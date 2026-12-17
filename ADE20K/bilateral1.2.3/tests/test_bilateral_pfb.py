from contextlib import ExitStack

import pytest
import torch
from torch.nn import functional as F

from segmentation import Config
from segmentation.models import BilateralPFBHead, build_model


@pytest.mark.parametrize("blocks,batch,height,width,parameters", [
    (0, 2, 32, 32, 201_710),
    (1, 1, 17, 25, 237_934),
    (2, 1, 4, 4, 238_062),
])
def test_head_backward_including_singleton_context(blocks, batch, height, width, parameters):
    torch.manual_seed(7)
    head = BilateralPFBHead(context_ir_blocks=blocks).train()
    assert sum(p.numel() for p in head.parameters()) == parameters
    features = [
        torch.randn(batch, 64, (height + scale - 1) // scale,
                    (width + scale - 1) // scale, requires_grad=True)
        for scale in (1, 2, 4)
    ]
    logits = head(*features)
    assert logits.shape == (batch, 150, height, width)
    F.cross_entropy(logits, torch.randint(150, (batch, height, width))).backward()
    for feature in features:
        assert feature.grad is not None and feature.grad.abs().sum() > 0
    for p in head.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


@pytest.mark.parametrize("source", ["pooled-fusion3", "context3"])
def test_segmentor_passes_exact_requested_backbone_features(source):
    assert Config().context_source == "context3"
    model = build_model(Config(stem_pretrained=False, context_source=source)).eval()
    features, inputs = {}, []
    with ExitStack() as hooks, torch.no_grad():
        for name in ("fusion3", "context2", "context3"):
            layer = getattr(model.backbone, name)
            hooks.enter_context(layer.register_forward_hook(
                lambda mod, args, out, name=name: features.update({name: out})
            ))
        hooks.enter_context(model.decode_head.register_forward_pre_hook(
            lambda mod, args: inputs.append(args)
        ))
        logits = model(torch.randn(1, 3, 129, 193))
    expected = ["fusion3", "context2"]
    if source == "context3":
        expected.append("context3")
    assert len(inputs) == 1 and len(inputs[0]) == len(expected)
    for tensor, name in zip(inputs[0], expected):
        assert tensor is features[name]
    assert [features[name].shape[-2:] for name in ("fusion3", "context2", "context3")] == [
        (17, 25), (9, 13), (5, 7)
    ]
    assert logits.shape == (1, 150, 17, 25)


def reference_fusion(stage, local, gated_context):
    reduced = stage.spatial_attention.reduce(local)
    descriptors = torch.cat((reduced.amax(1, keepdim=True),
                             reduced.mean(1, keepdim=True)), dim=1)
    spatial_mask = stage.spatial_attention.mask(descriptors)
    assert spatial_mask.shape == (local.size(0), 1, *local.shape[-2:])
    low = stage.local_project(local * spatial_mask)

    up = F.interpolate(gated_context, size=local.shape[-2:], mode="nearest")
    smooth = F.avg_pool2d(up, 3, stride=1, padding=1, count_include_pad=False)
    return stage.fuse(torch.cat((low, smooth), dim=1))


def test_both_stages_use_context_only_pooling_and_match_native_or_pooled_input():
    torch.manual_seed(15)
    head = BilateralPFBHead().eval()
    f3 = torch.randn(1, 64, 17, 25)
    c2 = torch.randn(1, 64, 9, 13)
    pooled = F.avg_pool2d(f3, 4, stride=4, ceil_mode=True, count_include_pad=False)
    with torch.no_grad():
        deep = head.deep_project(head.context_ir(pooled))
        channel_mask = head.stage16.channel_attention.mask(deep)
        assert channel_mask.shape == (1, 96, 1, 1)
        gated_deep = head.stage16.context_project(deep * channel_mask)
        stage16 = reference_fusion(head.stage16, c2, gated_deep)
        assert stage16.shape == (1, 64, 9, 13)
        middle = head.refine16(stage16)
        small_gate = head.stage8.projected_gate(middle.mean((2, 3), keepdim=True)).sigmoid()
        assert small_gate.shape == (1, 48, 1, 1)
        stage8 = reference_fusion(head.stage8, f3, head.stage8.context_project(middle) * small_gate)
        assert stage8.shape == (1, 48, 17, 25)
        logits = head.classifier(stage8)
        torch.testing.assert_close(head(f3, c2), logits)
        torch.testing.assert_close(head(f3, c2, pooled), logits)


def test_stage8_large_rectangular_gate_resizes_after_projection_and_trains():
    torch.manual_seed(19)
    stage = BilateralPFBHead().stage8.eval()
    local = torch.randn(1, 64, 131, 195)
    high = torch.randn(1, 64, 66, 98, requires_grad=True)
    with torch.no_grad():
        pooled = F.avg_pool2d(high, kernel_size=49, stride=(16, 20))
        gate = stage.projected_gate(pooled).sigmoid()
        assert gate.shape == (1, 48, 2, 3)
        gate = F.interpolate(gate, size=high.shape[-2:], mode="bilinear", align_corners=False)
        expected = reference_fusion(stage, local, stage.context_project(high) * gate)

    actual = stage(local, high)
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    for tensor in (high, stage.projected_gate.weight, stage.projected_gate.bias, stage.context_project[0].weight):
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0


@pytest.mark.parametrize("bad_input", [
    [(1, 32, 17, 25), (1, 64, 9, 13)],
    [(1, 64, 17, 25), (1, 64, 17, 25)],
    [(1, 64, 17, 25), (1, 64, 9, 13), (1, 64, 9, 13)],
    [(1, 64, 17, 25), (2, 64, 9, 13), (1, 64, 5, 7)],
])
def test_head_rejects_wrong_v2_feature_shapes(bad_input):
    with pytest.raises(ValueError):
        BilateralPFBHead()(*(torch.zeros(shape) for shape in bad_input))
