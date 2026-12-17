from contextlib import ExitStack

import pytest
import torch
from torch.nn import functional as F

from segmentation import Config
from segmentation.models import BilateralPFBHead, build_model


@pytest.mark.parametrize("blocks,batch,height,width,parameters", [
    (0, 2, 32, 32, 202_814),
    (1, 1, 17, 25, 239_038),
    (2, 1, 4, 4, 239_166),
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


def reference_fusion(stage, local, high):
    reduced = stage.spatial_attention.reduce(local)
    descriptors = torch.cat((reduced.amax(1, keepdim=True),
                             reduced.mean(1, keepdim=True)), dim=1)
    spatial_mask = stage.spatial_attention.mask(descriptors)
    assert spatial_mask.shape == (local.size(0), 1, *local.shape[-2:])
    low = stage.local_project(local * spatial_mask)

    channel_mask = stage.channel_attention.mask(high)
    assert channel_mask.shape == (high.size(0), high.size(1), 1, 1)
    projected = stage.context_project(high * channel_mask)
    up = F.interpolate(projected, size=local.shape[-2:], mode="nearest")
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
        stage16 = reference_fusion(head.stage16, c2, deep)
        assert stage16.shape == (1, 64, 9, 13)
        stage8 = reference_fusion(head.stage8, f3, head.refine16(stage16))
        assert stage8.shape == (1, 48, 17, 25)
        logits = head.classifier(stage8)
        torch.testing.assert_close(head(f3, c2), logits)
        torch.testing.assert_close(head(f3, c2, pooled), logits)


@pytest.mark.parametrize("bad_input", [
    [(1, 32, 17, 25), (1, 64, 9, 13)],
    [(1, 64, 17, 25), (1, 64, 17, 25)],
    [(1, 64, 17, 25), (1, 64, 9, 13), (1, 64, 9, 13)],
    [(1, 64, 17, 25), (2, 64, 9, 13), (1, 64, 5, 7)],
])
def test_head_rejects_wrong_v2_feature_shapes(bad_input):
    with pytest.raises(ValueError):
        BilateralPFBHead()(*(torch.zeros(shape) for shape in bad_input))
