import pytest
import torch
from torch.nn import functional as F

from segmentation import Config
from segmentation.models import BilateralPFBHead, build_model


@pytest.mark.parametrize("blocks,batch,height,width,parameters", [
    (0, 2, 32, 32, 16_586),
    (1, 1, 17, 25, 52_810),
    (2, 1, 4, 4, 89_034),
])
def test_head_backward_including_singleton_context(blocks, batch, height, width, parameters):
    torch.manual_seed(7)
    head = BilateralPFBHead(context_ir_blocks=blocks).train()
    assert sum(p.numel() for p in head.parameters()) == parameters
    x = torch.randn(batch, 64, height, width, requires_grad=True)
    logits = head(x)
    assert logits.shape == (batch, 150, height, width)
    F.cross_entropy(logits, torch.randint(150, (batch, height, width))).backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    for p in head.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


@pytest.mark.parametrize("source", ["pooled-fusion3", "context3"])
def test_segmentor_passes_exact_requested_backbone_features(source):
    model = build_model(Config(stem_pretrained=False, context_source=source)).eval()
    fusion3, context3, inputs = [], [], []
    tap = model.backbone.fusion3.register_forward_hook(lambda mod, args, out: fusion3.append(out))
    deep_tap = model.backbone.context3.register_forward_hook(lambda mod, args, out: context3.append(out))
    head_input = model.decode_head.register_forward_pre_hook(lambda mod, args: inputs.append(args))
    try:
        with torch.no_grad():
            logits = model(torch.randn(1, 3, 129, 193))
    finally:
        tap.remove()
        deep_tap.remove()
        head_input.remove()
    assert len(fusion3) == len(context3) == len(inputs) == 1
    assert inputs[0][0] is fusion3[0] and fusion3[0].shape == (1, 64, 17, 25)
    assert len(inputs[0]) == (2 if source == "context3" else 1)
    if source == "context3":
        assert inputs[0][1] is context3[0] and context3[0].shape == (1, 64, 5, 7)
    assert logits.shape == (1, 150, 17, 25)


def test_paper_attention_and_context_only_pooling_match_on_odd_input():
    torch.manual_seed(15)
    head = BilateralPFBHead().eval()
    x = torch.randn(1, 64, 17, 25)
    with torch.no_grad():
        reduced = head.spatial_attention.reduce(x)
        descriptor = torch.cat((reduced.amax(1, keepdim=True),
                                reduced.mean(1, keepdim=True)), dim=1)
        spatial_mask = head.spatial_attention.mask(descriptor)
        assert spatial_mask.shape == (1, 1, 17, 25)
        local = head.local_project(x * spatial_mask)

        pooled = F.avg_pool2d(x, 4, stride=4, ceil_mode=True, count_include_pad=False)
        assert pooled.shape == (1, 64, 5, 7)
        context = pooled + head.context_ir[0].transform(pooled)
        channel_mask = head.channel_attention.mask(context)
        assert channel_mask.shape == (1, 64, 1, 1)
        projected = head.context_project(context * channel_mask)
        upsampled = F.interpolate(projected, size=(17, 25), mode="nearest")
        smoothed = F.avg_pool2d(upsampled, 3, stride=1, padding=1, count_include_pad=False)

        fused = head.fuse(torch.cat((local, smoothed), dim=1))
        torch.testing.assert_close(head(x), head.classifier(fused))


def test_head_rejects_pyramid_and_incorrect_channel_width():
    head = BilateralPFBHead()
    x = torch.zeros(1, 64, 9, 13)
    for invalid in ((x, x, x), x[0], x[:, :32]):
        with pytest.raises(ValueError, match="single Fusion 3"):
            head(invalid)
    with pytest.raises(ValueError, match="context3"):
        head(x, x)
    with pytest.raises(ValueError, match="context_ir_blocks"):
        BilateralPFBHead(context_ir_blocks=-1)


def test_native_context_branch_uses_supplied_deep_feature_and_its_gradient():
    head = BilateralPFBHead().eval()
    f3 = torch.randn(1, 64, 17, 25, requires_grad=True)
    c3 = torch.randn(1, 64, 5, 7, requires_grad=True)
    head(f3, c3).square().mean().backward()
    for feature in (f3, c3):
        assert feature.grad is not None and feature.grad.abs().sum() > 0
