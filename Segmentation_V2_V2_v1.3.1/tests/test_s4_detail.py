"""Regression tests for the shared wider V2 head and its stride-4 detail path."""
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from segmentation import Config
from segmentation.config import network_kwargs
from segmentation.models import build_model
from segmentation.models.network import main_network


def up(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def test_gated_s4_logits_are_added_before_resizing_and_backpropagate():
    torch.manual_seed(31)
    cfg = Config(stem_pretrained=False)
    assert (cfg.projection_width, cfg.head_width, cfg.use_s4) == (64, 200, True)
    model = build_model(cfg).eval()
    head = model.decode_head.segment_head
    detail = head.detail
    assert head.fusion[0][0].weight.shape == (200, 192, 1, 1)
    assert detail.gate.weight.shape == (24, 200, 1, 1)
    assert detail.refine[0][0].groups == 24
    assert detail.classifier.weight.shape == (150, 24, 1, 1)
    assert detail.gate.bias is None and detail.classifier.bias is None
    assert torch.count_nonzero(detail.gate.weight) == 0

    # Nonzero gates and odd sizes distinguish sigmoid-before-resize from the reverse.
    with torch.no_grad():
        detail.gate.weight.normal_(0, 0.7)
    blocks, semantic = [], []
    hooks = [block.register_forward_hook(lambda m, args, y: blocks.append((m, y)))
             for block in model.backbone.stem.backbone]
    hooks.append(head.pre_classifier.register_forward_hook(lambda m, args, y: semantic.append(y)))
    image = torch.randn(2, 3, 65, 97)
    output = model(image)
    for hook in hooks:
        hook.remove()

    assert [m for m, _ in blocks] == list(model.backbone.stem.backbone)
    s4, x = blocks[3][1], semantic[0]
    assert s4.shape == (2, 24, 17, 25)
    assert x.shape == (2, 200, 9, 13)
    size = s4.shape[-2:]
    with torch.no_grad():
        gate = up(2 * F.conv2d(x, detail.gate.weight).sigmoid(), size)
        low = F.conv2d(detail.refine(s4) * gate, detail.classifier.weight)
        high = F.conv2d(x, head.classifier.weight, head.classifier.bias)
        expected = up(up(high, size) + low, image.shape[-2:])
    torch.testing.assert_close(output, expected)
    output.square().mean().backward()
    for layer in (head.proj1[0][0], head.proj2[0][0], head.proj3[0][0], head.classifier,
                  detail.gate, detail.refine[0][0], detail.classifier):
        grad = layer.weight.grad
        assert grad is not None and grad.isfinite().all() and grad.abs().sum() > 0


@torch.no_grad()
def test_backbone_taps_and_width_only_ablation():
    cfg = Config(stem_pretrained=False)
    model = build_model(cfg).eval()
    image = torch.randn(1, 3, 65, 97)
    baseline = model.backbone(image)
    features = model.backbone(image, return_s4=True)
    assert len(baseline) == 4 and len(features) == 5
    torch.testing.assert_close(baseline, features[:4], rtol=0, atol=0)
    assert features[4].shape == (1, 24, 17, 25)

    ablated = build_model(replace(cfg, use_s4=False)).eval()
    assert not any(".detail." in key for key in ablated.state_dict())
    captured = []
    hook = ablated.decode_head.segment_head.classifier.register_forward_hook(
        lambda m, args, y: captured.append(y))
    output = ablated(image)
    hook.remove()
    torch.testing.assert_close(output, up(captured[0], image.shape[-2:]))


@pytest.mark.parametrize("aux", [False, True])
def test_parameter_cap_includes_backbone_and_optional_auxiliary_head(aux):
    cfg = Config(stem_pretrained=False, use_aux=aux)
    model = build_model(cfg)
    model.backbone.requires_grad_(False)
    count = sum(p.numel() for p in model.parameters())
    if aux:
        assert sum(p.numel() for p in model.decode_head.auxiliary_head.parameters()) == 7_766
    assert count <= 1_000_000
    assert sum(p.numel() for p in model.backbone.parameters()) == 757_860
    assert count == sum(p.numel() for p in model.decode_head.parameters()) + 757_860


@pytest.mark.parametrize("options", [{"attention_type": "multiscale"}, {"head_width": 256}])
def test_over_budget_settings_rejected_in_both_entrypoints(options):
    cfg = Config(stem_pretrained=False, **options)
    with pytest.raises(ValueError, match="1,000,000"):
        main_network(**network_kwargs(cfg), stem_pretrained=False)
    with pytest.raises(ValueError, match="1,000,000"):
        build_model(cfg)


def test_optional_auxiliary_head_cannot_bypass_the_limit(monkeypatch):
    cfg = Config(stem_pretrained=False, head_width=212)
    count = sum(p.numel() for p in build_model(cfg).parameters())
    assert count <= 1_000_000 < count + 7_766

    def forbidden_download(*args, **kwargs):
        pytest.fail("Reject over-budget models before downloading stem weights")

    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", forbidden_download)
    with pytest.raises(ValueError, match="1,000,000"):
        build_model(replace(cfg, use_aux=True, stem_pretrained=True))
