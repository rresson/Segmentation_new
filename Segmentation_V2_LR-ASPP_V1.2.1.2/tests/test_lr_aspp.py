import pytest
import torch
from torch.nn import functional as F

from segmentation.models import LRASPPHead


def _features(hw, *, requires_grad=False):
    # An odd-sized crop can make S4 one pixel smaller than 2 × the fusion maps.
    s4_hw = tuple(2 * n - n % 2 for n in hw)
    s4 = torch.randn(1, 2, *s4_hw, requires_grad=requires_grad)
    f1, f2, f3 = (torch.randn(1, 4, *hw, requires_grad=requires_grad) for _ in range(3))
    return s4, f1, f2, f3


def _up(x, size):
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


@pytest.mark.parametrize('feature_hw,gate_hw', [((32, 32), (1, 1)), ((129, 177), (2, 3)),
                                                ((13, 177), (1, 3))])
def test_figure_10_gate_and_s4_residual_fusion(feature_hw, gate_hw):
    torch.manual_seed(7)
    head = LRASPPHead(4, num_classes=3, width=8, refine_channels=24, s4_channels=2).eval()
    # Nonzero gates distinguish the two masks and sigmoid-before-upsampling order.
    with torch.no_grad():
        head.semantic_guidance.weight.normal_()
        head.spatial_attention.weight.normal_(std=0.1)
    s4, f1, f2, f3 = _features(feature_hw, requires_grad=True)
    output, aux = head((s4, f1, f2, f3), return_aux=True)

    # Independently reconstruct the original LR-ASPP high branch and pooling grid.
    high = F.avg_pool2d(f3, 2, 2, ceil_mode=True, count_include_pad=False)
    h, w = high.shape[-2:]
    kh, kw = min(49, h), min(49, w)
    pooled = torch.stack([
        torch.stack([high[:, :, i:i + kh, j:j + kw].mean(dim=(-2, -1))
                     for j in range(0, w - kw + 1, 20)], dim=-1)
        for i in range(0, h - kh + 1, 16)
    ], dim=-2)
    assert pooled.shape[-2:] == gate_hw
    gate = torch.sigmoid(head.gate[0](pooled))
    semantic = head.project(high)
    refined = F.relu(semantic + head.refine(semantic))
    expected_aux = head.high_classifier(refined * _up(gate, (h, w)))
    torch.testing.assert_close(aux, expected_aux)

    size = s4.shape[-2:]
    summary = torch.cat((f1.mean(1, keepdim=True), f1.amax(1, keepdim=True)), dim=1)
    spatial = 2 * torch.sigmoid(F.conv2d(summary, head.spatial_attention.weight, padding=1))
    guidance = _up(2 * torch.sigmoid(F.conv2d(high, head.semantic_guidance.weight)), size)
    residual = F.conv2d(f1 * spatial, head.f1_proj.weight) + F.conv2d(f2, head.f2_proj.weight)
    detail = s4 * guidance + _up(residual, size)
    expected = head.low_classifier(detail) + _up(expected_aux, size)
    torch.testing.assert_close(output, expected)
    output.square().mean().backward()
    for tensor in (s4, f1, f2, f3, head.f1_proj.weight, head.f2_proj.weight,
                   head.semantic_guidance.weight, head.spatial_attention.weight,
                   head.gate[0].weight, head.refine[3].weight):
        assert tensor.grad is not None and tensor.grad.isfinite().all() and tensor.grad.abs().sum() > 0


def test_default_and_narrow_head_budgets():
    head = LRASPPHead(64, 150)
    assert sum(p.numel() for p in head.parameters() if p.requires_grad) == 248_550
    assert head.refine[3].groups == head.refine[3].in_channels == 552
    for proj in (head.f1_proj, head.f2_proj, head.semantic_guidance):
        assert proj.weight.shape == (24, 64, 1, 1) and proj.bias is None
    assert head.low_classifier.weight.shape == (150, 24, 1, 1)
    narrow = LRASPPHead(64, 150, width=128, refine_channels=0)
    assert narrow.refine is None
    assert sum(p.numel() for p in narrow.parameters()) == 44_366
    with pytest.raises(ValueError, match="exceeding 255,000"):
        LRASPPHead(64, 150, width=168, refine_channels=576)


@pytest.mark.parametrize('detail_source,tap', [('fusion1', 1), ('fusion3', 3)])
def test_detail_source_selects_actual_backbone_outputs(detail_source, tap):
    from segmentation import Config
    from segmentation.models import build_model

    model = build_model(Config(stem_pretrained=False, detail_source=detail_source)).eval()
    stem = model.backbone.stem.backbone
    stem_calls, taps, inputs = [], [], []
    hooks = [block.register_forward_hook(lambda m, args, out: stem_calls.append((m, out)))
             for block in stem]
    hooks.append(model.backbone.register_forward_hook(lambda m, args, out: taps.append(out)))
    hooks.append(model.decode_head.register_forward_pre_hook(lambda m, args: inputs.append(args[0])))
    with torch.no_grad():
        logits, aux = model(torch.randn(1, 3, 65, 99), return_aux=True)
    for hook in hooks:
        hook.remove()

    assert [m for m, out in stem_calls] == list(stem)
    assert len(inputs) == len(taps) == 1
    s4, detail, f2, f3 = inputs[0]
    assert s4 is taps[0][0] is stem_calls[3][1]
    assert detail is taps[0][tap] and f2 is taps[0][2] and f3 is taps[0][3]
    assert s4.shape == (1, 24, 17, 25)
    assert detail.shape == f2.shape == f3.shape == (1, 64, 9, 13)
    assert logits.shape == (1, 150, 17, 25) and aux.shape == (1, 150, 5, 7)


@torch.no_grad()
def test_s4_features_match_both_existing_backbone_interfaces():
    from segmentation.models.seaformer import SeaFormerBackbone

    backbone = SeaFormerBackbone(pretrained_stem=False).eval()
    image = torch.randn(1, 3, 65, 99)
    f1, f2, f3, _ = backbone(image)
    s4, a, b, c = backbone(image, return_s4_fusions=True)
    torch.testing.assert_close((a, b, c), (f1, f2, f3))
    torch.testing.assert_close(backbone(image, return_pyramid=True), (s4, f2, f3))
    with pytest.raises(ValueError, match='return_pyramid'):
        backbone(image, return_pyramid=True, return_s4_fusions=True)


def test_spatial_attention_starts_at_identity_and_learns_a_mask():
    torch.manual_seed(5)
    head = LRASPPHead(4, 3, width=8, refine_channels=0, s4_channels=2).eval()
    no_mask = LRASPPHead(4, 3, width=8, refine_channels=0, s4_channels=2, spatial_attention=False).eval()
    assert head.spatial_attention.weight.shape == (1, 2, 3, 3)
    assert head.spatial_attention.bias is None
    no_mask.load_state_dict({k: v for k, v in head.state_dict().items()
                             if k != 'spatial_attention.weight'}, strict=True)
    features = _features((11, 13))
    s4, f1, _, _ = features
    baseline = no_mask(features)
    output = head(features)
    torch.testing.assert_close(output, baseline, rtol=0, atol=0)
    output.square().mean().backward()
    assert head.spatial_attention.weight.grad.abs().sum() > 0
    with torch.no_grad():
        head.spatial_attention.weight[:, :, 1, 1] = 0.25
        mask = 2 * torch.sigmoid(0.25 * (f1.mean(1, keepdim=True) + f1.amax(1, keepdim=True)))
        delta = _up(head.f1_proj(f1 * (mask - 1)), s4.shape[-2:])
        expected_delta = F.conv2d(delta, head.low_classifier.weight)
        torch.testing.assert_close(head(features) - baseline, expected_delta)


@pytest.mark.parametrize('hw', [(32, 32), (13, 17)])
def test_high_classifier_runs_at_chosen_resolution_with_equivalent_logits(hw):
    early = LRASPPHead(4, 3, width=8, refine_channels=24, s4_channels=2, high_classifier_first=True).eval()
    late = LRASPPHead(4, 3, width=8, refine_channels=24, s4_channels=2, high_classifier_first=False).eval()
    late.load_state_dict(early.state_dict(), strict=True)
    features = _features(hw)
    sizes = []
    for head in (early, late):
        head.high_classifier.register_forward_pre_hook(lambda m, args: sizes.append(args[0].shape[-2:]))
    torch.testing.assert_close(early(features), late(features), rtol=1e-5, atol=1e-6)
    assert sizes == [tuple((s + 1) // 2 for s in hw), tuple(features[0].shape[-2:])]
