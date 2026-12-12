import pytest
import torch
from torch.nn import functional as F

from segmentation.models import LRASPPHead


@pytest.mark.parametrize('feature_hw,gate_hw', [((32, 32), (1, 1)), ((129, 177), (2, 3)),
                                                ((13, 177), (1, 3))])
def test_figure_10_gate_and_logit_fusion(feature_hw, gate_hw):
    torch.manual_seed(7)
    head = LRASPPHead(4, num_classes=3, width=8, refine_channels=24).eval()
    low, fused = (torch.randn(1, 4, *feature_hw, requires_grad=True) for _ in range(2))
    output = head((low, fused))

    # 独立按图 10 取大窗口的平均值，检查池化步幅、门控和两路分类的相加顺序。
    high = F.avg_pool2d(fused, 2, 2, ceil_mode=True, count_include_pad=False)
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
    gated = refined * F.interpolate(gate, size=(h, w), mode='bilinear', align_corners=False)
    expected = head.low_classifier(low) + head.high_classifier(
        F.interpolate(gated, size=feature_hw, mode='bilinear', align_corners=False))
    torch.testing.assert_close(output, expected)
    output.square().mean().backward()
    for grad in (low.grad, fused.grad, head.gate[0].weight.grad, head.refine[3].weight.grad):
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0



def test_default_and_legacy_head_budgets():
    head = LRASPPHead(64, 150)
    assert sum(p.numel() for p in head.parameters() if p.requires_grad) == 249_792
    assert head.refine[3].groups == head.refine[3].in_channels == 552
    old = LRASPPHead(64, 150, width=128, refine_channels=0)
    assert old.refine is None
    assert sum(p.numel() for p in old.parameters()) == 45_608
    with pytest.raises(ValueError, match="exceeding 250,000"):
        LRASPPHead(64, 150, width=168, refine_channels=560)


@pytest.mark.parametrize('detail_source,tap', [('fusion1', 0), ('fusion3', 2)])
def test_detail_source_selects_actual_backbone_outputs(detail_source, tap):
    from segmentation import Config
    from segmentation.models import build_model

    model = build_model(Config(stem_pretrained=False, detail_source=detail_source)).eval()
    taps, inputs = [], []
    backbone = model.backbone.register_forward_hook(lambda module, args, output: taps.append(output))
    head = model.decode_head.register_forward_pre_hook(lambda module, args: inputs.append(args[0]))
    with torch.no_grad():
        model(torch.randn(1, 3, 65, 99))
    backbone.remove()
    head.remove()
    assert inputs[0][0] is taps[0][tap]
    assert inputs[0][1] is taps[0][2]


def test_spatial_attention_starts_at_identity_and_learns_a_mask():
    head = LRASPPHead(4, 3, width=8, refine_channels=0).eval()
    old = LRASPPHead(4, 3, width=8, refine_channels=0, spatial_attention=False).eval()
    assert head.spatial_attention.weight.shape == (1, 2, 3, 3)
    assert head.spatial_attention.bias is None
    old.load_state_dict({k: v for k, v in head.state_dict().items()
                         if k != 'spatial_attention.weight'}, strict=True)
    torch.manual_seed(5)
    low, fused = (torch.randn(1, 4, 11, 13) for _ in range(2))
    baseline = old((low, fused))
    output = head((low, fused))
    torch.testing.assert_close(output, baseline, rtol=0, atol=0)
    output.square().mean().backward()
    assert head.spatial_attention.weight.grad.abs().sum() > 0
    with torch.no_grad():
        head.spatial_attention.weight[:, :, 1, 1] = 0.25
        mask = 2 * torch.sigmoid(0.25 * (low.mean(1, keepdim=True) + low.amax(1, keepdim=True)))
        expected_delta = head.low_classifier(low * mask) - head.low_classifier(low)
        torch.testing.assert_close(head((low, fused)) - baseline, expected_delta)


@pytest.mark.parametrize('hw', [(32, 32), (13, 17)])
def test_high_classifier_runs_at_chosen_resolution_with_equivalent_logits(hw):
    early = LRASPPHead(4, 3, width=8, refine_channels=24, high_classifier_first=True).eval()
    late = LRASPPHead(4, 3, width=8, refine_channels=24, high_classifier_first=False).eval()
    late.load_state_dict(early.state_dict(), strict=True)
    inputs = tuple(torch.randn(1, 4, *hw) for _ in range(2))
    sizes = []
    for head in (early, late):
        head.high_classifier.register_forward_pre_hook(lambda module, args: sizes.append(args[0].shape[-2:]))
    torch.testing.assert_close(early(inputs), late(inputs), rtol=1e-5, atol=1e-6)
    assert sizes == [tuple((s + 1) // 2 for s in hw), hw]
    sizes.clear()
    early_main, early_aux = early(inputs, return_aux=True)
    late_main, late_aux = late(inputs, return_aux=True)
    assert sizes == [early_aux.shape[-2:], hw, early_aux.shape[-2:]]
    torch.testing.assert_close(early_aux, late_aux, rtol=0, atol=0)
    torch.testing.assert_close(early_main, early(inputs), rtol=0, atol=0)
    torch.testing.assert_close(late_main, late(inputs), rtol=0, atol=0)
