import pytest
import torch
from torch.nn import functional as F

from segmentation.models import LRASPPHead


@pytest.mark.parametrize('feature_hw,gate_hw', [((32, 32), (1, 1)), ((129, 177), (2, 3)),
                                                ((13, 177), (1, 3))])
def test_figure_10_gate_and_logit_fusion(feature_hw, gate_hw):
    torch.manual_seed(7)
    head = LRASPPHead(4, num_classes=3, width=8, refine_channels=24, low_channels=2).eval()
    low_hw = tuple(2 * side - 1 for side in feature_hw)
    low = torch.randn(1, 2, *low_hw, requires_grad=True)
    fused = torch.randn(1, 4, *feature_hw, requires_grad=True)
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
    expected = head.low_classifier(low) + F.interpolate(
        head.high_classifier(gated), size=low_hw, mode='bilinear', align_corners=False)
    torch.testing.assert_close(output, expected)
    output.square().mean().backward()
    for grad in (low.grad, fused.grad, head.gate[0].weight.grad, head.refine[3].weight.grad):
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_default_and_unrefined_head_budgets():
    head = LRASPPHead(64, 150)
    assert head.low_classifier.in_channels == 24
    assert sum(p.numel() for p in head.parameters() if p.requires_grad) == 241_308
    assert head.refine[3].groups == head.refine[3].in_channels == 544
    unrefined = LRASPPHead(64, 150, width=128, refine_channels=0)
    assert unrefined.refine is None
    assert sum(p.numel() for p in unrefined.parameters()) == 39_916
    within_budget = LRASPPHead(64, 150, width=168, refine_channels=568)
    assert sum(p.numel() for p in within_budget.parameters()) == 249_684
    with pytest.raises(ValueError, match="exceeding 250,000"):
        LRASPPHead(64, 150, width=168, refine_channels=569)


def test_detail_gate_starts_as_identity_and_learns_spatial_weighting():
    torch.manual_seed(17)
    head = LRASPPHead(8, 3, width=8, refine_channels=0, low_channels=8)
    detail = torch.randn(2, 8, 13, 19)
    fused = torch.randn(2, 8, 7, 10)
    attention = head.low_attention
    for training in (False, True):
        attention.train(training)
        torch.testing.assert_close(attention(detail), detail, atol=0, rtol=0)

    optimizer = torch.optim.SGD(attention.parameters(), lr=0.1)
    head((detail, fused)).square().mean().backward()
    assert attention.mask[1].weight.grad.abs().sum() > 0
    optimizer.step()
    optimizer.zero_grad()

    captured = []
    handle = head.low_classifier.register_forward_pre_hook(
        lambda module, args: captured.append(args[0]))
    output = head((detail, fused))
    handle.remove()
    reduced = attention.reduce(detail)
    summary = torch.cat((reduced.amax(1, keepdim=True), reduced.mean(1, keepdim=True)), 1)
    expected = detail * (2 * attention.mask(summary).sigmoid())
    torch.testing.assert_close(captured[0], expected)
    assert not torch.equal(captured[0], detail)
    output.square().mean().backward()
    assert attention.reduce[0].weight.grad.abs().sum() > 0
