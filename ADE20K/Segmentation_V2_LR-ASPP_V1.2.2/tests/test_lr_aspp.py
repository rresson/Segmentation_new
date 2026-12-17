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
    assert sum(p.numel() for p in head.parameters() if p.requires_grad) == 339_012
    assert head.refine[3].groups == head.refine[3].in_channels == 552
    old = LRASPPHead(64, 150, width=128, refine_channels=0)
    assert old.refine is None
    assert sum(p.numel() for p in old.parameters()) == 119_468
    with pytest.raises(ValueError, match="exceeding 250,000"):
        LRASPPHead(64, 150, width=168, refine_channels=560)


@pytest.mark.parametrize("auxiliary_loss", [False, True])
def test_pooled_residual_reaches_main_and_aux_and_trains_at_batch_one(auxiliary_loss):
    torch.manual_seed(42)
    head = LRASPPHead(4, num_classes=3, width=8, refine_channels=16).train()
    low, fused = torch.randn(1, 4, 15, 21), torch.randn(1, 4, 15, 21)
    high = head.high_pool(fused)
    assert high.shape[-2:] == (8, 11)
    assert [branch[0](high).shape[-2:] for branch in head.pyramid] == [(1, 1), (2, 2), (4, 4)]
    assert all(torch.count_nonzero(branch[-1].weight) == 0 for branch in head.pyramid)
    optimizer = torch.optim.SGD(head.parameters(), lr=0.1)
    for step in range(2):
        main, aux = head((low, fused), return_aux=True)
        assert main.shape == (1, 3, 15, 21) and aux.shape == (1, 3, 8, 11)
        optimizer.zero_grad()
        (aux if auxiliary_loss else main).square().mean().backward()
        for branch in head.pyramid:
            assert branch[-1].weight.grad.abs().sum() > 0
            if step == 1:
                assert branch[1].weight.grad.abs().sum() > 0
        optimizer.step()

    head.eval()
    with torch.no_grad():
        # Independently reconstruct the modified features, including placement before the original gate.
        base = head.project(high)
        base = torch.relu(base + head.refine(base))
        context = torch.zeros_like(base)
        for bins, branch in zip((1, 2, 4), head.pyramid, strict=True):
            x = F.adaptive_avg_pool2d(high, bins)
            x = F.conv2d(F.relu(F.conv2d(x, branch[1].weight)), branch[-1].weight)
            context += F.interpolate(x, high.shape[-2:], mode='bilinear', align_corners=False)
        gate = head.gate(high.mean(dim=(-2, -1), keepdim=True))
        gated = (base + context) * gate
        main, aux = head((low, fused), return_aux=True)
        torch.testing.assert_close(aux, head.high_classifier(gated))
        up = F.interpolate(gated, low.shape[-2:], mode='bilinear', align_corners=False)
        torch.testing.assert_close(main, head.low_classifier(low) + head.high_classifier(up))
