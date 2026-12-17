import pytest
import torch
from torch.nn import functional as F

from segmentation.models import LRASPPHead


@pytest.mark.parametrize('feature_hw,gate_hw', [((32, 32), (1, 1)), ((129, 177), (2, 3)),
                                                ((13, 177), (1, 3))])
def test_figure_10_gate_and_logit_fusion(feature_hw, gate_hw):
    torch.manual_seed(7)
    head = LRASPPHead(4, num_classes=3, width=8, refine_channels=24, low_channels=4).eval()
    with torch.no_grad():
        head.semantic_gate.weight.normal_(0, 0.5)
    low_hw = (feature_hw[0] * 2 - 1, feature_hw[1] * 2)
    low = torch.randn(1, 4, *low_hw, requires_grad=True)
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
    mask = 2 * F.conv2d(high, head.semantic_gate.weight).sigmoid()
    mask = F.interpolate(mask, size=low_hw, mode='bilinear', align_corners=False)
    semantic_logits = F.interpolate(head.high_classifier(gated), size=low_hw,
                                    mode='bilinear', align_corners=False)
    expected = head.low_classifier(low * mask) + semantic_logits
    torch.testing.assert_close(output, expected)
    output.square().mean().backward()
    for grad in (low.grad, fused.grad, head.semantic_gate.weight.grad, head.gate[0].weight.grad, head.refine[3].weight.grad):
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0



def test_default_and_legacy_head_budgets():
    head = LRASPPHead(64, 150)
    assert sum(p.numel() for p in head.parameters() if p.requires_grad) == 245_460
    assert head.refine[3].groups == head.refine[3].in_channels == 552
    old = LRASPPHead(64, 150, width=128, refine_channels=0, low_channels=24)
    assert old.refine is None
    assert sum(p.numel() for p in old.parameters()) == 41_276
    with pytest.raises(ValueError, match="exceeding 250,000"):
        LRASPPHead(64, 150, width=168, refine_channels=576, low_channels=24)


def test_semantic_and_local_gates_are_identity_at_initialization_and_independent():
    torch.manual_seed(22)
    head = LRASPPHead(4, 3, width=8, refine_channels=0, low_channels=6,
                      semantic_gate=True, local_attention=True).eval()
    low = torch.rand(2, 6, 17, 19)
    fused = torch.rand(2, 4, 9, 10)
    high = F.avg_pool2d(fused, 2, 2, ceil_mode=True, count_include_pad=False)

    def fused_output_with_detail(detail, aux):
        up = F.interpolate(aux, size=low.shape[-2:], mode='bilinear', align_corners=False)
        return up + head.low_classifier(detail)

    output, aux = head((low, fused), return_aux=True)
    # Bilinear interpolation of a constant on an odd grid can differ by one FP32 ULP.
    torch.testing.assert_close(output, fused_output_with_detail(low, aux), rtol=1e-5, atol=1e-6)
    assert torch.count_nonzero(head.semantic_gate.weight) == 0 and head.semantic_gate.bias is None
    output.square().mean().backward()
    assert head.semantic_gate.weight.grad.abs().sum() > 0
    assert head.low_attention.mask[-1].weight.grad.abs().sum() > 0

    with torch.no_grad():
        head.semantic_gate.weight.normal_()
        head.low_attention.mask[-1].weight.fill_(1)
    local_inputs = []
    hook = head.low_attention.register_forward_pre_hook(lambda mod, args: local_inputs.append(args[0]))
    output, updated_aux = head((low, fused), return_aux=True)
    hook.remove()
    torch.testing.assert_close(local_inputs[0], low, rtol=0, atol=0)
    torch.testing.assert_close(updated_aux, aux, rtol=0, atol=0)
    guided_mask = F.interpolate(2 * head.semantic_gate(high).sigmoid(), size=low.shape[-2:],
                                mode='bilinear', align_corners=False)
    expected = fused_output_with_detail(head.low_attention(low) * guided_mask, aux)
    torch.testing.assert_close(output, expected)
