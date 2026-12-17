import torch
from torch.nn import functional as F

from segmentation.models.fusion_block import (
    DepthwiseSeparableResidual,
    MultiFieldDepthwiseResidual,
    segment_block,
    segment_block2,
)


def test_only_second_multilevel_refinement_gets_dilated_weights():
    head = segment_block2((64, 64, 64), hidden_channel=128, num_refine_blocks=3)
    assert [type(block) for block in head.refine] == [
        DepthwiseSeparableResidual, MultiFieldDepthwiseResidual, DepthwiseSeparableResidual,
    ]
    assert all(type(block) is DepthwiseSeparableResidual for block in segment_block(64, 128).refine)
    branch = head.refine[1].dilated
    assert branch.groups == branch.in_channels == branch.out_channels == 128
    assert branch.kernel_size == (3, 3) and branch.padding == branch.dilation == (2, 2)
    assert branch.bias is None and branch.weight.numel() == 1152
    assert torch.count_nonzero(branch.weight) == 0


def test_multifield_preserves_original_weights_and_initial_predictions():
    torch.manual_seed(17)
    baseline = DepthwiseSeparableResidual(8).eval()
    baseline_rng = torch.get_rng_state()
    torch.manual_seed(17)
    expanded = MultiFieldDepthwiseResidual(8).eval()
    assert torch.equal(torch.get_rng_state(), baseline_rng)
    shared = expanded.state_dict()
    del shared['dilated.weight']
    torch.testing.assert_close(shared, baseline.state_dict(), rtol=0, atol=0)
    with torch.no_grad():
        # 使原有 pointwise BN 传递残差，避免恒等输出掩盖分支错误。
        baseline.pointwise[1].weight.fill_(1)
        expanded.pointwise[1].weight.fill_(1)
        x = torch.rand(2, 8, 9, 13)
        torch.testing.assert_close(expanded(x), baseline(x), rtol=0, atol=0)


def test_dilated_and_local_convolutions_sum_before_shared_normalization():
    torch.manual_seed(32)
    block = MultiFieldDepthwiseResidual(8).train()
    with torch.no_grad():
        block.dilated.weight.normal_(0, 0.2)
        block.pointwise[1].weight.fill_(0.2)
    x = torch.rand(2, 8, 9, 13, requires_grad=True)
    before_bn = []
    local, norm = block.depthwise[0]
    hook = norm.register_forward_pre_hook(lambda module, args: before_bn.append(args[0]))
    result = block(x)
    hook.remove()
    assert result.shape == x.shape
    assert len(before_bn) == 1
    expected = F.conv2d(x, local.weight, padding=1, groups=8)
    expected = expected + F.conv2d(x, block.dilated.weight, padding=2, dilation=2, groups=8)
    torch.testing.assert_close(before_bn[0], expected)
    result.square().mean().backward()
    for weight in (x, local.weight, block.dilated.weight, block.pointwise[0].weight):
        assert weight.grad.isfinite().all() and weight.grad.abs().sum() > 0
