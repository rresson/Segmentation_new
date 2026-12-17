import torch
from torch.nn import functional as F

from segmentation.models.fusion_block import segment_block2


def test_spatial_weights_act_on_projected_features_before_fusion():
    torch.manual_seed(7)
    head = segment_block2((64, 64, 64), hidden_channel=200).eval()
    features = [torch.randn(2, 64, 9, 13) for _ in range(3)]
    projected = [layer(x) for layer, x in zip((head.proj1, head.proj2, head.proj3), features)]
    weights = head.spatial_weights(*projected)
    assert weights.shape == (2, 3, 9, 13)
    torch.testing.assert_close(weights, torch.ones_like(weights), atol=0, rtol=0)
    weights[:, 1].mean().backward()
    conv = head.spatial_weights.conv
    assert conv.weight.grad.abs().sum() > 0

    with torch.no_grad():
        conv.weight.normal_(0, 0.15)
        descriptors = torch.stack([stat for p in projected for stat in (p.mean(1), p.amax(1))], dim=1)
        expected = 3 * F.softmax(F.conv2d(descriptors, conv.weight, padding=1), dim=1)
        torch.testing.assert_close(expected.sum(1), torch.full((2, 9, 13), 3.0))
        captured = []
        hook = head.fusion.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
        output = head(*features, output_size=(65, 97), s4=torch.randn(2, 24, 17, 25))
        hook.remove()
        assert output.shape == (2, 150, 65, 97)
        assert captured[0].shape == (2, 192, 9, 13)
        for actual, weight, feature in zip(captured[0].chunk(3, 1), expected.chunk(3, 1), projected):
            torch.testing.assert_close(actual, weight * feature)
