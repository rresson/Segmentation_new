import pytest
import torch
from torch.nn import functional as F

from segmentation.models import PPLiteSegHead


def test_spatial_pyramid_accepts_single_image_and_odd_shapes():
    torch.manual_seed(7)
    head = PPLiteSegHead(num_classes=150).train()
    inputs = tuple(torch.randn(1, 64, h, w, requires_grad=True)
                   for h, w in ((9, 13), (5, 7), (3, 4)))

    logits = head(inputs)
    assert logits.shape == (1, 150, 9, 13)
    loss = F.cross_entropy(logits, torch.randint(150, (1, 9, 13)))
    loss.backward()

    for feature in inputs:
        assert feature.grad is not None and torch.isfinite(feature.grad).all()
        assert feature.grad.abs().sum() > 0
    for parameter in head.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_default_decoder_budget_counts_all_training_parameters():
    head = PPLiteSegHead(num_classes=150)
    assert sum(p.numel() for p in head.parameters()) == 239_456


def test_decoder_rejects_wrong_v2_features_before_fusion():
    head = PPLiteSegHead().eval()
    f8 = torch.empty(1, 64, 9, 13)
    c16 = torch.empty(1, 64, 5, 7)
    c32 = torch.empty(1, 64, 3, 4)
    for features in ((f8, f8, f8), (f8, c32, c16)):
        with pytest.raises(ValueError, match="spatial strides"):
            head(features)
    with pytest.raises(ValueError, match="64"):
        head((f8[:, :24], c16, c32))


def test_context_and_decoder_follow_paper_at_each_resolution():
    torch.manual_seed(20)
    head = PPLiteSegHead().eval()
    inputs = [torch.randn(1, 64, h, w) for h, w in ((11, 15), (6, 8), (3, 4))]
    low, middle, deep = inputs
    with torch.no_grad():
        bins = [branch(deep) for branch in head.sppm.branches]
        assert [tuple(pool.shape[-2:]) for pool in bins] == [(1, 1), (2, 2), (4, 4)]
        context = sum(F.interpolate(pool, size=deep.shape[-2:], mode='bilinear',
                                    align_corners=False) for pool in bins)
        decoded = head.sppm.out(context)
        for arm, skip, out_channels in ((head.fuse16, middle, 64), (head.fuse8, low, 32)):
            lateral = arm.lateral(skip)
            high = F.interpolate(decoded, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            descriptor = torch.cat([stat(x, dim=1, keepdim=True) for x in (lateral, high)
                                    for stat in (torch.mean, torch.amax)], dim=1)
            alpha = arm.attention(descriptor)
            assert alpha.shape == (1, 1, *skip.shape[-2:])
            decoded = arm.out(alpha * lateral + (1 - alpha) * high)
            assert decoded.shape == (1, out_channels, *skip.shape[-2:])
        torch.testing.assert_close(head(inputs), head.classifier(decoded))
