import pytest
import torch
from torch.nn import functional as F

from segmentation import Config
from segmentation.config import network_kwargs
from segmentation.models import build_model
from segmentation.models.fusion_block import MultiScaleSemanticInjection
from segmentation.models.network import main_network


def test_shared_projection_and_gate_bias_on_an_odd_grid():
    torch.manual_seed(17)
    block = MultiScaleSemanticInjection(64, 128)
    assert sum(p.numel() for p in block.parameters()) == 5_120
    fused = torch.randn(1, 128, 9, 13)
    context = torch.randn(1, 64, 5, 7, requires_grad=True)
    with torch.no_grad():
        torch.testing.assert_close(block(fused, context), fused, rtol=0, atol=0)
        block.project[-1].weight.normal_(0, 0.15)

    sizes = []
    hook = block.project.register_forward_hook(lambda module, args, out: sizes.append(out.shape[-2:]))
    actual = block(fused, context)
    hook.remove()
    assert sizes == [(1, 1), (2, 2), (4, 4)]
    with torch.no_grad():
        maps = []
        for size in (1, 2, 4):
            x = F.adaptive_avg_pool2d(context, size)
            x = F.relu6(F.conv2d(x, block.project[0].weight))
            x = F.conv2d(x, block.project[2].weight)
            maps.append(F.interpolate(x, (9, 13), mode="bilinear", align_corners=False))
        gate, bias = torch.stack(maps).mean(0).chunk(2, dim=1)
        torch.testing.assert_close(actual, fused * (2 * gate.sigmoid()) + bias)
    actual.square().mean().backward()
    for tensor in (context, *block.parameters()):
        assert tensor.grad.isfinite().all() and tensor.grad.abs().sum() > 0


@pytest.mark.parametrize("adapted", [False, True])
def test_context2_conditions_fusion_before_refinement_without_auxiliary_head(adapted):
    cfg = Config(stem_pretrained=False, head_name="multilevel", use_aux=False)
    if adapted:
        model = build_model(cfg)
        encoder, head = model.backbone, model.decode_head.segment_head
    else:
        model = main_network(**network_kwargs(cfg), stem_pretrained=False)
        encoder, head = model, model.segment_head
    model.eval()
    features, injection, refine = [], [], []
    encoder.context2.register_forward_hook(lambda module, args, out: features.append(out))
    head.fusion.register_forward_hook(lambda module, args, out: features.append(out))
    head.semantic_injection.register_forward_hook(lambda module, args, out: injection.append((args, out)))
    head.refine.register_forward_pre_hook(lambda module, args: refine.append(args[0]))
    with torch.no_grad():
        head.semantic_injection.project[-1].weight.normal_(0, 0.1)
        output = model(torch.randn(1, 3, 65, 97))
    assert output.shape == (1, 150, 65, 97)
    context2, fused = features
    assert context2.shape == (1, 64, 5, 7)
    assert fused.shape == (1, 128, 9, 13)
    ((args, modulated),) = injection
    assert args[0] is fused and args[1] is context2
    assert refine[0] is modulated
