"""Checkpoint equivalence, learnability and training-loss regressions."""
from copy import deepcopy
from dataclasses import asdict, replace

import pytest
import torch
from torch.nn import functional as F

from segmentation import Config
from segmentation.checkpoints import load_full_model
from segmentation.config import prepare_config
from segmentation.engine import train_one_epoch
from segmentation.freezing import configure_trainable, set_training_mode
from segmentation.models import LRASPPHead, build_model
from test_v2_backbone import reference_modules


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize('spatial', [False, True])
@pytest.mark.parametrize('early', [False, True])
def test_v121_migration_preserves_trained_attention_and_logits(spatial, early):
    # Recreate V1.2.1's module structure, including its bias-free high classifier.
    cfg = Config(stem_pretrained=False, spatial_attention=spatial,
                 high_classifier_first=early, semantic_guidance=False)
    old = build_model(cfg).eval()
    old.decode_head.high_classifier.bias = None
    with torch.no_grad():
        old.decode_head.low_classifier.bias.uniform_(-1, 1)
        if spatial:
            old.decode_head.spatial_attention.weight.normal_(std=0.07)
    metadata = asdict(cfg)
    metadata['head_name'] = 'lr_aspp_v1_2_1'
    metadata.pop('semantic_guidance')
    metadata.pop('aux_loss_weight')
    checkpoint = {'config': metadata, 'model': old.state_dict()}
    current_cfg = replace(cfg, semantic_guidance=True)
    current = build_model(current_cfg).eval()
    load_full_model(current, checkpoint, current_cfg)
    for key, value in old.state_dict().items():
        torch.testing.assert_close(current.state_dict()[key], value, rtol=0, atol=0)
    assert torch.count_nonzero(current.decode_head.high_classifier.bias) == 0
    assert torch.count_nonzero(current.decode_head.semantic_guidance.weight) == 0
    for hw in [(64, 64), (65, 97)]:
        image = torch.randn(1, 3, *hw)
        with torch.no_grad():
            torch.testing.assert_close(current(image), old(image), atol=1e-6, rtol=1e-5)
    if spatial:
        del checkpoint['model']['decode_head.spatial_attention.weight']
        with pytest.raises(RuntimeError, match='Missing key'):
            load_full_model(current, checkpoint, current_cfg)


def test_v12_migration_preserves_both_main_and_auxiliary_logits():
    config, models, _ = reference_modules('Segmentation_V2_LR-ASPP_V1.2', '_reference_lr_v12')
    previous_cfg = config.Config(stem_pretrained=False)
    previous = models.build_model(previous_cfg).eval()
    with torch.no_grad():
        previous.decode_head.high_classifier.bias.uniform_(-1, 1)
    cfg = Config(stem_pretrained=False)
    current = build_model(cfg).eval()
    load_full_model(current, {'config': asdict(previous_cfg), 'model': previous.state_dict()}, cfg)
    for hw in [(64, 64), (65, 97)]:
        image = torch.randn(1, 3, *hw)
        with torch.no_grad():
            old_outputs = previous(image, return_aux=True)
            outputs = current(image, return_aux=True)
        for old, new in zip(old_outputs, outputs):
            torch.testing.assert_close(new, old, atol=1e-6, rtol=1e-5)


def test_current_checkpoint_cannot_silently_reinitialize_missing_guidance():
    cfg = Config(stem_pretrained=False)
    model = build_model(cfg)
    checkpoint = {'config': asdict(cfg), 'model': model.state_dict()}
    del checkpoint['model']['decode_head.semantic_guidance.weight']
    with pytest.raises(RuntimeError, match='Missing key'):
        load_full_model(model, checkpoint, cfg)


@pytest.mark.parametrize('spatial', [False, True])
def test_guidance_changes_channels_differently_and_receives_gradient_at_zero(spatial):
    torch.manual_seed(9)
    head = LRASPPHead(4, 3, width=8, refine_channels=24, spatial_attention=spatial).eval()
    low = torch.randn(2, 4, 13, 17)
    fused = torch.randn(2, 4, 13, 17)
    reference = deepcopy(head)
    reference.semantic_guidance = None
    torch.testing.assert_close(head((low, fused)), reference((low, fused)), rtol=0, atol=0)
    head((low, fused)).square().mean().backward()
    grad = head.semantic_guidance.weight.grad
    assert grad.isfinite().all() and grad.abs().sum() > 0
    captured = []
    hook = head.low_classifier.register_forward_pre_hook(lambda m, args: captured.append(args[0]))
    with torch.no_grad():
        head.semantic_guidance.weight[0, 0] = 1
        head.semantic_guidance.weight[1, 0] = -1
        head((low, fused))
    hook.remove()
    # Zero rows leave the remaining channels unchanged; opposite rows act differently.
    torch.testing.assert_close(captured[0][:, 2:], low[:, 2:], rtol=0, atol=0)
    assert not torch.allclose(captured[0][:, :2], low[:, :2])


def test_aux_only_supervises_high_branch_and_classifier_is_reused():
    model = build_model(Config(stem_pretrained=False)).eval()
    configure_trainable(model, ('decode_head',))
    image = torch.randn(1, 3, 65, 97)
    calls = []
    hook = model.decode_head.high_classifier.register_forward_hook(lambda m, args, out: calls.append(out))
    main, aux = model(image, return_aux=True)
    hook.remove()
    assert len(calls) == 1 and calls[0] is aux
    assert main.shape == (1, 150, 9, 13) and aux.shape == (1, 150, 5, 7)
    F.cross_entropy(aux, torch.randint(150, (1, 5, 7))).backward()
    head = model.decode_head
    for parameter in (head.high_classifier.weight, head.high_classifier.bias,
                      head.project[0].weight, head.gate[0].weight, head.refine[3].weight):
        assert parameter.grad is not None and parameter.grad.isfinite().all()
        assert parameter.grad.abs().sum() > 0
    for module in (head.low_classifier, head.semantic_guidance, head.spatial_attention):
        assert all(p.grad is None for p in module.parameters())
    assert all(p.grad is None for p in model.backbone.parameters())


@pytest.mark.parametrize('aux_weight', [0.0, 0.1])
def test_training_step_matches_masked_ce_and_weighted_gradients(aux_weight):
    torch.manual_seed(8)
    cfg = prepare_config(Config(mode='head', stem_pretrained=False, amp=False,
                               head_width=8, head_refine_channels=24, aux_loss_weight=aux_weight))
    model = build_model(cfg)
    configure_trainable(model, cfg.trainable_prefixes)
    reference = deepcopy(model)
    set_training_mode(reference, cfg.trainable_prefixes)
    images = torch.randn(2, 3, 33, 47)
    labels = torch.randint(150, (2, 33, 47))
    labels[:, ::2] = 255
    main, aux = reference(images, return_aux=True)

    def pixel_ce(logits):
        scaled = F.interpolate(logits, size=labels.shape[-2:], mode='bilinear', align_corners=False)
        valid = labels != 255
        return F.cross_entropy(scaled.permute(0, 2, 3, 1)[valid], labels[valid])

    expected = pixel_ce(main)
    if aux_weight:
        expected = expected + aux_weight * pixel_ce(aux)
    expected.backward()
    optimizer = torch.optim.SGD(model.decode_head.parameters(), lr=1e-3)
    batches = [(images, torch.full_like(labels, 255)), (images, labels)]
    actual = train_one_epoch(model, batches, optimizer, torch.amp.GradScaler('cpu', enabled=False),
                             cfg, torch.device('cpu'))
    assert actual == pytest.approx(expected.item(), abs=2e-6)
    for (name, parameter), (other_name, other) in zip(model.decode_head.named_parameters(),
                                                    reference.decode_head.named_parameters()):
        assert name == other_name
        torch.testing.assert_close(parameter.grad, other.grad, atol=3e-6, rtol=1e-5)
    assert all(p.grad is None for p in model.backbone.parameters())
    assert model.decode_head.semantic_guidance.weight.grad.abs().sum() > 0


@pytest.mark.parametrize('invalid', [-0.1, float('inf'), float('nan')])
def test_aux_weight_validation(invalid):
    with pytest.raises(ValueError, match='aux_loss_weight'):
        prepare_config(Config(aux_loss_weight=invalid))
