from copy import deepcopy
from dataclasses import asdict
import importlib
import importlib.util
from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

from segmentation import Config
from segmentation.checkpoints import load_backbone
from segmentation.config import prepare_config
from segmentation.engine import train_one_epoch, validate
from segmentation.freezing import configure_trainable, set_training_mode
from segmentation.models import build_model


def load_original_project():
    folder = Path(__file__).resolve().parents[2] / 'Segmentation_V2_LR-ASPP_V1.2/segmentation'
    if not (folder / '__init__.py').is_file():
        pytest.skip('Comparing releases requires the sibling Segmentation_V2_LR-ASPP_V1.2 directory')
    name = '_reference_lr_aspp_original'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, folder / '__init__.py',
                                                      submodule_search_locations=[str(folder)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].Config, importlib.import_module(name + '.models').build_model


def test_full_checkpoint_from_v12_restores_shared_features_and_aux_predictions(tmp_path):
    old_config, old_builder = load_original_project()
    original_cfg = old_config(stem_pretrained=False)
    original = old_builder(original_cfg).eval()
    checkpoint = tmp_path / 'best_miou.pth'
    torch.save({'config': asdict(original_cfg), 'model': original.state_dict()}, checkpoint)
    cfg = Config(model_checkpoint=str(checkpoint))
    model = build_model(cfg).eval()
    load_backbone(model, cfg)
    transferred = model.state_dict()
    for key, value in original.state_dict().items():
        if key != 'decode_head.low_classifier.weight':
            torch.testing.assert_close(transferred[key], value, rtol=0, atol=0)
    assert model.decode_head.low_classifier.weight.shape == (150, 24, 1, 1)
    assert torch.count_nonzero(model.decode_head.low_classifier.weight) == 0
    assert torch.count_nonzero(model.decode_head.semantic_gate.weight) == 0

    image = torch.randn(1, 3, 65, 97)
    calls = []
    hook = model.decode_head.high_classifier.register_forward_hook(
        lambda module, args, output: calls.append(output.shape[-2:]))
    with torch.no_grad():
        actual, actual_aux = model(image, return_aux=True)
        _, expected_aux = original(image, return_aux=True)
        expected = F.interpolate(expected_aux, size=(17, 25), mode='bilinear', align_corners=False)
        expected = expected + original.decode_head.low_classifier.bias.view(1, -1, 1, 1)
    torch.testing.assert_close(actual_aux, expected_aux, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert calls == [(5, 7)]
    calls.clear()
    validate(model, [(image, torch.zeros(1, 65, 97, dtype=torch.long))], cfg, torch.device('cpu'))
    hook.remove()
    assert calls == [(5, 7)]


def test_native_resolution_aux_supervises_only_the_high_semantic_branch():
    torch.manual_seed(3)
    model = build_model(Config(stem_pretrained=False)).eval()
    image = torch.randn(1, 3, 65, 97)
    main, aux = model(image, return_aux=True)
    assert main.shape == (1, 150, 17, 25)
    assert aux.shape == (1, 150, 5, 7)
    torch.testing.assert_close(main, model(image), rtol=0, atol=0)
    loss = F.cross_entropy(aux, torch.randint(150, (1, 5, 7)))
    loss.backward()
    head = model.decode_head
    for weight in (head.high_classifier.weight, head.project[0].weight, head.gate[0].weight,
                   head.refine[3].weight):
        assert weight.grad is not None and weight.grad.isfinite().all() and weight.grad.abs().sum() > 0
    assert head.low_classifier.weight.grad is None
    assert head.semantic_gate.weight.grad is None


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

    if aux_weight:
        main, aux = reference(images, return_aux=True)
    else:
        main = reference(images)

    # 直接筛选有效像素，与训练器使用 ignore_index 的实现独立。
    def pixel_ce(logits):
        scaled = F.interpolate(logits, size=labels.shape[-2:], mode='bilinear', align_corners=False)
        valid = labels != 255
        return F.cross_entropy(scaled.permute(0, 2, 3, 1)[valid], labels[valid])

    expected = pixel_ce(main)
    if aux_weight:
        expected = expected + aux_weight * pixel_ce(aux)
    expected.backward()

    calls = []
    hook = model.decode_head.high_classifier.register_forward_hook(
        lambda module, args, output: calls.append(output.shape[-2:]))
    optimizer = torch.optim.SGD(model.decode_head.parameters(), lr=1e-3)
    batches = [(images, torch.full_like(labels, 255)), (images, labels)]
    actual = train_one_epoch(model, batches, optimizer, torch.amp.GradScaler('cpu', enabled=False),
                             cfg, torch.device('cpu'))
    hook.remove()

    assert actual == pytest.approx(expected.item(), abs=2e-6)
    assert calls == [(3, 3)]
    for (name, parameter), (other_name, other) in zip(model.decode_head.named_parameters(),
                                                       reference.decode_head.named_parameters()):
        assert name == other_name
        torch.testing.assert_close(parameter.grad, other.grad, atol=3e-6, rtol=1e-5)
