from copy import deepcopy

import pytest
import torch
from torch.nn import functional as F

from segmentation import Config
from segmentation.config import prepare_config
from segmentation.engine import train_one_epoch
from segmentation.freezing import configure_trainable, set_training_mode
from segmentation.models import build_model


def test_native_resolution_aux_supervises_only_the_high_semantic_branch():
    torch.manual_seed(3)
    model = build_model(Config(stem_pretrained=False)).eval()
    image = torch.randn(1, 3, 65, 97)
    main, aux = model(image, return_aux=True)
    assert main.shape == (1, 150, 9, 13)
    assert aux.shape == (1, 150, 5, 7)
    torch.testing.assert_close(main, model(image), rtol=0, atol=0)
    loss = F.cross_entropy(aux, torch.randint(150, (1, 5, 7)))
    loss.backward()
    head = model.decode_head
    for weight in (head.high_classifier.weight, head.project[0].weight, head.gate[0].weight,
                   head.refine[3].weight):
        assert weight.grad is not None and weight.grad.isfinite().all() and weight.grad.abs().sum() > 0
    assert head.low_classifier.weight.grad is None
    assert head.spatial_attention.weight.grad is None
    assert all(parameter.grad is None for parameter in head.detail_fusion.parameters())


@pytest.mark.parametrize('aux_weight', [0.0, 0.1])
@pytest.mark.parametrize('classifier_first', [True, False])
def test_training_step_matches_masked_ce_and_weighted_gradients(aux_weight, classifier_first):
    torch.manual_seed(8)
    cfg = prepare_config(Config(mode='head', stem_pretrained=False, amp=False,
                                head_width=8, head_refine_channels=24, aux_loss_weight=aux_weight,
                                high_classifier_first=classifier_first))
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
    if classifier_first:
        assert calls == [(3, 3)]
    else:
        assert calls == ([(5, 6), (3, 3)] if aux_weight else [(5, 6)])
    for (name, parameter), (other_name, other) in zip(model.decode_head.named_parameters(),
                                                       reference.decode_head.named_parameters()):
        assert name == other_name
        torch.testing.assert_close(parameter.grad, other.grad, atol=3e-6, rtol=1e-5)
