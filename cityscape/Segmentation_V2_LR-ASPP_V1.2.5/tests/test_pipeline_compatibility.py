from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from segmentation import Config
from segmentation.checkpoints import load_backbone
from segmentation.config import prepare_config
from segmentation.models import build_model
from segmentation.pipeline import backbone_training_checkpoint
from segmentation.run_paths import prepare_output_dir
from test_v2_backbone import reference_modules


def allocate(config):
    prepared = prepare_config(config)
    output = prepare_output_dir(prepared, explicit_output_dir=bool(config.output_dir))
    return prepared, output


def test_custom_from_scratch_and_explicit_output_never_overwrite(tmp_path):
    cfg = Config(output_root=str(tmp_path))
    assert allocate(cfg)[1] == tmp_path / 'run1/custom'
    assert allocate(cfg)[1] == tmp_path / 'run2/custom'
    explicit = replace(cfg, output_dir=str(tmp_path / 'legacy_custom'))
    first = allocate(explicit)[1]
    (first / 'keep.txt').write_text('keep old training')
    assert allocate(explicit)[1] == tmp_path / 'legacy_custom_2'
    assert (first / 'keep.txt').read_text() == 'keep old training'
    with pytest.raises(ValueError, match='run_name'):
        allocate(replace(cfg, run_name='../escape'))


def test_head_auto_uses_latest_pretrain_and_resume_uses_original_directory(tmp_path):
    source = tmp_path / 'run1/pretrain/backbone_best_miou.pth'
    source.parent.mkdir(parents=True)
    source.write_bytes(b'weights')
    cfg = Config(mode='head', output_root=str(tmp_path))
    prepared, output = allocate(cfg)
    assert output == tmp_path / 'run1/head1'
    assert Path(prepared.backbone_checkpoint) == source
    assert allocate(cfg)[1] == tmp_path / 'run1/head2'
    (tmp_path / 'run2/pretrain').mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match='run2'):
        allocate(cfg)
    # 续训依据原 checkpoint，不受尚未完成的新 run 影响。
    resume = output / 'last.pth'
    resume.write_bytes(b'state')
    assert allocate(replace(cfg, resume=str(resume)))[1] == output
    assert not (tmp_path / 'run1/head3').exists()


def test_full_model_initialization_is_strict_and_does_not_download(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    cfg = Config(stem_pretrained=False)
    original = build_model(cfg)
    with torch.no_grad():
        original.decode_head.detail_fusion.alpha.fill_(0.25)
        original.decode_head.detail_fusion.beta.fill_(-0.125)
    source = tmp_path / 'complete.pth'
    payload = {'config': asdict(cfg), 'model': original.state_dict()}
    torch.save(payload, source)

    def forbidden_download(*args, **kwargs):
        raise AssertionError('A complete checkpoint must not download ImageNet weights')

    monkeypatch.setattr(torch.hub, 'load_state_dict_from_url', forbidden_download)
    initialized_cfg = replace(cfg, model_checkpoint=str(source), stem_pretrained=True)
    initialized = build_model(initialized_cfg)
    load_backbone(initialized, initialized_cfg)
    for name, value in original.state_dict().items():
        torch.testing.assert_close(value, initialized.state_dict()[name], rtol=0, atol=0)
    with pytest.raises(ValueError, match='seaformer_attention'):
        load_backbone(initialized, replace(initialized_cfg, seaformer_attention='lepe'))
    with pytest.raises(ValueError, match='head_width'):
        load_backbone(initialized, replace(initialized_cfg, head_width=16))
    for missing in ('decode_head.high_classifier.weight', 'decode_head.detail_fusion.alpha',
                    'decode_head.detail_fusion.beta'):
        damaged = payload['model'].copy()
        del damaged[missing]
        torch.save({**payload, 'model': damaged}, source)
        with pytest.raises(RuntimeError, match='Missing key'):
            load_backbone(initialized, initialized_cfg)


@pytest.mark.parametrize("with_aux", [False, True])
def test_custom_v121_checkpoint_preserves_shared_state_and_predictions(tmp_path, with_aux):
    version = "1.2.1.1" if with_aux else "1.2.1"
    old_config, old_models, _ = reference_modules(
        f"Segmentation_V2_LR-ASPP_V{version}", "_reference_lr_aspp_v" + version.replace(".", "")
    )
    options = {"aux_loss_weight": 0.1} if with_aux else {}
    old_cfg = old_config.Config(stem_pretrained=False, **options)
    old = old_models.build_model(old_cfg).eval()
    with torch.no_grad():
        old.decode_head.spatial_attention.weight.fill_(0.2)
    source = tmp_path / 'best_miou.pth'
    checkpoint = {'config': asdict(old_cfg), 'model': old.state_dict()}
    torch.save(checkpoint, source)

    cfg = Config(mode='custom', model_checkpoint=str(source))
    assert backbone_training_checkpoint(source, cfg) == source
    current = build_model(cfg).eval()
    load_backbone(current, cfg)
    loaded = current.state_dict()
    for name, value in checkpoint['model'].items():
        torch.testing.assert_close(loaded[name], value, rtol=0, atol=0)
    with torch.no_grad():
        image = torch.randn(1, 3, 65, 97)
        main, aux = current(image, return_aux=True)
        if with_aux:
            old_main, old_aux = old(image, return_aux=True)
            torch.testing.assert_close(aux, old_aux, rtol=0, atol=0)
        else:
            old_main = old(image)
    torch.testing.assert_close(main, old_main, rtol=0, atol=0)

    del checkpoint['model']['decode_head.spatial_attention.weight']
    torch.save(checkpoint, source)
    with pytest.raises(RuntimeError, match='Missing key'):
        load_backbone(current, cfg)


def test_custom_v124_replaces_only_convolutional_fusion(tmp_path):
    old_config, old_models, _ = reference_modules('Segmentation_V2_LR-ASPP_V1.2.4', '_reference_lr_aspp_v124')
    old_cfg = old_config.Config(stem_pretrained=False)
    old = old_models.build_model(old_cfg).eval()
    with torch.no_grad():
        old.decode_head.detail_fusion[-1][-1].weight.fill_(1)
    source = tmp_path / 'v124.pth'
    torch.save({'config': asdict(old_cfg), 'model': old.state_dict()}, source)
    cfg = Config(model_checkpoint=str(source))
    current = build_model(cfg).eval()
    load_backbone(current, cfg)
    shared = {name: value for name, value in old.state_dict().items()
              if not name.startswith('decode_head.detail_fusion.')}
    loaded = current.state_dict()
    assert loaded.keys() - shared.keys() == {'decode_head.detail_fusion.alpha', 'decode_head.detail_fusion.beta'}
    for name, value in shared.items():
        torch.testing.assert_close(loaded[name], value, rtol=0, atol=0)
    assert all(torch.count_nonzero(p) == 0 for p in current.decode_head.detail_fusion.parameters())


def test_v2_backbone_can_transfer_but_its_full_head_cannot(tmp_path):
    torch.set_num_threads(2)
    reference_config, models, checkpoints = reference_modules()
    v2_cfg = reference_config.Config(stem_pretrained=False)
    v2 = models.build_model(v2_cfg)
    complete = tmp_path / 'v2_full.pth'
    torch.save({'model': v2.state_dict(), 'config': asdict(v2_cfg)}, complete)
    cfg = Config(stem_pretrained=False, backbone_checkpoint=str(complete))
    target = build_model(cfg)
    load_backbone(target, cfg)
    for name, value in v2.backbone.state_dict().items():
        torch.testing.assert_close(value, target.backbone.state_dict()[name], rtol=0, atol=0)
    with pytest.raises(ValueError, match='Full checkpoint backbone_name'):
        load_backbone(target, replace(cfg, backbone_checkpoint='', model_checkpoint=str(complete)))


@pytest.mark.parametrize('flags,parameters,macs', [
    ([], 977_257, 876_714_496),
    (['--detail-source', 'fusion3', '--no-spatial-attention', '--no-high-classifier-first'],
     977_239, 881_580_544),
    (['--seaformer-attention', 'multiscale', '--no-learnable-squeeze'], 1_167_109, 975_190_528),
])
def test_profile_cli_selects_new_and_previous_backbone_settings(tmp_path, flags, parameters, macs):
    import json
    import subprocess
    import sys
    project = Path(__file__).resolve().parents[1]
    output = tmp_path / 'profile.json'
    result = subprocess.run([sys.executable, str(project / 'profile_model.py'), '--size', '256',
                             '--output', str(output), *flags], cwd=tmp_path,
                            text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(output.read_text())
    assert report['input_shape'] == [1, 3, 256, 512]
    assert report['output_shape'] == [1, 19, 32, 64]
    assert report['parameters'] == parameters
    assert report['total_counted_macs'] == macs
    assert report['detail_source'] == ('fusion3' if 'fusion3' in flags else 'fusion1')
    assert report['spatial_attention'] == ('--no-spatial-attention' not in flags)
    assert report['high_classifier_first'] == ('--no-high-classifier-first' not in flags)


def test_original_full_checkpoint_migrates_bias_and_preserves_original_taps(tmp_path):
    old_config, old_models, _ = reference_modules('Segmentation_LR-ASPP', '_original_lr_aspp')
    old_cfg = old_config.Config(stem_pretrained=False)
    old = old_models.build_model(old_cfg).eval()
    with torch.no_grad():
        old.decode_head.high_classifier.bias.copy_(torch.linspace(-1, 1, 19))
        old.decode_head.low_classifier.bias.copy_(torch.linspace(0, 3, 19))
    path = tmp_path / 'original.pth'
    checkpoint = {'config': asdict(old_cfg), 'model': old.state_dict()}
    torch.save(checkpoint, path)
    cfg = Config(model_checkpoint=str(path))
    current = build_model(cfg).eval()
    load_backbone(current, cfg)
    assert current.decode_head.high_classifier.bias is None
    torch.testing.assert_close(current.decode_head.low_classifier.bias,
                               old.decode_head.low_classifier.bias + old.decode_head.high_classifier.bias)
    assert torch.count_nonzero(current.decode_head.spatial_attention.weight) == 0
    with torch.no_grad():
        for height, width in [(64, 64), (65, 97)]:
            image = torch.randn(1, 3, height, width)
            torch.testing.assert_close(current(image), old(image), rtol=1e-5, atol=1e-6)

    del checkpoint['model']['decode_head.project.0.weight']
    torch.save(checkpoint, path)
    with pytest.raises((ValueError, RuntimeError)):
        load_backbone(current, cfg)
