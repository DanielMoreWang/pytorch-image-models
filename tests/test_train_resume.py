"""End-to-end tests of train.py's stop/milestone/in-place resume behaviour and YAML config validation."""
import csv
from pathlib import Path

import pytest
import torch
import yaml
from PIL import Image
from torch import nn

from timm.utils import load_checkpoint_metadata

# torch < 2.5 (no safe_globals) can't load training checkpoints (floats, argparse.Namespace) with weights_only=True,
# nor resume them
needs_checkpoint_load = pytest.mark.skipif(
    not hasattr(torch.serialization, 'safe_globals'), reason='requires torch.load weights_only w/ safe_globals')


class _TinyClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.num_classes = num_classes
        self.fc = nn.Linear(3, num_classes)
        self.pretrained_cfg = dict(input_size=(3, 8, 8), mean=(0.5,) * 3, std=(0.5,) * 3,
                                   interpolation='bilinear', crop_pct=1.)

    def forward(self, x):
        return self.fc(x.mean((2, 3)))


@pytest.fixture
def image_folder(tmp_path):
    """A two class ImageFolder dataset with train and validation splits."""
    root = tmp_path / 'data'
    for split in ('train', 'validation'):
        for cls, color in (('a', (200, 30, 30)), ('b', (30, 30, 200))):
            d = root / split / cls
            d.mkdir(parents=True)
            for i in range(4):
                Image.new('RGB', (8, 8), color=color).save(d / f'{i}.png')
    return root


def _train_args(image_folder, output, **overrides):
    args = dict(
        data_dir=str(image_folder), num_classes=2, device='cpu', workers=0, batch_size=4, img_size=8,
        opt='sgd', lr=0.01, warmup_epochs=0, no_aug=True, output=str(output), checkpoint_hist=2,
    )
    args.update(overrides)
    argv = ['train.py']
    for k, v in args.items():
        flag = '--' + k.replace('_', '-')
        if v is True:
            argv.append(flag)
        elif isinstance(v, (list, tuple)):
            argv.extend([flag, *map(str, v)])
        else:
            argv.extend([flag, str(v)])
    return argv


def _run_train(monkeypatch, argv):
    import train
    monkeypatch.setattr(train, 'create_model', lambda *a, **kw: _TinyClassifier(kw['num_classes']))
    monkeypatch.setattr('sys.argv', argv)
    train.main()


def _summary_epochs(exp_dir):
    with (exp_dir / 'summary.csv').open() as f:
        lines = [l for l in f.read().splitlines() if l]
    assert sum(l.startswith('epoch') for l in lines) == 1, 'summary should have exactly one header'
    return [int(r['epoch']) for r in csv.DictReader(lines)]


def _checkpoint_epoch(path):
    return load_checkpoint_metadata(path)['epoch']


@needs_checkpoint_load
@pytest.mark.usefixtures('isolate_cli_backend_flags')
def test_stop_epoch_and_milestones(monkeypatch, tmp_path, image_folder):
    exp_dir = tmp_path / 'metrics' / 'train' / 'stop'
    checkpoints = tmp_path / 'checkpoints' / 'train' / 'stop'
    _run_train(monkeypatch, _train_args(
        image_folder, tmp_path, experiment='stop', epochs=4, stop_epoch=2, save_epochs=[1, 2], val_interval=2,
    ))
    # the milestone at 1 completed epoch forces an eval the val interval would skip, the stop epoch is always evaluated
    assert _summary_epochs(exp_dir) == [0, 1]
    assert (checkpoints / 'milestone-1.pth.tar').exists() and (checkpoints / 'milestone-2.pth.tar').exists()
    assert _checkpoint_epoch(checkpoints / 'milestone-2.pth.tar') == 1
    assert _checkpoint_epoch(checkpoints / 'last.pth.tar') == 1
    args = yaml.safe_load((exp_dir / 'args.yaml').read_text())
    assert args['epochs'] == 4 and args['stop_epoch'] == 2


@pytest.mark.usefixtures('isolate_cli_backend_flags')
def test_stop_epoch_out_of_range(monkeypatch, tmp_path, image_folder):
    with pytest.raises(ValueError, match='stop-epoch'):
        _run_train(monkeypatch, _train_args(image_folder, tmp_path, experiment='bad', epochs=2, stop_epoch=3))


@needs_checkpoint_load
@pytest.mark.usefixtures('isolate_cli_backend_flags')
def test_resume_auto_in_place(monkeypatch, tmp_path, image_folder):
    exp_dir = tmp_path / 'metrics' / 'train' / 'auto'
    checkpoints = tmp_path / 'checkpoints' / 'train' / 'auto'
    base = dict(experiment='auto', epochs=4, resume='auto', checkpoint_hist=2)
    # no checkpoint yet, auto starts a fresh run and stops after 2 epochs
    _run_train(monkeypatch, _train_args(image_folder, tmp_path, stop_epoch=2, **base))
    assert _summary_epochs(exp_dir) == [0, 1]
    assert _checkpoint_epoch(checkpoints / 'last.pth.tar') == 1

    # Simulate the six-column summary produced before performance metrics were added.
    summary = exp_dir / 'summary.csv'
    with summary.open() as f:
        old_rows = [row[:6] for row in csv.reader(f)]
    with summary.open('w') as f:
        csv.writer(f).writerows(old_rows)

    # same command without the stop, picks up from last.pth.tar and runs the remaining epochs in the same dir
    _run_train(monkeypatch, _train_args(image_folder, tmp_path, **base))
    assert _summary_epochs(exp_dir) == [0, 1, 2, 3]
    assert _checkpoint_epoch(checkpoints / 'last.pth.tar') == 3
    # the ranked history was restored so the max_history limit still holds across the resume
    assert len(list(checkpoints.glob('checkpoint-*.pth.tar'))) == 2
    # model_best tracks the best metric over the whole run, not just the epochs after the resume
    with (exp_dir / 'summary.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert rows[0]['train_time'] == '' and float(rows[2]['train_time']) > 0
    assert rows[0]['lr'] == old_rows[1][-1]
    best = max(range(len(rows)), key=lambda i: (float(rows[i]['eval_top1']), -i))
    assert _checkpoint_epoch(checkpoints / 'model_best.pth.tar') == best
    # args.yaml records the command as given, so re-running it is idempotent
    assert yaml.safe_load((exp_dir / 'args.yaml').read_text())['resume'] == 'auto'

    # already complete, a further auto resume is a no-op that doesn't disturb the summary
    _run_train(monkeypatch, _train_args(image_folder, tmp_path, **base))
    assert _summary_epochs(exp_dir) == [0, 1, 2, 3]


@pytest.mark.usefixtures('isolate_cli_backend_flags')
def test_resume_auto_requires_experiment(monkeypatch, tmp_path, image_folder):
    with pytest.raises(SystemExit):
        _run_train(monkeypatch, _train_args(image_folder, tmp_path, epochs=1, resume='auto'))


@pytest.mark.usefixtures('isolate_cli_backend_flags')
def test_fresh_run_resets_existing_summary(monkeypatch, tmp_path, image_folder):
    exp_dir = tmp_path / 'metrics' / 'train' / 'fresh'
    _run_train(monkeypatch, _train_args(image_folder, tmp_path, experiment='fresh', epochs=2))
    assert _summary_epochs(exp_dir) == [0, 1]
    _run_train(monkeypatch, _train_args(image_folder, tmp_path, experiment='fresh', epochs=1))
    assert _summary_epochs(exp_dir) == [0]


def _parse_with_config(monkeypatch, tmp_path, cfg):
    import train
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr('sys.argv', ['train.py', '--config', str(path), '--data-dir', '/nonexistent'])
    return train._parse_args()[0]


def test_load_config_warns_on_unknown_key(monkeypatch, tmp_path, caplog):
    args = _parse_with_config(monkeypatch, tmp_path, dict(lr=0.5, not_an_arg=1))
    assert args.lr == 0.5
    assert 'not_an_arg' in caplog.text


@pytest.mark.parametrize('cfg', [
    dict(sched='nope'),  # invalid choice
    dict(lr='fast'),              # non-numeric string where a float is expected
    dict(input_size=224),         # scalar where a list is expected
    dict(decay_milestones=[1, 'x']),
])
def test_load_config_rejects_invalid_values(monkeypatch, tmp_path, cfg):
    with pytest.raises(SystemExit):
        _parse_with_config(monkeypatch, tmp_path, cfg)


def test_load_config_accepts_valid_values(monkeypatch, tmp_path):
    args = _parse_with_config(monkeypatch, tmp_path, dict(
        sched='wsd', lr=3e-4, epochs=10, input_size=[3, 32, 32], mean=[0.5], amp=True, pin_mem=True,
        pretrained_cfg_overlay={'num_classes': 10}, save_epochs=[4, 8], stop_epoch=None,
    ))
    assert args.sched == 'wsd' and args.input_size == [3, 32, 32] and args.amp and args.save_epochs == [4, 8]


def test_load_config_converts_numeric_strings(monkeypatch, tmp_path):
    # YAML 1.1 reads 3e-4 as a string, the config loader converts it like the command line would
    args = _parse_with_config(monkeypatch, tmp_path, dict(lr='3e-4', epochs='10', mean=['0.5', 0.4, '0.3']))
    assert args.lr == 3e-4 and args.epochs == 10 and args.mean == [0.5, 0.4, 0.3]


def test_accumulation_partial_window() -> None:
    import train

    torch.manual_seed(42)
    images = torch.randn(8, 3, 8, 8)
    labels = torch.arange(8) % 2
    model = _TinyClassifier()
    reference = _TinyClassifier()
    reference.load_state_dict(model.state_dict())
    criterion = nn.CrossEntropyLoss()
    for net, batch, steps in [(model, 2, 3), (reference, 6, 1)]:
        args = train.parser.parse_args(['--grad-accum-steps', str(steps), '--no-prefetcher'])
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(images, labels), batch_size=batch)
        optimizer = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9)
        metrics = train.train_one_epoch(1, net, loader, criterion, optimizer, None, None, None, args, torch.device('cpu'))
        assert metrics['train_time'] > 0
        assert metrics['train_throughput'] * metrics['train_time'] == pytest.approx(8)
        assert metrics['step_time_ms'] == pytest.approx(metrics['train_time'] * 1000 / 2)
        assert metrics['peak_memory_gib'] is None
    torch.testing.assert_close(model.state_dict(), reference.state_dict())


def test_config_precedence(monkeypatch, tmp_path) -> None:
    import train

    base, override = tmp_path / 'base.yaml', tmp_path / 'override.yaml'
    base.write_text('opt: sgd\nlr: 0.1\n')
    override.write_text('opt: adamw\nlr: 0.001\n')
    monkeypatch.setattr('sys.argv', ['train.py', '-c', str(base), '-c', str(override), '--lr', '0.002'])
    args, _ = train._parse_args()
    assert args.opt == 'adamw' and args.lr == 0.002
    assert train.parser.parse_args([]).opt == 'sgd'


@pytest.mark.usefixtures('isolate_cli_backend_flags')
def test_epoch_metrics_with_skipped_validation(monkeypatch, tmp_path, image_folder) -> None:
    _run_train(monkeypatch, _train_args(
        image_folder, tmp_path, experiment='metrics', epochs=2, val_interval=2, log_interval=1,
    ))
    with (tmp_path / 'metrics' / 'train' / 'metrics' / 'summary.csv').open() as f:
        first, last = csv.DictReader(f)
    assert first['eval_top1'] == '' and last['eval_top1']
    for row in (first, last):
        assert float(row['train_time']) * float(row['train_throughput']) == pytest.approx(8)
        assert float(row['step_time_ms']) > 0
        assert row['peak_memory_gib'] == ''


@needs_checkpoint_load
@pytest.mark.usefixtures('isolate_cli_backend_flags')
def test_migrate_and_resume(monkeypatch, tmp_path, image_folder, caplog) -> None:
    import logging
    from scripts import migrate_outputs

    caplog.set_level(logging.INFO)
    root = tmp_path / 'output'
    group = 'lr_sweep/adamw'
    metrics = root / 'metrics' / group / 'run'
    checkpoints = root / 'checkpoints' / group / 'run'
    argv = _train_args(image_folder, root, group=group, experiment='run', epochs=2, resume='auto')
    _run_train(monkeypatch, [*argv, '--stop-epoch', '1'])
    assert {p.name for p in metrics.iterdir()} == {'args.yaml', 'summary.csv', 'train.log'}
    assert all(p.name.endswith('.pth.tar') for p in checkpoints.iterdir())
    first_log = (metrics / 'train.log').read_text()
    assert 'Epoch 0' in first_log

    legacy = root / group / 'run'
    legacy.mkdir(parents=True)
    (metrics / 'train.log').rename(legacy.with_suffix('.log'))
    for folder in (metrics, checkpoints):
        for file in folder.iterdir():
            file.rename(legacy / file.name)
    (legacy / 'notes.txt').write_text('keep')
    with pytest.raises(FileNotFoundError):
        _run_train(monkeypatch, argv)
    command = ['migrate_outputs.py', '--output', str(root)]
    monkeypatch.setattr('sys.argv', [*command, '--dry-run'])
    migrate_outputs.main()
    assert (legacy / 'summary.csv').exists()
    monkeypatch.setattr('sys.argv', command)
    migrate_outputs.main()
    assert not migrate_outputs.plan_moves(root)
    assert (legacy / 'notes.txt').read_text() == 'keep'
    assert (checkpoints / 'last.pth.tar').samefile(checkpoints / 'model_best.pth.tar')
    _run_train(monkeypatch, argv)
    assert _summary_epochs(metrics) == [0, 1]
    log = (metrics / 'train.log').read_text()
    assert log.startswith(first_log) and 'Epoch 1' in log
    (checkpoints / 'last.pth.tar').unlink()
    with pytest.raises(FileNotFoundError):
        _run_train(monkeypatch, argv)
    assert (metrics / 'train.log').read_text() == log


def test_output_conflicts_and_paths(tmp_path) -> None:
    import train
    from scripts.migrate_outputs import plan_moves

    for group, name in [('..', 'run'), ('train', '../run'), ('train', str(tmp_path))]:
        with pytest.raises(ValueError):
            train._run_directory(tmp_path, 'metrics', group, name)
    for folder in (tmp_path / 'run', tmp_path / 'metrics' / 'train' / 'run'):
        folder.mkdir(parents=True)
        (folder / 'args.yaml').write_text('config')
    with pytest.raises(FileExistsError):
        plan_moves(tmp_path)


@pytest.mark.usefixtures('isolate_cli_backend_flags')
def test_failed_run_log_and_metrics_only_resume(monkeypatch, tmp_path, image_folder) -> None:
    metrics = tmp_path / 'metrics' / 'train' / 'failed'
    argv = _train_args(image_folder, tmp_path, experiment='failed', epochs=1, resume='auto')
    with pytest.raises(ValueError, match='stop-epoch'):
        _run_train(monkeypatch, [*argv, '--stop-epoch', '2'])
    log = (metrics / 'train.log').read_text()
    assert 'Training failed' in log and 'ValueError' in log
    (metrics / 'args.yaml').write_text('epochs: 1')
    with pytest.raises(FileNotFoundError):
        _run_train(monkeypatch, argv)
    assert (metrics / 'args.yaml').read_text() == 'epochs: 1'
    assert (metrics / 'train.log').read_text() == log
