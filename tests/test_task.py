import pytest
import torch
import torch.nn as nn

from timm.task import (
    ClassificationTask, load_task_ema_checkpoint, resume_task_checkpoint,
)
from timm.utils import CheckpointSaver


class TinyClassifier(nn.Module):
    def __init__(self, in_chans=3, num_classes=3, hidden=5):
        super().__init__()
        self.num_classes = num_classes
        self.in_chans = in_chans
        self.num_features = hidden
        self.pretrained_cfg = {'mean': (0.5, 0.5, 0.5), 'std': (0.25, 0.25, 0.25)}
        self.fc = nn.Linear(in_chans, num_classes)

    def forward(self, x):
        return self.fc(x.mean((2, 3)))


class ModuleWrapper(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


def _load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def test_task_to_keeps_device_dtype_in_sync():
    task = ClassificationTask(TinyClassifier(), verbose=False).to(dtype=torch.float64)

    # moves that don't specify dtype must keep the current dtype
    for args, kwargs in [(('cpu',), {}), ((), {}), ((), {'memory_format': torch.channels_last})]:
        assert task.to(*args, **kwargs) is task
        assert task.dtype == next(task.parameters()).dtype == torch.float64

    # dtype-only move must keep the current device
    task.to('meta').to(torch.float32)
    assert task.device == next(task.parameters()).device == torch.device('meta')
    assert task.dtype == next(task.parameters()).dtype == torch.float32

    # rejected conversion leaves metadata untouched
    with pytest.raises(TypeError):
        task.to(torch.int64)
    assert task.dtype == torch.float32

    # conversions that bypass .to(), directly or via a parent module
    task.half()
    assert task.dtype == next(task.parameters()).dtype == torch.float16
    nn.Sequential(task).double()
    assert task.dtype == next(task.parameters()).dtype == torch.float64


def test_task_checkpoint_omits_empty_task_state_and_keeps_legacy_paths(tmp_path):
    task = ClassificationTask(TinyClassifier(), nn.CrossEntropyLoss(), verbose=False)
    optimizer = torch.optim.SGD(task.get_trainable_module().parameters(), lr=0.1)
    task.setup_ema(decay=0.0)

    path = tmp_path / 'task.pth.tar'
    CheckpointSaver(task.get_trainable_module(), optimizer, checkpoint_dir=tmp_path, task=task)._save(path, epoch=2)

    checkpoint = _load(path)
    assert 'state_dict' in checkpoint
    assert 'state_dict_ema' in checkpoint
    assert 'task_state' not in checkpoint
    assert 'task_state_ema' not in checkpoint

    legacy_save_path = tmp_path / 'legacy-save.pth.tar'
    CheckpointSaver(
        task.get_trainable_module(),
        optimizer,
        model_ema=task.get_trainable_module(ema=True),
        checkpoint_dir=tmp_path,
    )._save(legacy_save_path, epoch=2)
    legacy_checkpoint = _load(legacy_save_path)
    assert 'state_dict' in legacy_checkpoint
    assert 'state_dict_ema' in legacy_checkpoint

    legacy_resume_path = tmp_path / 'legacy-resume.pth.tar'
    torch.save({'model': task.get_eval_model().state_dict(), 'epoch': 5, 'version': 2}, legacy_resume_path)
    fresh_task = ClassificationTask(TinyClassifier(), nn.CrossEntropyLoss(), verbose=False)
    assert resume_task_checkpoint(fresh_task, legacy_resume_path, log_info=False) == 6


def test_base_eval_model_preserves_trainable_wrapper_for_use():
    task = ClassificationTask(TinyClassifier(), nn.CrossEntropyLoss(), verbose=False)
    wrapper = ModuleWrapper(task.get_trainable_module())
    task.trainable_module = wrapper

    assert task.get_eval_model() is wrapper
    assert set(task.get_clip_parameters()) == set(wrapper.parameters())


@pytest.mark.skipif(not hasattr(torch, 'compile'), reason='requires torch.compile')
def test_compiled_ema_eval_model_reflects_update():
    torch.manual_seed(7)
    x = torch.randn(2, 3, 8, 8)

    task = ClassificationTask(TinyClassifier(), nn.CrossEntropyLoss(), verbose=False)
    task.setup_ema(decay=0.0)
    task.compile(backend='eager')
    task.compile_ema(backend='eager')
    assert hasattr(task.get_eval_model(), '_orig_mod')
    assert hasattr(task.get_eval_model(ema=True), '_orig_mod')

    before = task.get_eval_model(ema=True)(x).detach().clone()
    with torch.no_grad():
        for p in task.get_trainable_module().parameters():
            p.add_(0.25)

    task.update_ema(step=2)
    after = task.get_eval_model(ema=True)(x).detach()
    current = task.get_eval_model()(x).detach()

    assert not torch.allclose(before, after)
    assert torch.allclose(after, current)


@pytest.mark.skipif(not hasattr(torch, 'compile'), reason='requires torch.compile')
def test_compiled_eval_checkpoint_load_uses_unwrapped_state_dict_target():
    src_task = ClassificationTask(TinyClassifier(), nn.CrossEntropyLoss(), verbose=False)
    state_dict = src_task.get_checkpoint_state()['state_dict']

    task = ClassificationTask(TinyClassifier(), nn.CrossEntropyLoss(), verbose=False)
    task.compile(backend='eager')
    assert hasattr(task.get_eval_model(), '_orig_mod')

    task.load_checkpoint_state(state_dict)
