#!/usr/bin/env python3
"""Single-GPU ViT classification, adapted from the timm ImageNet trainer.

Based on the PyTorch ImageNet example and NVIDIA Apex examples.
Hacked together by / Copyright 2020 Ross Wightman (https://github.com/rwightman)
"""
import argparse
import logging
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
import yaml
from torch import nn
from torch.optim import Optimizer

from timm import utils
from timm.data import FastCollateMixup, Mixup, create_dataset, create_loader, resolve_input_data_config
from timm.loss import create_classification_loss
from timm.models import create_model, model_parameters, resolve_model_input_args, resume_checkpoint
from timm.optim import create_optimizer_v2, optimizer_kwargs
from timm.scheduler import create_scheduler_v2, scheduler_kwargs
from timm.scheduler.scheduler import Scheduler
from timm.task import ClassificationEvaluator

_logger = logging.getLogger('train')
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('-c', '--config', action='append', help='YAML defaults, later files override earlier files')
parser.add_argument('--data-dir', default='', help='ImageFolder root or WebDataset shard directory')
parser.add_argument('--dataset', default='', help='Empty for ImageFolder, wds/ for WebDataset')
parser.add_argument('--train-split', default='train')
parser.add_argument('--val-split', default='validation')
parser.add_argument('--train-num-samples', type=int)
parser.add_argument('--val-num-samples', type=int)
parser.add_argument('--class-map', default='')
parser.add_argument('-b', '--batch-size', type=int, default=128)
parser.add_argument('-vb', '--validation-batch-size', type=int)
parser.add_argument('-j', '--workers', type=int, default=4)
parser.add_argument('--persistent-workers', action=argparse.BooleanOptionalAction, default=True)
parser.add_argument('--pin-mem', action='store_true')
parser.add_argument('--no-prefetcher', action='store_true')

model_args = parser.add_argument_group('ViT and execution')
model_args.add_argument(
    '--model', default='vit_tiny_patch16_224', choices=['vit_tiny_patch16_224', 'vit_small_patch16_224'],
)
model_args.add_argument('--num-classes', type=int, default=100)
model_args.add_argument('--img-size', type=int)
model_args.add_argument('--input-size', type=int, nargs=3)
model_args.add_argument('--mean', type=float, nargs='+')
model_args.add_argument('--std', type=float, nargs='+')
model_args.add_argument('--drop', type=float, default=0.)
model_args.add_argument('--drop-path', type=float)
model_args.add_argument('--grad-checkpointing', action='store_true')
model_args.add_argument('--model-kwargs', nargs='+', action=utils.ParseKwargs, default={})
model_args.add_argument('--pretrained', action='store_true')
model_args.add_argument('--pretrained-path', default='')
model_args.add_argument('--pretrained-cfg-overlay', nargs='+', action=utils.ParseKwargs, default={})
model_args.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
model_args.add_argument('--amp', action=argparse.BooleanOptionalAction, default=False)
model_args.add_argument('--amp-dtype', choices=['float16', 'bfloat16'], default='float16')
model_args.add_argument('--torchcompile', nargs='?', const='inductor', help='Optional torch.compile backend')
model_args.add_argument('--torchcompile-mode')
model_args.add_argument('--seed', type=int, default=42)

opt = parser.add_argument_group('optimizer and schedule')
opt.add_argument('--opt', default='sgd', help='timm optimizer name')
opt.add_argument('--opt-eps', type=float)
opt.add_argument('--opt-betas', type=float, nargs=2)
opt.add_argument('--opt-foreach', action=argparse.BooleanOptionalAction)
opt.add_argument('--opt-kwargs', nargs='+', action=utils.ParseKwargs, default={}, help='e.g. fused=True')
opt.add_argument('--momentum', type=float, default=0.9)
opt.add_argument('--weight-decay', type=float, default=2e-5)
opt.add_argument('--layer-decay', type=float)
opt.add_argument('--grad-accum-steps', type=int, default=1)
opt.add_argument('--clip-grad', type=float)
opt.add_argument('--clip-mode', choices=['norm', 'value', 'agc'], default='norm')
opt.add_argument('--epochs', type=int, default=300)
opt.add_argument('--sched', default='cosine', choices=['cosine', 'step', 'multistep', 'wsd', 'none'])
opt.add_argument('--sched-on-updates', action='store_true')
opt.add_argument('--decay-epochs', type=float)
opt.add_argument('--decay-milestones', type=int, nargs='+', default=[90, 180, 270])
opt.add_argument('--lr', type=float, help='Explicit LR, bypasses effective batch scaling')
opt.add_argument('--lr-base', type=float, default=0.1)
opt.add_argument('--lr-base-size', type=int, default=256)
opt.add_argument('--lr-base-scale', choices=['linear', 'sqrt'])
opt.add_argument('--warmup-lr', type=float, default=1e-5)
opt.add_argument('--warmup-epochs', type=int, default=5)
opt.add_argument('--warmup-prefix', action='store_true')
opt.add_argument('--min-lr', type=float, default=0.)

aug = parser.add_argument_group('augmentation')
aug.add_argument('--no-aug', action='store_true')
aug.add_argument('--train-interpolation', default='random')
aug.add_argument('--scale', type=float, nargs=2, default=[0.08, 1.])
aug.add_argument('--ratio', type=float, nargs=2, default=[3 / 4, 4 / 3])
aug.add_argument('--hflip', type=float, default=0.5)
aug.add_argument('--color-jitter', type=float, default=0.4)
aug.add_argument('--aa', help='AutoAugment policy, e.g. rand-m9-mstd0.5-inc1')
aug.add_argument('--reprob', type=float, default=0.)
aug.add_argument('--remode', default='pixel')
aug.add_argument('--recount', type=int, default=1)
aug.add_argument('--smoothing', type=float, default=0.1)
aug.add_argument('--mixup', type=float, default=0.)
aug.add_argument('--cutmix', type=float, default=0.)
aug.add_argument('--cutmix-minmax', nargs=2, type=float)
aug.add_argument('--mixup-prob', type=float, default=1.)
aug.add_argument('--mixup-switch-prob', type=float, default=0.5)
aug.add_argument('--mixup-mode', choices=['batch', 'pair', 'elem'], default='batch')
aug.add_argument('--mixup-off-epoch', type=int, default=0)

run = parser.add_argument_group('checkpoints and logging')
run.add_argument('--output', default='./output', help='Root for metrics/ and checkpoints/')
run.add_argument('--group', default='train', help='Relative experiment group, e.g. lr_sweep/adamw_fused')
run.add_argument('--experiment', default='')
run.add_argument('--resume', default='', help='Checkpoint path or auto for a named experiment')
run.add_argument('--checkpoint-hist', type=int, default=10)
run.add_argument('--stop-epoch', type=int)
run.add_argument('--save-epochs', type=int, nargs='+', default=[])
run.add_argument('--val-interval', type=int, default=1)
run.add_argument('--log-interval', type=int, default=50)
run.add_argument('--log-wandb', action='store_true')
run.add_argument('--wandb-project')
run.add_argument('--wandb-resume-id')


def _parse_args() -> tuple[argparse.Namespace, str]:
    """Merge YAML defaults, then apply command line overrides."""
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument('-c', '--config', action='append', default=[])
    configs, _ = config_parser.parse_known_args()
    actions = {a.dest: a for a in parser._actions}
    defaults = {}
    for path in configs.config:
        cfg = yaml.safe_load(Path(path).read_text())
        if not isinstance(cfg, dict):
            parser.error(f'{path} must contain a mapping')
        for key, value in cfg.items():
            action = actions.get(key)
            if action is None:
                _logger.warning('Ignoring unknown config key %s', key)
                continue
            if value is None:
                continue
            if isinstance(action, utils.ParseKwargs):
                if not isinstance(value, dict):
                    parser.error(f'{key} expects a mapping')
            elif isinstance(action.default, bool) or isinstance(action, argparse.BooleanOptionalAction):
                if not isinstance(value, bool):
                    parser.error(f'{key} expects a boolean')
            else:
                many = action.nargs == '+' or isinstance(action.nargs, int)
                values = value if many else [value]
                if not isinstance(values, list) or not values:
                    parser.error(f'{key} expects a nonempty list')
                if isinstance(action.nargs, int) and len(values) != action.nargs:
                    parser.error(f'{key} expects {action.nargs} values')
                try:
                    if action.type in (int, float) and any(isinstance(v, bool) for v in values):
                        parser.error(f'{key} expects numeric values')
                    if action.type is int and any(isinstance(v, float) for v in values):
                        parser.error(f'{key} expects integers')
                    values = [(action.type or str)(v) for v in values]
                except (TypeError, ValueError):
                    parser.error(f'Invalid value for {key}: {value}')
                if action.choices and any(v not in action.choices for v in values):
                    parser.error(f'{key} must be one of {action.choices}')
                value = values if many else values[0]
            defaults[key] = value
    args = parser.parse_args(namespace=argparse.Namespace(**defaults))
    if args.resume == 'auto' and not args.experiment:
        parser.error('--resume auto requires --experiment')
    if min(args.batch_size, args.grad_accum_steps, args.val_interval, args.log_interval, args.epochs) < 1:
        parser.error('Batch size, accumulation steps, intervals and epochs must be positive')
    return args, yaml.safe_dump(vars(args))


def make_loaders(
        args: argparse.Namespace,
        config: dict,
        device: torch.device,
) -> tuple:
    """Run mixing during uint8 collation with prefetching, otherwise after transfer."""
    prefetch = not args.no_prefetcher
    mix = None
    if args.mixup or args.cutmix or args.cutmix_minmax:
        if args.batch_size % 2:
            parser.error('Mixup and CutMix require an even batch size')
        mixer = FastCollateMixup if prefetch else Mixup
        mix = mixer(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, cutmix_minmax=args.cutmix_minmax,
            prob=args.mixup_prob, switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
            label_smoothing=args.smoothing, num_classes=args.num_classes,
        )

    val_batch = args.validation_batch_size or args.batch_size
    train_set = create_dataset(
        args.dataset, root=args.data_dir, split=args.train_split, is_training=True, seed=args.seed,
        class_map=args.class_map, batch_size=args.batch_size, num_samples=args.train_num_samples,
    )
    val_set = create_dataset(
        args.dataset, root=args.data_dir, split=args.val_split, class_map=args.class_map,
        batch_size=val_batch, num_samples=args.val_num_samples,
    )
    common = dict(
        input_size=config['input_size'], mean=config['mean'], std=config['std'], device=device,
        use_prefetcher=prefetch, pin_memory=args.pin_mem, num_workers=args.workers,
        persistent_workers=args.persistent_workers and args.workers > 0,
    )
    interpolation = config['interpolation'] if args.no_aug else args.train_interpolation or config['interpolation']
    train_loader = create_loader(
        train_set, batch_size=args.batch_size, is_training=True, no_aug=args.no_aug,
        interpolation=interpolation, scale=args.scale, ratio=args.ratio, hflip=args.hflip,
        color_jitter=args.color_jitter, auto_augment=args.aa, re_prob=args.reprob,
        re_mode=args.remode, re_count=args.recount, collate_fn=mix if prefetch else None, **common,
    )
    val_loader = create_loader(
        val_set, batch_size=val_batch, interpolation=config['interpolation'],
        crop_pct=config['crop_pct'], crop_mode=config['crop_mode'], **common,
    )
    return train_loader, val_loader, mix


def train_one_epoch(
        epoch: int,
        model: nn.Module,
        loader: torch.utils.data.DataLoader,
        criterion: nn.Module,
        optimizer: Optimizer,
        scheduler: Optional[Scheduler],
        scaler: Optional[utils.NativeScaler],
        mix: Optional[Mixup],
        args: argparse.Namespace,
        device: torch.device,
) -> dict:
    model.train()
    if hasattr(loader.dataset, 'set_epoch'):
        loader.dataset.set_epoch(epoch)
    if mix is not None and args.mixup_off_epoch and epoch >= args.mixup_off_epoch:
        mix.mixup_enabled = False

    batches = len(loader)
    steps = args.grad_accum_steps
    first_update = epoch * math.ceil(batches / steps)
    updates = first_update
    total = torch.zeros((), device=device, dtype=torch.float64)
    samples = 0
    cuda = device.type == 'cuda'
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    for i, (images, targets) in enumerate(loader):
        if args.no_prefetcher:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if mix is not None:
                images, targets = mix(images, targets)
        with torch.autocast(device.type, dtype=getattr(torch, args.amp_dtype), enabled=args.amp):
            loss = criterion(model(images), targets)
        total += loss.detach() * len(images)
        samples += len(images)

        # The last accumulation window may contain fewer batches.
        window = min(steps, batches - (i // steps) * steps)
        update = (i + 1) % steps == 0 or i + 1 == batches
        parameters = None
        if update and args.clip_grad is not None:
            parameters = model_parameters(model, exclude_head=args.clip_mode == 'agc')
        if scaler is not None:
            scaler(loss / window, optimizer, args.clip_grad, args.clip_mode, parameters, need_update=update)
        else:
            (loss / window).backward()
            if update:
                if parameters is not None:
                    utils.dispatch_clip_grad(parameters, args.clip_grad, mode=args.clip_mode)
                optimizer.step()
        if update:
            optimizer.zero_grad(set_to_none=True)
            updates += 1
            if scheduler is not None and args.sched_on_updates:
                scheduler.step_update(updates)
            if updates % args.log_interval == 0:
                # Reading loss already waits for the current training stream.
                avg_loss = total.item() / samples
                elapsed = time.perf_counter() - start
                _logger.info(
                    'Epoch %d batch %d/%d loss %.5f lr %.3g | %.1f img/s | %.2f ms/update | peak %s',
                    epoch, i + 1, batches, avg_loss, optimizer.param_groups[0]['lr'],
                    samples / elapsed, 1000 * elapsed / (updates - first_update),
                    f'{torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB' if cuda else 'N/A',
                )
    if not samples:
        raise ValueError('Empty training loader. Check batch size and dataset split.')
    if cuda:
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    return dict(
        loss=total.item() / samples,
        train_time=elapsed,
        train_throughput=samples / elapsed,
        step_time_ms=1000 * elapsed / (updates - first_update),
        peak_memory_gib=torch.cuda.max_memory_allocated(device) / 2**30 if cuda else None,
    )


@torch.no_grad()
def validate(
        model: nn.Module,
        loader: torch.utils.data.DataLoader,
        args: argparse.Namespace,
        device: torch.device,
) -> dict:
    model.eval()
    evaluator = ClassificationEvaluator(device)
    for images, targets in loader:
        if args.no_prefetcher:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=getattr(torch, args.amp_dtype), enabled=args.amp):
            output = model(images)
        evaluator.update(output, targets)
    return evaluator.compute()


def _run_directory(root: Path, category: str, group: str, name: str) -> Path:
    """Keep run files inside the selected output tree."""
    path = root / category
    for part in (group, name):
        if not isinstance(part, str) or not Path(part).parts or Path(part).anchor or '..' in Path(part).parts:
            raise ValueError(f'Expected a relative group and experiment name, got {part!r}')
        path /= part
    if path.resolve() != root.resolve() / category / group / name:
        raise ValueError(f'Output path escapes {category}: {path}')
    return path


def main() -> None:
    if not logging.root.handlers:
        utils.setup_default_logging()
    args, args_text = _parse_args()
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    utils.random_seed(args.seed)

    overlay = dict(file=args.pretrained_path, num_classes=-1) if args.pretrained_path else {}
    overlay.update(args.pretrained_cfg_overlay)
    model = create_model(**resolve_model_input_args(
        args.model, vars(args), pretrained=args.pretrained, pretrained_cfg_overlay=overlay or None,
        num_classes=args.num_classes, drop_rate=args.drop, drop_path_rate=args.drop_path, **args.model_kwargs,
    ))
    if args.grad_checkpointing:
        model.set_grad_checkpointing()
    config = resolve_input_data_config(model, vars(args))
    name = args.experiment or f'{datetime.now():%Y%m%d-%H%M%S}-{args.model}-{config["input_size"][-1]}'
    root = Path(args.output)
    metrics = _run_directory(root, 'metrics', args.group, name)
    checkpoints = _run_directory(root, 'checkpoints', args.group, name)
    if args.resume == 'auto' and not (checkpoints / 'last.pth.tar').is_file():
        legacy = root / args.group / name
        existing = any(
            (folder / file).exists()
            for folder in (metrics, legacy, root / name)
            for file in ('summary.csv', 'args.yaml', 'last.pth.tar')
        )
        if existing or any(checkpoints.glob('*.pth.tar')):
            raise FileNotFoundError(f'Missing {checkpoints / "last.pth.tar"}. Check the group or migrate old runs.')

    metrics.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(metrics / 'train.log', mode='a' if args.resume else 'w', encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(name)s %(message)s'))
    logging.root.addHandler(handler)
    try:
        _train(args, args_text, model, config, device, name, metrics, checkpoints)
    except Exception:
        _logger.exception('Training failed')
        raise
    finally:
        logging.root.removeHandler(handler)
        handler.close()


def _train(
        args: argparse.Namespace,
        args_text: str,
        model: nn.Module,
        config: dict,
        device: torch.device,
        name: str,
        metrics: Path,
        checkpoints: Path,
) -> None:
    model.to(device)
    train_loader, val_loader, mix = make_loaders(args, config, device)
    criterion = create_classification_loss(smoothing=args.smoothing, soft_targets=mix is not None).to(device)

    if args.lr is None:
        ratio = args.batch_size * args.grad_accum_steps / args.lr_base_size
        adaptive = any(name in args.opt.lower() for name in ('ada', 'lamb'))
        scale = args.lr_base_scale or ('sqrt' if adaptive else 'linear')
        args.lr = args.lr_base * (math.sqrt(ratio) if scale == 'sqrt' else ratio)
    optimizer = create_optimizer_v2(model, **optimizer_kwargs(args), **args.opt_kwargs)
    scaler = utils.NativeScaler() if args.amp and args.amp_dtype == 'float16' and device.type == 'cuda' else None
    params = sum(p.numel() for p in model.parameters())
    _logger.info('%s, %d parameters, %s lr=%g', args.model, params, args.opt, args.lr)

    saver = utils.CheckpointSaver(
        model, optimizer, args=args, amp_scaler=scaler, checkpoint_dir=str(checkpoints),
        recovery_dir=str(checkpoints), max_history=args.checkpoint_hist,
    )
    checkpoint = checkpoints / 'last.pth.tar' if args.resume == 'auto' else Path(args.resume)
    start = 0
    if args.resume and (args.resume != 'auto' or checkpoint.exists()):
        start = resume_checkpoint(model, str(checkpoint), optimizer, scaler) or 0
        if checkpoint.resolve().parent == checkpoints.resolve():
            saver.load_state_dict_from_checkpoint(str(checkpoint))

    updates = math.ceil(len(train_loader) / args.grad_accum_steps)
    scheduler, epochs = create_scheduler_v2(optimizer, **scheduler_kwargs(args), updates_per_epoch=updates)
    if scheduler is not None and start:
        if args.sched_on_updates:
            scheduler.step_update(start * updates)
        else:
            scheduler.step(start)
    stop = args.stop_epoch if args.stop_epoch is not None else epochs
    if not 0 < stop <= epochs:
        raise ValueError(f'--stop-epoch must be between 1 and {epochs}')
    if start >= stop:
        return

    (metrics / 'args.yaml').write_text(args_text)
    summary = metrics / 'summary.csv'
    performance_fields = ('train_time', 'train_throughput', 'step_time_ms', 'peak_memory_gib')
    utils.trim_summary(summary, start, extra_fields=performance_fields)
    if args.log_wandb:
        import wandb
        wandb.init(project=args.wandb_project, name=name, config=vars(args), id=args.wandb_resume_id,
                   resume='must' if args.wandb_resume_id else None)
    if args.torchcompile:
        # Keep the original module in the saver so checkpoints also load in eager mode.
        model = torch.compile(model, backend=args.torchcompile, mode=args.torchcompile_mode)

    for epoch in range(start, stop):
        train_metrics = train_one_epoch(
            epoch, model, train_loader, criterion, optimizer, scheduler, scaler, mix, args, device,
        )
        completed = epoch + 1
        evaluate = completed % args.val_interval == 0 or completed == stop or completed in args.save_epochs
        eval_metrics = validate(model, val_loader, args, device) if evaluate else dict(loss=None, top1=None, top5=None)
        lr = sum(g['lr'] for g in optimizer.param_groups) / len(optimizer.param_groups)
        loss = train_metrics.pop('loss')
        peak = train_metrics['peak_memory_gib']
        _logger.info(
            'Epoch %d lr=%g loss=%.5f | %.2f s | %.1f img/s | %.2f ms/update | peak %s | validation=%s',
            epoch, lr, loss, train_metrics['train_time'], train_metrics['train_throughput'],
            train_metrics['step_time_ms'], f'{peak:.2f} GiB' if peak is not None else 'N/A',
            eval_metrics if evaluate else 'skipped',
        )
        utils.update_summary(
            epoch, {'loss': loss}, eval_metrics, summary, lr=lr, log_wandb=args.log_wandb, extra_metrics=train_metrics,
        )
        if evaluate:
            saver.save_checkpoint(epoch, metric=eval_metrics['top1'])
            if completed in args.save_epochs:
                saver.save_milestone(completed)
        if scheduler is not None and not args.sched_on_updates:
            scheduler.step(completed)
    if args.log_wandb:
        wandb.finish()


if __name__ == '__main__':
    main()
