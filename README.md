# ViT optimizer benchmark

A single-GPU fork of [PyTorch Image Models (timm)](https://github.com/huggingface/pytorch-image-models)
for studying optimizer dynamics and convergence on ImageNet-100. The trainer targets ViT-Tiny/16 and
ViT-Small/16 from scratch at 224 × 224. Ross Wightman's original ViT implementation, initialization,
optimizer implementations, and parameter grouping are unchanged. See [LICENSE](LICENSE) for Apache 2.0
and the source headers for attribution. Dataset and pretrained weight terms apply separately.

## Install

Use Python 3.10+ and a recent matching PyTorch and torchvision pair. On NVIDIA systems install the
CUDA build appropriate for your driver in this environment before installing the fork.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -c "import torch, timm; print(torch.__version__, torch.cuda.is_available(), timm.__file__)"
```

The package still imports as `timm`. Use a separate environment from upstream timm.
Install `webdataset` for tar shards, `wandb` for tracking, or `-r requirements-dev.txt` for tests with pip.

## Prepare ImageNet-100

Use your licensed ImageNet images and the CMC 100-synset list. Place or symlink only those class folders
under each split, with the same synset names in both. Put validation images into their class directories.
The loader assigns indices by sorted folder name. The trainer does not download the data or select a
subset automatically.

```text
/path/to/imagenet100/
  train/<synset>/<image>.JPEG
  val/<synset>/<image>.JPEG
```

For WebDataset, use `--dataset wds/ --data-dir /path/to/shards` with split metadata in `_info.json`
or supply shard ranges and actual counts, e.g. `--train-split 'train-{000..009}.tar|10000'`
and `--val-split 'val-{000..001}.tar|1000'`. Each sample needs an image and a matching
`.cls` containing a zero-based class index. Use enough shards for the worker count.

## Train and resume

```bash
python train.py -c configs/vit_tiny.yaml -c configs/adamw.yaml \
  --data-dir /path/to/imagenet100 --val-split val \
  --experiment tiny-adamw-42 --seed 42 --resume auto
```

This example uses BF16 autocast and fused AdamW. Check BF16 support with
`torch.cuda.is_bf16_supported()`. Replace the optimizer file and experiment name for each run.
Later YAML files override earlier keys, and CLI flags win. Mapping options such as `opt_kwargs`
are replaced as a whole. Unknown YAML keys produce a warning. Use `python train.py --help` for flags.

| Example | Learning rate | Weight decay | Details |
| --- | ---: | ---: | --- |
| `configs/adamw.yaml` | 0.001 | 0.05 | Native fused AdamW |
| `configs/sgd.yaml` | 0.1 | 0.00002 | SGD with 0.9 momentum and timm's default Nesterov |
| `configs/muon.yaml` | 0.02 | 0.05 | Momentum 0.95, AdamW fallback at 0.05 times the scheduled LR |

These are starting points for tuning. Without configs, the defaults are ViT-Tiny, 100 classes,
FP32, SGD, batch 128, 300 epochs, five warmup epochs, cosine decay, smoothing 0.1 and weight decay
0.00002. Without `--lr`, the base LR of 0.1 scales by effective batch size divided by 256, using
the square root of that ratio for optimizer names containing `ada` or `lamb`. Set an explicit LR
when comparing optimizers. The original CLI defaulted to ResNet-50 with the model's default head.

- Use `--model vit_small_patch16_224` or `--num-classes N` to change the model or label count.
- For a smaller GPU try `-b 32 --grad-accum-steps 4 --clip-grad 1`. Add `--sched-on-updates` for
  optimizer-step scheduling. Default scheduling is per epoch.
- Enable RandAugment and batch mixing with `--aa rand-m9-mstd0.5-inc1 --mixup 0.8 --cutmix 1.0`.
  Mixing requires even training batches. These augmentations are off by default.
- CUDA enables TF32 matmul and cuDNN benchmarking. PyTorch selects available SDPA kernels.
  Add `--torchcompile` for Inductor. Prefetching and persistent workers are enabled by default.
  Tune `--workers` and use `--pin-mem` for asynchronous transfers. Use `--no-prefetcher` for comparison.
- Use `--opt-kwargs fused=False --opt-foreach` to try foreach AdamW with the AdamW example.
  Fused and foreach modes depend on optimizer and device support. Muon retains its own suitability
  checks and AdamW fallback. Its YAML can also set `fallback_list: ['head.*']` under `opt_kwargs`.
- Use `--log-wandb --wandb-project vit-optim` to opt into WandB. Metrics are saved locally by default.

Runs write `args.yaml`, `summary.csv`, `last.pth.tar`, ranked checkpoints and `model_best.pth.tar`
under `output/train/<experiment>/`. Best means highest validation top-1. Repeat the command with
`--resume auto` to continue. Keep the same optimizer, schedule, data and batch settings.
`--stop-epoch 10` pauses after ten epochs without shortening the schedule. Validation and checkpoint
saving follow `--val-interval`, with extra saves at `--save-epochs` and the final epoch.

```bash
python validate.py --data-dir /path/to/imagenet100 --split val --num-classes 100 \
  --checkpoint output/train/tiny-adamw-42/model_best.pth.tar
python benchmark.py --num-classes 100 -b 32 --amp --amp-dtype bfloat16
python -m pytest -q tests/test_train_resume.py tests/test_optim.py tests/test_scheduler.py
```

## Code and limits

- `train.py` runs single-label training and evaluation. `validate.py` evaluates checkpoints.
  `benchmark.py` measures synthetic throughput independently of the training recipe.
- `timm/models/vision_transformer.py` and `timm/layers/` define the networks.
  EVA and NaFlex remain for conditional imports. Other architectures and deprecated model import
  paths were removed. The public factory still accepts
  `timm.create_model('vit_tiny_patch16_224', pretrained=False, num_classes=100)`.
- `timm/optim/` holds optimizer code. To add SOAP in future, implement it there, register its
  options in `_optim_factory.py`, and add update and resume tests in `tests/test_optim.py`.
  SOAP is currently unavailable.
- `timm/data/`, `loss/`, `scheduler/`, `task/` and `utils/` provide loaders, losses, schedules,
  evaluation and checkpoints. Shared libraries retain functionality beyond the trainer.
- The trainer omits distributed execution, EMA, distillation, multilabel tasks, sweeps and variable
  resolution schedules. CPU is intended for smoke tests. Resume restores training state at epoch
  boundaries but does not restore worker RNG streams or guarantee bitwise replay.

See [cleanup and verification](CLEANUP.md) and [performance notes](PERFORMANCE.md).
