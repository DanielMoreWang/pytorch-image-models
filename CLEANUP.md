# Optimizer benchmark cleanup

The starting point was a clean `optimizer-benchmark` checkout at
`3832dfe21084ead36484f368c172be48c8987038`. All changes are local to the working tree.

| Scope | Original | Research fork |
| --- | ---: | ---: |
| Files | 560 | 273 |
| Python files | 354 | 225 |
| Python lines | 170,869 | 68,140 |
| Lines in train.py | 1,845 | 397 |

Counts cover tracked source files originally and existing tracked files plus non-ignored additions
afterwards. Lines are newline counts (`wc -l`) including comments and blanks. Generated environments,
caches, datasets and checkpoints are excluded. In total 293 files were removed, 20 modified and six added.

## Scope and dependencies

- Removed 121 documentation files, 33 historical result files, five conversion tools, four upstream
  workflows and the old upgrade guide. Kept the license, attribution, contribution material and secret scan.
- Removed legacy and distributed launchers, ONNX and inference tools, Hub entry point, checkpoint
  averaging and cleaning, bulk and sweep runners, the class-weight CLI, and their obsolete tests.
- Removed 111 files under `timm/models/`, including unrelated architectures, pruning data and deprecated
  import shims. Updated `MANIFEST.in`, model imports, registration tests and shared test fixtures.
  The original ViT implementation still registers other variants from the same file. Its conditional
  NaFlex path imports EVA, and shared attention also references EVA. All three modules remain.
- Replaced the general training CLI with single-device classification. The trainer uses the existing
  input resolver, dataset and loader factories, loss factory, evaluator, optimizer factory, scheduler,
  and checkpoint saver. Removed distillation tasks and exports. The standalone validation and benchmark
  tools now default to ViT-Tiny. Benchmark logging also handles runs shorter than five iterations.
- Kept the optimizer registry and implementations intact, including dynamic optional imports and Muon
  fallback groups. Added four optional YAML files, updated package metadata, and replaced the README.
  See [performance notes](PERFORMANCE.md) for profiling and future research suggestions.

Direct runtime dependencies are torch, torchvision, NumPy, Pillow, PyYAML, huggingface_hub and
safetensors. The Hub and safetensors packages support the retained model factory and checkpoint paths.
PDM backend builds editable installs. WebDataset and WandB are optional. The training recipes use
native PyTorch optimizers or timm Muon and require no additional optimizer packages.

## Verification

Tested with Python 3.14.3 and PyTorch 2.16.0 on macOS CPU in a temporary venv. The initial editable
installation used pip. Subsequent installs reused the venv's build backend and installed dependencies
with `python -m pip install --no-build-isolation --no-deps -e .`. The final `pip check` passed.

The following checks ran on the original checkout and after tooling removal, trainer replacement,
model pruning and final training edits.

- Imported the editable package. Created 100-class ViT-Tiny and ViT-Small with 5,543,716 and
  21,704,164 parameters respectively.
- Seeded PyTorch with 42 and used two CPU threads. Checked every initial ViT-Tiny tensor against
  the saved original. Reused the same input of shape [2, 3, 224, 224] and targets [0, 1].
  Ran two cross-entropy updates each with SGD, AdamW and Muon at base LR 0.001, momentum 0.9
  where applicable, and weight decay 0.01. Verified warmup followed by cosine decay.
  The second forward's [2, 100] logits, head weight gradient and complete post-update model state
  matched the baseline with zero absolute and relative tolerance.
- Trained ViT-Tiny on generated ImageFolder data with six images per split, 100 logits,
  batch size two, accumulation two, AdamW at 0.001, no augmentation and no warmup. Stopped after
  epoch one and resumed from disk for epoch two. Both checkpoints' full model and optimizer states
  matched the original exactly. Validation losses were 1.526165 and 1.074065. These are reproducibility
  checks on synthetic examples, with no implications for ImageNet accuracy.

Additional checks on the simplified fork passed.

| Check | Result |
| --- | --- |
| `python -m pytest -q tests --ignore=tests/test_models.py` | 3,365 passed, 604 skipped |
| Focused model tests for both target names excluding inference, plus short benchmark regression | 29 passed, 2 skipped, 2,690 deselected |
| CPU BF16, eager compile backend, fused AdamW, RandAugment, Mixup and CutMix | One epoch at 32 × 32 |
| Muon with AdamW fallback and non-prefetched CutMix | One epoch at 32 × 32 |
| WebDataset tar shards, foreach SGD, clipping and update scheduling | One epoch at 32 × 32 |
| Persistent worker with Mixup disabled after epoch one | Two epochs at 32 × 32 |
| Standalone validation and synthetic inference and training benchmark | ViT-Tiny at 224 × 224 |

The complete model catalog was not tested. No CUDA device or ImageNet-100 data was available.
CUDA BF16, FlashAttention dispatch, TF32, CUDA fused kernels, pinned transfer overlap, GPU memory,
Inductor compilation, full-scale convergence and WandB logging remain unverified. Recheck those on the
target machine before interpreting optimizer differences. The CPU smoke tests do not establish GPU
throughput or equivalence across kernels.
