# Performance checks for optimizer comparisons

No CUDA throughput claims have been measured in this cleanup. Profile the actual training loop alongside
the synthetic benchmark. Record GPU model, driver, PyTorch version, precision, seed, effective batch,
optimizer settings and peak allocated memory for each trial.

| Potential cost | Measurement or follow-up |
| --- | --- |
| Host synchronization | Training accumulates detached loss on device. Reading it at log intervals and validation summaries synchronizes CUDA. Increase `--log-interval` during timing and avoid per-parameter `.item()` calls. |
| Input stalls | Compare real ImageFolder and WebDataset throughput to synthetic batches. Sweep worker count and pinning, then inspect copy overlap on a CUDA timeline. Account for JPEG decoding, RandAugment and memory used by prefetched batches. |
| Temporary allocations | Compare peak memory for fused and foreach AdamW. Inspect Mixup target creation, clipping, and Muon's matrix workspaces before reusing buffers or changing precision. |
| Python dispatch | Profile optimizer and scheduler steps separately. Compiling the model leaves optimizer updates and logging in Python. Report compilation latency separately from steady-state throughput. |
| Logging and storage | Measure epoch time with local CSV only, then with WandB and checkpoint writes. Keep validation cadence identical when comparing wall time to target accuracy. |

For a GPU baseline, verify the selected SDPA backend, check BF16 loss and gradient finiteness, then compare
eager and compiled runs from identical weights. Use CUDA events with synchronization at measurement
boundaries. Track examples and optimizer updates to a fixed validation target across several seeds.
Tune each optimizer on the same budget. Add sampled gradient and update norms only after measuring
their overhead. A future exact-replay experiment should also capture sampler and augmentation RNG state.
