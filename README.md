# DL_A2 checkpoint storage

Public storage for the **7 final 50M-token checkpoints** of the AMA564 Assignment 2
(GPT-2 Small baseline × 3 seeds, RoPE × 3 seeds, NoPE control × 1 seed).

**Release:** https://github.com/SwingJungle/DL_A2_checkpoint/releases/tag/v1.0-checkpoints-20261130

| Run | Parameters | Download |
|---|---:|---|
| baseline_1337 | 124,439,808 | [baseline_1337_ckpt_50m.pt](https://github.com/SwingJungle/DL_A2_checkpoint/releases/download/v1.0-checkpoints-20261130/baseline_1337_ckpt_50m.pt) |
| rope_1337 | 123,653,376 | [rope_1337_ckpt_50m.pt](https://github.com/SwingJungle/DL_A2_checkpoint/releases/download/v1.0-checkpoints-20261130/rope_1337_ckpt_50m.pt) |
| baseline_1338 | 124,439,808 | [baseline_1338_ckpt_50m.pt](https://github.com/SwingJungle/DL_A2_checkpoint/releases/download/v1.0-checkpoints-20261130/baseline_1338_ckpt_50m.pt) |
| rope_1338 | 123,653,376 | [rope_1338_ckpt_50m.pt](https://github.com/SwingJungle/DL_A2_checkpoint/releases/download/v1.0-checkpoints-20261130/rope_1338_ckpt_50m.pt) |
| baseline_1339 | 124,439,808 | [baseline_1339_ckpt_50m.pt](https://github.com/SwingJungle/DL_A2_checkpoint/releases/download/v1.0-checkpoints-20261130/baseline_1339_ckpt_50m.pt) |
| rope_1339 | 123,653,376 | [rope_1339_ckpt_50m.pt](https://github.com/SwingJungle/DL_A2_checkpoint/releases/download/v1.0-checkpoints-20261130/rope_1339_ckpt_50m.pt) |
| nope_1337 | 123,653,376 | [nope_1337_ckpt_50m.pt](https://github.com/SwingJungle/DL_A2_checkpoint/releases/download/v1.0-checkpoints-20261130/nope_1337_ckpt_50m.pt) |

Each `.pt` is a full training checkpoint containing `model`, `optimizer`, `scheduler`,
`step`, `tokens_seen` and RNG state (about 1.48–1.49 GB). `CHECKPOINTS.md` contains the
full SHA256 table; `SHA256SUMS` and `MANIFEST.json` are provided alongside the assets.

```python
import torch
ckpt = torch.load("baseline_1337_ckpt_50m.pt", map_location="cpu", weights_only=False)
state_dict = ckpt["model"]
```

The assignment code, configurations and report live in the main submission archive.
