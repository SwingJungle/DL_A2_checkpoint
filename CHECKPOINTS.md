# AMA564 A2 checkpoints

Seven final 50M-token checkpoints from the AMA564 Assignment 2 run.

Release: <https://github.com/SwingJungle/DL_A2_checkpoint/releases/tag/v1.0-checkpoints-20261130>

Each `.pt` is a **full training checkpoint**: `model`, `optimizer`, `scheduler`, `step`,
`tokens_seen` and RNG state. Load with:

```python
import torch
ckpt = torch.load('baseline_1337_ckpt_50m.pt', map_location='cpu', weights_only=False)
state_dict = ckpt['model']
```

| Run | Parameters | Size | SHA256 |
|---|---:|---:|---|
| baseline_1337 | 124,439,808 | 1.49 GB | `a98b94417c38f330b4827634c14acf8cf5692354a492c4c16c01ec79fd4c9383` |
| rope_1337 | 123,653,376 | 1.48 GB | `273b76759d2c37e7fb03783912e713abcb810147f73a0892bf2b49e854816ec5` |
| baseline_1338 | 124,439,808 | 1.49 GB | `41159ceb583f94a9af99a8261f565bc70120b23e1229757cb907376873df3f45` |
| rope_1338 | 123,653,376 | 1.48 GB | `c9715df26526a7c651fe654bd00061d5d6cb6bd9cb7c694844fbc5d52bf84ff0` |
| baseline_1339 | 124,439,808 | 1.49 GB | `acdae643948cbab12e6a4e7f041664284f9c26bd540c4f7883128187a6cb5b68` |
| rope_1339 | 123,653,376 | 1.48 GB | `97479721edd6a1c9674c2fd2b1c99227c918d4d1f2ca6cb838d2f1426584f7bd` |
| nope_1337 | 123,653,376 | 1.48 GB | `0e5fc8c6641670c65813d3afc237f4ba64f377fdd034de57a69e00d56f394000` |

The same hashes are in `SHA256SUMS` and `MANIFEST.json`.

## Data streams

The four token streams used by the runs are listed in `MANIFEST.json` with SHA256, but
are not uploaded here; they can be regenerated with `python -m src.data --prepare`.