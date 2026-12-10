# Exported policies (ONNX)

All three are the actor network only: input `obs` [1, 35], output `act` [1, 6] (5 arm joint targets + 1 gripper command),
MLP 35 → 64 → 64 → 6 with ELU, exported with `scripts/export_onnx.py`. Each file is about 27 KB.

| File | md5 | Source checkpoint (md5) | What it is | Provenance |
|---|---|---|---|---|
| `r6_policy.onnx` | `75a35bd585d57acb712724e9e301d073` | `r6_model_final.pt` (`d86e499cdbd24217a41f406c6dcc0ee1`) | Base lift policy, arm-straight-up start | Project log: source "by file name, not verified". Checked for this repo: all six actor tensors of the source `.pt` occur byte-for-byte in the ONNX file. |
| `ud75_policy.onnx` | `f4d139bde9fd34e8c770be3f290b2bdd` | `ud75_model_final.pt` (`1a95a267f5540028e02af541b443bcf0`) | Start-pose curriculum, 75 % of the way to the real HOME pose | Same: "by file name, not verified" in the project log; byte check passed. |
| `wa80_policy.onnx` | `eb9fb2e4cf8ecdb47b5fde2466cb99c7` | `wa80_model_final.pt` (`a5127d9466d5489e8eab8ff63a4dce7e`) | Start-pose curriculum, 80 % | Same: "by file name, not verified" in the project log; byte check passed. |

No separate ONNX-runtime evaluation was recorded for these files; the success rates in [docs/results.md](../docs/results.md) were measured
on the PyTorch checkpoints in Isaac Lab. The `.pt` checkpoints are not included.

Observation layout (35): joint positions 7 (5 arm + 2 jaws) · joint velocities 7 · last action 6 · object position in the base frame 3 ·
TCP-to-object vector 3 · object descriptor 5 (width, height, shape one-hot) · lying-object features 3 · cone flag 1.
The object terms are the camera-noise versions (`LP_CAM=1`). See `task/landerpi_reach/cfg_lift.py`.
