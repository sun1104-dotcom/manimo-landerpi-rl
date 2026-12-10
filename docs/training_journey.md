# Training journey

How the LanderPi grasping policy got from "move the hand to a point" to "start from the real robot's folded pose and lift a cube",
including what failed. Numbers are from [results.md](results.md).

Common setup: Isaac Lab 3.0 on a GPU cluster (one NVIDIA L40S per job), rsl_rl PPO, actor and critic MLP [64, 64] (ELU),
4096 parallel envs, 30 Hz control (physics dt 1/120 s, decimation 4), seed 7 unless stated. Jobs were submitted with SGE (`qsub`);
trained policies were recorded to `.npz` on the cluster (no rendering there) and replayed on a laptop in Isaac Sim (`scripts/replay_lp_lift.py`).

## 1. L1 Reach

Goal: move the tool centre point (TCP) to a target. Final model v2cl: median settled error 1.49 cm.

- **Floating base**: the first version spawned the base 5 cm above the floor; fixed the spawn height.
- **NaN divergence with an adaptive learning rate**: the same setup blew up twice around iteration 319 (value loss 1e25 → NaN).
  Switching to a **fixed learning rate 3e-4** (and seed 7) fixed it, and fixed LR stayed the default for the rest of the project.

## 2. L2 Lift (30 mm cube)

Five reward versions (f1 → f4b, table in results.md). The main lessons:

- **All-zero rewards** in the first smoke test: the reach kernel (std 0.05 m) was far too narrow for the starting distance → added a wide reach term.
- **Reward hacking, round 1 (f3)**: the reward only paid for "raising", so the arm raised the cube in any posture — folded back onto its body
  with joints at their limits. Fix: a lift *band* (4–10 cm) plus a joint-limit-proximity penalty.
- **Over-correction (f4)**: stronger penalties made training stable but lifting fell from 81 % to 29 % of steps; f4b with weaker penalties kept 76 %.
- Reading the logs: an rsl_rl `Episode_Reward` value is the weighted episode sum divided by the episode length in seconds,
  so `lift_success` 7.7 at weight 10 means about 77 % of steps succeeded.

## 3. L3 Object randomisation

Goal: one policy for objects that differ in mass (10–80 g), friction (0.2–0.8), size and shape.

- **L3a, from scratch (f5, f5b)**: lift_success stayed 0 while value loss was normal. A learning-curve check showed that even f4b only broke through
  in its last 300 of 1500 iterations, so the runs most likely just ran out of iterations; the next run continued from f4b instead.
- Physics check: the heaviest + slipperiest combination (80 g, μ 0.2) cannot be held with a 1.5 N jaw force (friction force ≈ 0.6 N < weight 0.78 N),
  so some envs can never succeed — success rates have a ceiling below 100 %.
- Later stages added shapes (cubes, spheres, cylinders, lying cylinders, boxes) with a 5-number object descriptor in the observation,
  and penalties for slip, drops, holding the object inside the robot's base zone, wandering while holding, and re-grasping.

## 4. Toward the real robot: camera noise and a motion rule

- **Camera-like observations** (`LP_CAM=1`): per-episode bias, per-update noise, 10 Hz updates, random latency, dropouts, outliers,
  wrong size/heading/class, and a field-of-view check (the last estimate is held while the object is out of view).
- **Motion rule** (`j1rule.py`): to move more like the real arm is driven, the action
  passes through a rule layer — joint 1 has its own state machine, at most two joints move at a time, no dithering — and the policy is
  penalised when the rule blocks it or when a joint reverses.
- r1 → r6 with this rule reached **G 0.936** on 512 envs (r6). Training r6 for 450 more iterations (r7) dropped to 0.439:
  **more training is not always better — evaluate every stage and keep the best model, not the last one.**

## 5. Start-pose curriculum

The real robot starts folded (HOME pose), but r6 was trained with the arm straight up. Starting r6 from HOME gave **G 0.242**.

- **Training directly from HOME (r9–r13)**: G 0.145–0.652.
- **Fine-tuning r6 at the HOME pose**: every variant fell below the r6 baseline (0.906 on that test): 0.432–0.836.
- **Resume restored the old learning rate**: two runs with different requested LRs produced identical files. The checkpoint load
  restores the optimizer state including its learning rate, so the requested LR never took effect. Fix: `LP_RESET_LR=1` patches the runner's
  `load()` to set the configured LR after loading (`task/landerpi_reach/cfg.py`); a 2-iteration test at LR 1e-12 confirmed the actor stayed identical to r6.
  A fresh optimizer and a critic-only warm-up (`LP_FRESH_OPT`, `LP_WARMUP_ITERS`) did not help either (0.807 / 0.818).
- **What worked: small steps.** The reset pose moves N % toward HOME per stage (`scripts/home_pose.py`), with short fine-tunes (10–50 iterations,
  LR 5e-5) and a G gate per stage, several seeds per stage near the end: 10 % → 80 % reached **G 0.891 at 75 % (ud75)** and
  **0.867 at 80 % (wa80)** on 512 envs (0.835 / 0.838 on 2048 envs).
- **Where it stopped**: 82.5 % and 85 % failed for all 10 candidates; a KL anchor to the previous policy and very low LRs did not get past G 0.86.

## 6. How the work was run

More than 200 numbered tasks, each a written job plan with numeric pass/fail gates (e.g. "G ≥ gate", "exit code 0", "value loss < 50"),
a fixed maximum number of resubmissions, md5 checks on every uploaded file, and a result log written step by step.
AI use: Claude (chat) drafted much of the task code and job files, and Claude Code submitted and polled the cluster jobs under these rules;
I set the direction, made the design decisions, reviewed the results and checked the replays.
