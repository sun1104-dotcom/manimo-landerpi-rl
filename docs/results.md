# Results

All numbers are simulation results (Isaac Lab 3.0, PhysX) copied from the project's model log and the L1/L2 summary.
Nothing here is a real-robot result. Each number is given with the number of parallel evaluation environments ("envs")
where the source records it.

## Metrics

| Name | Definition |
|---|---|
| **G** (main score) | Share of envs in which the grasp sequence reached its DONE phase **and** the object was still lifted afterwards (eval log line `[J1] envs with phase DONE AND object still lifted (lift_ok) afterwards`). |
| lift ≥ 4 cm | Share of envs that lifted the object at least 4 cm at least once. |
| no-drop | Share of envs that lifted the object and never dropped it. |
| lift_ok ≥ 0.5 | Share of envs whose object was lifted (height ≥ target and TCP within 4 cm) in at least half of the steps. |
| pose N % | Curriculum stage: the arm's reset pose is moved N % of the way from the training default (all joints 0, arm straight up) toward the real robot's folded HOME pose (0, 0.5, −1.6, −1.5, 0) rad. |

Evaluations run 900 steps per env (3 episodes of 300 steps at 30 Hz) with `scripts/eval_lp_lift.py`.
**G values from different series are not directly comparable**: start pose, start noise, camera field of view and object set
differ between series, and 512-env and 2048-env results differ (e.g. ud75: 0.891 on 512 envs, 0.835 on 2048 envs).

## L1 Reach (model v2cl)

1000 PPO iterations (about 11 min on one L40S). From one recorded 36 s rollout (env count not recorded):

- settled TCP-to-target error: median **1.49 cm**; **98.4 %** of settled steps within 3 cm (88.9 % over all steps)
- TCP speed mean 0.038 m/s

## L2 Lift, 30 mm cube (model f4b)

1500 iterations (about 55 min). From one recorded 900-step rollout (env count not recorded):

- cube held ≥ 4 cm in **76 %** of steps, max height 5.3 cm, TCP within 2 cm of the cube in 62 % of steps
- training log: lift_success 4.32, value loss 7.3, action std 0.22

| Version | Reward change | Result |
|---|---|---|
| f1 | reach / grasp / lift / lift_success | arm flails, closes the jaws in the air, pushes the cube away |
| f2 | + fine reach, penalty for closing far from the cube, cube-pushing penalty | reaches the cube (88 % of steps within 2 cm), never lifts |
| f3 | + grasp reward saturating at the cube width, carry-up reward | lifts (81 % of steps, up to 13.7 cm) but folds the arm onto the body, joints at their limits |
| f4 | lift band 4–8 cm, joint-limit penalty, stronger smoothness | stable training, lifting drops to 29 % |
| **f4b** | weaker penalties, band 4–10 cm | **76 %**, height stays in the band → adopted |

## Camera-noise stage (before the motion rule)

| Model | Eval | lift ≥ 4 cm | no-drop | lift_ok ≥ 0.5 |
|---|---|---|---|---|
| ft5 | 512 envs, e06 condition | 0.855 | 0.709 | — |
| ft5 | 512 envs, e06n condition | 0.840 | 0.682 | — |
| q2 (ft5 + 150 it, new cube range) | 512 envs, e06n | 0.854 | 0.701 | 0.184 |

## Base policy r6 (motion rule for the real servos, 3 cm cubes, arm-up start)

| Model | G | lift ≥ 4 cm | no-drop | lift_ok ≥ 0.5 | envs |
|---|---|---|---|---|---|
| r1 | 0.859 | 0.896 | 0.752 | 0.004 | 512 |
| r2 | 0.908 | 0.947 | 0.805 | 0.008 | 512 |
| r3 | 0.912 | 0.932 | 0.854 | 0.014 | 512 |
| r4 | 0.891 | 0.943 | 0.789 | 0.004 | 512 |
| r5 | 0.912 | 0.965 | 0.871 | 0.008 | 512 |
| **r6** | **0.936** | **0.973** | **0.906** | 0.043 | 512 |
| r7 (+450 it from r6) | 0.439 | 0.518 | 0.432 | 0.000 | 512 |

r6 robustness evaluations (G, 512 envs): "fov" 0.863, "wide" 0.750, "clean" 0.939 (condition names as in the training log).
Other r6 evaluations: 0.906 (512, re-evaluation "h0"), 0.891 (512) / 0.899 (2048) with zero start noise.
**Starting r6 directly from the real HOME pose: G 0.242 (512)** — the motivation for the start-pose curriculum below.

## Starting from the real HOME pose

Direct attempts (G, 512 envs): r9 0.652, r10 0.174, r11 0.145, r12 0.480, r13 0.211.
Fine-tuning r6 at pose 0 % against its own baseline G 0.906 (512) all failed: 0.836 (two runs, identical files), 0.713, 0.432 (1200 it),
0.807 and 0.818 (fresh optimizer + 50-iteration critic warm-up). Small first steps (pose 2.5–10 %, 150 it) gave 0.820–0.865: all FAIL.

## Start-pose curriculum (pose 10 % → 80 %)

Each stage fine-tunes the previous stage for 10–50 iterations (LR 5e-5, LR reset after loading, start noise 0) and must pass a G gate.
Where several seeds/lengths were tried, the selected candidate is listed.

| Stage | Model | From | Iterations | G (512) | lift ≥ 4 cm | no-drop | lift_ok ≥ 0.5 |
|---|---|---|---|---|---|---|---|
| 10 % | sz10 | r6 | 50 | 0.885 | 0.953 | 0.832 | 0.020 |
| 20 % | sz20 | sz10 | 50 | 0.906 | 0.955 | 0.793 | 0.078 |
| 30 % | sz30 | sz20 | 50 | 0.926 | 0.961 | 0.811 | 0.281 |
| 40 % | sz40 | sz30 | 50 | 0.887 | 0.934 | 0.781 | 0.266 |
| 45 % | tc45 | sz40 | 25 | 0.920 | 0.947 | 0.832 | 0.367 |
| 50 % | tc50 | tc45 | 25 | 0.889 | 0.936 | 0.803 | 0.369 |
| 55 % | tc55 | tc50 | 25 | 0.916 | 0.957 | 0.781 | 0.506 |
| 60 % | ud60 | tc55 | 15 | 0.881 | 0.930 | 0.795 | 0.455 |
| 62.5 % | uc62p5 | ud60 | 25 | 0.873 | 0.912 | 0.748 | 0.441 |
| 65 % | uc65r | uc62p5 | 25 | 0.887 | 0.936 | 0.771 | 0.434 |
| 70 % | uc70 | uc65r | 25 | 0.873 | 0.912 | 0.787 | 0.432 |
| **75 %** | **ud75** | uc70 | 15 | **0.891** (2048: **0.835**) | 0.926 | 0.738 | 0.434 |
| **80 %** | **wa80** | ud75 | 25 | **0.867** (2048: **0.838**) | 0.900 | 0.762 | 0.451 |

- Jumping straight from 40 % to 42.5 / 45 / 50 % with 50 iterations failed (G 0.834 / 0.869 / 0.836), so later stages used smaller steps and several seeds.
- wa80 did not pass the strict gate and was adopted under a softer gate (0.861).
- 82.5 % (5 candidates, G 0.795–0.820) and 85 % (5 candidates, G 0.773–0.822) did not pass.
- Follow-ups from ud75 with a KL anchor to the previous policy, or anchor + very low LR (2e-6 to 2e-5), reached G 0.838–0.854 on 2048 envs
  (ud75: 0.835) and stopped below the 0.86 target.

## Real robot

Real robot: a trained policy lifted a cube on the physical LanderPi (video: `docs/media/real_robot_cube.gif`). Only one object type was tried; no success rate was measured. Checkpoint: `ft6`.
