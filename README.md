# manimo-landerpi-rl

**Reinforcement learning (PPO, Isaac Lab) that teaches a 5-joint Hiwonder LanderPi arm to grasp and lift small objects, trained on a GPU cluster and exported to ONNX for the robot's Raspberry Pi 5.**

![Simulated grasp and lift in Isaac Sim](docs/media/sim_grasp_lift.gif)

*Isaac Sim: the trained policy grasping and lifting objects of different shapes.*

## My role

- Designed the RL training task and reward shaping: reach → lift → randomised objects → camera noise → motion rule → start-pose curriculum.
- Built the start-pose curriculum that moves training from the arm-up pose toward the real robot's folded HOME pose.
- Ran the cluster training and evaluation jobs, defined the evaluation metrics and pass gates, and selected the models.
- Team project (BU EC601 "ManiMo", Fall 2026) with **Cheongjae Lee**, who built the Isaac Sim + ROS 2 simulation, the real-robot deployment and the camera perception. Those parts are not in this repo.

## Results (simulation)

Each stage was trained, evaluated against a written pass/fail gate, and only then built on. G = grasp done **and** object still lifted
(512 evaluation envs unless noted). G values from different series are not directly comparable (start pose, noise and object set differ).

| Stage | What changed | Model | Result |
|---|---|---|---|
| 1. Reach | PPO, fixed learning rate (adaptive LR diverged to NaN) | v2cl | median TCP error **1.49 cm**, 98.4 % of settled steps within 3 cm |
| 2. Lift a 30 mm cube | 5 reward versions; f3 "hacked" the reward (arm folded onto its body), f4 over-corrected | f2 → f3 → f4 → **f4b** | cube never lifted → 81 % (folded arm) → 29 % → **76 %** of steps held ≥ 4 cm |
| 3. Camera-like noise | noisy, delayed, dropped-out object estimates | ft5 | lifted ≥ 4 cm 0.855, no drop 0.709 (different metric, no G yet) |
| 4. Motion rule for the real servos | joint 1 state machine, ≤ 2 joints moving, no dithering | r1 → r2 → r3 → r4 → r5 → **r6** | G 0.859 → 0.908 → 0.912 → 0.891 → 0.912 → **0.936** |
| | 450 more iterations on r6 | r7 | G 0.439: more training is not always better |
| 5. Real start pose | r6 started from the robot's folded HOME pose | r6 | G **0.242** |
| | training directly from HOME (r9–r13) | r9–r13 | G 0.145–0.652 |
| 6. Start-pose curriculum | move the start pose toward HOME in small steps, short fine-tunes, a G gate per stage | sz10 → sz20 → sz30 → sz40 | G 0.885 → 0.906 → 0.926 → 0.887 (pose 10 → 40 %) |
| | | tc45 → tc50 → tc55 → ud60 | G 0.920 → 0.889 → 0.916 → 0.881 (pose 45 → 60 %) |
| | | uc70 → **ud75** → **wa80** | G 0.873 → **0.891** → **0.867** (pose 70 → 80 %); on 2048 envs 0.835 / 0.838 |
| | 82.5 % and 85 % (10 candidates) | | all failed (G 0.773–0.822) |

Metric definitions, every curriculum stage and the failed runs are in [docs/results.md](docs/results.md).
G values from different evaluation conditions are not directly comparable.

**Real robot:** the best-tested checkpoint, `r6`, was run on the physical LanderPi and lifted a cube (single object type; no varied-object test on the real robot). `wa80` is the policy trained to start from the robot's folded HOME pose.

![Real LanderPi lifting a cube](docs/media/real_robot_cube.gif)


## Method

- **Simulator / RL:** Isaac Lab 3.0 (Isaac Sim 6.2), rsl_rl PPO, 4096 parallel envs, one L40S GPU per job, fixed learning rate (3e-4 from scratch, 5e-5 for curriculum fine-tunes).
- **Policy:** MLP 35 → 64 → 64 → 6 (ELU), 30 Hz (physics 120 Hz, decimation 4). Outputs: 5 arm joint targets + 1 gripper open/close.
- **Observations (35):** joint positions and velocities (arm + jaws), last action, object position, TCP-to-object vector, object descriptor (width, height, shape), lying-object features, cone flag. Object terms carry camera-like noise, latency and a field-of-view check.
- **Domain randomisation:** object mass 10–80 g, friction 0.2–0.8; several object shapes and sizes during the L3 stages; the final stages use 3 cm cubes.
- **Rewards:** staged reach terms, grasp saturating at the object width, carry-up and lift-band rewards. **Penalties** (negative weights): joint limits, closing the jaws in the air, knocking the object around, slip in the hand, dropping after lifting, re-opening the jaws after a failed grasp, holding the object raised close to the robot's own base/body, arm swinging back and forth or the hand wandering while holding (`held_action_rate`, `held_still`), joint direction reversals, motions blocked by the motion rule.
- **Motion rule** (`j1rule.py`): joint 1 state machine, at most two joints moving at a time, no dithering.
- **Curriculum:** the reset pose moves N % toward HOME per stage, short fine-tunes (10–50 iterations), a pass gate on G per stage.

## Lessons

- **Reward hacking:** paying only for "object goes up" made the arm fold back onto its body; a lift band and a joint-limit penalty fixed it.
- **Keep the best, not the last:** 450 more iterations on r6 dropped G from 0.936 to 0.439.
- **Resuming restores the old learning rate:** two fine-tunes with different requested LRs gave identical files; a small patch now resets the LR after loading.
- **Big jumps fail, small steps work:** fine-tuning r6 directly at the HOME pose never beat the baseline; moving the start pose in small stages reached 80 %.
- **Keep each stage short:** r6 had already been trained for about 56,000 iterations. Fine-tuning it from the HOME pose already made it worse within 100 iterations (G 0.906 → 0.865 after +41, about 0.81 after +91 to +141); the 1200-iteration run ended at 0.432. Curriculum stages of 10–50 iterations worked, so each stage is kept short and later fine-tunes start from the best checkpoint, not the last one.
- **Fixed LR over adaptive LR:** an adaptive schedule diverged to NaN twice in the first stage.

The full story with numbers: [docs/training_journey.md](docs/training_journey.md).

## Repository layout

```
task/landerpi_reach/   Isaac Lab task package (registers Isaac-Reach-LanderPi and Isaac-Lift-LanderPi)
  cfg.py               robot, Reach env, PPO runner config (+ LP_RESET_LR / LP_FRESH_OPT / LP_WARMUP_ITERS patches)
  cfg_lift.py          Lift env: objects, observations, rewards, events (all switches via LP_* environment variables)
  lift_mdp.py          custom observation / reward / reset terms, camera-noise model
  j1rule.py            motion-rule action term
scripts/
  lp_env.sh            the LP_* settings of the final curriculum stages
  home_pose.py         reset pose for curriculum stage N %
  train_template.qsub  one curriculum stage (SGE job template, placeholders)
  eval_template.qsub   evaluation on 512 / 2048 envs
  eval_lp_lift.py      evaluation script (prints G and the other metrics)
  record_lp_lift.py    record a rollout to .npz on a headless cluster
  replay_lp_lift.py    replay that .npz in Isaac Sim's Script Editor
  export_onnx.py       checkpoint → ONNX (actor only, no PyTorch needed)
models/                r6, ud75, wa80 as ONNX + models.md (md5, source checkpoints)
docs/                  results.md, training_journey.md
```

## How to run

Requirements: Isaac Lab 3.0 with rsl_rl (the jobs used the Isaac Lab 3.0 container on an SGE cluster), the LanderPi robot USD (**not included**; set `LP_ROBOT_USD`), and for the ONNX export numpy, onnx and onnxruntime.

```bash
# 1. make the task importable and set the robot asset
export PYTHONPATH=$PWD/task:$PYTHONPATH
export LP_ROBOT_USD=/path/to/landerpi_mecanum.usda

# 2. one curriculum stage (inside Isaac Lab)
source scripts/lp_env.sh
export LP_HOME=$(python3 scripts/home_pose.py 80 | cut -d= -f2)
./isaaclab.sh -p scripts/reinforcement_learning/train.py --rl_library rsl_rl --task Isaac-Lift-LanderPi \
  --checkpoint /path/to/previous_stage/model_final.pt --num_envs 4096 --max_iterations 25 --seed 11

# 3. evaluate
EVAL_STEPS=900 ./isaaclab.sh -p scripts/eval_lp_lift.py --task Isaac-Lift-LanderPi \
  --checkpoint /path/to/model_final.pt --num_envs 512

# 4. export the actor to ONNX
python3 scripts/export_onnx.py /path/to/model_final.pt my_policy
```

On an SGE cluster use `scripts/train_template.qsub` / `scripts/eval_template.qsub` (fill `${PROJECT_DIR}`, `${SCC_USER}`, `${SGE_PROJECT}`).
Note: the commands above follow the original job files but were not re-run from this repo layout.

## Credits

- Team project for BU EC601 (Fall 2026) with Cheongjae Lee (simulation, ROS 2, real-robot deployment, perception).
- Training ran on the Boston University Shared Computing Cluster.
- AI use: development used Claude (chat) and Claude Code for code drafting and for submitting and monitoring cluster jobs; design decisions, reviews and replay checks are my own.
- License: MIT (see `LICENSE`).
