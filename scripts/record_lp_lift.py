#!/usr/bin/env python3
"""record_lp_lift.py - play a trained Isaac-Lift-LanderPi checkpoint headless and record robot + cube trajectories (L2).
Derived from record_lp_rollout.py (Reach); adds the cube pose (obj_pos_w, obj_quat_w xyzw), the ee body quaternion (ee_quat_w) and a lift summary.

Runs INSIDE the Isaac Lab 3.0 container on the SCC (needs the GPU -> submit it with train_lp_record.qsub).
It reuses Isaac Lab's own RSL-RL play entry point (isaaclab_rl/entrypoints/backends/play_rsl_rl.py, read 2026-11-01)
and swaps only two things: it keeps a handle on the env after it is created, and it replaces run_playback()
with a recording loop. Everything else (task lookup, checkpoint loading, ONNX/JIT export) is Isaac Lab's own code.

Settings come from environment variables, so Isaac Lab's argparse is untouched:
  REC_STEPS (default 1080 = 36 s at 30 Hz = 3 episodes), REC_OUT (default rollout.npz),
  REC_EE_BODY (default guide_rod_link), REC_CMD (default ee_pose), REC_TARGET_PERIOD_S (default 4.0)

Usage (inside the container; all normal play args are passed through):
  python record_lp_rollout.py --task Isaac-Reach-LanderPi --checkpoint <model_999.pt> --num_envs 1 --device cuda:0

Writes: REC_OUT (npz) and, via Isaac Lab, <checkpoint dir>/exported/policy.pt + policy.onnx.
STATUS: the numpy post-processing was tested on synthetic data; the Isaac Lab part has NOT been run yet.
"""
import os
import sys

import numpy as np

REC_STEPS = int(os.environ.get("REC_STEPS", "900"))
REC_OUT = os.environ.get("REC_OUT", "rollout.npz")
EE_BODY = os.environ.get("REC_EE_BODY", "guide_rod_link")
CMD_NAME = os.environ.get("REC_CMD", "ee_pose")
TARGET_PERIOD_S = float(os.environ.get("REC_TARGET_PERIOD_S", "4.0"))
ENV_I = 0                      # which env is recorded (REC_KIND / REC_WIDTH_MM pick the first env with that object variant; default env 0)
EXTRA = {}                     # constant per-recording info saved into the npz (object kind / size / mass / friction)
REST_Z = float(os.environ.get("REC_REST_Z", "0.015"))      # cube centre height when resting (LP_TABLE_H + LP_OBJ_SIZE/2), env 0 origin z = 0
LIFT_H = float(os.environ.get("REC_LIFT_H", "0.04"))
TCP = (float(os.environ.get("LP_TCP_X", "-0.003")), float(os.environ.get("LP_TCP_Y", "0.0")), float(os.environ.get("LP_TCP_Z", "0.020")))
LATCH = os.environ.get("REC_LATCH", "0") == "1"
LATCH_H = float(os.environ.get("LATCH_H", "0.045"))        # object height above rest needed to latch (m)
LATCH_N = int(os.environ.get("LATCH_N", "10"))             # steps (30 Hz) all conditions must hold in a row
LATCH_TCP = float(os.environ.get("LATCH_TCP", "0.04"))     # max TCP-object distance to latch (m)
LATCH_TOL = float(os.environ.get("LATCH_TOL", "0.01"))     # max change of jaw closure per step to count as stable
LATCH_REL = float(os.environ.get("LATCH_REL", "1e9"))      # max change per step of the object-minus-TCP vector (m): object must move WITH the hand
UNLATCH_TCP = float(os.environ.get("UNLATCH_TCP", "0.05"))  # TCP-object distance above which the latch is released
ARM_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5"]

_warned = set()


def _warn(what, err):
    if what not in _warned:
        _warned.add(what)
        print(f"[REC][WARN] could not read {what}: {type(err).__name__}: {err}", flush=True)


def to_np(x):
    """warp array / torch tensor / numpy -> numpy (Isaac Lab 3.0 may hand out warp arrays)."""
    try:
        import warp as wp

        if isinstance(x, wp.array):
            x = wp.to_torch(x)
    except Exception:
        pass
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def read_first(fns, what):
    """Try several accessors; return the first one that works (as numpy), else None."""
    last = None
    for fn in fns:
        try:
            return to_np(fn())
        except Exception as err:  # attribute missing in this Isaac Lab version, etc.
            last = err
    _warn(what, last)
    return None


def names_of(robot, attr):
    for obj in (robot, getattr(robot, "data", None)):
        try:
            v = list(getattr(obj, attr))
            if v:
                return v
        except Exception:
            pass
    return []


def quat_order(q):
    """q: (N, 4). For a (nearly) unrotated base the big component tells the order."""
    m = np.abs(q).mean(axis=0)
    return "wxyz" if m[0] >= m[3] else "xyzw"


def quat_rotate_inverse(q_wxyz, v):
    """R(q)^T v for unit quaternions (w, x, y, z); works on (..., 4) and (..., 3)."""
    q = q_wxyz / np.linalg.norm(q_wxyz, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - w * z)
    R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y)
    R[..., 2, 1] = 2 * (y * z + w * x)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return np.einsum("...ji,...j->...i", R, v)


def fmt(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return "n/a"
    return (f"mean {x.mean():.4f} | median {np.median(x):.4f} | p90 {np.percentile(x, 90):.4f} | max {x.max():.4f}")


def postprocess(rec, joint_names, body_names, dt, out_path):
    """Stack the per-step lists, derive base-frame tip positions + errors, print a summary, save an npz."""
    out = {k: np.stack(v) for k, v in rec.items() if v}
    n = max((len(v) for v in rec.values()), default=0)
    if n == 0:
        print("[REC][ERROR] nothing was recorded", flush=True)
        return out
    out["t"] = np.arange(1, n + 1) * dt
    out["dt"] = np.array(dt)
    out["joint_names"] = np.array(joint_names)
    out["body_names"] = np.array(body_names)
    out["ee_body"] = np.array(EE_BODY)

    ep = out["ep_step"].astype(int) if "ep_step" in out else np.arange(n)
    seg = max(1, int(round(TARGET_PERIOD_S / dt)))
    settled = (ep % seg) >= int(round(1.0 / dt))  # skip the first 1 s after a target change / reset
    resets = np.zeros(n, bool)
    resets[1:] = np.diff(ep) <= 0  # state right AFTER an auto-reset (episode counter went down)
    print(f"[REC] steps={n} dt={dt:.5f}s ({n * dt:.1f} s) resets={int(resets.sum())} "
          f"target period={seg} steps, settled steps={int(settled.sum())}", flush=True)

    # tip position in the robot root frame (the frame the command is expressed in)
    if all(k in out for k in ("ee_w", "root_pos_w", "root_quat_w")):
        order = quat_order(out["root_quat_w"])
        q = out["root_quat_w"] if order == "wxyz" else out["root_quat_w"][:, [3, 0, 1, 2]]
        out["ee_b"] = quat_rotate_inverse(q, out["ee_w"] - out["root_pos_w"])
        out["quat_order"] = np.array(order)
        print(f"[REC] root quaternion order assumed {order}; mean |q| = "
              f"{np.abs(out['root_quat_w']).mean(0).round(3).tolist()}", flush=True)
        rp = out["root_pos_w"]
        print(f"[REC] base (root) world pos: z min {rp[:, 2].min():.4f} max {rp[:, 2].max():.4f} | "
              f"peak-to-peak xyz {np.ptp(rp, axis=0).round(5).tolist()}  (fixed base -> all ~0)", flush=True)
        print(f"[REC] tip (base frame) min {out['ee_b'].min(0).round(3).tolist()} "
              f"max {out['ee_b'].max(0).round(3).tolist()}", flush=True)
        if "cmd" in out:
            err = np.linalg.norm(out["ee_b"] - out["cmd"][:, :3], axis=1)
            out["ee_err"] = err
            print(f"[REC] tip-to-target error, all steps : {fmt(err)} | frac<0.03 {(err < 0.03).mean():.3f}", flush=True)
            print(f"[REC] tip-to-target error, settled   : {fmt(err[settled])} | "
                  f"frac<0.03 {(err[settled] < 0.03).mean() if settled.any() else float('nan'):.3f}", flush=True)
            print("[REC]   (training log said ~0.016 m mean: if this is far off, the frame / body assumption is wrong)",
                  flush=True)
        valid = ~resets[1:]
        speed = np.linalg.norm(np.diff(out["ee_b"], axis=0), axis=1)[valid] / dt
        if speed.size:
            print(f"[REC] tip speed m/s (no reset jumps): mean {speed.mean():.3f} p95 {np.percentile(speed, 95):.3f} "
                  f"max {speed.max():.3f}", flush=True)

    if "joint_pos" in out:
        jp = out["joint_pos"]
        valid = ~resets[1:]
        djp = np.abs(np.diff(jp, axis=0))[valid] / dt
        for name in ARM_JOINTS:
            if name in joint_names:
                i = joint_names.index(name)
                v = djp[:, i] if djp.size else np.zeros(1)
                print(f"[REC] {name}: pos min {jp[:, i].min():+.3f} max {jp[:, i].max():+.3f} rad | "
                      f"speed p95 {np.percentile(v, 95):.2f} max {v.max():.2f} rad/s", flush=True)
        for name in ("left_jaw_joint", "right_jaw_joint"):
            if name in joint_names:
                i = joint_names.index(name)
                print(f"[REC] {name}: pos min {jp[:, i].min():+.4f} max {jp[:, i].max():+.4f} m", flush=True)

    lift_summary(out, joint_names, resets, dt)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    out.update(EXTRA)
    np.savez(out_path, **out)
    print(f"[REC] saved {out_path} ({os.path.getsize(out_path) / 1024:.0f} KB), keys: {sorted(out.keys())}", flush=True)
    return out


def quat_apply_xyzw(q, v):
    """Rotate v (N,3) by unit quaternions q (N,4) in (x, y, z, w) order (Isaac Lab 3.0)."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    xyz, w = q[..., :3], q[..., 3:4]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def lift_summary(out, joint_names, resets, dt):
    """Cube height, TCP-cube distance, jaw closure, per-episode lift result. TCP = ee body origin + TCP offset in the ee frame."""
    if "obj_pos_w" not in out:
        print("[REC][WARN] no cube pose recorded", flush=True)
        return
    n = len(out["obj_pos_w"])
    h = out["obj_pos_w"][:, 2] - REST_Z
    out["obj_h"] = h
    print(f"[REC] cube height above rest: mean {h.mean():+.4f} | p90 {np.percentile(h, 90):+.4f} | max {h.max():+.4f} m | "
          f"frac >= {LIFT_H} m: {(h >= LIFT_H).mean():.3f}", flush=True)
    if "ee_w" in out and "ee_quat_w" in out:
        off = np.broadcast_to(np.array(TCP, float), out["ee_w"].shape)
        tcp = out["ee_w"] + quat_apply_xyzw(out["ee_quat_w"], off)
        out["tcp_w"] = tcp
        d = np.linalg.norm(out["obj_pos_w"] - tcp, axis=1)
        out["tcp_obj_dist"] = d
        print(f"[REC] TCP-to-cube distance: {fmt(d)} | frac<0.02 {(d < 0.02).mean():.3f} frac<0.04 {(d < 0.04).mean():.3f}", flush=True)
        d0 = np.linalg.norm(out["obj_pos_w"] - out["ee_w"], axis=1)
        print(f"[REC] guide_rod origin-to-cube distance (no offset): {fmt(d0)}", flush=True)
        out["lift_ok"] = (h >= LIFT_H) & (d < 0.04)
        print(f"[REC] lift success steps (h>=target and TCP within 4 cm): {int(out['lift_ok'].sum())}/{n} = {out['lift_ok'].mean():.3f}", flush=True)
    jp = out.get("joint_pos")
    if jp is not None and "left_jaw_joint" in joint_names and "right_jaw_joint" in joint_names:
        il, ir = joint_names.index("left_jaw_joint"), joint_names.index("right_jaw_joint")
        clo = (np.abs(jp[:, il]) + np.abs(jp[:, ir])) / (2 * 0.019)
        out["jaw_closure"] = clo
        print(f"[REC] jaw closure 0..1: mean {clo.mean():.3f} | frac>0.5 {(clo > 0.5).mean():.3f} | frac>0.9 {(clo > 0.9).mean():.3f}", flush=True)
    ep = out["ep_step"].astype(int) if "ep_step" in out else np.arange(n)
    starts = [0] + [i for i in range(1, n) if resets[i]] + [n]
    for k in range(len(starts) - 1):
        a, b = starts[k], starts[k + 1]
        if b - a < 5:
            continue
        line = f"[REC] episode {k}: steps {a}-{b - 1} | cube max height {h[a:b].max():+.4f} m"
        if "tcp_obj_dist" in out:
            line += f" | min TCP-cube dist {out['tcp_obj_dist'][a:b].min():.4f} m"
        if "jaw_closure" in out:
            line += f" | max closure {out['jaw_closure'][a:b].max():.2f}"
        print(line, flush=True)


def main():
    import torch

    import isaaclab_rl.entrypoints.backends.play_rsl_rl as P

    captured = {}
    orig_create = P.create_isaaclab_env

    def create_and_capture(*args, **kwargs):
        env = orig_create(*args, **kwargs)
        captured["env"] = env
        return env

    def record_playback(step, dt=None, args_cli=None, env_cfg=None, **kwargs):
        base = captured["env"].unwrapped
        robot = base.scene["robot"]
        data = robot.data
        odata = base.scene["object"].data
        global ENV_I, REST_Z
        nenv = int(base.num_envs)
        kind_t = getattr(base, "lp_kind", None)
        if kind_t is not None and os.environ.get("REC_KIND"):
            want_k, want_w = int(os.environ["REC_KIND"]), int(os.environ.get("REC_WIDTH_MM", "0"))
            kinds = to_np(kind_t).astype(int)
            widths = np.round(to_np(base.lp_width) * 1000).astype(int)
            sel = np.where((kinds == want_k) & (widths == want_w))[0]
            if len(sel):
                ENV_I = int(sel[0])
            else:
                print(f"[REC][WARN] no env with kind {want_k} width {want_w} mm; recording env 0", flush=True)
        if kind_t is not None:
            REST_Z = float(to_np(base.lp_rest_z)[ENV_I])
            EXTRA["obj_kind"] = np.array(int(to_np(kind_t)[ENV_I]))
            EXTRA["obj_width_m"] = np.array(float(to_np(base.lp_width)[ENV_I]))
            EXTRA["obj_height_m"] = np.array(2.0 * REST_Z)
        mass = read_first([lambda: odata.body_mass, lambda: odata.body_mass.torch, lambda: odata.default_mass], "object mass")
        if mass is not None:
            EXTRA["obj_mass_kg"] = np.array(float(np.asarray(mass).reshape(nenv, -1)[ENV_I, 0]))
        mat = read_first([lambda: base.scene["object"].root_view.get_material_properties()], "object material")
        if mat is not None:
            EXTRA["obj_friction"] = np.array(float(np.asarray(mat).reshape(nenv, -1, 3)[ENV_I, 0, 0]))
        print(f"[REC] env index {ENV_I} of {nenv}; object info: " + ", ".join(f"{k}={float(v):.4f}" for k, v in EXTRA.items()), flush=True)
        joint_names = names_of(robot, "joint_names")
        body_names = names_of(robot, "body_names")
        print(f"[REC] joints ({len(joint_names)}): {joint_names}", flush=True)
        print(f"[REC] bodies ({len(body_names)}): {body_names}", flush=True)
        if EE_BODY not in body_names:
            raise RuntimeError(f"[REC] body '{EE_BODY}' not found among {body_names}")
        ee_idx = body_names.index(EE_BODY)
        step_dt = float(getattr(base, "step_dt", None) or dt or 1.0 / 30.0)


        # ---------------- hold latch (REC_LATCH=1): freeze the 5 arm actions while the object is clearly held ----------------
        LS = {}
        if LATCH:
            am = base.action_manager
            orig_pa = am.process_action
            il_, ir_ = joint_names.index("left_jaw_joint"), joint_names.index("right_jaw_joint")
            ee_i = body_names.index(EE_BODY)
            LS.update(prev_rel=np.zeros((nenv, 3)), cnt=np.zeros(nenv, int), on=np.zeros(nenv, bool), held=np.zeros((nenv, 5)), prev_clo=np.zeros(nenv),
                      n_latch_steps=0, n_false=0, n_true_hold=0, n_true_hold_latched=0, n_release=0, n_steps=0)
            tcp_off = np.array(TCP, float)

            def patched(action):
                try:
                    a = to_np(action).copy()
                    jp_ = to_np(data.joint_pos)
                    clo = (np.abs(jp_[:, il_]) + np.abs(jp_[:, ir_])) / (2 * 0.019)
                    op = to_np(odata.root_pos_w)
                    h_ = op[:, 2] - to_np(base.lp_rest_z)
                    ee_p = to_np(data.body_pos_w)[:, ee_i]
                    ee_q = to_np(data.body_quat_w)[:, ee_i]
                    tcp_ = ee_p + quat_apply_xyzw(ee_q, np.broadcast_to(tcp_off, ee_p.shape))
                    d_ = np.linalg.norm(op - tcp_, axis=1)
                    epl = to_np(base.episode_length_buf).astype(int)
                    rel_ = op - tcp_
                    relok = np.linalg.norm(rel_ - LS["prev_rel"], axis=1) < LATCH_REL
                    LS["prev_rel"] = rel_
                    stable = np.abs(clo - LS["prev_clo"]) < LATCH_TOL
                    holding = (a[:, 5] < 0) & (clo > 0.15) & (clo < 0.95) & stable & relok & (h_ >= LATCH_H) & (d_ < LATCH_TCP)
                    LS["cnt"] = np.where(holding, LS["cnt"] + 1, 0)
                    new = (~LS["on"]) & (LS["cnt"] >= LATCH_N)
                    LS["held"][new] = a[new, :5]
                    release = LS["on"] & ((clo >= 0.95) | (d_ > UNLATCH_TCP) | (h_ < 0.02) | (a[:, 5] >= 0) | (epl <= 1))
                    LS["n_release"] += int(release.sum())
                    LS["on"] = (LS["on"] | new) & ~release
                    LS["cnt"][release] = 0
                    LS["prev_clo"] = clo
                    idx = np.where(LS["on"])[0]
                    if len(idx):
                        t = torch.as_tensor(LS["held"][idx], dtype=action.dtype, device=action.device)
                        action[torch.as_tensor(idx, device=action.device), :5] = t
                    truth = (h_ >= 0.03) & (d_ < LATCH_TCP) & (clo < 0.95)
                    LS["n_steps"] += nenv
                    LS["n_latch_steps"] += int(LS["on"].sum())
                    LS["n_false"] += int((LS["on"] & ~truth).sum())
                    LS["n_true_hold"] += int(truth.sum())
                    LS["n_true_hold_latched"] += int((truth & LS["on"]).sum())
                except Exception as err:  # noqa: BLE001
                    _warn("latch", err)
                return orig_pa(action)

            am.process_action = patched
            print(f"[REC][LATCH] on: H>={LATCH_H} m, {LATCH_N} steps, TCP<{LATCH_TCP}, tol {LATCH_TOL}, rel {LATCH_REL}, release TCP>{UNLATCH_TCP}", flush=True)

        keys = ("joint_pos", "joint_vel", "joint_target", "ee_w", "ee_quat_w", "root_pos_w", "root_quat_w", "obj_pos_w", "obj_quat_w", "ep_step", "action")
        rec = {k: [] for k in keys}
        if LATCH:
            rec["latched"] = []

        def put(key, fns, pick=None):
            arr = read_first(fns, key)
            if arr is None:
                return
            arr = arr[ENV_I]
            if pick is not None:
                arr = arr[pick]
            rec[key].append(np.array(arr, copy=True))

        def snapshot():
            put("joint_pos", [lambda: data.joint_pos])
            put("joint_vel", [lambda: data.joint_vel])
            put("joint_target", [lambda: data.joint_pos_target])
            put("ee_w", [lambda: data.body_pos_w, lambda: data.body_link_pos_w], pick=ee_idx)
            put("root_pos_w", [lambda: data.root_pos_w, lambda: data.root_link_pos_w])
            put("root_quat_w", [lambda: data.root_quat_w, lambda: data.root_link_quat_w])
            put("ee_quat_w", [lambda: data.body_quat_w, lambda: data.body_link_quat_w], pick=ee_idx)
            put("obj_pos_w", [lambda: odata.root_pos_w, lambda: odata.root_link_pos_w])
            put("obj_quat_w", [lambda: odata.root_quat_w, lambda: odata.root_link_quat_w])
            put("ep_step", [lambda: base.episode_length_buf])
            put("action", [lambda: base.action_manager.action])
            if LATCH:
                rec["latched"].append(bool(LS["on"][ENV_I]))

        print(f"[REC] recording {REC_STEPS} steps of env 0 (step dt {step_dt:.5f} s) -> {REC_OUT}", flush=True)
        with torch.inference_mode():  # same as Isaac Lab's own playback loop
            for i in range(REC_STEPS):
                step()
                snapshot()
                if i % 200 == 0:
                    print(f"[REC] step {i}/{REC_STEPS}", flush=True)
        if LATCH and LS["n_steps"]:
            print(f"[REC][LATCH] all {nenv} envs: latched steps {LS['n_latch_steps']} | false latch (latched but not really held) {LS['n_false']} "
                  f"= {LS['n_false'] / max(1, LS['n_latch_steps']):.4f} of latched | really-held steps {LS['n_true_hold']}, of them latched "
                  f"{LS['n_true_hold_latched'] / max(1, LS['n_true_hold']):.3f} | releases {LS['n_release']}", flush=True)
            lt = np.array(rec["latched"], bool)
            a_ = np.stack(rec["action"])[:, :5]
            jp_ = np.stack(rec["joint_pos"])
            m = lt[1:] & lt[:-1]
            if m.any():
                print(f"[REC][LATCH] recorded env: latched steps {int(lt.sum())}/{len(lt)}; while latched mean |d action| {np.abs(np.diff(a_, axis=0))[m].mean():.5f}, "
                      f"max joint move per step {np.abs(np.diff(jp_, axis=0))[m].max():.5f} rad", flush=True)
        postprocess(rec, joint_names, body_names, step_dt, REC_OUT)

    # The play entry point does not discover external tasks (training does): register them here.
    import landerpi_reach  # noqa: F401  (gym.register of Isaac-Reach-LanderPi and Isaac-Lift-LanderPi on import; PYTHONPATH set by the qsub)
    try:
        import isaaclab.cli as _cli

        _cli.load_external_tasks()
    except Exception as err:  # noqa: BLE001
        print(f"[REC][WARN] isaaclab.cli.load_external_tasks() failed: {type(err).__name__}: {err}", flush=True)

    P.create_isaaclab_env = create_and_capture
    P.run_playback = record_playback
    print(f"[REC] steps={REC_STEPS} out={REC_OUT} ee_body={EE_BODY} cmd={CMD_NAME}", flush=True)
    P.run(sys.argv[1:])


if __name__ == "__main__":
    main()
