#!/usr/bin/env python3
"""eval_lp_lift_v7.py (TASK_187) = v6 + [START] episode-start joint positions, [CAM0] camera visibility at episode start, [WRIST] joint5 use and jaw alignment
error at the first close, [FORCE] jaw force estimate while held, readable shape names (cuboid, sphere, cyl-up, cyl-lying, egg-lying, egg-up, box, cone).
eval_lp_lift_v6.py = v5 + stability metrics for LP_J1RULE=1 ([J1] / [MOT] lines: joint1 drift while LOCKED, return to 0, <=2 movers, reversals, tremor, lateral alignment error). eval_lp_lift_v3.py (v2 + base-zone and jitter metrics: EVAL_MIN_BASE_DIST default 0.12 m; prints lift_far = lift_ok while the object is farther than that from the robot base centre, the share of lift_ok steps inside the base zone, and the mean |action change| per step) - evaluate a trained Isaac-Lift-LanderPi checkpoint on MANY envs (default 512) and report success / drops per cube mass and friction bin (L3a/L3b).
Same hook as record_lp_lift.py (reuses Isaac Lab's play entry point, replaces run_playback with a measuring loop). Runs INSIDE the Isaac Lab 3.0 container on the SCC.

Settings (environment variables): EVAL_STEPS (default 900 = 3 episodes of 300 steps), EVAL_OUT (default eval.npz), REC_REST_Z (0.015), REC_LIFT_H (0.04),
EVAL_UP_H (0.03, height counted as "up" for drop counting), EVAL_NBINS (4). LP_RAND_MASS / LP_RAND_MU must be the same as in training (read by cfg_lift.py).
Per env it measures: lift_ok fraction of steps (cube height >= LIFT_H and TCP within 4 cm), number of drops (cube above EVAL_UP_H then below it, not counting resets),
max height, mean jaw closure, plus the cube mass and static friction of that env (read from the sim; warns if it cannot).
Prints [EVAL] lines and a mass x friction table; saves per-env arrays to EVAL_OUT.
STATUS: the Isaac Lab part has NOT been run yet.
"""
import os
import sys

import numpy as np

EVAL_STEPS = int(os.environ.get("EVAL_STEPS", "900"))
EVAL_OUT = os.environ.get("EVAL_OUT", "eval.npz")
REST_Z = float(os.environ.get("REC_REST_Z", "0.015"))
LIFT_H = float(os.environ.get("REC_LIFT_H", "0.04"))
UP_H = float(os.environ.get("EVAL_UP_H", "0.03"))
NBINS = int(os.environ.get("EVAL_NBINS", "4"))
MIN_BASE = float(os.environ.get("EVAL_MIN_BASE_DIST", "0.12"))
EE_BODY = os.environ.get("REC_EE_BODY", "guide_rod_link")
TCP = (float(os.environ.get("LP_TCP_X", "-0.003")), float(os.environ.get("LP_TCP_Y", "0.0")), float(os.environ.get("LP_TCP_Z", "0.020")))
JAW_TRAVEL = 0.019


def to_np(x):
    try:
        import warp as wp

        if isinstance(x, wp.array):
            x = wp.to_torch(x)
    except Exception:
        pass
    if hasattr(x, "torch") and not hasattr(x, "detach"):
        x = x.torch
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def read_first(fns, what):
    last = None
    for fn in fns:
        try:
            return to_np(fn())
        except Exception as err:  # noqa: BLE001
            last = err
    print(f"[EVAL][WARN] could not read {what}: {type(err_or(last)).__name__}: {last}", flush=True)
    return None


def err_or(e):
    return e if e is not None else Exception()


def quat_apply_xyzw(q, v):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    xyz, w = q[..., :3], q[..., 3:4]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def bins_of(x, n):
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-9:
        return np.zeros(len(x), int), np.array([lo, hi])
    edges = np.linspace(lo, hi + 1e-9, n + 1)
    return np.clip(np.digitize(x, edges[1:-1]), 0, n - 1), edges


def report(res):
    n = len(res["lift_frac"])
    print(f"[EVAL] envs={n} steps={res['steps']}", flush=True)
    for key, label in (("lift_frac", "lift_ok fraction of steps"), ("drops", "drops per env"), ("max_h", "max cube height (m)"), ("closure", "mean jaw closure")):
        v = res[key]
        print(f"[EVAL] {label}: mean {v.mean():.3f} | median {np.median(v):.3f} | p10 {np.percentile(v, 10):.3f} | p90 {np.percentile(v, 90):.3f}", flush=True)
    print(f"[EVAL] envs that lifted the cube >= {LIFT_H} m at least once: {(res['max_h'] >= LIFT_H).mean():.3f}", flush=True)
    print(f"[EVAL] envs with lift_ok fraction >= 0.5: {(res['lift_frac'] >= 0.5).mean():.3f}", flush=True)
    print(f"[EVAL] envs with zero drops and lifted: {((res['drops'] == 0) & (res['max_h'] >= LIFT_H)).mean():.3f}", flush=True)
    if res.get("kind") is not None and res.get("width") is not None:
        names = {0: "cuboid", 1: "sphere", 2: "cyl-up", 3: "capsule", 4: "other", 5: "cyl-lying", 6: "box", 8: "cone", 9: "egg-lying", 10: "egg-up"}
        k, w = res["kind"], res["width"] * 1000.0
        print("[EVAL] by shape and width: kind width_mm n | lift_frac drops max_h closure", flush=True)
        for kk in sorted(set(k.tolist())):
            for ww in sorted(set(np.round(w[k == kk]).astype(int).tolist())):
                s = (k == kk) & (np.round(w).astype(int) == ww)
                print(f"[EVAL] {names[kk]:9s} {ww:3d} mm n={int(s.sum()):3d} | lift {res['lift_frac'][s].mean():.2f} drops {res['drops'][s].mean():.2f} max_h {res['max_h'][s].mean():.3f} closure {res['closure'][s].mean():.2f}", flush=True)
    m, mu = res.get("mass"), res.get("mu")
    if m is None:
        print("[EVAL][WARN] cube mass not readable: no table", flush=True)
        return
    print(f"[EVAL] cube mass kg: min {m.min():.4f} max {m.max():.4f} | friction: " + (f"min {mu.min():.3f} max {mu.max():.3f}" if mu is not None else "n/a"), flush=True)
    bm, em = bins_of(m, NBINS)
    if mu is None:
        for i in range(NBINS):
            s = bm == i
            if s.any():
                print(f"[EVAL] mass {em[i] * 1000:.0f}-{em[i + 1] * 1000:.0f} g: n={int(s.sum())} lift_frac {res['lift_frac'][s].mean():.3f} drops {res['drops'][s].mean():.2f}", flush=True)
        return
    bf, ef = bins_of(mu, NBINS)
    print("[EVAL] table rows = mass bin (g), columns = friction bin; cell = lift_frac / drops per env / n", flush=True)
    print("[EVAL] friction bins: " + " | ".join(f"{ef[j]:.2f}-{ef[j + 1]:.2f}" for j in range(NBINS)), flush=True)
    for i in range(NBINS):
        cells = []
        for j in range(NBINS):
            s = (bm == i) & (bf == j)
            cells.append(f"{res['lift_frac'][s].mean():.2f}/{res['drops'][s].mean():.1f}/{int(s.sum())}" if s.any() else "-")
        print(f"[EVAL] mass {em[i] * 1000:.0f}-{em[i + 1] * 1000:.0f} g: " + " | ".join(cells), flush=True)


def mot_report(res, cmd, ph, jq, lat, reset, lift_ok, lat_tcp=None, dist=None):
    """Stability metrics. cmd (T,N,5) commanded arm targets, ph (T,N) phase 0 ALIGN 1 LOCKED 2 RETURN 3 DONE, jq (T,N,5) measured arm joints, lat (T,N) lateral object error in the arm frame (m)."""
    T, N = ph.shape
    step = np.diff(cmd, axis=0)                              # (T-1, N, 5)
    rs = reset[1:]                                           # (T-1, N) episode boundary
    mv = (np.abs(step) > 1e-5) & ~rs[:, :, None]
    nmov = mv.sum(2)
    print(f"[MOT] motors moving per step: max {int(nmov.max())} | mean {nmov.mean():.3f} | share of steps with >2 movers {(nmov > 2).mean():.4f}", flush=True)
    sgn = np.sign(step) * mv
    last = np.zeros((N, 5))
    revs = np.zeros((N, 5))
    for t in range(T - 1):
        s_ = sgn[t]
        nz = s_ != 0
        revs += nz & (last != 0) & (s_ != last)
        last = np.where(nz, s_, last)
        last = np.where(rs[t][:, None], 0, last)
    per_env = revs.sum(1)
    print(f"[MOT] direction reversals of the commanded targets per env (900 steps, all 5 joints): mean {per_env.mean():.2f} | p90 {np.percentile(per_env, 90):.1f} | max {per_env.max():.0f} | per joint mean " + " ".join(f"j{k + 1}:{revs[:, k].mean():.2f}" for k in range(5)), flush=True)
    cmd_step = np.abs(step) * ~rs[:, :, None]
    print("[MOT] mean |commanded step| per step (rad) per joint: " + " ".join(f"j{k + 1}:{cmd_step[:, :, k].mean():.4f}" for k in range(5)), flush=True)
    d2 = np.abs(np.diff(jq, n=2, axis=0))                    # measured second difference = tremor
    d2 = np.where(rs[1:, :, None] | rs[:-1, :, None], np.nan, d2)
    print("[MOT] tremor (mean |2nd difference| of MEASURED joints, rad) per joint: " + " ".join(f"j{k + 1}:{np.nanmean(d2[:, :, k]):.5f}" for k in range(5)), flush=True)
    # ---- joint1: drift while LOCKED, lateral error at lock, return
    seg_max = np.zeros(N)
    lo = np.full(N, np.inf)
    hi = np.full(N, -np.inf)
    lat_lock = []
    cmd_lock_move = np.zeros(N)
    c_lo = np.full(N, np.inf)
    c_hi = np.full(N, -np.inf)
    for t in range(1, T):
        brk = reset[t] | (ph[t] != 1)
        fin = brk & (hi > lo)
        seg_max = np.where(fin, np.maximum(seg_max, hi - lo), seg_max)
        cmd_lock_move = np.where(fin, np.maximum(cmd_lock_move, c_hi - c_lo), cmd_lock_move)
        lo = np.where(brk, np.inf, lo)
        hi = np.where(brk, -np.inf, hi)
        c_lo = np.where(brk, np.inf, c_lo)
        c_hi = np.where(brk, -np.inf, c_hi)
        first = (ph[t] == 1) & (ph[t - 1] == 0) & ~reset[t]
        if first.any():
            lat_lock.extend(lat[t][first].tolist())
        inl = ~brk
        lo = np.where(inl, np.minimum(lo, jq[t, :, 0]), lo)
        hi = np.where(inl, np.maximum(hi, jq[t, :, 0]), hi)
        c_lo = np.where(inl, np.minimum(c_lo, cmd[t, :, 0]), c_lo)
        c_hi = np.where(inl, np.maximum(c_hi, cmd[t, :, 0]), c_hi)
    seg_max = np.where(np.isfinite(lo) & (hi > lo), np.maximum(seg_max, hi - lo), seg_max)
    ever_locked = (ph == 1).any(0)
    print(f"[J1] envs that reached LOCKED: {ever_locked.mean():.3f} | measured joint1 range while LOCKED (rad): mean {seg_max[ever_locked].mean():.4f} | p90 {np.percentile(seg_max[ever_locked], 90):.4f} | max {seg_max[ever_locked].max():.4f} | COMMANDED joint1 motion while LOCKED: max {cmd_lock_move.max():.6f}", flush=True)
    if lat_lock:
        la = np.abs(np.array(lat_lock)) * 1000.0
        print(f"[J1] lateral object error in the arm frame right after the turn (mm): mean {la.mean():.1f} | p90 {np.percentile(la, 90):.1f} | max {la.max():.1f} | n={len(la)}  (jaw gap 49 mm, cube 30 mm: < 9 mm is fine)", flush=True)
    if lat_tcp is not None and dist is not None:
        near = (dist < 0.03) & (ph >= 1)
        vals = []
        for n in range(N):
            ts = np.where(near[:, n])[0]
            if len(ts):
                vals.append(abs(lat_tcp[ts[0], n]) * 1000.0)
        if vals:
            v_ = np.array(vals)
            print(f"[J1] lateral offset TCP -> object (arm frame) when the TCP first gets within 3 cm of the cube, joint1 locked (mm): mean {v_.mean():.1f} | p90 {np.percentile(v_, 90):.1f} | max {v_.max():.1f} | n={len(v_)} of {N} envs (jaw gap 49 mm, cube 30 mm: < 9 mm still grasps)", flush=True)
        else:
            print("[J1] lateral offset TCP -> object: no env got within 3 cm of the cube", flush=True)
    held = (ph >= 2).any(0)
    done = (ph == 3).any(0)
    age = np.zeros(N, int)
    q1f = np.full(N, np.nan)
    for t in range(T):
        age = np.where((ph[t] == 3) & ~reset[t], age + 1, 0)
        hit = age == 30                                     # 1 s after the return command arrived
        q1f = np.where(hit & np.isnan(q1f), np.abs(jq[t, :, 0]), q1f)
    done = done & ~np.isnan(q1f) | done                     # keep the count of envs that reached DONE
    print(f"[J1] envs that started RETURN (object held): {held.mean():.3f} | reached 12 o'clock (phase DONE): {done.mean():.3f} | |joint1| 1 s after DONE started (rad): " + (f"mean {np.nanmean(q1f):.4f} | max {np.nanmax(q1f):.4f} | n={int((~np.isnan(q1f)).sum())}" if (~np.isnan(q1f)).any() else "n/a"), flush=True)
    ok_ret = (ph == 3) & lift_ok
    print(f"[J1] envs with phase DONE AND object still lifted (lift_ok) afterwards: {(ok_ret.any(0)).mean():.3f}", flush=True)
    res["j1_lock_range"] = seg_max
    res["rev_per_env"] = per_env


def main():
    import torch

    import isaaclab_rl.entrypoints.backends.play_rsl_rl as P

    captured = {}
    orig_create = P.create_isaaclab_env

    def create_and_capture(*args, **kwargs):
        env = orig_create(*args, **kwargs)
        captured["env"] = env
        return env

    def eval_playback(step, dt=None, args_cli=None, env_cfg=None, **kwargs):
        base = captured["env"].unwrapped
        robot = base.scene["robot"]
        obj = base.scene["object"]
        data, odata = robot.data, obj.data
        body_names = list(getattr(robot, "body_names", None) or getattr(data, "body_names"))
        joint_names = list(getattr(robot, "joint_names", None) or getattr(data, "joint_names"))
        ee_idx = body_names.index(EE_BODY)
        il, ir = joint_names.index("left_jaw_joint"), joint_names.index("right_jaw_joint")
        nenv = int(base.num_envs)

        mass = read_first([lambda: odata.body_mass, lambda: odata.body_mass.torch, lambda: odata.default_mass], "cube mass")
        mass = None if mass is None else np.asarray(mass).reshape(nenv, -1)[:, 0]
        mat = read_first([lambda: obj.root_view.get_material_properties()], "cube material")
        mu = None if mat is None else np.asarray(mat).reshape(nenv, -1, 3)[:, 0, 0]
        rest_t = getattr(base, "lp_rest_z", None)
        rest = np.full(nenv, REST_Z) if rest_t is None else to_np(rest_t).astype(float)
        width_t, kind_t = getattr(base, "lp_width", None), getattr(base, "lp_kind", None)
        width = None if width_t is None else to_np(width_t).astype(float)
        kind = None if kind_t is None else to_np(kind_t).astype(int)
        egg_t = getattr(base, "lp_egg", None)
        egg = np.zeros(nenv, bool) if egg_t is None else to_np(egg_t).astype(bool)
        if kind is not None:   # v7: display codes for eggs (9 egg-lying, 10 egg-up); res["kind_raw"] keeps the env kinds
            kind_raw = kind.copy()
            kind = np.where(egg & (kind_raw == 5), 9, np.where(egg & (kind_raw == 3), 10, kind_raw))
        from landerpi_reach import lift_mdp as LM
        try:
            from landerpi_reach import j1rule as J1M
            j5r = float(J1M.J5_RANGE) if float(J1M.J5_RANGE) > 0 else 2.09
        except Exception:  # noqa: BLE001
            j5r = 2.09
        il_b, ir_b = body_names.index("left_jaw_link"), body_names.index("right_jaw_link")
        start_q, cam0 = [], []

        def at_start(mask):
            jp_ = to_np(data.joint_pos)
            start_q.append(jp_[mask][:, [joint_names.index(f"joint{k}") for k in range(1, 6)]].astype(float))
            try:
                v_ = to_np(LM._cam_visible(base)).astype(bool)
                cam0.append(v_[mask])
            except Exception as err:  # noqa: BLE001
                if not cam0:
                    print(f"[CAM0][WARN] _cam_visible failed: {type(err).__name__}: {err}", flush=True)
        print(f"[EVAL] num_envs={nenv}, evaluating {EVAL_STEPS} steps, per-env rest height: {rest_t is not None}", flush=True)

        al_hist, f_hist = [], []
        h_hist, d_hist, c_hist, e_hist = [], [], [], []
        b_hist, a_hist = [], []
        cmd_hist, ph_hist, jq_hist, lat_hist, lt_hist = [], [], [], [], []
        try:
            term = base.action_manager.get_term("arm_action")
            if not hasattr(term, "phase"):
                term = None
        except Exception:  # noqa: BLE001
            term = None
        jn_arm = [joint_names.index(f"joint{k}") for k in range(1, 6)]
        print(f"[EVAL] J1RULE term present: {term is not None}", flush=True)
        with torch.inference_mode():
            at_start(np.ones(nenv, bool))
            for i in range(EVAL_STEPS):
                step()
                opos = to_np(odata.root_pos_w)
                eepos = to_np(data.body_pos_w)[:, ee_idx]
                eequat = to_np(data.body_quat_w)[:, ee_idx]
                tcp = eepos + quat_apply_xyzw(eequat, np.broadcast_to(np.array(TCP, float), eepos.shape))
                jp = to_np(data.joint_pos)
                h_hist.append(opos[:, 2] - rest)
                d_hist.append(np.linalg.norm(opos - tcp, axis=1))
                c_hist.append((np.abs(jp[:, il]) + np.abs(jp[:, ir])) / (2 * JAW_TRAVEL))
                e_hist.append(to_np(base.episode_length_buf).astype(int).copy())
                b_hist.append(np.linalg.norm(opos[:, :2] - to_np(data.root_pos_w)[:, :2], axis=1))
                try:
                    a_hist.append(to_np(base.action_manager.action).astype(float).copy())
                except Exception as err:  # noqa: BLE001
                    if i == 0:
                        print(f"[EVAL][WARN] could not read actions: {type(err).__name__}: {err}", flush=True)
                if term is not None:
                    cmd_hist.append(to_np(term.processed_actions).astype(float).copy())
                    ph_hist.append(to_np(term.phase).astype(int).copy())
                    lat_hist.append(to_np(term.lat_err).astype(float).copy())
                    lt_hist.append(to_np(term.lat_tcp).astype(float).copy())
                jq_hist.append(jp[:, jn_arm].astype(float).copy())
                e_now = e_hist[-1]
                if (e_now == 0).any():
                    at_start(e_now == 0)
                bp = to_np(data.body_pos_w)
                jl = (bp[:, il_b] - bp[:, ir_b])[:, :2]
                ax = quat_apply_xyzw(to_np(odata.root_quat_w), np.broadcast_to(np.array([1.0, 0.0, 0.0]), opos.shape))[:, :2]
                t_ = np.degrees(np.abs(np.arctan2(jl[:, 0] * ax[:, 1] - jl[:, 1] * ax[:, 0], (jl * ax).sum(1))))   # 0..180 angle jaw line <-> object X axis
                err = np.full(nenv, np.nan)
                if kind is not None:
                    cub = kind == 0
                    m90 = np.mod(t_, 90.0)
                    err[cub] = np.minimum(m90, 90.0 - m90)[cub]                 # cube: 0 = jaws across a face, 45 = across the corners
                    lyi = np.isin(kind, [5, 6, 9])
                    err[lyi] = np.abs(90.0 - t_)[lyi]                           # lying cylinder / box / lying egg: 0 = across the axis
                al_hist.append(err)
                try:
                    f_hist.append(to_np(LM.jaw_force_est(base)).astype(float))
                except Exception as err_:  # noqa: BLE001
                    if i == 0:
                        print(f"[FORCE][WARN] jaw_force_est failed: {type(err_).__name__}: {err_}", flush=True)
                if i % 200 == 0:
                    print(f"[EVAL] step {i}/{EVAL_STEPS}", flush=True)
        h, d, c, e = (np.stack(a) for a in (h_hist, d_hist, c_hist, e_hist))  # (T, N)
        lift_ok = (h >= LIFT_H) & (d < 0.04)
        up = h > UP_H
        reset = np.zeros_like(up)
        reset[1:] = np.diff(e, axis=0) <= 0
        drop = (up[:-1] & ~up[1:]) & ~reset[1:]
        res = {"steps": EVAL_STEPS, "lift_frac": lift_ok.mean(0), "drops": drop.sum(0).astype(float), "max_h": h.max(0), "closure": c.mean(0)}
        if mass is not None:
            res["mass"] = mass
        if mu is not None:
            res["mu"] = mu
        if width is not None:
            res["width"] = width
        if kind is not None:
            res["kind"] = kind
        bd = np.stack(b_hist)                                  # (T, N) horizontal object-base distance
        far = lift_ok & (bd > MIN_BASE)
        res["far_frac"] = far.mean(0)
        res["inzone_share"] = np.array([(lift_ok & (bd <= MIN_BASE)).sum() / max(1, lift_ok.sum())])
        if len(a_hist) == EVAL_STEPS:
            ah = np.stack(a_hist)                              # (T, N, A)
            da = np.abs(np.diff(ah, axis=0)).mean(axis=2)      # (T-1, N)
            da = np.where(reset[1:], np.nan, da)
            res["jitter"] = np.nanmean(da, axis=0)
        report(res)
        if term is not None and cmd_hist:
            mot_report(res, np.stack(cmd_hist), np.stack(ph_hist), np.stack(jq_hist), np.stack(lat_hist), reset, lift_ok, np.stack(lt_hist), d)
        print(f"[EVAL] min base distance for lift_far: {MIN_BASE} m", flush=True)
        print(f"[EVAL] lift_far fraction of steps: mean {res['far_frac'].mean():.3f} | envs with lift_far fraction >= 0.5: {(res['far_frac'] >= 0.5).mean():.3f}", flush=True)
        print(f"[EVAL] share of lift_ok steps with the object inside the base zone: {float(res['inzone_share'][0]):.3f}", flush=True)
        if "jitter" in res:
            print(f"[EVAL] jitter: mean |action change| per step {np.nanmean(res['jitter']):.3f} | p90 {np.nanpercentile(res['jitter'], 90):.3f}", flush=True)
        # ---- v7 extra lines
        sq = np.concatenate(start_q, 0) if start_q else np.zeros((0, 5))
        if len(sq):
            print(f"[START] episode-start arm joint positions (rad, n={len(sq)}) mean " + " ".join(f"j{k + 1}:{sq[:, k].mean():+.3f}" for k in range(5)) +
                  " | min " + " ".join(f"j{k + 1}:{sq[:, k].min():+.3f}" for k in range(5)) + " | max " + " ".join(f"j{k + 1}:{sq[:, k].max():+.3f}" for k in range(5)), flush=True)
        if cam0:
            print(f"[CAM0] visible at step 0: {cam0[0].mean():.3f} (n={len(cam0[0])}) | all episode starts: {np.concatenate(cam0).mean():.3f} (n={len(np.concatenate(cam0))}) (camera model lift_mdp._cam_visible, CAM_MIN {LM.CAM_MIN} m)", flush=True)
        jq_all = np.stack(jq_hist)
        q5 = np.abs(jq_all[:, :, 4])
        al = np.stack(al_hist)
        first_err = []
        first_kind = []
        closed = (c > 0.25) & (d < 0.04)
        for n in range(nenv):
            prev = False
            for t in range(len(al)):
                if reset[t, n]:
                    prev = False
                if closed[t, n] and not prev:
                    if np.isfinite(al[t, n]):
                        first_err.append(al[t, n]); first_kind.append(kind[n] if kind is not None else -1)
                    prev = True
                elif not closed[t, n]:
                    pass
        fe = np.array(first_err)
        wl = f"[WRIST] joint5 |q| mean {q5.mean():.3f} rad | share of steps |q5| > 0.7*J5_RANGE ({0.7 * j5r:.2f}) {(q5 > 0.7 * j5r).mean():.3f} | "
        if len(fe):
            fk = np.array(first_kind)
            wl += f"alignment error at first close (deg): mean {fe.mean():.1f} p90 {np.percentile(fe, 90):.1f} n={len(fe)}"
            for nm, sel in (("cube", fk == 0), ("lying", np.isin(fk, [5, 6, 9]))):
                if sel.any():
                    wl += f" | {nm} mean {fe[sel].mean():.1f} p90 {np.percentile(fe[sel], 90):.1f} n={int(sel.sum())}"
        else:
            wl += "alignment error at first close: no close event on a cube / lying object"
        print(wl, flush=True)
        if len(f_hist) == EVAL_STEPS:
            fh = np.stack(f_hist)
            held = (d < 0.04) & (c > 0.25) & (h > 0.01)
            if held.any():
                fv = fh[held]
                line = f"[FORCE] jaw force estimate while held (d<4cm, closure>0.25, h>1cm; n={held.sum()} env-steps): mean {fv.mean():.3f} p90 {np.percentile(fv, 90):.3f} max {fv.max():.3f} N | share > 1.0 N {(fv > 1.0).mean():.3f}"
                if egg.any() and (held & egg[None, :]).any():
                    fe_ = fh[held & egg[None, :]]
                    line += f" | eggs: mean {fe_.mean():.3f} p90 {np.percentile(fe_, 90):.3f} max {fe_.max():.3f} share > 1.0 N {(fe_ > 1.0).mean():.3f} (n={len(fe_)})"
                print(line, flush=True)
            else:
                print("[FORCE] no held steps", flush=True)
            res["force_mean_held"] = np.array([fh[held].mean() if held.any() else np.nan])
        res["egg"] = egg
        if res.get("kind") is not None and res.get("width") is not None:
            kk_, ww_ = res["kind"], np.round(res["width"] * 1000.0).astype(int)
            names_ = {0: "cuboid", 1: "sphere", 2: "cyl-up", 3: "capsule", 4: "other", 5: "cyl-lying", 6: "box", 8: "cone", 9: "egg-lying", 10: "egg-up"}
            for k_ in sorted(set(kk_.tolist())):
                for w_ in sorted(set(ww_[kk_ == k_].tolist())):
                    s_ = (kk_ == k_) & (ww_ == w_)
                    print(f"[EVAL] far {names_[k_]:9s} {w_:3d} mm n={int(s_.sum()):3d} | lift_far {res['far_frac'][s_].mean():.2f}" + (f" jitter {np.nanmean(res['jitter'][s_]):.3f}" if "jitter" in res else ""), flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(EVAL_OUT)), exist_ok=True)
        np.savez(EVAL_OUT, **{k: np.asarray(v) for k, v in res.items()})
        print(f"[EVAL] saved {EVAL_OUT}", flush=True)

    import landerpi_reach  # noqa: F401
    try:
        import isaaclab.cli as _cli

        _cli.load_external_tasks()
    except Exception as err:  # noqa: BLE001
        print(f"[EVAL][WARN] isaaclab.cli.load_external_tasks() failed: {type(err).__name__}: {err}", flush=True)

    P.create_isaaclab_env = create_and_capture
    P.run_playback = eval_playback
    print(f"[EVAL] steps={EVAL_STEPS} out={EVAL_OUT}", flush=True)
    P.run(sys.argv[1:])


if __name__ == "__main__":
    main()
