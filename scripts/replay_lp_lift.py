"""replay_lp_rollout.py - replay an SCC rollout (rollout_run2.npz) on the URDF-imported LanderPi in Isaac Sim.

Run it in Isaac Sim's  Window > Script Editor  (open the LanderPi stage first).
It does NOT need Isaac Lab: it only reads joint angles from the npz and sets them on the robot every frame
(kinematic replay: what the policy's joints did, no physics of its own). The base is pinned in place.

Edit the 4 settings below, press Run. Stop early with:  replay_stop()
STATUS: written without being run (Isaac Sim 6.1 API names are tried in order; see the prints).
"""
import time

import numpy as np

# ---------------- settings ----------------
NPZ_PATH = r"rollout.npz"   # path to a rollout recorded with scripts/record_lp_lift.py
SPEED = 1.0          # 1.0 = real time (30 Hz data), 0.5 = half speed
LOOP = True          # replay again at the end
ROOT_PATH = None     # None = auto-find the prim that has ArticulationRootAPI; or e.g. "/landerpi_mecanum"
SHOW_TARGET = False   # draw a red sphere at the commanded target (npz key 'cmd', base frame)
# ------------------------------------------

import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Gf, Sdf, UsdGeom, UsdPhysics

d = np.load(NPZ_PATH, allow_pickle=True)
jn = [str(x) for x in d["joint_names"]]
jp = d["joint_pos"].astype(np.float64)
dt = float(d["dt"])
cmd = d["cmd"][:, :3] if "cmd" in d.files else None
n = len(jp)
print(f"[REPLAY] {n} frames, dt={dt:.4f}s ({n * dt:.1f}s), npz joints={jn}")

stage = omni.usd.get_context().get_stage()
root = ROOT_PATH
if root is None:
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            root = str(p.GetPath())
            break
if root is None:
    raise RuntimeError("[REPLAY] no ArticulationRootAPI prim found; set ROOT_PATH")
print(f"[REPLAY] articulation root: {root}")

# --- articulation wrapper: try the API names of different Isaac Sim versions ---
art, multi = None, False
for mod, cls, is_multi in (
    ("isaacsim.core.prims", "SingleArticulation", False),
    ("omni.isaac.core.articulations", "Articulation", False),
    ("isaacsim.core.prims", "Articulation", True),
):
    try:
        m = __import__(mod, fromlist=[cls])
        art = getattr(m, cls)(root) if not is_multi else getattr(m, cls)(root)
        multi = is_multi
        print(f"[REPLAY] using {mod}.{cls}")
        break
    except Exception as e:  # noqa: BLE001
        print(f"[REPLAY] {mod}.{cls} not usable: {type(e).__name__}: {e}")
if art is None:
    raise RuntimeError("[REPLAY] no articulation API worked; send me the prints above")

if SHOW_TARGET:
    tp = "/World/replay_target"
    sph = UsdGeom.Sphere.Define(stage, Sdf.Path(tp))
    sph.CreateRadiusAttr(0.015)
    sph.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.1, 0.1)])
    tgt_xf = UsdGeom.Xformable(sph.GetPrim())
    tgt_op = None
    for _o in tgt_xf.GetOrderedXformOps():
        if _o.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            tgt_op = _o
            break
    if tgt_op is None:
        tgt_xf.ClearXformOpOrder()
        tgt_op = tgt_xf.AddTranslateOp()

def _get_ops(prim):
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    return xf.AddTranslateOp(), xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)


obj = d["obj_pos_w"].astype(np.float64) if "obj_pos_w" in d.files else None
objq = d["obj_quat_w"].astype(np.float64) if "obj_quat_w" in d.files else None   # Isaac Lab 3.0: (x, y, z, w)
rootw = d["root_pos_w"].astype(np.float64) if "root_pos_w" in d.files else None
tcpw = d["tcp_w"].astype(np.float64) if "tcp_w" in d.files else None
CUBE = float(d["obj_size"]) if "obj_size" in d.files else 0.03
if obj is not None:
    cp = "/World/replay_cube"
    cube = UsdGeom.Cube.Define(stage, Sdf.Path(cp))
    cube.CreateSizeAttr(CUBE)
    cube.CreateDisplayColorAttr([Gf.Vec3f(0.1, 0.4, 1.0)])
    cube_t, cube_o = _get_ops(cube.GetPrim())
if tcpw is not None:
    tp2 = "/World/replay_tcp"
    tsph = UsdGeom.Sphere.Define(stage, Sdf.Path(tp2))
    tsph.CreateRadiusAttr(0.006)
    tsph.CreateDisplayColorAttr([Gf.Vec3f(0.1, 1.0, 0.1)])
    tcp_t = _get_ops(tsph.GetPrim())[0]

state = {"t0": None, "ready": False, "idx": None, "root_pos": None, "root_quat": None, "warm": 0, "sub": None}


def _dof_names():
    v = art.dof_names
    return [str(x) for x in (v[0] if multi and len(v) and not isinstance(v[0], str) else v)]


def _setup():
    names = _dof_names()
    missing = [j for j in jn if j not in names]
    print(f"[REPLAY] robot dofs: {names}")
    if missing:
        print(f"[REPLAY][WARN] npz joints not on the robot (ignored): {missing}")
    state["map"] = [(names.index(j), k) for k, j in enumerate(jn) if j in names]
    state["ndof"] = len(names)
    pos, quat = art.get_world_pose()
    pos, quat = np.asarray(pos, float).reshape(-1, 3)[0], np.asarray(quat, float).reshape(-1, 4)[0]
    state["root_pos"], state["root_quat"] = pos, quat
    print(f"[REPLAY] base pinned at {pos.round(4).tolist()}")
    state["ready"] = True


def _rot(q, v):  # q = (w,x,y,z)
    w, x, y, z = q / np.linalg.norm(q)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R @ v


def _on_update(_e):
    try:
        if not state["ready"]:
            state["warm"] += 1
            if state["warm"] < 10:  # let physics start before touching the articulation
                return
            if hasattr(art, "initialize"):
                art.initialize()
            _setup()
            state["t0"] = time.time()
            return
        k = int((time.time() - state["t0"]) * SPEED / dt)
        if k >= n:
            if LOOP:
                state["t0"] = time.time()
                k = 0
            else:
                print("[REPLAY] done")
                replay_stop()
                return
        q = np.zeros(state["ndof"])
        for di, ki in state["map"]:
            q[di] = jp[k, ki]
        if multi:
            art.set_joint_positions(q[None, :])
            art.set_joint_velocities(np.zeros((1, state["ndof"])))
            art.set_world_poses(state["root_pos"][None, :], state["root_quat"][None, :])
        else:
            art.set_joint_positions(q)
            art.set_joint_velocities(np.zeros(state["ndof"]))
            art.set_world_pose(state["root_pos"], state["root_quat"])
        if obj is not None:
            shift = state["root_pos"] - rootw[k] if rootw is not None else np.zeros(3)
            cube_t.Set(Gf.Vec3d(*[float(c) for c in (obj[k] + shift)]))
            x, y, z, w = objq[k]
            cube_o.Set(Gf.Quatd(float(w), Gf.Vec3d(float(x), float(y), float(z))))
        if tcpw is not None:
            shift = state["root_pos"] - rootw[k] if rootw is not None else np.zeros(3)
            tcp_t.Set(Gf.Vec3d(*[float(c) for c in (tcpw[k] + shift)]))
        if SHOW_TARGET and cmd is not None:
            w = state["root_pos"] + _rot(state["root_quat"], cmd[k])
            tgt_op.Set(Gf.Vec3d(*[float(c) for c in w]))
    except Exception as e:  # noqa: BLE001
        print(f"[REPLAY][ERROR] {type(e).__name__}: {e}")
        replay_stop()


def replay_stop():
    if state["sub"] is not None:
        state["sub"].unsubscribe()
        state["sub"] = None
    print("[REPLAY] stopped")


omni.timeline.get_timeline_interface().play()
state["sub"] = omni.kit.app.get_app().get_post_update_event_stream().create_subscription_to_pop(
    _on_update, name="replay_lp_rollout")
print("[REPLAY] running. Stop with replay_stop()")
