# lp_env.sh - environment for the final LanderPi lift task (the settings of the home-start curriculum models ud75 / wa80).
# Source it before train/eval:  source scripts/lp_env.sh
# Every switch is read by task/landerpi_reach/{cfg.py,cfg_lift.py,lift_mdp.py,j1rule.py}; unset switches = code defaults.
# Derived from the real job files; values unchanged. (The original job set LP_ARM_VEL twice, 1.4 then 0.7; the last value, 0.7, is the one used.)

# robot / actuators
export LP_ARM_EFFORT=0.6 LP_ARM_VEL=0.7 LP_JAW_FORCE=2.0 LP_TABLE_H=0.0
# optimizer (PPO lr is fixed; LP_RESET_LR=1 forces this lr after loading a checkpoint, see cfg.py)
export LP_LR=5.0e-5 LP_SCHED=fixed LP_RESET_LR=1
# rewards (weights)
export LP_AR_W=-3.0 LP_JV_W=-0.3 LP_SLIP_W=-6.0 LP_DROP_W=-15.0 LP_ZONE_W=-2.0 LP_STILL_W=-20.0 LP_JL_W=-0.05 \
       LP_CENTER_W=2.0 LP_HELDAR_W=-4.0 LP_REGRASP_W=-1.0 LP_ALIGN_W=1.0 LP_BLK_W=-2.0 LP_REV_W=-0.5
export LP_MIN_BASE_DIST=0.12 LP_MAX_H=0.12 LP_LIFT_H=0.07 LP_HELDUP=0.03 LP_EP_S=20
# objects: domain randomisation (mass kg, friction), object set and spawn area (m)
export LP_RAND_MASS=0.01,0.08 LP_RAND_MU=0.2,0.8 LP_SHAPES=1 LP_DESC=1 LP_SMALL_DUP=0 LP_LYING=1 LP_BOXES=2 LP_CONES=0 \
       LP_CONEOBS=1 LP_MINW=0.020 LP_WEAKDUP=2 LP_ONLYCUBE=1
export LP_OBJX=0.165 LP_OBJY=0.035 LP_RNGX=0.02 LP_RNGY=0.075 LP_SPAWNZ=-0.008 LP_DRIFT=0.06 LP_FP=1 LP_FP_PAD=0.05
# camera-like observation noise, field of view and latency
export LP_CAM=1 LP_CAM_SCALE=0.5 LP_CAM_FOV=1 LP_CAM_MIN=0.15 LP_CAM_DELAY_MAX=3
# motion rule for the real servos (j1rule.py): joint1 state machine, max 2 moving joints, no dithering
export LP_J1RULE=1 LP_REV_THR=0.08 LP_IDLE_RST=45 LP_EMA=0.2 LP_PERSIST=6 LP_START_THR=0.04 LP_FREEZE_HELD=1
# start-pose curriculum: arm reset pose = PCT % of the way to the real HOME pose (python3 scripts/home_pose.py PCT)
export LP_HOME_NOISE=0 LP_HOME=${LP_HOME:-0.0,0.375,-1.2,-1.125,0.0}   # default = 75 %
