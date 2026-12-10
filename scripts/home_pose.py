"""Start-pose curriculum helper: print LP_HOME for a stage that moves the reset pose PCT % of the way
from the training default (all joints 0 = arm straight up) toward the real robot's folded HOME pose.

Usage:  python3 home_pose.py 75      -> LP_HOME=0.0,0.375,-1.2,-1.125,0.0
"""
import sys

FINAL_HOME = [0.0, 0.5, -1.6, -1.5, 0.0]   # rad, joints 1..5

a = float(sys.argv[1]) / 100.0
print("LP_HOME=" + ",".join(("%.4f" % (a * v)).rstrip("0").rstrip(".") if v else "0.0" for v in FINAL_HOME))
