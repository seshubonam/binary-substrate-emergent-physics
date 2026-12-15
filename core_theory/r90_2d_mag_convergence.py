#!/usr/bin/env python3
"""
ROUND 90 — EXP 4: GAUGE TRUNCATION CONVERGENCE (E_max = 3 vs E_max = 4, 278,640 STATES!)
ON THE 2D TWO-PLAQUETTE MAGNETICALLY GAUGED CHIRAL 3-4-5-0 BINARY SMG MODEL!
"""
import os
import sys, time
import numpy as np
from scipy.sparse.linalg import eigsh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r89_exhaustive_chiral_sectors_and_2d_magnetic_gauged_smg import build_2d_magnetic_gauged_smg

t0 = time.time()
print("========================================================================================")
print("ROUND 90 EXP 4: E_max=3 (168,560) vs E_max=4 (278,640) CONVERGENCE OF 2D MAGNETIC SMG")
print("========================================================================================")
for Emax in [3, 4]:
    H, B1, B2, _, _, dim = build_2d_magnetic_gauged_smg(E_max=Emax, g=1.0, t_hop=1.0, V_smg=3.0)
    ev, vc = eigsh(H, k=3, which="SA", tol=1e-8); o = np.argsort(ev); ev = ev[o]; vc = vc[:, o]
    gs = vc[:, 0]
    print(f"  E_max={Emax} (dim={dim:6d}) | E0={ev[0]:+9.5f} | dE1={ev[1]-ev[0]:.5f} | "
          f"<cos B1>={float(gs@(B1@gs)):+.5f} | <cos B2>={float(gs@(B2@gs)):+.5f}")
print(f"Done in {time.time()-t0:.1f}s!")
