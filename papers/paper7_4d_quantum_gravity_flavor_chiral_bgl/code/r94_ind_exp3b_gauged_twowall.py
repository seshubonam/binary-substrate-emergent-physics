#!/usr/bin/env python3
"""
ROUND 94-IND EXP 3B: SHARED DYNAMICALLY GAUGED CHIRAL 3-4-5-0 TWO-WALL SLAB (44,720 STATES!)
Physical Left-Handed Wall {0, 1} (V=0) + Mirror Right-Handed Wall {2, 3} (V=V_mir)
coupled by BOTH live cross-wall bulk tunneling t_perp = 0.35 AND a SHARED LIVE DYNAMICAL U(1) GAUGE FIELD!
"""
import os
import sys, json, time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "core_theory")))
from r87_gauged_smg_L234_ward import apply_monomial, q_ch

t0 = time.time()
print("========================================================================================")
print("ROUND 94-IND EXP 3B: SHARED-GAUGE CHIRAL 3-4-5-0 TWO-WALL SLAB (44,720 STATES!)")
print("========================================================================================")

def build_gauged_twowall_3450(E_max=6, g=0.80, t_wall=0.50, t_perp=0.35, V_mir=0.0):
    n_modes = 16; dim_f = 1 << n_modes
    states = np.arange(dim_f, dtype=np.int32)
    Q_site = np.zeros((dim_f, 4), dtype=np.int16)
    for x in range(4):
        for a in range(4): Q_site[:, x] += q_ch[a] * ((states >> (4*x + a)) & 1).astype(np.int16)
    ferm_sec = states[np.sum(Q_site, axis=1) == 0]
    nF = len(ferm_sec); f2i = {int(s): i for i, s in enumerate(ferm_sec)}
    Q_sec = Q_site[ferm_sec]
    cQ = np.zeros((nF, 4), dtype=np.int16)
    cQ[:, 1] = Q_sec[:, 1]; cQ[:, 2] = Q_sec[:, 1] + Q_sec[:, 2]; cQ[:, 3] = Q_sec[:, 1] + Q_sec[:, 2] + Q_sec[:, 3]
    nE = 2 * E_max + 1; dim = nF * nE
    E0_arr = np.arange(-E_max, E_max + 1)

    rows_l, cols_l, vals_l = [], [], []
    diag_E = np.zeros((nF, nE))
    for x in range(4):
        Ex = E0_arr[None, :] + cQ[:, x:x+1]
        diag_E += 0.5 * g * g * (Ex * Ex)
    idx_all = np.arange(dim, dtype=np.int32)
    rows_l.append(idx_all); cols_l.append(idx_all); vals_l.append(diag_E.ravel())

    # Physical link (0->1): t_wall; Bulk links (1->2), (3->0): t_perp; Mirror link (2->3): t_wall
    link_specs = [(0, 1, t_wall, 1), (1, 2, t_perp, 0), (2, 3, t_wall, 0), (3, 0, -t_perp, 0)]
    for (u, v, tuv, dE0_s) in link_specs:
        for a in range(4):
            q = q_ch[a]
            ops = [(4*u+a, True), (4*v+a, False)]
            dE0 = dE0_s * q
            valid_e = [(ie, ie + dE0) for ie in range(nE) if 0 <= ie + dE0 < nE]
            if not valid_e: continue
            es = np.array([p[0] for p in valid_e], dtype=np.int32)
            ed = np.array([p[1] for p in valid_e], dtype=np.int32)
            for fi, s in enumerate(ferm_sec):
                sgn, s2 = apply_monomial(int(s), ops)
                if sgn != 0.0 and s2 in f2i:
                    fi2 = f2i[s2]; amp = -tuv * sgn
                    r1 = fi2*nE + ed; c1 = fi*nE + es
                    rows_l.append(r1); cols_l.append(c1); vals_l.append(np.full(len(es), amp))
                    rows_l.append(c1); cols_l.append(r1); vals_l.append(np.full(len(es), amp))

    # Pure Chiral 3-4-5-0 Binary SMG O_1 + O_2 ON MIRROR WALL LINK (2->3) ONLY!
    if abs(V_mir) > 0:
        u, v = 2, 3
        ops_o1 = [(4*u+0, True), (4*u+1, False), (4*v+1, False), (4*u+2, False)]
        ops_o2 = [(4*u+0, True), (4*v+0, True), (4*u+1, True), (4*u+2, True), (4*v+2, True), (4*u+3, True)]
        es = np.arange(nE, dtype=np.int32)
        for ops in [ops_o1, ops_o2]:
            for fi, s in enumerate(ferm_sec):
                sgn, s2 = apply_monomial(int(s), ops)
                if sgn != 0.0 and s2 in f2i:
                    fi2 = f2i[s2]; amp = V_mir * sgn
                    r1 = fi2*nE + es; c1 = fi*nE + es
                    rows_l.append(r1); cols_l.append(c1); vals_l.append(np.full(nE, amp))
                    rows_l.append(c1); cols_l.append(r1); vals_l.append(np.full(nE, amp))

    H = coo_matrix((np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))), shape=(dim, dim)).tocsr()
    return H, ferm_sec, f2i, nE, dim

def eval_link(gs, ferm_sec, f2i, nE, u, v, dE0_s=0):
    tot = 0.0
    for a in range(4):
        q = q_ch[a] * dE0_s
        ops = [(4*u+a, True), (4*v+a, False)]
        valid_e = [(ie, ie + q) for ie in range(nE) if 0 <= ie + q < nE]
        es = np.array([p[0] for p in valid_e], dtype=np.int32)
        ed = np.array([p[1] for p in valid_e], dtype=np.int32)
        acc = 0.0
        for fi, s in enumerate(ferm_sec):
            sgn, s2 = apply_monomial(int(s), ops)
            if sgn != 0.0 and s2 in f2i:
                fi2 = f2i[s2]
                acc += sgn * float(np.dot(gs[fi2*nE + ed], gs[fi*nE + es]))
        tot += abs(acc)
    return tot / 4.0

print(f"  {'V_mir':>5s} | {'E0':>8s} {'dE1':>7s} | {'Cross |<c1^d U c2>|':>19s} | {'Phys |<c0^d U c1>|':>18s} | {'Mir |<c2^d U c3>|':>17s} | {'Cross/Phys':>10s}")
rows = []
for Vm in [0.0, 1.0, 2.5, 5.0]:
    H, ferm_sec, f2i, nE, dim = build_gauged_twowall_3450(E_max=6, g=0.80, t_wall=0.50, t_perp=0.35, V_mir=Vm)
    ev, vc = eigsh(H, k=3, which="SA", tol=1e-8); o = np.argsort(ev); ev = ev[o]; vc = vc[:, o]
    E0 = float(ev[0]); d1 = float(ev[1] - E0); gs = vc[:, 0]
    hc = eval_link(gs, ferm_sec, f2i, nE, 1, 2, 0)
    hp = eval_link(gs, ferm_sec, f2i, nE, 0, 1, 1)
    hm = eval_link(gs, ferm_sec, f2i, nE, 2, 3, 0)
    print(f"  {Vm:5.1f} | {E0:+8.4f} {d1:7.4f} | {hc:19.5f} | {hp:18.5f} | {hm:17.5f} | {hc/max(hp,1e-9):10.4f}")
    rows.append({"V_mir": Vm, "E0": E0, "dE1": d1, "hyb_cross": hc, "hyb_phys": hp, "hyb_mir": hm, "ratio": hc/max(hp,1e-9)})

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "r94_ind_exp3b_gauged_twowall.json"), "w") as f:
    json.dump(rows, f, indent=2)
print(f"\nRound 94-Ind Exp 3B completed in {time.time()-t0:.1f}s!")
