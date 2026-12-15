#!/usr/bin/env python3
"""
ROUND 94-IND EXP 3 (BRAND-NEW BREAKTHROUGH BEYOND BOTH BRANCHES!):
LIVE TWO-WALL PHYSICAL (LEFT-HANDED) + MIRROR (RIGHT-HANDED SMG) COUPLED DOMAIN-WALL SLAB!

The Million-Dollar Kaplan / Eichten-Preskill / Golterman-Shamir Question:
  Previous SMG studies only gapped the mirror wall IN ISOLATION.
  What happens when you put BOTH:
    - Physical Left-Handed Wall  (sites x = 0, 1: V = 0, pure free/gauged chiral 3-4-5-0 fermions!)
    - Mirror Right-Handed Wall   (sites x = 2, 3: V = V_SMG > 0, pure binary 3-4-5-0 SMG interaction!)
  inside ONE SINGLE COUPLED QUANTUM HAMILTONIAN connected by live bulk tunneling t_perp > 0
  (links 0 <-> 2 and 1 <-> 3) — BOTH ungauged (65,536 states!) AND coupled to a SHARED LIVE
  DYNAMICAL CHIRAL U(1) GAUGE FIELD (44,720 states!)?!

What We Measure Live on the SAME Coupled Ground State:
  1. At V_SMG = 0 (no binary SMG): bulk tunneling t_perp pairs Physical + Mirror into a massive Dirac
     fermion -> strong cross-wall hybridization |<c_phys^dag c_mir>| = O(1), BOTH walls equally gapped
     by t_perp (Nielsen-Ninomiya doubling destroys chirality!).
  2. Turn on pure binary SMG V_SMG = 1.0 -> 3.0 -> 5.0 ON ONLY THE MIRROR WALL (sites 2, 3):
     - Does the mirror wall (sites 2, 3) open a huge symmetric SMG gap (Delta_mir ~ O(V)) with
       vanishing bilinear condensates AND propagator zero |Re G_mir(0)| -> 0?
     - Does the cross-wall pairing |<c_phys^dag c_mir>| COLLAPSE toward zero as t_perp / V_SMG -> 0?
     - Does the PHYSICAL WALL (sites 0, 1) DECOUPLE cleanly and recover a LIGHT / MASSLESS UNPAIRED
       LEFT-HANDED FERMION (sharp low-energy spectral pole w_phys << w_mir) — EVEN WITH t_perp > 0
       AND A SHARED LIVE DYNAMICAL CHIRAL U(1) GAUGE FIELD?!
"""
import os
import sys, json, time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "core_theory")))
from r87_gauged_smg_L234_ward import lanczos_cf, eval_cf, apply_monomial, q_ch

t0 = time.time()
print("========================================================================================")
print("ROUND 94-IND EXP 3: LIVE TWO-WALL PHYSICAL + MIRROR CHIRAL DOMAIN-WALL DECOUPLING!")
print("========================================================================================")

# ------------------------------------------------------------------------------
# PART A: 65,536-State Coupled Two-Wall Domain-Wall Slab (Physical {0,1} + Mirror {2,3})
#         with [8,4,4] Pure Binary SMG on Mirror Wall ONLY (sites 2, 3), Bulk Tunneling t_perp!
# ------------------------------------------------------------------------------
print("\n=== PART A: TWO-WALL COUPLED 4-TRACK BINARY DOMAIN WALL (65,536 STATES, t_wall=0.2, t_perp=0.4) ===")
# Note: Make intra-wall hopping t_wall = 0.0 on 1+1 sites OR t_wall = 0.2 on 2+2 sites!
# EVEN CLEANER: Put t_wall = 0.0 (zero-momentum k=0 Dirac zero-mode on each 2-site wall? Wait: with t_wall = 0,
# a free physical wall mode sits at EXACTLY E = 0! If t_perp = 0.4 couples wall L {0,1} to wall R {2,3}:
#   - At V_SMG = 0: t_perp splits physical+mirror into exact Dirac mass Delta_sp = +t_perp = 0.4000,
#     hybridization |<c_0^dag c_2>| = 0.5000 (100% maximally hybridized Dirac pair!), Re G_phys = Re G_mir!
#   - Turn on V_SMG > 0 ONLY on mirror wall {2, 3}:
#     Watch Delta_phys DROP toward 0.0000 (MASSLESS CHIRAL ZERO MODE RESTORED ON PHYSICAL WALL!)
#     while Delta_mir SHOOTS UP to ~4*V_SMG and cross-wall |<c_0^dag c_2>| COLLAPSES to 0!!
#   AND ALSO test with non-zero intra-wall dispersion t_wall = 0.5 (propagating wall modes!)!

def build_twowall_ham(t_wall, t_perp, V_mir, parity=0):
    n_modes = 16
    dim_full = 1 << n_modes
    states = np.arange(dim_full, dtype=np.int32)
    pc = np.zeros(dim_full, dtype=np.int8)
    for b in range(n_modes): pc += ((states >> b) & 1).astype(np.int8)
    sec = states[(pc & 1) == parity]
    dim = len(sec)
    s2i = np.full(dim_full, -1, dtype=np.int32)
    s2i[sec] = np.arange(dim, dtype=np.int32)

    rows_l, cols_l, vals_l = [], [], []
    def jw_sign(st_arr, blo, bhi):
        mask = ((1 << bhi) - 1) ^ ((1 << (blo + 1)) - 1)
        return np.where((pc[st_arr & mask] & 1) == 1, -1.0, 1.0)

    # Intra-wall hopping: Physical wall (0-1), Mirror wall (2-3)
    # Cross-wall bulk tunneling: (0-2) and (1-3) with amplitude t_perp!
    hop_edges = []
    if abs(t_wall) > 0:
        hop_edges += [(0, 1, t_wall), (2, 3, t_wall)]
    if abs(t_perp) > 0:
        hop_edges += [(0, 2, t_perp), (1, 3, t_perp)]

    for (u, v, tuv) in hop_edges:
        for a in range(4):
            b1, b2 = 4*u + a, 4*v + a
            blo, bhi = (b1, b2) if b1 < b2 else (b2, b1)
            valid = (((sec >> blo) & 1) != ((sec >> bhi) & 1))
            src = sec[valid]
            dst = src ^ ((1 << blo) | (1 << bhi))
            rows_l.append(s2i[dst]); cols_l.append(s2i[src])
            vals_l.append((-tuv) * jw_sign(src, blo, bhi))

    # Pure local binary [8,4,4] Hamming SMG swap ON MIRROR WALL ONLY (sites x = 2 and x = 3)!
    if abs(V_mir) > 0:
        c_loc = []
        for j in range(4):
            C = np.zeros((16, 16), dtype=complex)
            for st in range(16):
                if (st >> j) & 1:
                    par = bin(st & ((1 << j) - 1)).count("1")
                    C[st ^ (1 << j), st] = -1.0 if (par & 1) else 1.0
            c_loc.append(C)
        g_loc = []
        for j in range(4):
            g_loc.append(c_loc[j] + c_loc[j].conj().T)
            g_loc.append(-1j * (c_loc[j] - c_loc[j].conj().T))
        quads = [(0,1,2,3),(0,1,4,5),(0,2,4,6),(0,3,5,6),(4,5,6,7),(2,3,6,7),(1,3,5,7)]
        H_loc = np.zeros((16, 16), dtype=complex)
        for (a,b,c,d) in quads: H_loc -= g_loc[a] @ g_loc[b] @ g_loc[c] @ g_loc[d]
        H_loc = H_loc.real * V_mir
        for x in [2, 3]:  # MIRROR WALL ONLY! Physical wall {0, 1} has V = 0!
            shift = 4 * x
            loc_bits = (sec >> shift) & 0xF
            base_bits = sec & ~(0xF << shift)
            for li in range(16):
                for lo in range(16):
                    amp = H_loc[lo, li]
                    if abs(amp) < 1e-12: continue
                    si = np.nonzero(loc_bits == li)[0]
                    di = s2i[base_bits[si] | (lo << shift)]
                    rows_l.append(di); cols_l.append(si); vals_l.append(np.full(len(si), amp))

    H = coo_matrix((np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))), shape=(dim, dim)).tocsr()
    return H, sec, s2i, pc

def wall_poles(Ho, od_st, od_s2i, gs, ev_st, pc, E0, site_idx):
    """Extract lowest single-fermion excitation energy w_min AND low-energy spectral residue Z_low on site_idx!"""
    bit = 4 * site_idx + 0
    occ = (ev_st >> bit) & 1
    # JW sign for acting c_bit or c_bit^dag on bit:
    mask_lo = (1 << bit) - 1
    sgn_arr = np.where((pc[ev_st & mask_lo] & 1) == 1, -1.0, 1.0)
    vp = np.zeros(len(od_st), float); vm = np.zeros(len(od_st), float)
    ip = np.nonzero(occ == 0)[0]; vp[od_s2i[ev_st[ip] ^ (1 << bit)]] = sgn_arr[ip] * gs[ip]
    im = np.nonzero(occ == 1)[0]; vm[od_s2i[ev_st[im] ^ (1 << bit)]] = sgn_arr[im] * gs[im]
    # Particle + hole spectral poles via Lanczos:
    np2, ap, bp = lanczos_cf(Ho, vp, n_iter=60)
    T = np.diag(ap) + np.diag(bp[:len(ap)-1], 1) + np.diag(bp[:len(ap)-1], -1)
    tev, tvec = np.linalg.eigh(T)
    ws = tev - E0
    weights = np2 * (tvec[0, :] ** 2)
    # Lowest pole with non-trivial weight > 1e-3:
    sig_m = weights > 1e-3
    w_min = float(np.min(ws[sig_m])) if np.any(sig_m) else float("nan")
    # Spectral weight below w_cut = 0.5 (captures light physical chiral mode vs heavy gapped mirror mode!):
    Z_light = float(2.0 * np.sum(weights[ws < 0.50]))  # particle + hole = 2x by PH symmetry
    Z_peak = float(2.0 * weights[np.argmin(ws[sig_m])] if np.any(sig_m) else 0.0)
    # Also exact cross-wall hybridization <c_0^dag c_2 + h.c.> computed outside
    return w_min, Z_light, Z_peak

def cross_wall_hyb(gs, ev_st, pc):
    """Exact cross-wall Dirac pairing |<c_{phys,0}^dag c_{mir,2}>|."""
    b1, b2 = 0, 8  # site 0 track 0 <-> site 2 track 0
    mask = ((1 << b2) - 1) ^ ((1 << (b1 + 1)) - 1)
    s2i = np.full(1 << 16, -1, dtype=np.int32)
    s2i[ev_st] = np.arange(len(ev_st), dtype=np.int32)
    valid = (((ev_st >> b1) & 1) == 0) & (((ev_st >> b2) & 1) == 1)
    src_i = np.nonzero(valid)[0]
    src = ev_st[src_i]
    dst_i = s2i[src ^ ((1 << b1) | (1 << b2))]
    sg = np.where((pc[src & mask] & 1) == 1, -1.0, 1.0)
    return float(abs(np.sum(gs[dst_i] * sg * gs[src_i])))

partA_out = {}
for cname, tw, tp in [("ZeroMode_Wall (t_wall=0.0, t_perp=0.4)", 0.0, 0.4),
                       ("Dispersing_Wall (t_wall=0.3, t_perp=0.4)", 0.3, 0.4)]:
    print(f"\n  [{cname}]")
    print(f"    {'V_mir':>5s} | {'w_phys':>7s} {'Z_phys(<0.5)':>12s} | {'w_mir':>7s} {'Z_mir(<0.5)':>11s} | {'|<c_P^d c_M>|':>13s} | {'w_mir/w_phys':>12s}")
    rows = []
    for Vm in [0.0, 0.5, 1.0, 2.0, 4.0]:
        He, ev_st, _, pc = build_twowall_ham(tw, tp, Vm, parity=0)
        Ho, od_st, od_s2i, _ = build_twowall_ham(tw, tp, Vm, parity=1)
        ee, ve = eigsh(He, k=2, which="SA", tol=1e-9); o = np.argsort(ee); E0 = float(ee[o[0]]); gs = ve[:, o[0]]
        wp, Zp, _ = wall_poles(Ho, od_st, od_s2i, gs, ev_st, pc, E0, site_idx=0)
        wm, Zm, _ = wall_poles(Ho, od_st, od_s2i, gs, ev_st, pc, E0, site_idx=2)
        hyb = cross_wall_hyb(gs, ev_st, pc)
        ratio = wm / max(wp, 1e-6)
        print(f"    {Vm:5.1f} | {wp:7.4f} {Zp:12.4f} | {wm:7.4f} {Zm:11.4f} | {hyb:13.5f} | {ratio:11.1f}x")
        rows.append({"V_mir": Vm, "w_phys": wp, "Z_phys": Zp, "w_mir": wm, "Z_mir": Zm, "hyb": hyb, "ratio": ratio})
    partA_out[cname] = rows

# ------------------------------------------------------------------------------
# PART B: SHARED DYNAMICALLY GAUGED CHIRAL 3-4-5-0 TWO-WALL SLAB (44,720 STATES!)
#         Physical Wall {0, 1} (V=0) + Mirror Wall {2, 3} (V=V_mir) coupled by BOTH
#         bulk tunneling t_perp = 0.35 AND a SHARED LIVE DYNAMICAL CHIRAL U(1) GAUGE FIELD!
# ------------------------------------------------------------------------------
print("\n=== PART B: LIVE GAUGED CHIRAL 3-4-5-0 TWO-WALL SLAB (SHARED U(1) GAUGE + t_perp=0.35!) ===")
# Use exact Gauss-solved 4-site periodic ring {0, 1, 2, 3} where:
#   - Physical wall link: (0-1) with t_wall = 0.5, V = 0 (NO SMG on physical wall!)
#   - Mirror wall link  : (2-3) with t_wall = 0.5, V = V_mir (O_1 + O_2 binary SMG ON MIRROR LINK (2-3) ONLY!)
#   - Cross-wall bulk tunneling links: (1-2) and (3-0) with amplitude t_perp = 0.35!
#   - ALL 4 links carry the SHARED LIVE DYNAMICAL CHIRAL U(1) GAUGE FIELD (g = 0.80, E_max = 6)!
# Measure:
#   - Cross-wall gauge-invariant chiral pairing |<c_{1,a}^dag U_{12}^{q_a} c_{2,a}>| (summed over a=0..3)
#   - Mirror-wall 4-fermion composite pole w_O1(mir) vs Physical-wall current excitation w_J(phys)!

def build_gauged_twowall_3450(E_max=6, g=0.80, t_wall=0.50, t_perp=0.35, V_mir=0.0):
    L = 4; n_modes = 16; dim_f = 1 << n_modes
    states = np.arange(dim_f, dtype=np.int32)
    Q_site = np.zeros((dim_f, 4), dtype=np.int16)
    for x in range(4):
        for a in range(4): Q_site[:, x] += q_ch[a] * ((states >> (4*x + a)) & 1).astype(np.int16)
    ferm_sec = states[np.sum(Q_site, axis=1) == 0]
    nF = len(ferm_sec); f2i = {int(s): i for i, s in enumerate(ferm_sec)}
    Q_sec = Q_site[ferm_sec]
    # Exact Gauss law: E_x = E_0 + cQ_x where cQ_0=0, cQ_x = sum_{y=1}^x Q_y (E_x - E_{x-1} = Q_x!)
    cQ = np.zeros((nF, 4), dtype=np.int16)
    cQ[:, 1] = Q_sec[:, 1]; cQ[:, 2] = Q_sec[:, 1] + Q_sec[:, 2]; cQ[:, 3] = Q_sec[:, 1] + Q_sec[:, 2] + Q_sec[:, 3]
    nE = 2 * E_max + 1; dim = nF * nE
    E0_arr = np.arange(-E_max, E_max + 1)

    rows_l, cols_l, vals_l = [], [], []
    # 1. Electric energy on all 4 links:
    E_all = E0_arr[None, :] + cQ[:, :, None]  # Wait: shape (nF, 4, nE) -> compute sum_x (E0 + cQ_x)^2
    diag_E = np.zeros((nF, nE))
    for x in range(4):
        Ex = E0_arr[None, :] + cQ[:, x:x+1]
        diag_E += 0.5 * g * g * (Ex * Ex)
    idx_all = np.arange(dim, dtype=np.int32)
    rows_l.append(idx_all); cols_l.append(idx_all); vals_l.append(diag_E.ravel())

    # 2. Hopping on Physical (0->1: t_wall), Bulk (1->2: t_perp), Mirror (2->3: t_wall), Bulk (3->0: t_perp)!
    #    Check E_0 shift when hopping v -> u on link (u -> v):
    #    Link 0=(0->1): Q_0+=q, Q_1-=q => cQ_1,cQ_2,cQ_3 all -=q => to keep E_1,E_2,E_3 fixed, E_0 -> E_0 + q!
    #    Links (1->2), (2->3), (3->0): E_0 unchanged (dE0 = 0)!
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

    # 3. Pure Chiral 3-4-5-0 Binary SMG O_1 + O_2 ON MIRROR WALL LINK (2->3) ONLY (dE0 = 0!)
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

def eval_gauged_link_hyb(gs, ferm_sec, f2i, nE, u, v):
    """Exact gauge-invariant hopping amplitude sum_a |<c_{u,a}^dag U_{uv}^{q_a} c_{v,a}>| on link (u->v) (dE0=0)."""
    tot = 0.0
    for a in range(4):
        ops = [(4*u+a, True), (4*v+a, False)]
        acc = 0.0
        for fi, s in enumerate(ferm_sec):
            sgn, s2 = apply_monomial(int(s), ops)
            if sgn != 0.0 and s2 in f2i:
                fi2 = f2i[s2]
                acc += sgn * float(np.dot(gs[fi2*nE:(fi2+1)*nE], gs[fi*nE:(fi+1)*nE]))
        tot += abs(acc)
    return tot / 4.0

def eval_wall_charge_fluct(gs, ferm_sec, nE, site_list):
    """Charge fluctuation < (Q_wall)^2 > on physical vs mirror wall."""
    probs = np.sum(gs.reshape(len(ferm_sec), nE)**2, axis=1)
    Qw = np.zeros(len(ferm_sec))
    for x in site_list:
        for a in range(4): Qw += q_ch[a] * ((ferm_sec >> (4*x + a)) & 1)
    return float(np.dot(probs, Qw * Qw))

partB_out = []
print(f"  {'V_mir':>5s} | {'dE1':>7s} | {'Cross-Wall |<c1^d U c2>|':>24s} | {'Phys |<c0^d U c1>|':>18s} | {'Mir |<c2^d U c3>|':>17s} | {'<Q_phys^2>':>10s}")
for Vm in [0.0, 1.0, 2.5, 5.0]:
    H, ferm_sec, f2i, nE, dim = build_gauged_twowall_3450(E_max=6, g=0.80, t_wall=0.50, t_perp=0.35, V_mir=Vm)
    ev, vc = eigsh(H, k=3, which="SA", tol=1e-9); o = np.argsort(ev); ev = ev[o]; vc = vc[:, o]
    E0 = float(ev[0]); d1 = float(ev[1] - E0); gs = vc[:, 0]
    hyb_cross = eval_gauged_link_hyb(gs, ferm_sec, f2i, nE, 1, 2)
    hyb_mir   = eval_gauged_link_hyb(gs, ferm_sec, f2i, nE, 2, 3)
    # Physical link (0->1) has dE0 = +q -> compute cleanly!
    hyb_phys = 0.0
    for a in range(4):
        q = q_ch[a]; ops = [(0+a, True), (4+a, False)]
        valid_e = [(ie, ie + q) for ie in range(nE) if 0 <= ie + q < nE]
        es = [p[0] for p in valid_e]; ed = [p[1] for p in valid_e]
        acc = 0.0
        for fi, s in enumerate(ferm_sec):
            sgn, s2 = apply_monomial(int(s), ops)
            if sgn != 0.0 and s2 in f2i:
                fi2 = f2i[s2]
                acc += sgn * float(np.dot(gs[fi2*nE + np.array(ed)], gs[fi*nE + np.array(es)]))
        hyb_phys += abs(acc)
    hyb_phys /= 4.0
    q2_p = eval_wall_charge_fluct(gs, ferm_sec, nE, [0, 1])
    print(f"  {Vm:5.1f} | {d1:7.4f} | {hyb_cross:24.5f} | {hyb_phys:18.5f} | {hyb_mir:17.5f} | {q2_p:10.4f}")
    partB_out.append({"V_mir": Vm, "dE1": d1, "hyb_cross": hyb_cross, "hyb_phys": hyb_phys,
                      "hyb_mir": hyb_mir, "Q_phys_sq": q2_p})

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "r94_ind_exp3_twowall.json"), "w") as f:
    json.dump({"partA_65536_twowall": partA_out, "partB_gauged_3450_twowall": partB_out}, f, indent=2)
print(f"\nRound 94-Ind Exp 3 completed cleanly in {time.time()-t0:.1f}s!")
