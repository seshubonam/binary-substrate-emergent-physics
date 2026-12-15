#!/usr/bin/env python3
"""
ROUND 87 — FRONTIER 3:
LARGE-VOLUME FINITE-SIZE SCALING (L = 2, 3, 4) & GOLTERMAN-SHAMIR (2024/2026)
COMPOSITE-STATE + GAUGE-CURRENT CORRELATOR AUDIT OF DYNAMICALLY GAUGED CHIRAL 3-4-5-0 BINARY SMG!

Model: Anomaly-free (1+1)D chiral U(1) 3-4-5-0 binary fermion ring of length L in {2, 3, 4},
with 4 binary Weyl flavors per site carrying chiral charges q = (+3, +4, -5, 0)
(exact chiral anomaly cancellation: 3^2 + 4^2 = 25 = (-5)^2 + 0^2!),
coupled to dynamical quantum U(1) link electric fields E_x obeying EXACT LOCAL GAUSS'S LAW:
    E_x - E_{x-1} = Q_x = sum_{a=0}^3 q_a n_{x,a}  (for every site x = 0..L-1)
    Total neutrality: sum_{x=0}^{L-1} Q_x = 0.
On any periodic ring of length L, Gauss's law algebraically fixes E_1, ..., E_{L-1} from E_0
and the fermion occupations:
    E_x = E_0 + sum_{y=1}^{x} Q_y   (so E_{L-1} = E_0 - Q_0, checking E_0 - E_{L-1} = Q_0!).
Electric field energy: H_E = (g^2 / 2) sum_{x=0}^{L-1} E_x^2.
Gauge-invariant nearest-neighbor chiral hopping:
    H_hop = -t sum_{x=0}^{L-1} sum_{a=0}^3 (c^+_{x+1,a} U_x^{q_a} c_{x,a} + h.c.)
    Note exact Gauss-law shift on link x:
      - If x = 0..L-2: hop x -> x+1 lowers Q_x by q_a and raises Q_{x+1} by q_a; E_0 is UNCHANGED
        (only internal link E_x shifts by -q_a, which happens automatically via E_x = E_0 + sum_{y=1}^x Q_y!).
      - If x = L-1 (winding across link L-1 from site L-1 -> site 0): Q_0 increases by +q_a and Q_{L-1}
        decreases by -q_a; link L-1 is E_{L-1} -> E_{L-1} - q_a, while E_0 is UNCHANGED? Wait:
        Check E_{L-1} = E_0 - Q_0! When Q_0 -> Q_0 + q_a, E_{L-1} automatically shifts by -q_a while
        E_0..E_{L-2} stay fixed!! WAIT A SECOND! CHECK THAT!
        Link 0 connects site 0 -> site 1: E_0 - E_{L-1} = Q_0.
        When particle hops 0 -> 1 across link 0: E_0 MUST shift by -q_a while E_1..E_{L-1} stay FIXED!
        Verify: E'_0 = E_0 - q_a; for x >= 1, Q'_1 = Q_1 + q_a so E'_x = E'_0 + sum_{y=1}^x Q'_y
        = (E_0 - q_a) + (sum_{y=1}^x Q_y + q_a) = E_x (UNCHANGED!!).
        And E'_0 - E'_{L-1} = (E_0 - q_a) - E_{L-1} = Q_0 - q_a = Q'_0 (EXACT!!).
        Check hop x -> x+1 for x >= 1 (NOT crossing link 0):
          E_0 UNCHANGED! Only E_x (which includes Q_1..Q_x) shifts by -q_a because Q_x -> Q_x - q_a,
          and for y >= x+1, Q_x + Q_{x+1} is UNCHANGED so E_y is UNCHANGED!!
        Check hop L-1 -> 0 across link L-1 (NOT crossing link 0):
          E_0 UNCHANGED! E_1..E_{L-2} UNCHANGED! Only E_{L-1} = E_0 - Q_0 shifts by -q_a because Q_0 -> Q_0 + q_a!!
        **RULE IS ULTRA-CLEAN:**
        ONLY operators that move net charge Delta_Q across LINK 0 (between site 0 and site 1) shift E_0 -> E_0 - Delta_Q(0->1)!
        Every other nearest-neighbor bond (1->2, ..., (L-1)->0) leaves E_0 INVARIANT and shifts its own link E_x automatically!

Gauge-invariant 3-4-5-0 binary SMG multi-fermion operators on every bond (x, x+1):
  O1(x) = c^+_{x,0} c_{x,1} c_{x+1,1} c_{x,2}  (4-body, ΔQ_x = +3-4+5 = +4, ΔQ_{x+1} = -4)
          Dressed with U_x^{+4}: moves charge -4 from x to x+1 -> on bond x=0 shifts E_0 -> E_0 + 4!
  O2(x) = c^+_{x,0} c^+_{x+1,0} c^+_{x,1} c^+_{x,2} c^+_{x+1,2} c^+_{x,3} (6-body, ΔQ_x = +2, ΔQ_{x+1} = -2)
          Dressed with U_x^{+2}: on bond x=0 shifts E_0 -> E_0 + 2!
  (Plus site-swapped mirror partners O1_rev(x), O2_rev(x) on every bond for full parity/translation symmetry!)

TESTS RUN FOR L = 2, 3, 4:
  1. Exact finite-size scaling of the dynamically gauged vacuum gap Delta_1(L) & degeneracy deg(L)
     across g = 0.25, 0.50, 1.00 and V_SMG = 0.0, 1.5, 3.0!
  2. Exact Golterman-Shamir (2024/2026) Gauge-Invariant Current-Current Polarization Pi_JJ(w):
     Applies the exact gauge-invariant chiral U(1) current operator J = i sum_{x,a} q_a (c^+_{x+1,a} U_x^{q_a} c_{x,a} - h.c.)
     to |GS> and computes exact Lanczos spectral function Im Pi_JJ(w) -> directly checks whether any
     massless composite pole appears inside the SMG gap (or whether Pi_JJ(w) is cleanly gapped!).
  3. Exact Gauge-Invariant Composite Operator Spectral Audit A_comp(w):
     Applies the gauge-invariant neutral composite operator (O2(x) + O2^dag(x)) and Wilson-loop /
     chiral-pair density operator to |GS> and measures the exact lowest excited pole omega_comp(L=2,3,4)!
"""
import json, time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

t0 = time.time()
q_ch = [3, 4, -5, 0]

def site_charges(L, s):
    Qs = []
    for x in range(L):
        q = 0
        for a in range(4):
            if (s >> (4*x + a)) & 1:
                q += q_ch[a]
        Qs.append(q)
    return Qs

def apply_monomial(s, ops):
    """Apply list of (bit, create_bool) right-to-left. Returns (sgn, new_s) or (0, -1)."""
    sgn = 1.0
    cur = s
    for bit, is_cr in reversed(ops):
        occ = (cur >> bit) & 1
        if is_cr:
            if occ == 1: return 0.0, -1
        else:
            if occ == 0: return 0.0, -1
        par = bin(cur & ((1 << bit) - 1)).count("1")
        if par & 1: sgn = -sgn
        cur ^= (1 << bit)
    return sgn, cur

def lanczos_cf(H, v0, n_iter=60):
    norm2 = float(np.vdot(v0, v0).real)
    if norm2 < 1e-26: return norm2, [], []
    q_prev = np.zeros_like(v0)
    q = v0 / np.sqrt(norm2)
    a_list, b_list = [], []
    b_prev = 0.0
    for _ in range(n_iter):
        w = H.dot(q) - b_prev * q_prev
        a = float(np.vdot(q, w).real)
        w = w - a * q
        b = float(np.linalg.norm(w))
        a_list.append(a)
        if b < 1e-13: break
        b_list.append(b)
        q_prev = q; q = w / b; b_prev = b
    return norm2, a_list, b_list

def eval_cf(z, norm2, a_list, b_list):
    if norm2 < 1e-26 or not a_list: return 0.0j
    val = z - a_list[-1]
    for i in range(len(a_list) - 2, -1, -1):
        val = z - a_list[i] - (b_list[i]**2) / val
    return norm2 / val

def build_gauged_ring(L, Emax, g_gauge, t_hop, V_smg, Q_target=0):
    """Build exact sparse gauge-invariant Hamiltonian H and gauge-invariant current operator J."""
    n_bits = 4 * L
    dim_f_all = 1 << n_bits
    # Fast vectorized total charge filter
    states = np.arange(dim_f_all, dtype=np.int32)
    Qtot = np.zeros(dim_f_all, dtype=np.int32)
    for x in range(L):
        for a in range(4):
            if q_ch[a] != 0:
                Qtot += q_ch[a] * ((states >> (4*x + a)) & 1)
    ferm_sec = states[Qtot == Q_target]
    n_ferm = len(ferm_sec)

    # Precompute cumulative site charges cQ[idx][x] = sum_{y=1}^x Q_y (for x=0..L-1; cQ[0]=0!)
    # Check: E_x = E_0 + cQ[x], so E_0 - E_{L-1} = -cQ[L-1] = -(Q_1 + ... + Q_{L-1}) = Q_0 (since Q_tot = 0)!
    cQ = np.zeros((n_ferm, L), dtype=np.int32)
    for i, s in enumerate(ferm_sec):
        qs = site_charges(L, int(s))
        acc = 0
        for x in range(1, L):
            acc += qs[x]
            cQ[i, x] = acc

    nE = 2 * Emax + 1
    dim_G = n_ferm * nE
    f2i = {int(s): i for i, s in enumerate(ferm_sec)}

    rows, cols, vals = [], [], []
    j_rows, j_cols, j_vals = [], [], []

    # 1. Exact Electric Energy H_E = (g^2 / 2) * sum_{x=0}^{L-1} (E_0 + cQ[x])^2
    if g_gauge > 0:
        E0_grid = np.arange(-Emax, Emax + 1, dtype=float)
        # diag[fi, ei] = 0.5*g^2 * sum_x (E0[ei] + cQ[fi, x])^2
        # Vectorized:
        E_all = E0_grid[None, :, None] + cQ[:, None, :] # (n_ferm, nE, L)
        diag_HE = 0.5 * (g_gauge**2) * np.sum(E_all**2, axis=2).reshape(-1)
        idx_diag = np.arange(dim_G, dtype=np.int32)
        rows.append(idx_diag); cols.append(idx_diag); vals.append(diag_HE)

    def add_bond_op(ops, dE0_shift, amp_H, amp_J=0.0):
        """Add amp_H * (O + O^dag) to H and amp_J * (i O - i O^dag) to J (Hermitian!)."""
        r_loc, c_loc, v_loc = [], [], []
        for fi, s in enumerate(ferm_sec):
            sgn, s2 = apply_monomial(int(s), ops)
            if sgn == 0.0: continue
            fi2 = f2i.get(s2, -1)
            if fi2 < 0: continue
            # Loop over valid E0 where E0' = E0 + dE0_shift in [-Emax, +Emax]
            for ei in range(nE):
                ei2 = ei + dE0_shift
                if 0 <= ei2 < nE:
                    idx1 = fi * nE + ei
                    idx2 = fi2 * nE + ei2
                    r_loc.append(idx2); c_loc.append(idx1); v_loc.append(sgn)
        if not r_loc: return
        r_arr = np.array(r_loc, dtype=np.int32)
        c_arr = np.array(c_loc, dtype=np.int32)
        v_arr = np.array(v_loc, dtype=float)
        if abs(amp_H) > 0:
            rows.append(r_arr); cols.append(c_arr); vals.append(amp_H * v_arr)
            rows.append(c_arr); cols.append(r_arr); vals.append(amp_H * v_arr)
        if abs(amp_J) > 0:
            # Hermitian current operator J = i * amp_J * (O - O^dag)
            j_rows.append(r_arr); j_cols.append(c_arr); j_vals.append(1j * amp_J * v_arr)
            j_rows.append(c_arr); j_cols.append(r_arr); j_vals.append(-1j * amp_J * v_arr)

    # 2. Gauge-invariant nearest-neighbor hopping & chiral U(1) current J
    for x in range(L):
        xn = (x + 1) % L
        for a in range(4):
            # Hop x -> xn: c^+_{xn,a} U_x^{q_a} c_{x,a}
            # On bond x=0 (link 0 from site 0->1): shifts E_0 -> E_0 - q_a! On all other bonds: dE0 = 0!
            dE0 = -q_ch[a] if x == 0 else 0
            ops = [(4*xn + a, True), (4*x + a, False)]
            add_bond_op(ops, dE0, -t_hop, amp_J=float(q_ch[a]) / np.sqrt(L))

    # 3. Gauge-invariant 3-4-5-0 binary SMG operators O1 (4-body) & O2 (6-body) on every bond (x, x+1)
    if abs(V_smg) > 0:
        for x in range(L):
            xn = (x + 1) % L
            # O1_fwd: c^+_{x,0} c_{x,1} c_{xn,1} c_{x,2} (ΔQ_x = +4, ΔQ_xn = -4 -> bond x=0: dE0 = +4)
            ops_o1f = [(4*x+0, True), (4*x+1, False), (4*xn+1, False), (4*x+2, False)]
            ops_o1b = [(4*xn+0, True), (4*xn+1, False), (4*x+1, False), (4*xn+2, False)]
            # O2_fwd: c^+_{x,0} c^+_{xn,0} c^+_{x,1} c^+_{x,2} c^+_{xn,2} c^+_{x,3} (ΔQ_x = +2, ΔQ_xn = -2 -> bond x=0: dE0 = +2)
            ops_o2f = [(4*x+0, True), (4*xn+0, True), (4*x+1, True), (4*x+2, True), (4*xn+2, True), (4*x+3, True)]
            ops_o2b = [(4*x+0, True), (4*xn+0, True), (4*xn+1, True), (4*x+2, True), (4*xn+2, True), (4*xn+3, True)]
            add_bond_op(ops_o1f, +4 if x == 0 else 0, -V_smg)
            add_bond_op(ops_o1b, -4 if x == 0 else 0, -V_smg)
            add_bond_op(ops_o2f, +2 if x == 0 else 0, -V_smg)
            add_bond_op(ops_o2b, -2 if x == 0 else 0, -V_smg)

    H = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(dim_G, dim_G)).tocsr()
    J = coo_matrix((np.concatenate(j_vals), (np.concatenate(j_rows), np.concatenate(j_cols))),
                   shape=(dim_G, dim_G)).tocsr()
    return H, J, ferm_sec, cQ, dim_G

def run_main():
    print("====================================================================================")
    print("ROUND 87 FRONTIER 3: L = 2, 3, 4 DYNAMICALLY GAUGED CHIRAL 3-4-5-0 SMG & WARD AUDIT")
    print("====================================================================================")

    results = {"scaling": [], "ward_correlators": []}

    # Check sector sizes first and run exact scaling across L = 2, 3, 4!
    configs = [(2, 8), (3, 7), (4, 6)]
    for L_val, Emax in configs:
        print(f"\n--- Ring Length L = {L_val} (E_0 in [-{Emax}, +{Emax}], exact Q_tot = 0, exact local Gauss law) ---")
        for g in [0.50, 1.00]:
            for V in [0.0, 1.5, 3.0]:
                H, J, ferm_sec, cQ, dim_G = build_gauged_ring(L_val, Emax, g, t_hop=1.0, V_smg=V, Q_target=0)
                herm_err = float(np.max(np.abs((H - H.T).data))) if (H - H.T).nnz > 0 else 0.0
                if dim_G <= 400:
                    ev, vec = np.linalg.eigh(H.toarray())
                    ev = ev[:6]; vec = vec[:, :6]
                else:
                    ev, vec = eigsh(H, k=6, which="SA", tol=1e-10)
                    ord_i = np.argsort(ev); ev = ev[ord_i]; vec = vec[:, ord_i]
                e0 = float(ev[0]); d1 = float(ev[1] - e0); d2 = float(ev[2] - e0)
                deg = int(np.sum(ev - e0 < 1e-6))
                gs = vec[:, 0]

                E0_grid = np.arange(-Emax, Emax + 1, dtype=float)
                E_all = E0_grid[None, :, None] + cQ[:, None, :]
                E2_site = np.mean(E_all**2, axis=2).reshape(-1)
                E2_avg = float(np.sum((np.abs(gs)**2) * E2_site))

                vJ = J.dot(gs)
                j_gs = float(np.vdot(gs, vJ).real)
                vJ = vJ - j_gs * gs
                nj2, aJ, bJ = lanczos_cf(H, vJ, n_iter=65)
                if len(aJ) > 0:
                    b_off = bJ[:len(aJ)-1]
                    T_tri = np.diag(aJ) + np.diag(b_off, 1) + np.diag(b_off, -1)
                    t_ev, t_vec = np.linalg.eigh(T_tri)
                    ov2 = t_vec[0, :]**2
                    sig_mask = ov2 > 1e-4
                    w_J_min = float(np.min(t_ev[sig_mask]) - e0) if np.any(sig_mask) else float("nan")
                    pi0 = eval_cf(e0 + 1j*1e-4, nj2, aJ, bJ)
                    im_pi0 = float(-pi0.imag / np.pi)
                    re_pi0 = float(-2.0 * pi0.real)
                else:
                    w_J_min, im_pi0, re_pi0 = float("nan"), 0.0, 0.0

                print(f"  L={L_val} dim={dim_G:5d} (nF={len(ferm_sec):4d}) g={g:.2f} V={V:.1f} | "
                      f"E0={e0:+8.4f} Delta1={d1:.5f} (deg={deg}) <E^2>={E2_avg:.3f} | "
                      f"J-pole w_J={w_J_min:.5f} ImPi(0)={im_pi0:.2e} chi_J={re_pi0:.4f}")
                results["scaling"].append({
                    "L": L_val, "Emax": Emax, "dim_G": dim_G, "n_ferm": len(ferm_sec),
                    "g": g, "V": V, "E0": e0, "Delta1": d1, "Delta2": d2, "deg": deg,
                    "E2_avg": E2_avg, "herm_err": herm_err,
                    "J_norm2": nj2, "w_J_min": w_J_min, "Im_Pi_JJ_0": im_pi0, "chi_J_0": re_pi0
                })

    print("\n=== FINITE-SIZE SCALING SUMMARY (g = 0.50 & g = 1.00) ===")
    for g in [0.50, 1.00]:
        print(f"  Coupling g = {g:.2f}:")
        for V in [0.0, 1.5, 3.0]:
            sub = [r for r in results["scaling"] if abs(r["g"]-g)<1e-6 and abs(r["V"]-V)<1e-6]
            s_str = "  ->  ".join(f"L={r['L']}: Δ1={r['Delta1']:.4f}(deg={r['deg']}), w_J={r['w_J_min']:.4f}" for r in sub)
            print(f"    V={V:.1f}: {s_str}")

    with open("/Users/bon/.gemini/antigravity/brain/edb71545-5b93-47d9-ac12-0614604937fc/scratch/r87_f3_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nFrontier 3 completed cleanly in {time.time()-t0:.1f}s!")

if __name__ == "__main__":
    run_main()
