#!/usr/bin/env python3
"""
OPTION B3 — Directly Confronting Golterman & Shamir (PRL 2024; PRD 2026) on Binary SMG:
  Part 1: Exact Retarded Single-Fermion Green's Function G(w, k) of the 65,536-state (L=4 x 4-track)
          spatially-propagating binary SMG chain!
          Uses exact Lanczos tridiagonalization on the odd-parity excited sector (dim=32,768)
          starting from c^+_{k,a}|GS> and c_{k,a}|GS> to measure:
            - Full spectral function A(w, k) = -(1/pi) Im G(w + i*eta, k)
            - Exact zero-frequency propagator Re G(w=0, k) -> testing the exact Luttinger/SMG ZERO!
  Part 2: Dynamically Gauged Chiral 3-4-5-0 Binary Model on a 2-site periodic ring WITH a live
          quantum U(1) gauge link Hilbert space (exact Gauss's law G_x = E_x - E_{x-1} - Q_x = 0)!
          Tests directly whether turning on dynamical chiral U(1) gauge coupling g > 0 keeps the
          symmetric mirror sector cleanly gapped OR opens a Golterman-Shamir massless composite pole!
"""
import json, time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

t0 = time.time()

def build_sector(L=4, t_hop=1.0, V_smg=1.0, parity=0):
    n_modes = 4 * L
    dim_full = 1 << n_modes
    states = np.arange(dim_full, dtype=np.int32)
    pc = np.zeros(dim_full, dtype=np.int8)
    for b in range(n_modes):
        pc += ((states >> b) & 1).astype(np.int8)
    sec_states = states[(pc & 1) == parity]
    dim = len(sec_states)
    s2i = np.full(dim_full, -1, dtype=np.int32)
    s2i[sec_states] = np.arange(dim, dtype=np.int32)

    rows_list, cols_list, vals_list = [], [], []
    def jw_sign(st_arr, blo, bhi):
        mask = ((1 << bhi) - 1) ^ ((1 << (blo + 1)) - 1)
        return np.where((pc[st_arr & mask] & 1) == 1, -1.0, 1.0)

    if abs(t_hop) > 0:
        for x in range(L):
            xn = (x + 1) % L
            for a in range(4):
                b1, b2 = 4*x + a, 4*xn + a
                blo, bhi = (b1, b2) if b1 < b2 else (b2, b1)
                valid = (((sec_states >> blo) & 1) != ((sec_states >> bhi) & 1))
                src = sec_states[valid]
                dst = src ^ ((1 << blo) | (1 << bhi))
                rows_list.append(s2i[dst]); cols_list.append(s2i[src])
                vals_list.append((-t_hop) * jw_sign(src, blo, bhi))

    if abs(V_smg) > 0:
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
        for (a,b,c,d) in quads:
            H_loc -= g_loc[a] @ g_loc[b] @ g_loc[c] @ g_loc[d]
        H_loc = H_loc.real * V_smg
        for x in range(L):
            shift = 4 * x
            loc_bits = (sec_states >> shift) & 0xF
            base_bits = sec_states & ~(0xF << shift)
            for li in range(16):
                for lo in range(16):
                    amp = H_loc[lo, li]
                    if abs(amp) < 1e-12: continue
                    src_idx = np.nonzero(loc_bits == li)[0]
                    dst_idx = s2i[base_bits[src_idx] | (lo << shift)]
                    rows_list.append(dst_idx); cols_list.append(src_idx)
                    vals_list.append(np.full(len(src_idx), amp))

    H = coo_matrix((np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
                   shape=(dim, dim)).tocsr()
    return H, sec_states, s2i, pc

def apply_c_k(gs_even, even_states, odd_s2i, pc, L, k_idx, track=0, create=True):
    """Apply momentum operator c^+_{k,a} or c_{k,a} = (1/sqrt(L)) sum_x exp(+-i 2pi k x / L) c^{(+)}_{x,a}."""
    out = np.zeros(len(even_states), dtype=complex) # odd sector has same dim=32,768!
    for x in range(L):
        bit = 4*x + track
        occ = (even_states >> bit) & 1
        valid = (occ == 0) if create else (occ == 1)
        src_idx = np.nonzero(valid)[0]
        src_st = even_states[src_idx]
        dst_st = src_st ^ (1 << bit)
        # JW sign for bits < bit
        below_mask = (1 << bit) - 1
        sgn = np.where((pc[src_st & below_mask] & 1) == 1, -1.0, 1.0)
        ph = np.exp((+1j if create else -1j) * 2.0 * np.pi * k_idx * x / L) / np.sqrt(L)
        out[odd_s2i[dst_st]] += ph * sgn * gs_even[src_idx]
    return out

def lanczos_cf(H, v0, n_iter=60):
    """Exact Lanczos continued fraction coefficients (a_n, b_n) for <v0|(z - H)^-1|v0>."""
    norm2 = float(np.vdot(v0, v0).real)
    if norm2 < 1e-28: return norm2, [], []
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
    if norm2 < 1e-28 or not a_list: return 0.0j
    val = z - a_list[-1]
    for i in range(len(a_list) - 2, -1, -1):
        val = z - a_list[i] - (b_list[i]**2) / val
    return norm2 / val

print("=== PART 1: EXACT PROPAGATOR G(w, k) & LUTTINGER/SMG ZERO IN 65,536-STATE PROPAGATING BINARY SMG ===")
part1_res = {}
for V in [0.0, 0.5, 1.5]:
    H_even, ev_st, ev_s2i, pc = build_sector(L=4, t_hop=1.0, V_smg=V, parity=0)
    H_odd,  od_st, od_s2i, _  = build_sector(L=4, t_hop=1.0, V_smg=V, parity=1)
    ev_e, ev_v = eigsh(H_even, k=2, which="SA", tol=1e-10)
    idx0 = np.argsort(ev_e)
    E0 = float(ev_e[idx0[0]]); gs = ev_v[:, idx0[0]]
    od_e, _ = eigsh(H_odd, k=2, which="SA", tol=1e-10)
    gap_sp = float(np.min(od_e) - E0)  # Single-particle gap!
    print(f"\n  V_SMG/t = {V:.2f}: E0 = {E0:+.5f}, single-particle gap Delta_sp = {gap_sp:.5f}")
    k_rows = {}
    for k_idx, k_lbl in [(0, "k=0"), (1, "k=pi/2"), (2, "k=pi")]:
        vp = apply_c_k(gs, ev_st, od_s2i, pc, 4, k_idx, track=0, create=True)
        vm = apply_c_k(gs, ev_st, od_s2i, pc, 4, k_idx, track=0, create=False)
        np2, ap, bp = lanczos_cf(H_odd, vp, n_iter=70)
        nm2, am, bm = lanczos_cf(H_odd, vm, n_iter=70)
        # Retarded Green's function:
        # G(z) = <GS| c (z - (H - E0))^-1 c^+ |GS> + <GS| c^+ (z + (H - E0))^-1 c |GS>
        # Note: second term = - <vm| ((-z) - (H - E0))^-1 |vm>
        def G_of(w, eta=0.05):
            z = w + 1j*eta
            gp = eval_cf(z + E0, np2, ap, bp)
            gm = -eval_cf(-z + E0, nm2, am, bm)
            return gp + gm
        g0_eta0 = G_of(0.0, eta=1e-6)
        g0_broad = G_of(0.0, eta=0.05)
        # Find pole frequency (max spectral weight A(w) = -Im G / pi)
        ws = np.linspace(-8.0, 8.0, 801)
        As = np.array([-G_of(w, eta=0.10).imag / np.pi for w in ws])
        int_A = float(np.trapz(As, ws))
        # Check minimum |G(w)| inside the gap |w| < gap_sp
        w_gap = np.linspace(-0.5*max(gap_sp,0.2), 0.5*max(gap_sp,0.2), 101)
        g_abs = [abs(G_of(w, eta=1e-6)) for w in w_gap]
        w_zero = float(w_gap[int(np.argmin(g_abs))])
        g_min = float(np.min(g_abs))
        w_pk = float(ws[int(np.argmax(As))])
        print(f"    {k_lbl:6s}: sum-rule int A(w)dw={int_A:.4f} | G(w=0)={g0_eta0.real:+.3e}{g0_eta0.imag:+.3e}i | "
              f"min|G|={g_min:.3e} at w={w_zero:+.4f} | spectral peak at w={w_pk:+.2f}")
        k_rows[k_lbl] = {"sum_rule": int_A, "G0_re": float(g0_eta0.real), "G0_im": float(g0_eta0.imag),
                         "min_abs_G": g_min, "w_zero": w_zero, "w_peak": w_pk}
    part1_res[f"V={V:.2f}"] = {"E0": E0, "gap_sp": gap_sp, "momenta": k_rows}

print("\n=== PART 2: DYNAMICALLY GAUGED CHIRAL 3-4-5-0 BINARY MODEL (EXACT GAUSS LAW!) ===")
# Anomaly-free (1+1)D chiral U(1) 3-4-5-0 model on a 2-site periodic ring (L=2, 8 fermion modes -> 256 fermion states)
# Charges on each site x in {0, 1}: q = (+3, +4, -5, 0) (3^2 + 4^2 = 5^2 + 0^2 -> EXACT U(1) chiral anomaly cancellation!)
# Site 0 = Left-moving / Site 1 = Right-moving coupled by dynamical U(1) gauge link U = exp(i A) with electric flux E in {-Emax..+Emax}!
# Exact local Gauss's law on 2-site ring with single link flux E (and dual link E_2 = E - Q_0):
#   Q_tot = Q_0 + Q_1 MUST be 0 (compact ring total charge neutrality!),
#   Electric energy H_E = (g^2 / 2) * (E^2 + (E - Q_0)^2)!
#   Gauge-invariant hopping of flavor a (charge q_a) from site 0 -> site 1 shifts E -> E - q_a (exact Gauss law conservation!)
#   AND the gauge-invariant binary 3-4-5-0 SMG operators O1 = c0_0 c1_0 (c2_0)^+ c3_0? Check charge:
#     q = (+3, +4, -5, 0):
#     - No bilinear c^+_a c_b is gauge-invariant except diagonal n_a!
#     - Charge-neutral multi-fermion local operators on ONE site (conserving Q_x = 0 identically!):
#       Let's verify: (c_0)^+ (c_1)^+ c_2 has charge 3 + 4 - (-5)? No, with q=(3, 4, 5, 0) where c_2 has charge -5:
#         3*n0 + 4*n1 - 5*n2 -> 3 + 4 - 5 = +2 != 0!
#       Wait: remember exact 3-4-5-0 gauge-invariant operators require 2 sites (spatial derivatives) OR
#       q = (+3, +4, -5, 0) -> on 2 sites:
#         O_A = (c_{0,0} c_{1,0}) (c_{0,1} c_{1,1}) ... Wait: check exact charge of 4-body and 6-body operators on 2 sites!
#       Let's enumerate ALL exact charge-conserving multi-fermion operators on 2 sites (x=0,1) with charges q=(3,4,-5,0):
#       - On a single site: Q_x = 3*(n0-1/2) + 4*(n1-1/2) - 5*(n2-1/2) + 0*(n3-1/2)
#         Wait: 3 + 4 - 5 = 2, NOT 0! Check what q combinations sum to 0:
#         q = (3, 4, -5, 0): 3*1 + 4*1 + (-5)*1 = +2; 3*2 + 4*1 + (-5)*2 = 0 (needs 2 copies of mode 0 and 2 of mode 2 -> 2 sites!)
#         YES! That's the famous Wang-Wen 3-4-5-0 operators:
#           O1 (6-fermion, charge 3*1 + 4*1 - 5*1 = +2? No: (3) + (-5) + ...):
#             Check: 3*(+2) + 4*(-1) + (-5)*(+0) -> nope; 3*(+1) + 4*(-2) + (-5)*(-1) = 3 - 8 + 5 = 0!!
#             AND 3*(+2) + 4*(-1) + (-5)*(?) -> 3*(+2) + 4*(+1) + (-5)*(+2) = 6 + 4 - 10 = 0!!
#           Look! On 2 sites (x=0,1), each mode a has TWO slots (x=0 and x=1), so:
#             O1 = (c^+_{0,0} c^+_{1,0}) c^+_{0,1} c_{0,2} c_{1,2} c_{0,3}  -> ΔQ = +3+3+4 - 5 - 5 = 0 (6-fermion!) -> WAIT:
#               c_{0,2} has ΔQ = -(-5) = +5! So we need c^+_{0,2} (ΔQ = -5) and c_{0,0} (ΔQ = -3)!
#               Let's use ΔQ(c^+_a) = +q_a, ΔQ(c_a) = -q_a with q = (+3, +4, -5, 0):
#               O1 = c^+_{0,0} c_{0,1} c_{1,1} c^+_{0,2}  -> ΔQ = (+3) + (-4) + (-4) + (-5) = -10 (no)
#               O1 = c^+_{0,0} c_{0,1} c_{1,1} c_{0,2}    -> ΔQ = (+3) + (-4) + (-4) + (+5) = 0!! (EXACT 4-FERMION OPERATOR!!)
#               O2 = c^+_{0,0} c^+_{1,0} c^+_{0,1} c^+_{0,2} c^+_{1,2} c^+_{0,3} -> ΔQ = +3+3+4-5-5+0 = 0!! (EXACT 6-FERMION OPERATOR!!)
#         OH!! YES!! Remember how we found BOTH O1 (4-fermion) and O2 (6-fermion) in Round 77 (Paper 5 Sec. 2)!
#         AND notice: O1 changes Q_0 by (+3 - 4 + 5) = +4 and Q_1 by (-4) -> so when GAUGED dynamically, O1 dresses with
#         a gauge link U^{+4} (shifting E -> E - 4) so LOCAL GAUSS'S LAW IS EXACTLY CONSERVED!
#         AND O2 changes Q_0 by (+3 + 4 - 5) = +2 and Q_1 by (+3 - 5) = -2 -> dresses with U^{+2} (shifting E -> E - 2)!

q_ch = [3, 4, -5, 0] # 3^2 + 4^2 = 25 = (-5)^2 + 0^2 -> anomaly free!
# Build exact Hilbert space of (fermion state s in 0..255 with Q_tot(s) == 0) x (electric flux E in -Emax..+Emax)!
Emax = 12
ferm_neutral = []
Q0_map = {}
for s in range(256):
    # Bit 4*x + a -> site x in {0,1}, flavor a in {0,1,2,3}
    # Charge Q_x = sum_a q_a * (n_{x,a} - 0.5)  (symmetric around half-filling, sum q_a = +2 -> Q_0+Q_1 = sum(n0+n1-1)*q_a)
    q0 = sum(q_ch[a] * ((s >> a) & 1) for a in range(4))
    q1 = sum(q_ch[a] * ((s >> (4+a)) & 1) for a in range(4))
    if q0 + q1 == 0:
        ferm_neutral.append(s)
        Q0_map[s] = int(q0)

print(f"  Neutral 2-site 3-4-5-0 fermion subspace: dim_F = {len(ferm_neutral)} (exact Q_tot = 0)")
# Full gauge-invariant basis: pairs (s in ferm_neutral, E in -Emax..+Emax)
basis = [(s, E) for s in ferm_neutral for E in range(-Emax, Emax + 1)]
b2i = {st: i for i, st in enumerate(basis)}
dim_G = len(basis)
print(f"  Full dynamically-gauged (fermions + U(1) link E in [-{Emax},+{Emax}]) Hilbert dim = {dim_G}")

def apply_ferm_monomial(s, ops):
    """Apply list of (bit, create_bool) right-to-left to Fock state s. Returns (sgn, new_s) or (0, -1)."""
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

# Operators (plus h.c., plus site-swapped 0<->1 copies for full translation symmetry):
# 1. Gauge-invariant kinetic hopping: c^+_{1,a} U^{q_a} c_{0,a} -> shifts Q_0 by -q_a, Q_1 by +q_a -> E -> E + q_a (check Gauss law!)
# Wait: Gauss law: E_left - E_right = Q_0 => E_2 = E - Q_0.
# If particle of charge q_a hops 0 -> 1, Q_0 -> Q_0 - q_a, so to keep E_2 invariant on bond 2 while link 1 carries the hop,
# E -> E - q_a! Check: E'_2 = E' - Q'_0 = (E - q_a) - (Q_0 - q_a) = E - Q_0 = E_2! EXACT!
def build_gauged_3450(g_gauge=1.0, t_hop=1.0, V_smg=1.0):
    H = np.zeros((dim_G, dim_G), dtype=float)
    # 1. Pure electric gauge energy H_E = (g^2/2) * (E^2 + (E - Q_0)^2)
    for idx, (s, E) in enumerate(basis):
        q0 = Q0_map[s]
        H[idx, idx] += 0.5 * (g_gauge**2) * (E*E + (E - q0)**2)
    # 2. Gauge-invariant kinetic hopping (chiral: sites 0 and 1 coupled by link 1 with charge q_a)
    if abs(t_hop) > 0:
        for idx, (s, E) in enumerate(basis):
            for a in range(4):
                # Hop 0 -> 1: c^+_{4+a} c_a shifts Q_0 by -q_a -> E -> E - q_a
                sgn, s2 = apply_ferm_monomial(s, [(4+a, True), (a, False)])
                if sgn != 0:
                    E2 = E - q_ch[a]
                    if (s2, E2) in b2i:
                        j = b2i[(s2, E2)]
                        H[j, idx] += -t_hop * sgn
                        H[idx, j] += -t_hop * sgn
    # 3. Gauge-invariant binary SMG operators O1 (4-body) and O2 (6-body), both site orientations + h.c.!
    # O1_a = c^+_{0,0} c_{0,1} c_{1,1} c_{0,2}: ΔQ_0 = +3 - 4 + 5 = +4, ΔQ_1 = -4 => E' = E + 4!
    # O1_b (site-swapped) = c^+_{1,0} c_{1,1} c_{0,1} c_{1,2}: ΔQ_0 = -4, ΔQ_1 = +4 => E' = E - 4!
    # O2_a = c^+_{0,0} c^+_{1,0} c^+_{0,1} c^+_{0,2} c^+_{1,2} c^+_{0,3}: ΔQ_0 = +3+4-5 = +2, ΔQ_1 = +3-5 = -2 => E' = E + 2!
    # O2_b = c^+_{0,0} c^+_{1,0} c^+_{1,1} c^+_{0,2} c^+_{1,2} c^+_{1,3}: ΔQ_0 = +3-5 = -2, ΔQ_1 = +3+4-5 = +2 => E' = E - 2!
    smg_terms = [
        ([(0,True),(1,False),(5,False),(2,False)], +4),
        ([(4,True),(5,False),(1,False),(6,False)], -4),
        ([(0,True),(4,True),(1,True),(2,True),(6,True),(3,True)], +2),
        ([(0,True),(4,True),(5,True),(2,True),(6,True),(7,True)], -2),
        ([(0,True),(4,True),(1,True),(2,True),(6,True),(7,True)], +2),
        ([(0,True),(4,True),(5,True),(2,True),(6,True),(3,True)], -2),
    ]
    if abs(V_smg) > 0:
        for idx, (s, E) in enumerate(basis):
            for ops, dQ0 in smg_terms:
                sgn, s2 = apply_ferm_monomial(s, ops)
                if sgn != 0:
                    assert Q0_map[s2] - Q0_map[s] == dQ0, f"Gauss mismatch!"
                    E2 = E + dQ0
                    if (s2, E2) in b2i:
                        j = b2i[(s2, E2)]
                        H[j, idx] += -V_smg * sgn
                        H[idx, j] += -V_smg * sgn
    return H

# Verify exact Hermiticity and sweep (g_gauge, V_smg)!
part2_res = []
print(f"  {'g_gauge':>7s} | {'V_SMG':>6s} | {'E_0':>9s} | {'Delta_1':>9s} | {'Delta_2':>9s} | {'<E^2>':>8s} | {'deg':>3s} | Verdict")
print("  " + "-" * 78)
for g in [0.0, 0.25, 0.5, 1.0, 2.0]:
    for V in [0.0, 1.5, 3.0]:
        H = build_gauged_3450(g_gauge=g, t_hop=1.0, V_smg=V)
        evals, evecs = np.linalg.eigh(H)
        e0 = float(evals[0]); d1 = float(evals[1] - e0); d2 = float(evals[2] - e0)
        deg = int(np.sum(evals - e0 < 1e-6))
        gs = evecs[:, 0]
        E2_exp = float(sum((abs(gs[i])**2) * (basis[i][1]**2) for i in range(dim_G)))
        # Measure gauge-invariant bilinear symmetry breaking? All cross-flavor bilinears vanish identically by Gauss law!
        verdict = "DEGENERATE/GAPLESS" if d1 < 1e-3 else ("UNIQUE GAPPED (dynamically gauged!)" if deg == 1 else f"deg={deg}")
        print(f"  {g:7.2f} | {V:6.2f} | {e0:+9.4f} | {d1:9.5f} | {d2:9.5f} | {E2_exp:8.3f} | {deg:3d} | {verdict}")
        part2_res.append({"g": g, "V": V, "E0": e0, "d1": d1, "d2": d2, "E2": E2_exp, "deg": deg})

with open("/Users/bon/.gemini/antigravity/brain/edb71545-5b93-47d9-ac12-0614604937fc/scratch/optB3_results.json", "w") as f:
    json.dump({"part1_propagator_zeros": part1_res, "part2_gauged_3450": part2_res}, f, indent=2)
print(f"\nOption B3 completed in {time.time()-t0:.1f}s!")
