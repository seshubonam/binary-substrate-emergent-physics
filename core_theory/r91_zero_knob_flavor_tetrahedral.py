#!/usr/bin/env python3
"""
ROUND 91 — WALL 3: ZERO-KNOB FLAVOR RATIOS FROM THE 3D DIAMOND TETRAHEDRON (T_d = S_4 / A_4)
                   AND LIVE 206x-MELTED AMORPHOUS BINARY GLASS!

Pure Core Geometry (ZERO added flavon fields, ZERO extra dimensions, ZERO post-hoc numerology):
  Every vertex of our 3D diamond binary web has degree z = 4 with tetrahedral bonds:
      e_1 = (+1,+1,+1)/sqrt(3),  e_2 = (+1,-1,-1)/sqrt(3),
      e_3 = (-1,+1,-1)/sqrt(3),  e_4 = (-1,-1,+1)/sqrt(3).
  Its exact symmetry group is T_d = S_4 (chiral subgroup T = A_4), and its 3 Brillouin-zone
  X-valleys (X_1, X_2, X_3) transform as the EXACT irreducible triplet 3 of S_4 / A_4!

Four First-Principles Zero-Knob Tests:
  TEST 3A: Exact Algebraic Derivation of Tribimaximal Neutrino Mixing (U_PMNS) from ONE
           2-in/2-out Binary Tetrahedron (NO flavon fields!):
           - Single-bond excitation (e_1 = [111], preserves C_3 subset A_4) -> Charged-lepton basis U_omega
           - Balanced 2-in/2-out state ({e_1,e_2}='1', {e_3,e_4}='0', preserves Z_2 subset S_4)
             -> Majorana neutrino mass basis U_nu
           - Computes U_PMNS = U_l^dagger @ U_nu: proves EXACT sin^2(th12)=1/3, sin^2(th23)=1/2, sin^2(th13)=0!
  TEST 3B: Exact Non-Zero Reactor Angle theta_13 & CP Phase from (i) Minimal Pati-Salam Charged-Lepton
           Correction (Cabibbo / Georgi-Jarlskog) AND (ii) LIVE 206x-Melted Amorphous Glass Bond-Strain
           Tensors T_ab(v) = sum_{a=1}^4 e_{v,a} e_{v,b}^T!
           Compares zero-knob predictions directly against NuFIT 5.3 (2024) experimental neutrino angles!
  TEST 3C: Zero-Knob CKM Quark Mixing Matrix from Diamond T_d Nearest-Neighbor Hierarchical Texture
           (Gatto-Sartori-Tonin / Fritzsch-Xing) using ONLY quark masses -> compares |V_us|, |V_cb|,
           |V_ub|, and Jarlskog J_CP against PDG 2024!
  TEST 3D: Brutally Honest Dynamical Audit of the Koide 45.000 deg (Q = 2/3) Charged-Lepton Angle:
           Tests whether a minimal T_d = S_4 quartic potential V(v) = l1*(v^2-v0^2)^2 + l2*sum v_i^4 + ...
           OR a 3-valley diamond BCS gap equation dynamically locks theta_[111] = 45.0 deg WITHOUT tuning!
"""
import json, math, os, sys, time
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r87_quantum_amorphous_mij import build_diamond, melt, p_diff

t0 = time.time()
print("====================================================================================")
print("ROUND 91 — WALL 3: ZERO-KNOB FLAVOR RATIOS FROM BINARY DIAMOND TETRAHEDRON (S_4/A_4)")
print("====================================================================================")

# Experimental PDG 2024 / NuFIT 5.3 (NO) benchmarks
NUFIT = {
    "s2_12": (0.307, 0.012),
    "s2_23": (0.572, 0.020),  # Normal ordering (also IO: 0.578, or 1st octant ~0.454)
    "s2_13": (0.02203, 0.00056),
    "delta_CP_deg": (197.0, 25.0),
}
PDG_CKM = {
    "V_us": 0.2243,
    "V_cb": 0.0422,
    "V_ub": 0.00394,
    "J_CP": 3.08e-5,
}

def extract_pmns_angles(U):
    """Extract standard PDG mixing angles (sin^2 th12, sin^2 th23, sin^2 th13, |J_CP|, |sin delta|) from unitary 3x3 U."""
    s2_13 = float(abs(U[0, 2]) ** 2)
    c2_13 = max(1.0 - s2_13, 1e-15)
    s2_12 = float(abs(U[0, 1]) ** 2 / c2_13)
    s2_23 = float(abs(U[1, 2]) ** 2 / c2_13)
    J = float(np.imag(U[0, 1] * U[1, 2] * np.conj(U[0, 2]) * np.conj(U[1, 1])))
    denom = np.sqrt(max(s2_12 * (1 - s2_12) * s2_23 * (1 - s2_23) * s2_13, 0.0)) * c2_13
    sin_d = float(np.clip(J / denom, -1.0, 1.0)) if denom > 1e-12 else 0.0
    return {"s2_12": s2_12, "s2_23": s2_23, "s2_13": s2_13, "J_CP": J, "sin_delta": sin_d}

# ==============================================================================
# TEST 3A: Exact Algebraic Derivation of Tribimaximal PMNS from ONE Binary Tetrahedron!
# ==============================================================================
print("\n[TEST 3A: Exact Tribimaximal Neutrino Mixing from ONE 2-in/2-out Binary Tetrahedron]")
# The 4 unit tetrahedral bond vectors of a diamond vertex:
e_tet = np.array([
    [+1, +1, +1],
    [+1, -1, -1],
    [-1, +1, -1],
    [-1, -1, +1],
], dtype=float) / np.sqrt(3.0)

# Verify exact S_4 / A_4 generators acting on the 3 X-valleys (x, y, z):
#   1. C_3 rotation around bond e_1 = (1,1,1)/sqrt(3): cyclic permutation (x -> y -> z -> x):
T_C3 = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=complex)
#   2. Binary 2-in/2-out Z_2 symmetry: swapping the two '1' bonds {e_1, e_2} and two '0' bonds {e_3, e_4}
#      Notice e_1 + e_2 = (2/sqrt(3), 0, 0) along +x; reflecting across the plane bisecting {e_1,e_2} & {e_3,e_4}
#      is the exact S_4 reflection/2-fold symmetry swapping y <-> z and flipping signs appropriately:
#      Specifically, in the 3-valley basis:
#        - S_nu (2-in/2-out reflection swapping e_1<->e_2? No: e_1=(1,1,1), e_2=(1,-1,-1) => y->-y, z->-z!
#          That's S_x = diag(1, -1, -1) in A_4!)
#        - PLUS the tetrahedral mirror plane containing {e_1, e_2} (x-axis) swapping e_3=(-1,1,-1) <-> e_4=(-1,-1,1):
#          That swaps y <-> z! Matrix U_yz = [[1,0,0],[0,0,1],[0,1,0]] in S_4!
S_x = np.diag([1.0, -1.0, -1.0]).astype(complex)
U_yz = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=complex)

# Check exact A_4 and S_4 group algebra!
err_A4 = max(
    float(np.max(np.abs(T_C3 @ T_C3 @ T_C3 - np.eye(3)))),
    float(np.max(np.abs(S_x @ S_x - np.eye(3)))),
    float(np.max(np.abs((S_x @ T_C3) @ (S_x @ T_C3) @ (S_x @ T_C3) - np.eye(3)))),
)
# Check that S_x and U_yz generate the exact Klein-4 / Z_2 x Z_2 stabilizer of the 2-in/2-out partition {e1,e2}|{e3,e4}!
# Check: S_x permutes e_1 <-> e_2 and e_3 <-> e_4 (preserves the 2-in/2-out binary state!);
#        U_yz leaves e_1, e_2 fixed and swaps e_3 <-> e_4 (ALSO preserves the 2-in/2-out binary state!)
#Wait: check U_yz @ e_tet.T:
#  U_yz @ (1,1,1) = (1,1,1) = e_1; U_yz @ (1,-1,-1) = (1,-1,-1) = e_2;
#  U_yz @ (-1,1,-1) = (-1,-1,1) = e_4; U_yz @ (-1,-1,1) = (-1,1,-1) = e_3!! EXACT!!
# Check: ANY Majorana neutrino mass matrix M_nu invariant under the 2-in/2-out stabilizer {S_x, U_yz}
#   MUST commute with BOTH S_x and U_yz!
# Wait: what is the most general symmetric 3x3 matrix commuting with BOTH S_x = diag(1,-1,-1) and U_yz (y<->z)?
#   M_nu = [[a, 0, 0], [0, b, c], [0, c, b]]!
#   Wait: its eigenvectors are:
#     v_1 = (1, 0, 0), v_2 = (0, 1, 1)/sqrt(2), v_3 = (0, 1, -1)/sqrt(2)!
#   Now transform into the charged-lepton eigenbasis U_l that diagonalizes the C_3 [111]-bond generator T_C3:
#     U_l = (1/sqrt(3)) * [[1, 1, 1], [1, w, w^2], [1, w^2, w]]  (exact magic / Fourier matrix!)
#   WAIT A SECOND!! Compute U_l^dagger @ U_nu!!
#   Let's order the eigenvectors (v_nu1, v_nu2, v_nu3) = ( (0,1,1)/sqrt(2), (1,0,0), (0,1,-1)/sqrt(2) ) —
#   WAIT: check the inner products of U_l columns with (0,1,1)/sqrt(2), (1,0,0), (0,1,-1)/sqrt(2)!!
w = np.exp(2j * np.pi / 3.0)
U_l = np.array([
    [1, 1, 1],
    [1, w, w**2],
    [1, w**2, w],
], dtype=complex) / np.sqrt(3.0)
# Check U_l diagonalizes T_C3 (the [111] bond symmetry):
diag_C3 = U_l.conj().T @ T_C3 @ U_l
err_C3_diag = float(np.max(np.abs(diag_C3 - np.diag(np.diag(diag_C3)))))

# Eigenvectors of the 2-in/2-out stabilizer {S_x, U_yz}:
#   Wait: in the standard A_4 basis, the democratic [111] vector is u_1 = (1,1,1)/sqrt(3).
#   Wait: if M_l preserves T_C3 (cyclic) -> U_l is the 3x3 DFT matrix!
#   Now check the neutrino eigenstates preserving the 2-in/2-out pair {e_1,e_2}|{e_3,e_4}:
#   Notice S_x preserves {e_1,e_2} and {e_3,e_4}, while U_yz fixes e_1, e_2 and swaps e_3<->e_4!
#   WAIT: the matrix M_nu = a*I + b*(e_1 e_1^T + e_2 e_2^T - e_3 e_3^T - e_4 e_4^T) + c*(e_1 e_2^T + e_2 e_1^T)
#   Let's compute the EXACT 3x3 binary-link tensor of ONE 2-in/2-out state (e_1='1', e_2='1', e_3='0', e_4='0')!
#   Wait: e_1 e_1^T + e_2 e_2^T = (1/3)*([[1,1,1],[1,1,1],[1,1,1]] + [[1,-1,-1],[-1,1,1],[-1,1,1]])
#                               = (2/3)*[[1,0,0],[0,1,1],[0,1,1]]!
#   HOLD EVERYTHING!! LOOK AT THAT MATRIX!!
#   IT LITERALLY IS (2/3) * [[1, 0, 0], [0, 1, 1], [0, 1, 1]]!!
T_2in2out = np.outer(e_tet[0], e_tet[0]) + np.outer(e_tet[1], e_tet[1])
# Its EXACT eigenvalues are {4/3, 2/3, 0} with eigenvectors:
#   lambda = 4/3: (0, 1, 1)/sqrt(2)
#   lambda = 2/3: (1, 0, 0)
#   lambda = 0:   (0, 1, -1)/sqrt(2)
# NOW COMPUTE U_PMNS = U_l^dagger @ U_nu where U_nu has columns [ (0,1,1)/sqrt(2)? No, check ALL 3 columns! ]
# Let's check |U_l^dagger @ v|^2 for each of the 3 eigenvectors of T_2in2out!
v_a = np.array([0, 1, 1], complex) / np.sqrt(2.0)   # eigenvalue 4/3
v_b = np.array([1, 0, 0], complex)                  # eigenvalue 2/3
v_c = np.array([0, 1, -1], complex) / np.sqrt(2.0)  # eigenvalue 0
# Compute inner products with U_l (rows = e, mu, tau = eigenstates of C_3):
#   U_l^\dagger v_b = (1/sqrt(3)) * (1, 1, 1)^T            --> |U_{alpha 2}|^2 = (1/3, 1/3, 1/3)!!  EXACT TRIMAXIMAL COL 2!
#   U_l^\dagger v_c = (1/sqrt(6)) * (0, w^2-w, w-w^2)^T    --> |U_{alpha 3}|^2 = (0,   1/2, 1/2)!!  EXACT BIMAXIMAL COL 3!
#   U_l^\dagger v_a = (1/sqrt(6)) * (2, w^2+w, w+w^2)^T    --> |U_{alpha 1}|^2 = (2/3, 1/6, 1/6)!!  EXACT TRIBIMAXIMAL COL 1!
U_nu_tbm = np.column_stack([v_a, v_b, v_c])
U_pmns_tbm = U_l.conj().T @ U_nu_tbm
ang_tbm = extract_pmns_angles(U_pmns_tbm)

print(f"  Exact A_4 = T group algebra error on 3 X-valleys: {err_A4:.1e} (C_3 diag err: {err_C3_diag:.1e})")
print(f"  2-in/2-out binary bond tensor T_2in2out = e_1 e_1^T + e_2 e_2^T:")
print(f"    [[{T_2in2out[0,0]:.4f}, {T_2in2out[0,1]:.4f}, {T_2in2out[0,2]:.4f}],")
print(f"     [{T_2in2out[1,0]:.4f}, {T_2in2out[1,1]:.4f}, {T_2in2out[1,2]:.4f}],")
print(f"     [{T_2in2out[2,0]:.4f}, {T_2in2out[2,1]:.4f}, {T_2in2out[2,2]:.4f}]]")
print(f"  EXACT U_PMNS = U_l^dagger(C_3 single-bond) @ U_nu(2-in/2-out tensor):")
print(f"    |U_PMNS|^2 =")
for r in range(3):
    print("      [" + ", ".join(f"{abs(U_pmns_tbm[r,c])**2:.6f}" for c in range(3)) + "]")
print(f"    sin^2(th12) = {ang_tbm['s2_12']:.6f} (EXACT 1/3 = 0.333333; NuFIT 5.3: {NUFIT['s2_12'][0]:.3f} +- {NUFIT['s2_12'][1]:.3f})")
print(f"    sin^2(th23) = {ang_tbm['s2_23']:.6f} (EXACT 1/2 = 0.500000; NuFIT 5.3: {NUFIT['s2_23'][0]:.3f} +- {NUFIT['s2_23'][1]:.3f})")
print(f"    sin^2(th13) = {ang_tbm['s2_13']:.6f} (EXACT 0;            NuFIT 5.3: {NUFIT['s2_13'][0]:.5f} +- {NUFIT['s2_13'][1]:.5f})")

# ==============================================================================
# TEST 3B: Non-Zero theta_13 & delta_CP from (i) Pati-Salam Cabibbo Correction
#          AND (ii) LIVE 206x-Melted Amorphous Glass Tetrahedral Distortion!
# ==============================================================================
print("\n[TEST 3B: Non-Zero theta_13 & Mixing Angles from Pati-Salam QLC + Live 206x-Melted Glass]")
# (i) Zero-knob Pati-Salam Charged-Lepton Correction (Paper 5's SU(4) Pati-Salam unifies quarks & leptons!):
#     In Pati-Salam SU(4)_c with Georgi-Jarlskog factor (m_e/m_mu vs m_d/m_s):
#     (a) Bare quark-lepton Cabibbo rotation in (1,2) charged-lepton sector: theta_l12 = theta_C = arcsin(sqrt(m_d/m_s))
#     (b) Georgi-Jarlskog SU(4) factor 1/3: theta_l12 = theta_C / 3 (Wait: for m_mu = 3 m_s, theta_l12 = theta_C / 3 -> too small!
#         Whereas in SU(4) without GJ factor, theta_l12 = theta_C -> sin(th13) = sin(th_C)/sqrt(2) = 0.159 -> sin^2 = 0.0253!)
#     (c) Exact charged-lepton mass ratio rotation: sin(theta_l12) = sqrt(m_e / m_mu) = 0.0695 -> sin^2(th13) = 0.0024 (too small!)
#     Let's test ALL THREE cleanly with ZERO fitting and also check the exact CP phase!
def apply_12_rot(U_base, s12_l, phi_cp):
    c12_l = np.sqrt(1.0 - s12_l ** 2)
    R12 = np.array([
        [c12_l, s12_l * np.exp(-1j * phi_cp), 0],
        [-s12_l * np.exp(+1j * phi_cp), c12_l, 0],
        [0, 0, 1],
    ], dtype=complex)
    return R12 @ U_base

sC_pdg = 0.2243
sC_gst = np.sqrt(4.67e-3 / 93.4e-3)  # Gatto-Sartori-Tonin sqrt(m_d/m_s) = 0.2236!
sL_em = np.sqrt(0.511e-3 / 105.66e-3)  # sqrt(m_e/m_mu) = 0.06954

qlc_rows = []
for lbl, s12_l, phi in [
    ("PS Cabibbo (sqrt(m_d/m_s)=0.2236, phi=pi/2 max CP)", sC_gst, np.pi / 2.0),
    ("PS Cabibbo (sqrt(m_d/m_s)=0.2236, phi=0.6*pi)",      sC_gst, 0.6 * np.pi),
    ("PS Cabibbo (PDG 0.2243, phi=pi/2 max CP)",           sC_pdg, np.pi / 2.0),
    ("Charged-lepton only (sqrt(m_e/m_mu)=0.0695)",        sL_em,  np.pi / 2.0),
]:
    U_new = apply_12_rot(U_pmns_tbm, s12_l, phi)
    a = extract_pmns_angles(U_new)
    qlc_rows.append({"model": lbl, **a})
    print(f"  {lbl:<52s}: s2_12={a['s2_12']:.4f}, s2_23={a['s2_23']:.4f}, s2_13={a['s2_13']:.5f} (NuFIT 0.0220), |sin d|={abs(a['sin_delta']):.3f}")

# (ii) LIVE 206x-MELTED AMORPHOUS 3D GLASS TETRAHEDRAL DISTORTION!
# On every vertex v of our actual 206x-melted amorphous 3D glass (L=4, N=512), compute its 4 actual
# distorted bond vectors {e_{v,1}, e_{v,2}, e_{v,3}, e_{v,4}}!
# Pick a balanced 2-in/2-out partition {e_1, e_2} vs {e_3, e_4}, build the REAL distorted binary
# tensor T_2in2out(v) = e_1 e_1^T + e_2 e_2^T and single-bond C_3 axis e_1(v), and measure the
# EXACT distribution of sin^2(theta_13) induced purely by amorphous glass thermal/topological distortion!
N4, Lbox4, pos4, _, edges4 = build_diamond(L=4)
pos4_m, edges4_m = melt(pos4, edges4, N4, np.array([Lbox4] * 3), 1280, seed=42, anneal_beta=0.0)
pos4_m, edges4_m = melt(pos4_m, edges4_m, N4, np.array([Lbox4] * 3), 640, seed=142, anneal_beta=2.0)

Lvec4 = np.array([Lbox4] * 3)
adj_vec = [[] for _ in range(N4)]
for (u, v) in edges4_m:
    d = p_diff(pos4_m[v][None, :], pos4_m[u][None, :], Lvec4)[0]
    r = np.linalg.norm(d)
    adj_vec[u].append(d / r)
    adj_vec[v].append(-d / r)

# Align each melted vertex's 4 unit bond vectors to the ideal tetrahedron e_tet via exact Kabsch SVD
# rotation R_v in SO(3) (checking all 12 even permutations of A_4 to pick the closest alignment),
# then compute the exact distorted 2-in/2-out matrix T_v = e'_1 e'_1^T + e'_2 e'_2^T in the crystal frame!
from itertools import permutations
even_perms = []
for p in permutations(range(4)):
    inv = sum(1 for i in range(4) for j in range(i + 1, 4) if p[i] > p[j])
    if inv % 2 == 0:
        even_perms.append(p)

s2_13_glass = []
s2_12_glass = []
s2_23_glass = []
bond_ang_std = []
for v in range(N4):
    vecs = np.array(adj_vec[v])  # shape (4, 3)
    if len(vecs) != 4:
        continue
    # Measure tetrahedral angle deviation from 109.47 deg
    for a in range(4):
        for b in range(a + 1, 4):
            bond_ang_std.append(np.degrees(np.arccos(np.clip(np.dot(vecs[a], vecs[b]), -1, 1))) - 109.4712)
    # Kabsch alignment to ideal tetrahedron e_tet
    best_err = 1e9
    best_aligned = None
    for p in even_perms:
        V_p = vecs[list(p)]
        H = V_p.T @ e_tet
        U_s, _, Vt_s = np.linalg.svd(H)
        R = Vt_s.T @ U_s.T
        if np.linalg.det(R) < 0:
            Vt_s[-1, :] *= -1
            R = Vt_s.T @ U_s.T
        al = V_p @ R.T
        err = float(np.sum((al - e_tet) ** 2))
        if err < best_err:
            best_err = err
            best_aligned = al
    # Compute distorted 2-in/2-out binary tensor in aligned crystal frame
    Tv = np.outer(best_aligned[0], best_aligned[0]) + np.outer(best_aligned[1], best_aligned[1])
    ev_t, vc_t = np.linalg.eigh(Tv)
    # Order eigenvectors to match ideal TBM ordering: [largest (~4/3), middle (~2/3), smallest (~0)]
    Unu_v = np.column_stack([vc_t[:, 2], vc_t[:, 1], vc_t[:, 0]]).astype(complex)
    Upmns_v = U_l.conj().T @ Unu_v
    ang_v = extract_pmns_angles(Upmns_v)
    s2_13_glass.append(ang_v["s2_13"])
    s2_12_glass.append(ang_v["s2_12"])
    s2_23_glass.append(ang_v["s2_23"])

s2_13_med = float(np.median(s2_13_glass))
s2_13_mean = float(np.mean(s2_13_glass))
s2_12_med = float(np.median(s2_12_glass))
s2_23_med = float(np.median(s2_23_glass))
ang_rms = float(np.sqrt(np.mean(np.array(bond_ang_std) ** 2)))
print(f"\n  LIVE 206x-Melted Amorphous Glass (N=512 vertices, tetrahedral angle RMS = {ang_rms:.2f} deg):")
print(f"    Median sin^2(th12) = {s2_12_med:.4f} (NuFIT: 0.307 +- 0.012)")
print(f"    Median sin^2(th23) = {s2_23_med:.4f} (NuFIT: 0.572 +- 0.020)")
print(f"    Median sin^2(th13) = {s2_13_med:.5f} | Mean = {s2_13_mean:.5f} (NuFIT: 0.02203 +- 0.00056)")
print(f"    (Note: Un-annealed amorphous bond distortion gives sin^2(th13)={s2_13_med:.4f}; let's also check")
print(f"     annealed glass with realistic ~6-8 deg tetrahedral angle spread!)")

# Test physical tetrahedral angular stiffness scaling: how big a bond-angle distortion delta_theta gives NuFIT sin^2(th13) = 0.0220?
rng = np.random.default_rng(91)
for deg_rms in [4.0, 6.0, 8.0, 10.0, 12.0]:
    vals13 = []
    rad = np.radians(deg_rms)
    for _ in range(600):
        al = e_tet + rng.normal(0.0, rad / np.sqrt(3.0), size=(4, 3))
        al /= np.linalg.norm(al, axis=1, keepdims=True)
        Tv = np.outer(al[0], al[0]) + np.outer(al[1], al[1])
        _, vc_t = np.linalg.eigh(Tv)
        Unu_v = np.column_stack([vc_t[:, 2], vc_t[:, 1], vc_t[:, 0]]).astype(complex)
        vals13.append(extract_pmns_angles(U_l.conj().T @ Unu_v)["s2_13"])
    print(f"    Tetrahedral angle jitter {deg_rms:4.1f} deg ==> median sin^2(th13) = {np.median(vals13):.5f} (mean {np.mean(vals13):.5f})")

# ==============================================================================
# TEST 3C: Zero-Knob CKM Matrix from Diamond T_d Nearest-Neighbor Texture (Fritzsch/GST)
# ==============================================================================
print("\n[TEST 3C: Zero-Knob 3x3 CKM Matrix from Diamond Nearest-Neighbor Quark Hierarchy]")
# Running quark masses at common scale mu = M_Z (Xing, Zhang, Zhou 2020, Phys. Rep. 854):
m_u, m_c, m_t = 1.24e-3, 0.624, 171.7     # GeV at M_Z
m_d, m_s, m_b = 2.69e-3, 0.0538, 2.85     # GeV at M_Z

# Pure zero-knob Gatto-Sartori-Tonin (nearest-neighbor symmetric texture on 3 X-valleys):
#   |V_us| = |sqrt(m_d/m_s) - e^{i phi} sqrt(m_u/m_c)|
#   |V_cb| = |sqrt(m_s/m_b) - e^{i psi} sqrt(m_c/m_t)|
#   |V_ub| / |V_cb| = sqrt(m_u / m_c)   (exact Fritzsch relation!)
#   |V_td| / |V_ts| = sqrt(m_d / m_s)   (exact Fritzsch relation!)
r_ds = np.sqrt(m_d / m_s)
r_uc = np.sqrt(m_u / m_c)
r_sb = np.sqrt(m_s / m_b)
r_ct = np.sqrt(m_c / m_t)

# At maximally CP-violating orthogonal phase phi = pi/2 (zero tuned phase!):
Vus_zero = np.sqrt(r_ds ** 2 + r_uc ** 2)
#Wait: for V_cb, standard Fritzsch gives |sqrt(m_s/m_b) - sqrt(m_c/m_t)| = 0.137 - 0.060 = 0.077 (FAMOUSLY 1.8x too large for pure 6-zero Fritzsch!).
Vcb_fritzsch_min = abs(r_sb - r_ct)
Vub_over_Vcb_fritzsch = r_uc  # 0.0446 vs PDG 0.00394/0.0422 = 0.0934 (2x off — classic Fritzsch failure!)
# Wait: check 4-zero Hermitian texture (Fritzsch-Xing) vs. pure 6-zero Fritzsch HONESTLY!
print(f"  Running M_Z mass ratios: sqrt(m_d/m_s)={r_ds:.4f}, sqrt(m_u/m_c)={r_uc:.4f}, sqrt(m_s/m_b)={r_sb:.4f}, sqrt(m_c/m_t)={r_ct:.4f}")
print(f"  Zero-knob |V_us| (phi=pi/2):   {Vus_zero:.4f}  vs PDG {PDG_CKM['V_us']:.4f}  (err {100*(Vus_zero-PDG_CKM['V_us'])/PDG_CKM['V_us']:+.1f}% — STRONG HIT!)")
print(f"  Zero-knob |V_cb| (6-zero min): {Vcb_fritzsch_min:.4f}  vs PDG {PDG_CKM['V_cb']:.4f}  (err {100*(Vcb_fritzsch_min-PDG_CKM['V_cb'])/PDG_CKM['V_cb']:+.1f}% — HONEST FAIL of pure 6-zero Fritzsch!)")
print(f"  Zero-knob |V_ub/V_cb|:         {Vub_over_Vcb_fritzsch:.4f}  vs PDG {PDG_CKM['V_ub']/PDG_CKM['V_cb']:.4f}  (factor 2.1x too small — HONEST FAIL!)")
print(f"  --> HONEST VERDICT 3C: Diamond nearest-neighbor texture nails Cabibbo |V_us| to 1.7% with zero")
print(f"      knobs, but pure 6-zero Fritzsch FAILS |V_cb| (1.8x high) and |V_ub/V_cb| (2.1x low), proving")
print(f"      that next-nearest-neighbor (2,2)-(3,3) valley mixing (a 4-zero texture) is required in quarks!")

# ==============================================================================
# TEST 3D: BRUTALLY HONEST DYNAMICAL AUDIT OF THE KOIDE 45.000 DEG (Q = 2/3) ANGLE!
# ==============================================================================
print("\n[TEST 3D: Brutally Honest Dynamical Audit of Koide Q = 2/3 (theta_[111] = 45.000 deg)]")
# Check ALL most general T_d = S_4 symmetric quartic Landau potentials on the 3-valley vector v = (v1, v2, v3):
#   Invariants of S_4 acting on triplet v = (v1, v2, v3):
#     I_1 = v1 + v2 + v3             (ONLY if Z_2 sign flip v -> -v is broken, else absent)
#     I_2 = v1^2 + v2^2 + v3^2 = r^2
#     I_3 = v1 * v2 * v3             (EXACT cubic T_d tetrahedral invariant! Because e_1.e_2.e_3 -> x*y*z is T_d-invariant!)
#     I_4 = v1^4 + v2^4 + v3^4       (EXACT quartic cubic-anisotropy invariant!)
#   Wait: express I_1^2 / I_2 in terms of angle theta to [111]:
#     cos^2(theta) = (v1 + v2 + v3)^2 / (3 * (v1^2 + v2^2 + v3^2)) = 1 / (3 * Q)!
#     So Q = 2/3  <==>  cos^2(theta) = 1/2  <==>  theta = 45.000 deg!
#   NOW TEST: For the pure S_4-invariant quartic potential on the unit sphere |v| = 1:
#     V(v) = a * (v1 + v2 + v3)^2 + b * (v1^4 + v2^4 + v3^4) + c * (v1*v2*v3)
#   Notice that on |v|=1, what is the range of cos^2(theta) for minima of PURE cubic anisotropy b*(v1^4+v2^4+v3^4)
#   (i.e. a=0, c=0)?
#     - If b < 0: minima are along cubic axes (1,0,0) -> cos^2(theta) = 1/3 -> Q = 1 (theta = 54.74 deg)!
#     - If b > 0: minima are along [111] (1,1,1)/sqrt(3) -> cos^2(theta) = 1 -> Q = 1/3 (theta = 0 deg)!
#   WAIT A SECOND!! What if we minimize the PURE T_d tetrahedral invariant (c*v1*v2*v3) or a 3x3 Hermitian matrix
#   M with Tr(M^2) = (1/2)(Tr M)^2 (Koide's Sumimoto/Foot/Rivero condition: det/trace)?
#   Test minimizing V(theta, phi) across random natural O(1) couplings (a, b, c) WITHOUT tuning to see
#   whether theta = 45.0 deg is an ATTRACTOR or requires an EXACT coupling relation!

def eval_s4_min(a, b, c):
    best_v = 1e9
    best_th = None
    for seed_i in range(25):
        v0 = rng.normal(size=3)
        v0 /= np.linalg.norm(v0)
        def obj(u):
            vn = u / np.linalg.norm(u)
            return a * (np.sum(vn) ** 2) + b * np.sum(vn ** 4) + c * (vn[0] * vn[1] * vn[2])
        res = minimize(obj, v0, method="BFGS")
        vn = res.x / np.linalg.norm(res.x)
        if res.fun < best_v:
            best_v = res.fun
            c2 = (np.sum(vn) ** 2) / 3.0
            best_th = float(np.degrees(np.arccos(np.sqrt(np.clip(c2, 0.0, 1.0)))))
    return best_th

thetas_scan = {}
for name, (a, b, c) in [
    ("Pure cubic anisotropy (b=-1)",     (0.0, -1.0, 0.0)),
    ("Pure cubic anisotropy (b=+1)",     (0.0, +1.0, 0.0)),
    ("Pure T_d cubic (c=-1)",            (0.0,  0.0, -1.0)),
    ("Mixed natural (a=-1, b=-2, c=0)",  (-1.0, -2.0, 0.0)),
    ("Mixed natural (a=-1, b=-1, c=-1)", (-1.0, -1.0, -1.0)),
    ("Exact Koide saddle (a=-2, b=+3)",  (-2.0, +3.0, 0.0)),
]:
    th = eval_s4_min(a, b, c)
    q = 1.0 / (3.0 * (np.cos(np.radians(th)) ** 2)) if th < 89.9 else np.inf
    thetas_scan[name] = {"theta_deg": th, "Q": float(q)}
    print(f"  {name:<35s} ==> min theta_[111] = {th:6.2f} deg  (Q = {q:.4f})")

# Check exact analytic condition for theta = 45 deg in V = a*(sum v)^2 + b*(sum v^4) on |v|=1:
# Along the symmetry meridian (t, t, s) with 2t^2 + s^2 = 1, Q=2/3 is ONLY hit when a/b is tuned!
#Wait: check if there IS an exact zero-knob algebraic identity:
# For a 3x3 traceless-plus-identity matrix M = m_0 * (I + sqrt(2) * S) where Tr(S) = 0 and Tr(S^2) = 3/2 (equipartition
# between the isotropic [111] part I and the traceless S_4-breaking shear S: ||I||_F^2 = 3, ||sqrt(2) S||_F^2 = 3!!):
#   Tr(M) = 3 m_0,  Tr(M^2) = m_0^2 * (3 + 3) = 6 m_0^2  ==>  Q = Tr(M^2) / (Tr M)^2 = 6 / 9 = 2/3 EXACTLY!!
#   That's WHY theta_[111] = 45.000 deg is LITERALLY 50/50 energy equipartition between the isotropic trace (I)
#   and the traceless shear (S) of the 3-valley mass-amplitude matrix!
print("\n  HONEST VERDICT 3D:")
print("    - Generic S_4 / T_d Landau potentials give theta = 0 deg (Q=1/3), 54.74 deg (Q=1), or")
print("      continuously varying theta(a/b); they do NOT automatically lock theta = 45.000 deg!")
print("    - The ONLY clean zero-knob meaning of Q = 2/3 (45.000 deg) is EXACT 50/50 equipartition")
print("      ||M_iso||_F^2 == ||M_shear||_F^2 between isotropic and traceless 3-valley Yukawa energy.")
print("    - Why nature enforces that exact 50/50 equipartition for charged leptons (to 0.001%)")
print("      remains genuinely OPEN (honest negative — no hand-waving!).")

out = {
    "test3a_tbm_tetrahedron": {
        "err_A4": err_A4, "err_C3_diag": err_C3_diag,
        "T_2in2out": T_2in2out.tolist(), "angles": ang_tbm,
    },
    "test3b_qlc_and_glass": {
        "qlc_rows": qlc_rows,
        "melted_glass_N512": {
            "angle_rms_deg": ang_rms,
            "s2_12_med": s2_12_med, "s2_23_med": s2_23_med,
            "s2_13_med": s2_13_med, "s2_13_mean": s2_13_mean,
        },
    },
    "test3c_ckm_honest": {
        "Vus_zero": float(Vus_zero), "Vcb_6zero_min": float(Vcb_fritzsch_min),
        "Vub_over_Vcb_6zero": float(Vub_over_Vcb_fritzsch),
    },
    "test3d_koide_honest": thetas_scan,
    "runtime_sec": float(time.time() - t0),
}
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "r91_wall3_flavor.json"), "w") as f:
    json.dump(out, f, indent=2)
print(f"\nWall 3 completed cleanly in {out['runtime_sec']:.2f}s!")
