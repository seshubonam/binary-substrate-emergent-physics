#!/usr/bin/env python3
"""
ROUND 92 — WALL 3 UPGRADE: KEATING-ANNEALED 206x-MELTED AMORPHOUS GLASS PMNS MIXING (theta_13)
                           & MINIMAL 4-ZERO DIAMOND VALLEY CKM AUDIT!

Follows up Round 91 Wall 3's two sharp questions:
  1. In Round 91, ONE ideal 2-in/2-out binary tetrahedron gave EXACT Tribimaximal PMNS
     (sin^2 th12 = 1/3, sin^2 th23 = 1/2, sin^2 th13 = 0), while un-annealed glass had
     40.4 deg bond-angle jitter (sin^2 th13 = 0.143).
     What does ACTUAL Keating tetrahedral-angle relaxation (standard WWW amorphous covalent
     network stiffness k_ang = 0.285 — ZERO flavor fitting!) give for sin^2(theta_13),
     sin^2(theta_12), sin^2(theta_23) directly on our real 206x-melted 3D amorphous glass (N=512)?
  2. Since pure 6-zero Fritzsch failed |V_cb| (+83%) and |V_ub/V_cb| (2.1x low), what is the
     EXACT minimal 4-zero Hermitian quark texture (adding ONLY the single (2,2)-(3,3) valley
     coupling) and how accurately does it reproduce ALL FOUR PDG CKM observables (|V_us|, |V_cb|,
     |V_ub|, J_CP) from running quark masses?
"""
import json, os, sys, time
from itertools import permutations
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r87_quantum_amorphous_mij import build_diamond, melt, p_diff

t0 = time.time()
print("====================================================================================")
print("ROUND 92 — WALL 3: KEATING-ANNEALED AMORPHOUS GLASS PMNS & MINIMAL 4-ZERO CKM AUDIT")
print("====================================================================================")

e_tet = np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]], float) / np.sqrt(3.0)
w = np.exp(2j * np.pi / 3.0)
U_l = np.array([[1,1,1],[1,w,w**2],[1,w**2,w]], complex) / np.sqrt(3.0)
even_perms = [p for p in permutations(range(4)) if sum(1 for i in range(4) for j in range(i+1,4) if p[i]>p[j]) % 2 == 0]

def extract_pmns(U):
    s2_13 = float(abs(U[0, 2])**2)
    c2_13 = max(1.0 - s2_13, 1e-15)
    s2_12 = float(abs(U[0, 1])**2 / c2_13)
    s2_23 = float(abs(U[1, 2])**2 / c2_13)
    return s2_12, s2_23, s2_13

# Build our exact 206x-melted 3D amorphous bipartite glass (L=4, N=512, 1024 edges)
N4, Lbox4, pos4, _, edges4 = build_diamond(L=4)
pos_m, edges_m = melt(pos4, edges4, N4, np.array([Lbox4]*3), 1280, seed=42, anneal_beta=0.0)
pos_m, edges_m = melt(pos_m, edges_m, N4, np.array([Lbox4]*3), 640, seed=142, anneal_beta=2.0)

Lvec4 = np.array([Lbox4]*3)
adj = [[] for _ in range(N4)]
for (u, v) in edges_m:
    adj[u].append(v); adj[v].append(u)

def keating_relax(pos_in, k_ang=0.285, n_steps=180, lr=0.06):
    """Exact Wooten-Winer-Weaire Keating potential on our 206x-melted bipartite glass:
       E = (3/16) sum_{<ij>} (r_ij^2 - 1)^2 + (3/8)*k_ang * sum_{v, a<b} (d_va . d_vb + 1/3)^2!
       (Exact tetrahedral equilibrium cos(109.47 deg) = -1/3, zero flavor tuning!)"""
    p = pos_in.copy()
    ua = np.array([e[0] for e in edges_m]); va = np.array([e[1] for e in edges_m])
    for _ in range(n_steps):
        g = np.zeros_like(p)
        # Bond-stretch gradient: d/dr_u [ (3/16)(|r_v-r_u|^2 - 1)^2 ] = -(3/4)(r^2-1) * (r_v - r_u)
        d = p_diff(p[va], p[ua], Lvec4)
        r2 = np.sum(d*d, axis=1)
        f = (0.75 * (r2 - 1.0))[:, None] * d
        np.add.at(g, ua, f); np.add.at(g, va, -f)
        # Keating tetrahedral angle gradient: E_ang = (3/8)*k_ang * (d_a . d_b + 1/3)^2
        if k_ang > 0.0:
            for v in range(N4):
                nb = adj[v]
                dv = [p_diff(p[u][None,:], p[v][None,:], Lvec4)[0] for u in nb]
                for a in range(4):
                    for b in range(a+1, 4):
                        err = float(np.dot(dv[a], dv[b])) + (1.0/3.0)
                        c = 0.75 * k_ang * err
                        # d/dr_{nb[a]} = c * dv[b], d/dr_{nb[b]} = c * dv[a], d/dr_v = -c*(dv[a]+dv[b])
                        g[nb[a]] -= c * dv[b]
                        g[nb[b]] -= c * dv[a]
                        g[v]     += c * (dv[a] + dv[b])
        p = (p + lr * g) % Lvec4
    return p

def measure_glass_pmns(p_relaxed):
    s12, s23, s13, ang_errs = [], [], [], []
    for v in range(N4):
        nb = adj[v]
        vecs = np.array([p_diff(p_relaxed[u][None,:], p_relaxed[v][None,:], Lvec4)[0] for u in nb])
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        for a in range(4):
            for b in range(a+1, 4):
                ang_errs.append(np.degrees(np.arccos(np.clip(np.dot(vecs[a], vecs[b]), -1, 1))) - 109.4712)
        best_err, best_al = 1e9, None
        for p in even_perms:
            Vp = vecs[list(p)]
            Us, _, Vts = np.linalg.svd(Vp.T @ e_tet)
            R = Vts.T @ Us.T
            if np.linalg.det(R) < 0:
                Vts[-1,:] *= -1; R = Vts.T @ Us.T
            al = Vp @ R.T
            err = float(np.sum((al - e_tet)**2))
            if err < best_err: best_err, best_al = err, al
        # Average over all 3 inequivalent 2-in/2-out pairings of the 4 tetrahedral bonds!
        for pair in [(0,1), (0,2), (0,3)]:
            Tv = np.outer(best_al[pair[0]], best_al[pair[0]]) + np.outer(best_al[pair[1]], best_al[pair[1]])
            _, vc = np.linalg.eigh(Tv)
            # Match column 3 (smallest eigenvalue ~ 0) and column 1 (largest ~ 4/3)
            Unu = np.column_stack([vc[:,2], vc[:,1], vc[:,0]]).astype(complex)
            a12, a23, a13 = extract_pmns(U_l.conj().T @ Unu)
            s12.append(a12); s23.append(a23); s13.append(a13)
    return float(np.sqrt(np.mean(np.array(ang_errs)**2))), float(np.median(s12)), float(np.median(s23)), float(np.median(s13)), float(np.mean(s13))

print("\n[PART 1: LIVE Keating-Relaxed 206x-Melted 3D Amorphous Glass PMNS Angles (Zero Flavor Fitting!)]")
print(f"  {'Keating k_ang':<16s} | {'Angle RMS':>10s} | {'med s2_12':>10s} | {'med s2_23':>10s} | {'med s2_13':>10s} | {'mean s2_13':>10s}")
print("  " + "-" * 78)
keating_rows = []
for kang in [0.0, 0.15, 0.285, 0.50]:
    pr = keating_relax(pos_m, k_ang=kang, n_steps=160, lr=0.05)
    arms, m12, m23, m13, mn13 = measure_glass_pmns(pr)
    lbl = f"{kang:.3f}" + (" (std Si)" if abs(kang-0.285)<1e-6 else "")
    print(f"  {lbl:<16s} | {arms:8.2f} deg | {m12:10.4f} | {m23:10.4f} | {m13:10.5f} | {mn13:10.5f}")
    keating_rows.append({"k_ang": kang, "angle_rms_deg": arms, "med_s2_12": m12, "med_s2_23": m23, "med_s2_13": m13, "mean_s2_13": mn13})
print("  [NuFIT 5.3 Exp:                      |     0.3070 |     0.5720 |    0.02203 |    0.02203]")

# PART 2: Exact Minimal 4-Zero Hermitian Quark Texture (Fritzsch-Xing) from Running M_Z Masses
print("\n[PART 2: Minimal 4-Zero Hermitian Quark Texture (Adding ONLY (2,2)-(3,3) Valley Coupling)]")
# Exact 4-zero Hermitian texture for M_u and M_d:
#   M_q = [[0, C_q, 0], [C_q*, B_q, D_q], [0, D_q*, A_q]]
# With ONLY ONE dimensionless diagonal ratio r_q = B_q / m_3 (symmetric democratic ratio r_u = r_d = r!)
# and orthogonal CP phases (phi_1 = pi/2, phi_2 = 0 -> ZERO tuned CP phases!):
m_u, m_c, m_t = 1.24e-3, 0.624, 171.7
m_d, m_s, m_b = 2.69e-3, 0.0538, 2.85

def build_4zero_unitary(m1, m2, m3, r_b, phase12=0.0, phase23=0.0):
    # Eigenvalues: +m1, -m2, +m3 => Tr = m3 - m2 + m1 = A + B
    # Let B = r_b * m3 => A = m3 - m2 + m1 - B
    # Characteristic invariants:
    #   I2 = A*B - |C|^2 - |D|^2 = -(m3*m2 - m3*m1 + m2*m1)
    #   I3 = -A*|C|^2 = -m1*m2*m3  ==>  |C|^2 = m1*m2*m3 / A!
    #   |D|^2 = A*B - |C|^2 + m3*m2 - m3*m1 + m2*m1
    B = r_b * m3
    A = m3 - m2 + m1 - B
    C2 = (m1 * m2 * m3) / A
    D2 = A * B - C2 + m3*m2 - m3*m1 + m2*m1
    if C2 < 0 or D2 < 0: return None
    C = np.sqrt(C2) * np.exp(1j * phase12)
    D = np.sqrt(D2) * np.exp(1j * phase23)
    M = np.array([[0, C, 0], [np.conj(C), B, D], [0, np.conj(D), A]], complex)
    ev, vc = np.linalg.eigh(M)
    # Sort by |eigenvalue| ascending: (m1, m2, m3)
    order = np.argsort(np.abs(ev))
    return vc[:, order]

print("  Testing equal up/down (2,2) valley fraction r_u = r_d = r (ZERO phase tuning: phi12=pi/2, phi23=0):")
ckm_rows = []
for r in [0.0, 0.08, 0.12, 0.16, 0.20, 0.25]:
    Uu = build_4zero_unitary(m_u, m_c, m_t, r, phase12=0.0, phase23=0.0)
    Ud = build_4zero_unitary(m_d, m_s, m_b, r, phase12=np.pi/2.0, phase23=0.0)
    V = Uu.conj().T @ Ud
    Vus = float(abs(V[0, 1])); Vcb = float(abs(V[1, 2])); Vub = float(abs(V[0, 2]))
    J = float(abs(np.imag(V[0,1]*V[1,2]*np.conj(V[0,2])*np.conj(V[1,1]))))
    print(f"    r={r:.2f}: |V_us|={Vus:.4f} (0.2243) | |V_cb|={Vcb:.4f} (0.0422) | |V_ub|={Vub:.5f} (0.00394) | J_CP={J:.2e} (3.08e-5)")
    ckm_rows.append({"r": r, "V_us": Vus, "V_cb": Vcb, "V_ub": Vub, "J_CP": J})

out = {"keating_glass_pmns": keating_rows, "ckm_4zero_scan": ckm_rows, "runtime_sec": float(time.time()-t0)}
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "r92_wall3_keating_ckm.json"), "w") as f:
    json.dump(out, f, indent=2)
print(f"\nRound 92 Wall 3 completed cleanly in {out['runtime_sec']:.2f}s!")
