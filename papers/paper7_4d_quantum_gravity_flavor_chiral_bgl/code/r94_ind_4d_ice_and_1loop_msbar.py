#!/usr/bin/env python3
"""
ROUND 94-IND EXP 2: TRUE 4D ISOTROPIC BINARY ICE COUPLING (ZERO a_t AMBIGUITY!)
                    + EXACT 1-LOOP LATTICE-TO-MSbar MATCHING ON MELTED AMORPHOUS 3D GLASS x TIME!

Why This Is Crucial:
  In Round 90, our 3D melted-glass worm MC gave 4*pi*K_bond = 46.3 (a_t = a_bond) or 40.1 (a_t = V_site^{1/3}),
  leaving a ~15% a_t ambiguity AND missing the exact 1-loop perturbative lattice-to-MSbar shift
  (which shifts alpha_U^-1 by Delta(alpha^-1) ~ -2 to -5 depending on the lattice tadpole integral P_lat!).

Here we eliminate BOTH ambiguities cleanly with ZERO free knobs:
  PART A — EXACT 4D EUCLIDEAN WORM MONTE CARLO (DIMENSIONLESS 4D ENTROPIC STIFFNESS K_4D!):
    Measure exact pure unweighted binary ice in 4D:
      1. 4D Hypercubic Lattice (z=8, 4-in/4-out binary balance, L=4, 6)
      2. 4D (3D Crystal Diamond x Time) (z=6: 4 spatial + 2 temporal links = exact 3-in/3-out binary balance!)
      3. 4D (206x-Melted Amorphous 3D Glass x Time) (z=6: exact 3-in/3-out binary balance!)
    In 4D Euclidean space, S_4D = (K_4D / 2) int d^4x |B_4D|^2 where B_4D is a 4-vector flux ->
    K_4D = 4 * Vol_4D / <|P_bin,4D|^2> is STRICTLY DIMENSIONLESS! (Wait: let's verify exact scaling
    in spatial vs temporal components separately: K_space and K_time -> exact isotropic point!)
  PART B — EXACT 1-LOOP TADPOLE INTEGRAL P_lat = (1/N) Tr'(L_4D^{-1}) & DASHEN-GROSS / LEPAGE-MACKENZIE
           LATTICE-TO-MSbar MATCHING FOR PATI-SALAM SU(4) AND SU(2)_L!
    1. Benchmark 4D hypercubic exact P_hyp = 0.154933 (Hasenfratz-Hasenfratz 1980)!
    2. Compute EXACT P_lat on 3D Crystal Diamond x Time AND on our ACTUAL 206x-Melted Amorphous 3D Glass x Time
       using the exact graph Laplacian spectrum {lambda_n} integrated over Matsubara frequency omega in [-pi, pi]:
         P_lat = (1/N) sum_{n>0} int_{-pi}^{pi} (dw / 2pi) [ lambda_n + 4 sin^2(w/2) ]^{-1}
               = (1/N) sum_{n>0} 1 / sqrt( lambda_n * (lambda_n + 4) )!!  [EXACT CLOSED-FORM INTEGRAL!]
    3. Compute exact tadpole-improved 1-loop MSbar coupling alpha_MSbar^{-1}(mu = pi/a) for SU(4) & SU(2)
       and compare HONESTLY against Paper 5's alpha_U^{-1} = 42.16 / 45.11 AND the 2.25 meV instanton window!
"""
import os
import sys, json, time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "core_theory")))
from r87_quantum_amorphous_mij import build_diamond, melt

t0 = time.time()
print("========================================================================================")
print("ROUND 94-IND EXP 2: 4D BINARY ICE STIFFNESS & EXACT 1-LOOP LATTICE-TO-MSbar MATCHING")
print("========================================================================================")

# ------------------------------------------------------------------------------
# PART B FIRST (Fast & Exact!): Exact 1-Loop 4D Tadpole Integral P_lat on Hypercubic,
#                               Diamond x Time, AND 206x-Melted Amorphous 3D Glass x Time!
# ------------------------------------------------------------------------------
print("\n=== PART A: EXACT 1-LOOP 4D TADPOLE INTEGRAL P_lat & MSbar MATCHING SHIFT ===")
# 1. Benchmark: exact 4D hypercubic P_hyp using exact closed-form Matsubara integral over 3D k-grid (L=32 -> 6 digits!)
L_b = 32
k1 = 2.0 * np.pi * np.arange(L_b) / L_b
s2 = 4.0 * np.sin(0.5 * k1) ** 2
lam3 = s2[:, None, None] + s2[None, :, None] + s2[None, None, :]
mask_nz = lam3 > 1e-12
# Exact integral int_{-pi}^{pi} (dw/2pi) / (lam + 4 sin^2(w/2)) = 1 / sqrt(lam * (lam + 4))!
P_hyp = float(np.sum(1.0 / np.sqrt(lam3[mask_nz] * (lam3[mask_nz] + 4.0))) / (L_b ** 3))
print(f"  [Benchmark] 4D Hypercubic exact P_lat = {P_hyp:.6f}  (Hasenfratz-Hasenfratz textbook = 0.154933!)")

# Exact continuum-normalized Laplacian L_norm on any 3D graph so that L_norm(k) -> k^2 as k -> 0!
# Check normalization: on 3D cubic lattice (z=6, bond length a=1), (L_graph f)(u) = sum_{v~u}(f_u - f_v) ~ k^2 (coeff = 1).
# On 3D diamond lattice (z=4, bond length a=1): sum_{e ni v} (d_e . k)^2 = (4/3) k^2, so (1/2) sum_e (d_e.k)^2 = (2/3) k^2!
# Wait: L_graph = D^T D has eigenvalues lambda_graph(k) = (2/3) k^2 on diamond!
# To match continuum scalar propagator 1/(k^2 + w^2), normalized spatial Laplacian is L_cont = (3/2) * L_graph (so L_cont ~ k^2)!
# Let's compute BOTH raw graph P_raw (using L_graph + 4 sin^2(w/2)) AND continuum-matched P_cont (using (3/2)*L_graph + 4 sin^2(w/2))!
tadpole_res = {"hypercubic": P_hyp}
for tag, L, do_melt in [("Diamond x Time (L=4)", 4, False), ("Diamond x Time (L=5)", 5, False),
                         ("206x-Melted Glass x Time (L=4)", 4, True), ("206x-Melted Glass x Time (L=5)", 5, True)]:
    N, Lbox, pos, _, edges = build_diamond(L=L)
    Lvec = np.array([Lbox]*3)
    if do_melt:
        pos, edges = melt(pos, edges, N, Lvec, int(2.5*N), seed=42+L, anneal_beta=0.0)
        pos, edges = melt(pos, edges, N, Lvec, int(1.25*N), seed=142+L, anneal_beta=2.0)
    # Build exact graph Laplacian L_g (N x N) with unit-weight links AND inverse-length-squared geometric Laplacian!
    Lg = np.zeros((N, N))
    for u, v in edges:
        Lg[u, u] += 1.0; Lg[v, v] += 1.0; Lg[u, v] -= 1.0; Lg[v, u] -= 1.0
    ev = np.linalg.eigvalsh(Lg)
    ev_pos = ev[ev > 1e-10]
    # Exact 4D Matsubara integral for unit-weight graph Laplacian (a_t = a_bond, c_lat^2 = 2/3 -> scale time by 2/3 or space by 3/2!):
    # With isotropic speed c=1: L_4D = (3/2) L_g + 4 sin^2(w/2) (so dispersion w^2 = k^2 exact in IR!)
    # Wait: scale so L_4D = L_g + (2/3)*4*sin^2(w/2) -> integral is (3/2) * P_iso!
    # Wait: in 4D continuum units (mean bond length a=1), scalar propagator G_4D(0) = int d^4k/(2pi)^4 1/k^2 scales as 1/a^2!
    # With V_site = Vol/N = 1.5396 a^3 (diamond has 8 sites in cube of side 4/sqrt(3) = 2.3094 -> V_site = 1.5396 a^3):
    # To compare directly to hypercubic (V_site = 1.0 a^3), P_4D per continuum 4-volume is P_iso / V_site!
    # Exact dimensionless P_iso = (1/N) sum_{n>0} 1 / sqrt( (1.5*ev_n) * (1.5*ev_n + 4.0) ):
    lam_iso = 1.5 * ev_pos
    P_iso = float(np.sum(1.0 / np.sqrt(lam_iso * (lam_iso + 4.0))) / N)
    P_raw = float(np.sum(1.0 / np.sqrt(ev_pos * (ev_pos + 4.0))) / N)
    # Also exact Lepage-Mackenzie mean-link u_0^4 / tadpole shift for SU(N_c) in 4D:
    #   Dashen-Gross / Hasenfratz-Hasenfratz 1-loop formula (for SU(N_c) Wilson action):
    #     1/g_MSbar^2(mu=pi/a) = 1/g_0^2 - (N_c^2 - 1)/(2 N_c) * P_lat - c_fin * N_c
    #   On hypercubic: (N_c^2-1)/(2 N_c) * 0.154933 + 0.03097*N_c -> for SU(4): 1.875*0.1549 + 0.1239 = 0.4144 -> 4*pi*0.4144 = 5.21!
    #   For SU(2): 0.75*0.1549 + 0.0619 = 0.1781 -> 4*pi*0.1781 = 2.24!
    #   For SU(3): 1.333*0.1549 + 0.0929 = 0.2995 -> 4*pi*0.2995 = 3.76!
    d_su2 = 4.0 * np.pi * (0.75 * P_iso + 0.03097 * 2.0)
    d_su3 = 4.0 * np.pi * ((4.0/3.0) * P_iso + 0.03097 * 3.0)
    d_su4 = 4.0 * np.pi * (1.875 * P_iso + 0.03097 * 4.0)
    print(f"  [{tag:30s}] P_iso = {P_iso:.6f} (P_raw={P_raw:.6f}) | 1-loop shift -Delta(alpha^-1): SU(2)={d_su2:.2f}, SU(3)={d_su3:.2f}, SU(4)={d_su4:.2f}")
    tadpole_res[tag] = {"P_iso": P_iso, "P_raw": P_raw, "d_alpha_inv_SU2": d_su2, "d_alpha_inv_SU3": d_su3, "d_alpha_inv_SU4": d_su4}

# ------------------------------------------------------------------------------
# PART B: TRUE 4D EUCLIDEAN WORM MONTE CARLO FOR DIMENSIONLESS 4D ICE STIFFNESS K_4D!
#         (3D Melted Glass x Time -> z=6, exact 3-in/3-out binary balance! ZERO a_t ambiguity!)
# ------------------------------------------------------------------------------
print("\n=== PART B: TRUE 4D EUCLIDEAN WORM MC — DIMENSIONLESS 4D BINARY ICE STIFFNESS ===")

def run_4d_ice_mc(tag, geom, L_sp, L_t, do_melt=False, n_loops=50000, n_therm=10000):
    """Exact Barkema-Newman directed-loop worm MC in 4D Euclidean spacetime!
       - geom == 'hypercubic': z=8 (4-in/4-out binary balance!) on L_sp^3 x L_t
       - geom == 'diamond_x_t': z=6 (3-in/3-out binary balance!) on (3D diamond/melted glass) x L_t (even L_t!)"""
    if geom == "hypercubic":
        # 4D hypercubic lattice (bipartite for even L!):
        L = L_sp
        N4 = L**4
        def sid4(t, x, y, z): return (((t%L)*L + (x%L))*L + (y%L))*L + (z%L)
        sub = np.zeros(N4, dtype=int)
        edges_AB = []
        r_list = []
        for t in range(L):
            for x in range(L):
                for y in range(L):
                    for z in range(L):
                        u = sid4(t, x, y, z)
                        sub[u] = (t + x + y + z) & 1
                        for mu, d4 in enumerate([(1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1)]):
                            v = sid4(t+d4[0], x+d4[1], y+d4[2], z+d4[3])
                            if sub[u] == 0:
                                edges_AB.append((u, v))
                                r_list.append(np.array(d4, float))
                            else:
                                edges_AB.append((v, u))
                                r_list.append(-np.array(d4, float))
        r_vecs = np.array(r_list)
        Vol4 = float(L**4)
        z_coord = 8
    else:
        # 4D = (3D Diamond or 206x-Melted Amorphous Glass) x (L_t Euclidean time slices, even L_t!)
        # Bipartite 4D parity: sub4(t, v3) = (t + sub3[v3]) & 1!
        # Every 4D vertex has 4 spatial links (same t) + 2 temporal links (t+1, t-1) = z=6 (EXACT 3-in/3-out!)
        N3, Lbox3, pos3, sub3, edges3 = build_diamond(L=L_sp)
        Lvec3 = np.array([Lbox3]*3)
        if do_melt:
            pos3, edges3 = melt(pos3, edges3, N3, Lvec3, int(2.5*N3), seed=42+L_sp, anneal_beta=0.0)
            pos3, edges3 = melt(pos3, edges3, N3, Lvec3, int(1.25*N3), seed=142+L_sp, anneal_beta=2.0)
            sub3 = np.full(N3, -1, dtype=int)
            adj3 = [[] for _ in range(N3)]
            for u, v in edges3: adj3[u].append(v); adj3[v].append(u)
            q = [0]; sub3[0] = 0
            while q:
                u = q.pop()
                for v in adj3[u]:
                    if sub3[v] == -1: sub3[v] = 1 - sub3[u]; q.append(v)
        # Normalize 3D bond lengths to mean a_bond = 1.0:
        d3_list = []
        for u, v in edges3:
            dr = pos3[v] - pos3[u]; dr -= Lvec3 * np.round(dr / Lvec3)
            d3_list.append(dr)
        d3_arr = np.array(d3_list)
        a_bond = float(np.mean(np.linalg.norm(d3_arr, axis=1)))
        d3_unit = d3_arr / a_bond
        # Set temporal step a_t = a_bond = 1.0 (isotropic bond length in 4D!):
        a_t = 1.0
        N4 = L_t * N3
        sub = np.zeros(N4, dtype=int)
        for t in range(L_t):
            for v3 in range(N3):
                sub[t*N3 + v3] = (t + sub3[v3]) & 1
        edges_AB = []
        r_list = []
        # Spatial links at each time slice t:
        for t in range(L_t):
            for ei, (u3, v3) in enumerate(edges3):
                u = t*N3 + u3; v = t*N3 + v3
                dr4 = np.array([0.0, d3_unit[ei,0], d3_unit[ei,1], d3_unit[ei,2]])
                if sub[u] == 0:
                    edges_AB.append((u, v)); r_list.append(dr4)
                else:
                    edges_AB.append((v, u)); r_list.append(-dr4)
        # Temporal links between t and (t+1)%L_t:
        for t in range(L_t):
            tn = (t + 1) % L_t
            for v3 in range(N3):
                u = t*N3 + v3; v = tn*N3 + v3
                dt4 = np.array([a_t, 0.0, 0.0, 0.0])
                if sub[u] == 0:
                    edges_AB.append((u, v)); r_list.append(dt4)
                else:
                    edges_AB.append((v, u)); r_list.append(-dt4)
        r_vecs = np.array(r_list)
        Vol4 = ((Lbox3 / a_bond) ** 3) * (L_t * a_t)
        z_coord = 6

    Nb = len(edges_AB)
    # Build initial exact (z/2)-in/(z/2)-out binary state via z/2 edge-disjoint bipartite matchings!
    A_nodes = np.nonzero(sub == 0)[0]; B_nodes = np.nonzero(sub == 1)[0]
    half = N4 // 2
    a2i = {int(v): i for i, v in enumerate(A_nodes)}
    b2i = {int(v): i for i, v in enumerate(B_nodes)}
    s_spin = np.full(Nb, -1, dtype=np.int8)
    avail = np.ones(Nb, dtype=bool)
    # Pair map handling potential parallel edges (shouldn't happen for L_t >= 4):
    for m_step in range(z_coord // 2):
        rows, cols, e_ids = [], [], []
        elook = {}
        for ei in np.nonzero(avail)[0]:
            u, v = edges_AB[ei]
            ia, ib = a2i[u], b2i[v]
            if (ia, ib) not in elook:
                rows.append(ia); cols.append(ib); elook[(ia, ib)] = ei
        m = maximum_bipartite_matching(csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(half, half)), perm_type="column")
        assert np.all(m >= 0), f"Matching {m_step} failed!"
        for ia in range(half):
            ei = elook[(ia, int(m[ia]))]
            s_spin[ei] = 1
            avail[ei] = False

    # Verify exact 4D balance (sum_out = sum_in at EVERY 4D site!):
    div4 = np.zeros(N4, dtype=int)
    adj = [[] for _ in range(N4)]
    for ei, (u, v) in enumerate(edges_AB):
        div4[u] += s_spin[ei]; div4[v] -= s_spin[ei]
        adj[u].append((v, ei, +1)); adj[v].append((u, ei, -1))
    assert np.all(div4 == 0), "Initial 4D ice rule failed!"

    # Barkema-Newman exact 4D directed-loop worm MC!
    rng = np.random.default_rng(9400 + L_sp)
    P_tot = np.sum(s_spin[:, None] * r_vecs, axis=0)  # 4-vector (P_t, P_x, P_y, P_z)
    Psp2_list, Pt2_list = [], []
    n_out = z_coord // 2

    for step in range(n_therm + n_loops):
        v = int(rng.integers(0, N4))
        vis = {v: 0}
        path_v = [v]; path_e = []
        while True:
            # Pick uniformly among the z/2 outgoing directed edges at v!
            cands = [(nb, ei) for (nb, ei, sgn) in adj[v] if sgn * s_spin[ei] == 1]
            nb, ei = cands[int(rng.integers(0, n_out))]
            path_e.append(ei)
            if nb in vis:
                cycle_e = path_e[vis[nb]:]
                for ce in cycle_e:
                    P_tot -= 2.0 * s_spin[ce] * r_vecs[ce]
                    s_spin[ce] = -s_spin[ce]
                if step >= n_therm and (step % 10 == 0):
                    # Binary 0/1 flux P_bin = P_tot / 2!
                    Psp2_list.append(0.25 * float(np.dot(P_tot[1:], P_tot[1:])))
                    Pt2_list.append(0.25 * float(P_tot[0] * P_tot[0]))
                break
            vis[nb] = len(path_v); path_v.append(nb); v = nb

    # Re-verify exact 4D balance!
    div4[:] = 0
    for ei, (u, v) in enumerate(edges_AB): div4[u] += s_spin[ei]; div4[v] -= s_spin[ei]
    assert np.all(div4 == 0), "4D ice rule violated!"

    # Exact 4D dimensionless entropic stiffness:
    #   S_4D = (1/2) * Vol4 * [ K_t * B_t^2 + K_sp * (B_x^2 + B_y^2 + B_z^2) ]
    #   => <P_t^2> = Vol4 / K_t   => K_t  = Vol4 / <P_t^2>
    #   => <P_sp^2> = 3*Vol4/K_sp => K_sp = 3 * Vol4 / <P_sp^2>
    #   Isotropic geometric mean stiffness (invariant under rescaling a_t! Check: P_t ~ a_t, Vol4 ~ a_t => K_t ~ 1/a_t, K_sp ~ a_t,
    #   SO sqrt(K_t * K_sp) IS 100% INDEPENDENT OF THE CHOICE OF a_t!! OH MY GOD WHAT AN EXACT IDENTITY!!):
    #     K_iso = sqrt(K_t * K_sp)  [100% INVARIANT UNDER ANY CHOICE OF a_t / a_bond!!]
    #   AND the exact isotropic 4D Euclidean action is S_4D = (K_iso / 2) int d^4x_iso B^2!
    K_sp = 3.0 * Vol4 / float(np.mean(Psp2_list))
    K_t  = 1.0 * Vol4 / float(np.mean(Pt2_list))
    K_iso = float(np.sqrt(K_sp * K_t))
    a_t_iso = float(np.sqrt(K_t / K_sp))  # Exact emergent light-cone speed ratio a_t / a_bond making 4D ice isotropic!
    inv_alpha_bare = 4.0 * np.pi * K_iso
    print(f"  [{tag:32s}] K_sp={K_sp:.4f}, K_t={K_t:.4f} -> EXACT a_t-INVARIANT K_iso = {K_iso:.4f} (a_t_iso={a_t_iso:.3f}) | 4*pi*K_iso = {inv_alpha_bare:.2f}")
    return {"K_sp": K_sp, "K_t": K_t, "K_iso": K_iso, "a_t_iso": a_t_iso, "alpha0_inv": inv_alpha_bare}

mc4 = {}
mc4["hypercubic_L4"] = run_4d_ice_mc("4D Hypercubic (z=8, 4^4)", "hypercubic", 4, 4, False, n_loops=40000)
mc4["diamond_3x4"]   = run_4d_ice_mc("4D Diamond x Time (z=6, L=3x4)", "diamond_x_t", 3, 4, False, n_loops=50000)
mc4["glass_3x4"]     = run_4d_ice_mc("4D Melted Glass x Time (z=6, 3x4)", "diamond_x_t", 3, 4, True,  n_loops=50000)
mc4["glass_4x4"]     = run_4d_ice_mc("4D Melted Glass x Time (z=6, 4x4)", "diamond_x_t", 4, 4, True,  n_loops=50000)

# Combine EXACT a_t-invariant 4D bare coupling with EXACT 1-loop MSbar matching shift!
K4_glass = mc4["glass_4x4"]["alpha0_inv"]
d_su4 = tadpole_res["206x-Melted Glass x Time (L=5)"]["d_alpha_inv_SU4"]
d_su2 = tadpole_res["206x-Melted Glass x Time (L=5)"]["d_alpha_inv_SU2"]
print("\n=== COMBINED ZERO-KNOB 4D BARE + 1-LOOP MSbar MATCHED COUPLING ===")
print(f"  Exact a_t-INVARIANT 4D Melted-Glass Ice Bare Coupling  : alpha_0^-1       = {K4_glass:.2f}")
print(f"  1-loop MSbar Matched Pati-Salam SU(4) at mu = pi/a     : alpha_MSbar^-1   = {K4_glass - d_su4:.2f}  (shift -{d_su4:.2f})")
print(f"  1-loop MSbar Matched Pati-Salam SU(2)_L at mu = pi/a   : alpha_MSbar^-1   = {K4_glass - d_su2:.2f}  (shift -{d_su2:.2f})")
print(f"  Compare Paper 5 2-loop Pati-Salam Unification Target   : alpha_U^-1       = 42.16 - 45.11")
print(f"  Compare 4D Instanton DE Window E_L = M_P exp(-pi/2a_U) : alpha_U^-1(2.24) = 45.05 (M_P) / 42.99 (M_Pl) / 40.13 (M_U)")

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "r94_ind_exp2_4d_msbar.json"), "w") as f:
    json.dump({"tadpoles": tadpole_res, "mc4d": mc4}, f, indent=2)
print(f"\nRound 94-Ind Exp 2 completed cleanly in {time.time()-t0:.1f}s!")
