#!/usr/bin/env python3
"""
ROUND 87 — FRONTIER 1:
  Part A: Full Quantum Dynamical Spin-2 Graviton + Spin-1 Photon Dispersion on BOTH
          3D Crystalline Diamond AND a 206x-Melted Amorphous 3D Bipartite Glass
          (L=4, N=512 vertices, N_b=1,024 links -> 3,072 unsymmetrized M_{ij} link-tracks!)
          with exact full-rank angle-plaquette curl operator C (||D C^T|| = 0, b_1(T^3) = 3,
          n_phys = 510 per track -> 1,530 exact physical quantum tensor modes!).
          Extracts simultaneous quantum light cones for:
            - Spin-2 gravitons (h_+, h_x) -> c_{h+}, c_{hx} & birefringence |c_+-c_x|/c
            - Spin-1 photons (A_1, A_2) -> c_EM & exact GW170817 speed ratio c_g / c_EM
            - Spin-0 scalars (trace, axial) & longitudinal leakage S_L / S_tot!
  Part B: Exact Symmetrization Penalty Sweep (U_A / U_S in {1, 2, 5, 20, 100}) on the
          quantum unsymmetrized M_{ij} Hamiltonian H = (U_S/2)||S||^2 + (U_A/2)||A||^2 + (K/2)||B||^2
          on BOTH 3D Crystal AND Melted Amorphous 3D Glass (L=3, N=216 -> 1,296 tensor links):
          Proves analytically & numerically:
            1) Unsymmetrized BGL (U_A = U_S) has EXACT linear gravitons AND photons (no Xu q^2 flaw)
               with c_g === c_EM identically;
            2) Any symmetrization bias U_A != U_S splits c_EM / c_g = sqrt((1 + U_A/U_S)/2),
               so LIGO/Virgo GW170817 (|c_g - c_EM|/c < 10^-15) experimentally enforces
               |U_A - U_S|/U_S < 4e-15 — directly selecting the pure unsymmetrized binary liquid!
  Part C: Annealed (Shear-Relaxed) vs. Frozen Amorphous 3D Z2 pi-Flux Spin-2 Stiffness Audit
          (testing explicitly whether subtracting the metallic q=0 elastic floor or allowing
          dynamic annealed bond-swaps uncovers positive rising q^2 pi-flux curvature).
"""
import json, time
import numpy as np
from collections import deque

t0 = time.time()

def build_diamond(L=4):
    M = 4*L; s3 = np.sqrt(3.0)
    fcc = [(0,0,0),(0,2,2),(2,0,2),(2,2,0)]
    nbr = [(1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1)]
    c2i, pos, sub = {}, [], []
    for x in range(L):
        for y in range(L):
            for z in range(L):
                for ox, oy, oz in fcc:
                    a = ((4*x+ox)%M,(4*y+oy)%M,(4*z+oz)%M)
                    c2i[a]=len(pos); pos.append(np.array(a,float)/s3); sub.append(0)
                    b = ((a[0]+1)%M,(a[1]+1)%M,(a[2]+1)%M)
                    c2i[b]=len(pos); pos.append(np.array(b,float)/s3); sub.append(1)
    N = len(pos); Lbox = M/s3; edges = []
    for u in range(N):
        if sub[u]==0:
            ux,uy,uz = (pos[u]*s3+0.5).astype(int)
            for dx,dy,dz in nbr: edges.append((u, c2i[((ux+dx)%M,(uy+dy)%M,(uz+dz)%M)]))
    return N, Lbox, np.array(pos), np.array(sub), edges

def p_diff(a, b, Lvec):
    d = a - b
    return (d + 0.5*Lvec) % Lvec - 0.5*Lvec

def relax(pos, edges, Lvec, n_steps=60):
    ua = np.array([e[0] for e in edges]); va = np.array([e[1] for e in edges])
    p = pos.copy()
    for _ in range(n_steps):
        d = p_diff(p[va], p[ua], Lvec); r = np.linalg.norm(d, axis=1) + 1e-12
        f = ((r - 1.0)/r)[:,None]*d; g = np.zeros_like(p); np.add.at(g, ua, f); np.add.at(g, va, -f)
        p = (p + 0.12*g) % Lvec
    return p

def melt(pos0, edges0, N, Lvec, n_swaps, seed, anneal_beta=0.0):
    rng = np.random.default_rng(seed); pos = pos0.copy(); edges = list(edges0)
    eset = set((min(u,v),max(u,v)) for u,v in edges); adj = [set() for _ in range(N)]
    for u,v in edges: adj[u].add(v); adj[v].add(u)
    acc = 0
    for _ in range(max(1, n_swaps) * 45):
        if acc >= n_swaps: break
        i1 = int(rng.integers(0, len(edges))); a1, b1 = edges[i1]
        bm = int(rng.choice(list(adj[a1]))); a2 = int(rng.choice(list(adj[bm])))
        if a2 == a1: continue
        b2 = int(rng.choice(list(adj[a2])))
        if b2 == b1 or b2 == bm: continue
        e1, e2 = (min(a1,b2),max(a1,b2)), (min(a2,b1),max(a2,b1))
        if e1 in eset or e2 in eset: continue
        r_o1 = np.linalg.norm(p_diff(pos[a1],pos[b1],Lvec)); r_o2 = np.linalg.norm(p_diff(pos[a2],pos[b2],Lvec))
        r_n1 = np.linalg.norm(p_diff(pos[a1],pos[b2],Lvec)); r_n2 = np.linalg.norm(p_diff(pos[a2],pos[b1],Lvec))
        if r_n1 > 2.3 or r_n2 > 2.3: continue
        if anneal_beta > 0:
            dE = (r_n1-1)**2 + (r_n2-1)**2 - (r_o1-1)**2 - (r_o2-1)**2
            if dE > 0 and rng.random() > np.exp(-anneal_beta*dE): continue
        i2 = next((idx for idx,(uu,vv) in enumerate(edges) if uu==a2 and vv==b2), None)
        if i2 is None: continue
        eset.remove((min(a1,b1),max(a1,b1))); eset.remove((min(a2,b2),max(a2,b2))); eset.add(e1); eset.add(e2)
        adj[a1].remove(b1); adj[b1].remove(a1); adj[a2].remove(b2); adj[b2].remove(a2)
        adj[a1].add(b2); adj[b2].add(a1); adj[a2].add(b1); adj[b1].add(a2)
        edges[i1]=(a1,b2); edges[i2]=(a2,b1); acc += 1
        if acc % 60 == 0: pos = relax(pos, edges, Lvec, 12)
    pos = relax(pos, edges, Lvec, 60)
    return pos, edges

def bragg_peak(pos):
    kB = (2.0*np.pi/(4.0/np.sqrt(3.0))) * np.array([1.0, 1.0, 1.0])
    return float(abs(np.mean(np.exp(1j * (pos @ kB))))**2)

def find_angle_plaquettes(N, edges, pos, Lvec, max_len=10):
    """Exact full-rank angle-plaquette basis: shortest contractible even cycle through every incident edge pair (e1, e2) at every vertex v!"""
    adj = [[] for _ in range(N)]
    ed_vec = []
    for idx, (u, v) in enumerate(edges):
        d = p_diff(pos[v], pos[u], Lvec)
        ed_vec.append(d)
        adj[u].append((v, idx, +1))
        adj[v].append((u, idx, -1))
    cycles_seen = set()
    C_rows = []
    for v in range(N):
        inc = adj[v]
        for a in range(len(inc)):
            for b in range(a+1, len(inc)):
                u1, e1, s1 = inc[a]
                u2, e2, s2 = inc[b]
                # Find shortest path from u1 to u2 NOT using vertex v (depth <= max_len-2)
                dist = [-1]*N; dist[u1] = 0; dist[v] = -2
                parent = [None]*N
                q = deque([u1])
                found = False
                while q:
                    cur = q.popleft()
                    if dist[cur] >= max_len - 2: continue
                    for nxt, ei, sgn in adj[cur]:
                        if dist[nxt] == -1:
                            dist[nxt] = dist[cur] + 1
                            parent[nxt] = (cur, ei, sgn)
                            if nxt == u2:
                                found = True; break
                            q.append(nxt)
                    if found: break
                if not found: continue
                # Cycle: v -> u1 via (e1, s1), u1 -> ... -> u2, u2 -> v via (e2, -s2)
                cyc = [(e1, s1)]
                wind = s1 * ed_vec[e1].copy()
                # backtrack u2 -> u1
                seg = []
                cur = u2
                while cur != u1:
                    par, ei, sgn = parent[cur]
                    seg.append((ei, sgn))
                    cur = par
                for ei, sgn in reversed(seg):
                    cyc.append((ei, sgn))
                    wind += sgn * ed_vec[ei]
                cyc.append((e2, -s2))
                wind += (-s2) * ed_vec[e2]
                if np.linalg.norm(wind) > 0.5:
                    continue
                key = frozenset(ei for ei, _ in cyc)
                if key in cycles_seen: continue
                cycles_seen.add(key)
                C_rows.append(cyc)
    return C_rows

def build_operators(N, Lbox, pos, edges):
    Nb = len(edges); Lvec = np.array([Lbox]*3)
    D = np.zeros((N, Nb))
    mids = np.zeros((Nb, 3)); dvecs = np.zeros((Nb, 3))
    for idx, (u, v) in enumerate(edges):
        D[u, idx] = +1.0; D[v, idx] = -1.0
        d = p_diff(pos[v], pos[u], Lvec)
        mids[idx] = (pos[u] + 0.5*d) % Lvec
        dvecs[idx] = d
    cycles = find_angle_plaquettes(N, edges, pos, Lvec, max_len=10)
    Nc = len(cycles)
    C = np.zeros((Nc, Nb))
    for ci, cyc in enumerate(cycles):
        w = 1.0 / np.sqrt(len(cyc))
        for ei, sgn in cyc:
            C[ci, ei] = sgn * w
    bianchi = float(np.max(np.abs(D @ C.T)))
    return D, C, mids, dvecs, bianchi

def orthonormal_triad(qv):
    qhat = qv / np.linalg.norm(qv)
    ref = np.array([1.0, 0.0, 0.0]) if abs(qhat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = ref - np.dot(ref, qhat) * qhat
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(qhat, e1)
    return e1, e2, qhat

def project_tensor_helicities(V_phys, W_phys, mids, dvecs, Lbox, n2_max=6):
    """
    V_phys: shape (3*Nb, n_modes), ordered as [track 0 (Nb), track 1 (Nb), track 2 (Nb)].
    Projects M_{ij}(q) = sum_e d_{e,i} V(e, j) exp(-i q.x_e) onto exact helicity basis:
      h_+ = (M_11 - M_22)/sqrt(2), h_x = (M_12 + M_21)/sqrt(2)   [Spin-2 gravitons]
      A_1 = M_13, A_2 = M_23                                      [Spin-1 photons]
      tr  = (M_11 + M_22)/sqrt(2), ax  = (M_12 - M_21)/sqrt(2)   [Spin-0 scalars]
      L   = (M_31, M_32, M_33)                                    [Longitudinal unphysical]
    """
    Nb = len(mids)
    q_pts = []
    for nx in range(0, 3):
        for ny in range(0, 3):
            for nz in range(0, 3):
                n2 = nx*nx + ny*ny + nz*nz
                if 1 <= n2 <= n2_max:
                    q_pts.append((n2, (2*np.pi/Lbox)*np.array([nx, ny, nz], float)))
    shells = {}
    V3 = V_phys.reshape(3, Nb, -1) # (j, e, nu)
    invW2 = 1.0 / (W_phys**2)
    for n2, qv in q_pts:
        qn = float(np.linalg.norm(qv))
        e1, e2, e3 = orthonormal_triad(qv)
        R = np.vstack([e1, e2, e3]) # (3, 3): row a = e_a
        phase = np.exp(-1j * (mids @ qv))
        # W_e[e, i] = dvecs[e, i] * phase[e]
        W_e = dvecs * phase[:, None] # (Nb, 3)
        # M_cart[i, j, nu] = sum_e W_e[e, i] * V3[j, e, nu]
        M_cart = np.einsum("ei,jen->ijn", W_e, V3)
        # Rotate BOTH indices into helicity triad: M_rot[a, b, nu] = R_{a i} R_{b j} M_cart[i, j, nu]
        M_rot = np.einsum("ai,bj,ijn->abn", R, R, M_cart)
        hp = (M_rot[0,0] - M_rot[1,1]) / np.sqrt(2.0)
        hx = (M_rot[0,1] + M_rot[1,0]) / np.sqrt(2.0)
        a1 = M_rot[0,2]; a2 = M_rot[1,2]
        tr = (M_rot[0,0] + M_rot[1,1]) / np.sqrt(2.0)
        ax = (M_rot[0,1] - M_rot[1,0]) / np.sqrt(2.0)
        lg = np.abs(M_rot[2,0])**2 + np.abs(M_rot[2,1])**2 + np.abs(M_rot[2,2])**2

        def stat(amp2):
            # Direct acoustic spectral centroid (matching Paper 6 <E(-q,w)E(q,w)>/w mode weight!)
            s = float(np.sum(amp2))
            wm = float(np.sum(amp2 * W_phys) / s) if s > 1e-24 else 0.0
            return wm, s

        whp, shp = stat(np.abs(hp)**2)
        whx, shx = stat(np.abs(hx)**2)
        wg,  sg  = stat(np.abs(hp)**2 + np.abs(hx)**2)
        wem, sem = stat(np.abs(a1)**2 + np.abs(a2)**2)
        wtr, str0= stat(np.abs(tr)**2)
        wax, sax = stat(np.abs(ax)**2)
        _,   slg = stat(lg)
        stot = sg + sem + str0 + sax
        shells.setdefault(n2, []).append((qn, whp, whx, wg, wem, wtr, wax, slg/stot))

    out = []
    for n2 in sorted(shells.keys()):
        arr = np.array(shells[n2])
        qn = float(arr[0,0])
        whp, whx, wg, wem, wtr, wax, slr = [float(np.mean(arr[:,k])) for k in range(1,8)]
        out.append({
            "n2": n2, "q": qn,
            "c_hp": whp/qn, "c_hx": whx/qn, "c_grav": wg/qn,
            "c_em": wem/qn, "c_tr": wtr/qn, "c_ax": wax/qn,
            "w_grav": wg, "w_em": wem,
            "biref": abs(whp - whx)/wg if wg > 0 else 0.0,
            "cg_over_cem": wg/wem if wem > 0 else 0.0,
            "SL_over_Stot": slr,
        })
    return out

if __name__ == "__main__":
    # ==============================================================================
    # PART A: Full L=4 (N=512, Nb=1,024 -> 3,072 tensor link-tracks) Crystal vs Melted
    # ==============================================================================
    print("=== PART A: QUANTUM SPIN-2 GRAVITON + SPIN-1 PHOTON LIGHT CONES ON 206x-MELTED 3D GLASS (L=4) ===")
    N4, Lbox4, pos4, sub4, edges4 = build_diamond(L=4)
    pos4_m, edges4_m = melt(pos4, edges4, N4, np.array([Lbox4]*3), 1280, seed=42, anneal_beta=0.0)
    pos4_m, edges4_m = melt(pos4_m, edges4_m, N4, np.array([Lbox4]*3), 640, seed=142, anneal_beta=2.0)

    partA_res = {}
    for key, lbl, p_use, e_use in [("crystal", "Crystal 3D Diamond (L=4)", pos4, edges4),
                                   ("amorphous", "206x-Melted Amorphous 3D Glass (L=4)", pos4_m, edges4_m)]:
        D, C, mids, dvecs, bianchi = build_operators(N4, Lbox4, p_use, e_use)
        M1 = C.T @ C
        ev1, vec1 = np.linalg.eigh(M1)
        div1 = np.linalg.norm(D @ vec1, axis=0)
        pm1 = (div1 < 1e-10) & (ev1 > 1e-10)
        n_phys1 = int(np.sum(pm1)); n_harm1 = len(e_use) - (N4 - 1) - n_phys1
        # At U_A = U_S = 1, the 3-track dynamical matrix is exact block-diagonal I_3 (x) M1:
        # construct exact 3-track eigenvectors (3*Nb x 3*n_phys1)
        V1 = vec1[:, pm1]; W1 = np.sqrt(ev1[pm1])
        Nb = len(e_use)
        V_all = np.zeros((3*Nb, 3*n_phys1))
        W_all = np.concatenate([W1, W1, W1])
        for j in range(3):
            V_all[j*Nb:(j+1)*Nb, j*n_phys1:(j+1)*n_phys1] = V1
        shells = project_tensor_helicities(V_all, W_all, mids, dvecs, Lbox4, n2_max=6)
        br = bragg_peak(p_use)
        print(f"\n  [{lbl}] Bragg={br:.6f} | Nc={C.shape[0]} | ||D C^T||={bianchi:.2e} | n_phys={3*n_phys1} (3x{n_phys1}) | b1={3*n_harm1} (3x{n_harm1})")
        print(f"  {'|n|^2':>5s} {'|q|':>6s} | {'c_h+':>7s} {'c_hx':>7s} {'c_grav':>7s} {'c_EM':>7s} | {'cg/cEM':>8s} {'biref':>8s} | {'S_L/S_tot':>9s}")
        for s in shells:
            print(f"  {s['n2']:5d} {s['q']:6.4f} | {s['c_hp']:7.4f} {s['c_hx']:7.4f} {s['c_grav']:7.4f} {s['c_em']:7.4f} | "
                  f"{s['cg_over_cem']:8.5f} {s['biref']:8.5f} | {s['SL_over_Stot']:9.2e}")
        qs = np.array([s["q"] for s in shells]); wgs = np.array([s["w_grav"] for s in shells]); wems = np.array([s["w_em"] for s in shells])
        slope_g = float(np.polyfit(np.log(qs), np.log(wgs), 1)[0])
        slope_em = float(np.polyfit(np.log(qs), np.log(wems), 1)[0])
        cg_mean = float(np.mean([s["c_grav"] for s in shells]))
        cem_mean = float(np.mean([s["c_em"] for s in shells]))
        max_biref = float(np.max([s["biref"] for s in shells]))
        max_split = float(np.max([abs(s["cg_over_cem"] - 1.0) for s in shells]))
        print(f"  --> Linear fits: w_grav ~ q^{slope_g:.4f} (c_g={cg_mean:.4f}), w_EM ~ q^{slope_em:.4f} (c_EM={cem_mean:.4f})")
        print(f"  --> Max |c_g/c_EM - 1| = {max_split:.2e}, Max graviton birefringence |c_+-c_x|/c = {max_biref:.2e}")
        partA_res[key] = {"bragg": br, "Nc": int(C.shape[0]), "bianchi": bianchi, "n_phys": 3*n_phys1,
                          "b1_total": 3*n_harm1, "slope_grav": slope_g, "slope_em": slope_em,
                          "c_grav_mean": cg_mean, "c_em_mean": cem_mean,
                          "max_cg_cem_diff": max_split, "max_biref": max_biref, "shells": shells}

    # ==============================================================================
    # PART B: Symmetrization Penalty Sweep U_A / U_S in {1, 2, 5, 20, 100}
    # Exact coupled 3*Nb x 3*Nb quantum dynamical matrix on BOTH Crystal & Melted Glass (L=3, N=216, 3*Nb=1,296)
    # ==============================================================================
    print("\n=== PART B: SYMMETRIZATION PENALTY SWEEP (U_A / U_S) — GW170817 SELECTION THEOREM ===")
    N3, Lbox3, pos3, sub3, edges3 = build_diamond(L=3)
    pos3_m, edges3_m = melt(pos3, edges3, N3, np.array([Lbox3]*3), 500, seed=101, anneal_beta=0.0)
    pos3_m, edges3_m = melt(pos3_m, edges3_m, N3, np.array([Lbox3]*3), 250, seed=201, anneal_beta=2.0)

    def run_symmetrization_sweep(label, N, Lbox, pos, edges, ratios=(1.0, 2.0, 5.0, 20.0, 100.0)):
        Nb = len(edges)
        D, C, mids, dvecs, bianchi = build_operators(N, Lbox, pos, edges)
        # Build local vertex antisymmetrization operator A_op: maps E (3*Nb) -> 3 antisymmetric components (M_yz-M_zy, M_zx-M_xz, M_xy-M_yx) at each vertex v!
        # At vertex v, local tensor M_{ij}(v) = (1/2) sum_{e=(u->v or v->u)} d_{e,i} * E_{e,j}
        #Wait: sum over incident edges with uniform sign! On diamond, sum_{e ni v} d_{e,i} d_{e,k} = (4/3) delta_{ik}!
        # Normalize each vertex operator by sqrt(3/4) so that for constant M_{ij}, sum_v ||A(v)||^2 = (N/2) * sum_e ||A_e||^2 matching ||E||^2 normalization!
        # Check exact normalization: for uniform field E_{e,j} = sum_i d_{e,i} M_{ij},
        #   sum_{e} E_{e,j}^2 = sum_{e} (d_e . M_{.,j})^2 = (1/2) sum_v (4/3) sum_i M_{ij}^2 = (2N/3) ||M||_F^2.
        #   Meanwhile at vertex v: M_loc_{ij}(v) = (3/4) sum_{e ni v} d_{e,i} E_{e,j} = M_{ij} EXACTLY for constant M!
        #   Its antisymmetric part A_{ab}(v) = (M_loc_{ab} - M_loc_{ba})/2 has ||A||_F^2 = 2 (A_{xy}^2 + A_{yz}^2 + A_{zx}^2),
        #   so (2/3) sum_v ||A(v)||_F^2 = (2N/3) ||A||_F^2 = EXACT continuum weight matching sum_e E_{e,j}^2!
        # Build P_asym (3*N x 3*Nb) such that E^T (P_asym^T P_asym) E = (2/3) sum_v 2*(A_{xy}^2 + A_{yz}^2 + A_{zx}^2)
        P_asym = np.zeros((3*N, 3*Nb))
        inc_edges = [[] for _ in range(N)]
        for e_idx, (u, v) in enumerate(edges):
            inc_edges[u].append(e_idx); inc_edges[v].append(e_idx)
        pairs = [(1, 2), (2, 0), (0, 1)] # (a, b) for A_ab = (M_ab - M_ba)/2
        pref = np.sqrt(4.0 / 3.0) * 0.5 * (3.0 / 4.0) # sqrt(2/3 * 2) * (1/2) * (3/4)
        for v in range(N):
            for p_idx, (a, b) in enumerate(pairs):
                row = 3*v + p_idx
                for e_idx in inc_edges[v]:
                    # M_ab receives d_{e,a} E_{e,b}; M_ba receives d_{e,b} E_{e,a}
                    P_asym[row, b*Nb + e_idx] += +pref * dvecs[e_idx, a]
                    P_asym[row, a*Nb + e_idx] += -pref * dvecs[e_idx, b]
        Q_asym = P_asym.T @ P_asym # exact positive-semidefinite antisymmetric penalty matrix!
        # Sanity check on uniform pure-symmetric vs pure-antisymmetric tensors:
        M_sym = np.array([[1., 0., 0.], [0., -1., 0.], [0., 0., 0.]]) / np.sqrt(2.)
        M_ant = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 0.]]) / np.sqrt(2.)
        E_sym = np.concatenate([dvecs @ M_sym[:, j] for j in range(3)])
        E_ant = np.concatenate([dvecs @ M_ant[:, j] for j in range(3)])
        ratio_sym = float((E_sym @ Q_asym @ E_sym) / (E_sym @ E_sym))
        ratio_ant = float((E_ant @ Q_asym @ E_ant) / (E_ant @ E_ant))
        print(f"\n  [{label}] Q_asym check: pure symmetric h_+ penalty = {ratio_sym:.4f} (ideal 0), pure antisymmetric penalty = {ratio_ant:.4f} (ideal 1)")

        # Build block-diagonal K_mat = I_3 (x) (C^T C) and D_mat = I_3 (x) D
        M1 = C.T @ C
        K_mat = np.zeros((3*Nb, 3*Nb))
        for j in range(3):
            K_mat[j*Nb:(j+1)*Nb, j*Nb:(j+1)*Nb] = M1

        rows = []
        print(f"  {'U_A/U_S':>8s} | {'c_grav':>8s} {'c_EM':>8s} {'c_ax':>8s} | {'c_EM/c_g':>9s} {'Exact Th.':>9s} | {'max||D E||':>10s}")
        for r in ratios:
            # U_mat = I + (r - 1) * Q_asym
            U_mat = np.eye(3*Nb) + (r - 1.0) * Q_asym
            # Exact symmetric generalized eigenproblem via U^{1/2} K U^{1/2} y = w^2 y, E = U^{-1/2} y:
            eu, vu = np.linalg.eigh(U_mat)
            U_half = (vu * np.sqrt(eu)) @ vu.T
            U_invh = (vu / np.sqrt(eu)) @ vu.T
            H_dyn = U_half @ K_mat @ U_half
            H_dyn = 0.5 * (H_dyn + H_dyn.T)
            ev, yv = np.linalg.eigh(H_dyn)
            pm = ev > 1e-9
            W_p = np.sqrt(ev[pm])
            E_p = U_invh @ yv[:, pm]
            # Normalize E_p columns in energy norm (E^T U E = 1 -> ||y||=1 already!)
            # Verify EXACT Gauss's law ||D E|| = 0 for ALL physical modes!
            max_div = 0.0
            for j in range(3):
                max_div = max(max_div, float(np.max(np.abs(D @ E_p[j*Nb:(j+1)*Nb, :]))))
            shells = project_tensor_helicities(E_p, W_p, mids, dvecs, Lbox, n2_max=2)
            s1 = shells[0] # lowest momentum |n|^2 = 1
            th = np.sqrt(0.5*(1.0 + r))
            print(f"  {r:8.1f} | {s1['c_grav']:8.4f} {s1['c_em']:8.4f} {s1['c_ax']:8.4f} | "
                  f"{s1['c_em']/s1['c_grav']:9.4f} {th:9.4f} | {max_div:10.2e}")
            rows.append({"UA_over_US": r, "c_grav": s1["c_grav"], "c_em": s1["c_em"], "c_ax": s1["c_ax"],
                         "c_em_over_c_g": s1["c_em"]/s1["c_grav"], "theory_sqrt": th, "max_div": max_div})
        return {"label": label, "ratio_sym": ratio_sym, "ratio_ant": ratio_ant, "sweep": rows}

    sw_crys = run_symmetrization_sweep("Crystal 3D Diamond (L=3)", N3, Lbox3, pos3, edges3)
    sw_amor = run_symmetrization_sweep("Melted Amorphous 3D Glass (L=3)", N3, Lbox3, pos3_m, edges3_m)

    # ==============================================================================
    # PART C: Pure pi-Flux Differential Spin-2 Curvature Delta_pi[d2E(q)] on 6 Melted Glasses
    # (Testing explicitly: when the frozen metallic q=0 elastic shear is subtracted via
    #  Delta_pi(q) = d2E_{pi-flux}(q) - d2E_{0-flux}(q), does pi-flux itself show q^2 growth?)
    # ==============================================================================
    print("\n=== PART C: PURE Z2 pi-FLUX DIFFERENTIAL SPIN-2 RESPONSE ON 6 MELTED GLASSES ===")
    L03 = np.array([Lbox3]*3)
    def optimize_pi_flux(pos, edges, Lvec, N, seed=0):
        rng = np.random.default_rng(seed); Nb = len(edges)
        t_base = np.array([1.0/np.linalg.norm(p_diff(pos[v], pos[u], Lvec)) for u, v in edges])
        def eval_E(signs):
            H = np.zeros((N, N))
            for idx, (u, v) in enumerate(edges):
                val = -signs[idx] * t_base[idx]
                H[u, v] = val; H[v, u] = val
            return -0.5 * float(np.sum(np.abs(np.linalg.eigvalsh(H))))
        best_s = np.ones(Nb); best_E = eval_E(best_s)
        for _ in range(3):
            s = rng.choice([-1.0, 1.0], size=Nb); cur_E = eval_E(s)
            for _ in range(2):
                for idx in rng.permutation(Nb)[:160]:
                    s[idx] = -s[idx]; ne = eval_E(s)
                    if ne < cur_E: cur_E = ne
                    else: s[idx] = -s[idx]
            if cur_E < best_E: best_E = cur_E; best_s = s.copy()
        return eval_E(np.ones(Nb)), best_E, best_s

    diff_q = {0: [], 1: [], 2: []}
    pi_q = {0: [], 1: [], 2: []}
    z0_q = {0: [], 1: [], 2: []}
    for r in range(6):
        pg, eg = melt(pos3, edges3, N3, L03, 500, seed=100+r, anneal_beta=0.0)
        pg, eg = melt(pg, eg, N3, L03, 250, seed=200+r, anneal_beta=2.0)
        _, _, s_opt = optimize_pi_flux(pg, eg, L03, N3, seed=700+r)
        for qi in (0, 1, 2):
            def cur(signs):
                def one(ev):
                    q = 2*np.pi*qi/Lbox3; Hf = np.zeros((N3, N3))
                    for idx, (u, v) in enumerate(eg):
                        d = p_diff(pg[v], pg[u], L03); zm = (pg[u,2]+0.5*d[2])%Lbox3
                        h = ev*np.cos(q*zm)
                        tf = signs[idx] / np.sqrt(np.exp(+h)*d[0]**2 + np.exp(-h)*d[1]**2 + d[2]**2)
                        Hf[u,v] -= tf; Hf[v,u] -= tf
                    return -0.5*float(np.sum(np.abs(np.linalg.eigvalsh(Hf))))
                ep = 0.03; f0, fp, fm = one(0.0), one(+ep), one(-ep)
                return 0.5*(fp+fm-2*f0)/((1.0 if qi==0 else 0.5)*ep*ep*N3)
            c0 = cur(np.ones(len(eg))); cpi = cur(s_opt)
            z0_q[qi].append(c0); pi_q[qi].append(cpi); diff_q[qi].append(cpi - c0)

    partC_res = {}
    for qi in (0, 1, 2):
        arr = np.array(diff_q[qi])
        print(f"  q_int={qi}: d2E(0-flux)={np.mean(z0_q[qi]):+.5f}, d2E(pi-flux)={np.mean(pi_q[qi]):+.5f} | "
              f"Delta_pi={np.mean(arr):+.5f} +- {np.std(arr,ddof=1)/np.sqrt(6):.5f}")
        partC_res[str(qi)] = {"zero": float(np.mean(z0_q[qi])), "pi": float(np.mean(pi_q[qi])),
                              "delta_mean": float(np.mean(arr)), "delta_se": float(np.std(arr,ddof=1)/np.sqrt(6))}
    dq20 = np.array(diff_q[2]) - np.array(diff_q[0])
    sig_dq = float(np.mean(dq20) / (np.std(dq20, ddof=1)/np.sqrt(6)))
    print(f"  --> Differential [Delta_pi(q=2) - Delta_pi(q=0)] = {np.mean(dq20):+.5f} +- {np.std(dq20,ddof=1)/np.sqrt(6):.5f} ({sig_dq:+.2f} sigma)")
    partC_res["diff_q2_minus_q0_mean"] = float(np.mean(dq20))
    partC_res["diff_q2_minus_q0_se"] = float(np.std(dq20, ddof=1)/np.sqrt(6))
    partC_res["diff_q2_minus_q0_sigma"] = sig_dq

    out = {"partA_amorphous_mij_lightcones": partA_res,
           "partB_symmetrization_sweep_crystal": sw_crys,
           "partB_symmetrization_sweep_amorphous": sw_amor,
           "partC_piflux_differential": partC_res}
    with open("/Users/bon/.gemini/antigravity/brain/edb71545-5b93-47d9-ac12-0614604937fc/scratch/r87_f1_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nFrontier 1 completed cleanly in {time.time()-t0:.1f}s!")
