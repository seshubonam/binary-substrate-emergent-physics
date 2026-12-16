#!/usr/bin/env python3
"""
Generate all 4 publication-grade vector PDF figures for Paper 7 (v1.3.0 audited):
  "Scalar Elimination, Causal-Diamond Horizons, Sign-Free 4D Metric-Gauge-Fermion EFT QMC,
   Coupled Two-Wall and 3+1D Gauged Chiral SMG, and 4D Melted-Glass Matching in Binary Gauge Liquids"
All plotted numbers are audited verbatim against Round 88-94 & Round 94-Ind datasets.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.4,
    "axes.labelsize": 8.6,
    "axes.titlesize": 9.0,
    "legend.fontsize": 7.0,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.6,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

# ==============================================================================
# FIG 1: Sign-Free 4D EFT QMC (6^4 Massless 1/r Gravity + 4^4 Zero-Tadpole Audit)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.90), gridspec_kw={"wspace": 0.34})

# Panel (a): 6^4 Live QMC Heavy-Probe Well vs Exact Massless 3D 1/r GR (R^2 = 0.99641)
r_vals = np.array([0.00, 1.00, 1.414, 1.732, 2.00, 2.236])
phi_qmc = np.array([-0.11516, -0.03280, -0.01922, -0.00919, -0.01045, -0.00314])
phi_err = np.array([0.00418, 0.00209, 0.00157, 0.00143, 0.00172, 0.00099])
phi_gr  = np.array([-0.10768, -0.02474, -0.00962, -0.00407, -0.00458, -0.00119])

ax1.plot(r_vals, phi_gr, "k--", lw=1.4, label=r"Exact massless 3D $1/r$ GR")
ax1.errorbar(r_vals, phi_qmc, yerr=phi_err, fmt="o-", color="#1f5aa6", ms=4.5, capsize=2.5,
             label=r"$6^4$ EFT QMC ($\mathrm{SU}(3)+\mathrm{U}(1)+M$)")
ax1.axhline(0.0, color="gray", lw=0.6, ls=":")
ax1.set_xlabel(r"Spatial separation $r / a$")
ax1.set_ylabel(r"Quantum metric well $\langle \phi(r) \rangle$")
ax1.set_title(r"(a) $6^4$ Sign-Free 4D QMC ($R^2 = 0.9964$)", pad=6)
ax1.legend(loc="lower right", frameon=True, framealpha=0.92)
ax1.text(0.05, 0.28, r"$\sigma_{\mathrm{QCD}}=0.624$ (confined)" + "\n" + r"$W_{11}^{\mathrm{U}(1)}=0.765$ (Coulomb)" + "\n" + r"$\langle\phi T_{00}\rangle$: $-61\sigma \to -16\sigma$",
         transform=ax1.transAxes, fontsize=6.8,
         bbox=dict(boxstyle="round,pad=0.25", fc="#f4f7fb", ec="#b0c4de", lw=0.7))

# Panel (b): 4^4 Audited Zero-Tadpole Spin-2 Stiffness vs Raw Plaquette-Averaging Artifact!
labels = ["Raw exp\nSU(2)\n(artifact)", "Zero-Tad\nSU(2)\n(plaq.)", "Zero-Tad\nSU(2)\n(site)", "Live\n4-Dirac\nFerm.", "Combined\nSU(2)+\nFerm."]
x = np.arange(len(labels))
k_vals = np.array([-0.771, +1.310, +1.654, +1.460, +1.706])
k_errs = np.array([0.280,  0.118,  0.114,  0.090,  0.164])
cols   = ["#c0392b", "#2980b9", "#1f5aa6", "#8e44ad", "#1b7837"]

ax2.bar(x, k_vals, yerr=k_errs, width=0.56, color=cols, alpha=0.86, capsize=2.8, edgecolor="#222222", lw=0.6)
ax2.axhline(0.0, color="black", lw=0.8)
ax2.axhline(1.50, color="#1b7837", lw=1.0, ls="--", label=r"Bare $\kappa_{\mathrm{bare}}=1.50$")
ax2.set_xticks(x)
ax2.set_xticklabels(labels, fontsize=6.6)
ax2.set_ylabel(r"Spin-2 stiffness $\kappa_{\mathrm{eff}}$")
ax2.set_title(r"(b) $4^4$ Exact-Det Zero-Tadpole Audit ($\mathrm{Sign}=+1$)", pad=6)
ax2.set_ylim(-1.35, 2.35)
ax2.legend(loc="lower right", frameon=True, framealpha=0.92)
ax2.text(0.04, 0.77, "Plaq. $\\cos^2(k_z/2)$\nartifact removed;\n$10\\sigma$ $M_B^2/M_F^2$ opp.",
         transform=ax2.transAxes, fontsize=6.6,
         bbox=dict(boxstyle="round,pad=0.22", fc="#fdf6f0", ec="#e0b090", lw=0.7))

fig.savefig(os.path.join(FIG_DIR, "fig1_4d_qmc_gravity_coexistence.pdf"))
plt.close(fig)

# ==============================================================================
# FIG 2: Discrete Raychaudhuri Focusing + 6th-Power Continuum Trace Eviction
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.85), gridspec_kw={"wspace": 0.34})

E_src = np.array([0.05, 0.10, 0.20, 0.40, 1.00, 2.00, 4.00])
th_meas = np.array([0.00167, 0.00338, 0.00691, 0.01440, 0.04010, 0.09855, 0.37194])
th_lin  = np.array([0.00156, 0.00312, 0.00625, 0.01249, 0.03123, 0.06245, 0.12491])
th_ode  = np.array([0.00151, 0.00303, 0.00614, 0.01259, 0.03456, 0.08548, 0.27757])

ax1.loglog(E_src, th_lin, "k--", lw=1.3, label=r"Linear Ricci $-\int R_{kk}\,dx$")
ax1.loglog(E_src, th_ode, ":", color="#d95f02", lw=1.7, label=r"Nonlinear Raychaudhuri ODE")
ax1.loglog(E_src, th_meas, "o-", color="#1f5aa6", ms=4.5, label=r"Live $32^3$ 16-ray bundle ($-\theta$)")
ax1.set_xlabel(r"Enclosed packet energy $E_{\mathrm{src}}$")
ax1.set_ylabel(r"Null-cone focusing rate $-\theta$")
ax1.set_title(r"(a) Live $32^3$ Raychaudhuri Focusing", pad=6)
ax1.legend(loc="upper left", frameon=True, framealpha=0.92)
ax1.text(0.45, 0.12, "Weak $R^2=0.9989$\nCaustic $2.98\\times$ lin.\nJacobson $=1.000000$",
         transform=ax1.transAxes, fontsize=6.9,
         bbox=dict(boxstyle="round,pad=0.25", fc="#f4f7fb", ec="#b0c4de", lw=0.7))

kmin = np.array([1.36035, 0.90690, 0.68017])
dev  = np.array([4.548e-2, 8.167e-3, 5.513e-4])
bir  = np.array([9.525e-2, 1.539e-2, 2.183e-3])
k_grid = np.linspace(0.55, 1.50, 50)

ax2.loglog(kmin, dev, "s-", color="#1f5aa6", ms=5.0, label=r"$|c_g/c_{\mathrm{EM}}-1| \propto (ka)^{6.23}$")
ax2.loglog(kmin, bir, "^-", color="#c0392b", ms=5.0, label=r"Graviton biref.\ $\propto (ka)^{5.38}$")
ax2.loglog(k_grid, 0.008167*(k_grid/0.9069)**6.23, "--", color="#1f5aa6", lw=0.9, alpha=0.6)
ax2.loglog(k_grid, 0.01539*(k_grid/0.9069)**5.38, "--", color="#c0392b", lw=0.9, alpha=0.6)
ax2.set_xlabel(r"Minimum wavevector $k_{\min} a$ ($L=4,3,2$)")
ax2.set_ylabel(r"Residual anisotropy at $U_T/U_S = 10$")
ax2.set_title(r"(b) $G_v^{-1}$ Trace Eviction Continuum Scaling", pad=6)
ax2.set_xlim(0.58, 1.55)
ax2.legend(loc="lower right", frameon=True, framealpha=0.92)
ax2.text(0.05, 0.72, "Melted glass $k=0$:\nleakage $\\leq 5\\times 10^{-15}$\nCassini $|\\gamma-1|<10^{-5}$",
         transform=ax2.transAxes, fontsize=6.9,
         bbox=dict(boxstyle="round,pad=0.25", fc="#fdf6f0", ec="#e0b090", lw=0.7))

fig.savefig(os.path.join(FIG_DIR, "fig2_horizon_raychaudhuri_scalars.pdf"))
plt.close(fig)

# ==============================================================================
# FIG 3: Coupled Two-Wall Chiral Decoupling + 3+1D Magnetically Gauged K_4 SMG
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.90), gridspec_kw={"wspace": 0.34})

# Panel (a): Coupled Two-Wall Physical + Mirror Chiral Decoupling (Shared Live U(1) Gauge Field, 44,720 st.)
V_tw = np.array([0.0, 1.0, 2.5, 5.0])
hyb_phys  = np.array([0.10240, 0.10245, 0.10246, 0.10243])
hyb_mir   = np.array([0.10240, 0.08867, 0.04843, 0.02496])
hyb_cross = np.array([0.07168, 0.06207, 0.03651, 0.02179])

ax1.plot(V_tw, hyb_phys / hyb_phys[0], "o-", color="#1b7837", ms=5.0, label=r"Physical LH wall ($0.03\%$ lock!)")
ax1.plot(V_tw, hyb_mir / hyb_mir[0], "s-", color="#c0392b", ms=4.8, label=r"Mirror RH wall ($4.1\times$ crushed)")
ax1.plot(V_tw, hyb_cross / hyb_cross[0], "^--", color="#1f5aa6", ms=4.8, label=r"Cross-wall pairing ($3.3\times$ cut)")
ax1.set_xlabel(r"Mirror-wall SMG strength $V_{\mathrm{mir}} / t$")
ax1.set_ylabel("Normalized chiral weight")
ax1.set_title(r"(a) Shared-Gauge Two-Wall Slab ($44{,}720$ st.)", pad=6)
ax1.set_ylim(0.0, 1.18)
ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.7)
ax1.text(0.42, 0.62, "Ungauged $65{,}536$ st.:\n$w_{\\mathrm{mir}}/w_{\\mathrm{phys}}=159{,}377\\times$\n$Z_{\\mathrm{phys}}=0.9995, Z_{\\mathrm{mir}}=0$",
         transform=ax1.transAxes, fontsize=6.6,
         bbox=dict(boxstyle="round,pad=0.23", fc="#f4faf4", ec="#88b888", lw=0.7))

# Panel (b): Converged E_max=3 (>1.08M states/sector) 3+1D Magnetically Gauged K_4 All-6-Sector Audit
qs = np.arange(6)
dE_v0 = np.array([+0.378, -0.125, +0.011, -0.058, +0.032, +0.505])
dE_v3 = np.array([+1.791, +4.115, +3.513, +3.546, +2.389, +6.156])

w = 0.36
ax2.bar(qs - w/2, dE_v0, width=w, color="#95a5a6", edgecolor="#555555", lw=0.6, label=r"$V_{\mathrm{SMG}}=0$ (unstable $Q=1,3$)")
ax2.bar(qs + w/2, dE_v3, width=w, color="#1f5aa6", edgecolor="#0f2f5f", lw=0.6, label=r"$V_{\mathrm{SMG}}=3.0$ (all 6 gapped!)")
ax2.axhline(0.0, color="black", lw=0.9)
ax2.set_xticks(qs)
ax2.set_xticklabels([r"$Q=0$"+"\n(gap)", r"$+1$", r"$+2$", r"$+3$", r"$+4$", r"$+5$"])
ax2.set_ylabel(r"Sector excitation energy $\Delta E(Q) / t$")
ax2.set_title(r"(b) Converged 3+1D $K_4$ ($E_{\max}=3,4$; $2.51\mathrm{M}$ st.)", pad=6)
ax2.set_ylim(-0.85, 8.45)
ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.2)
ax2.text(0.03, 0.56, "$E_{\\max}=4$ ($2.51\\mathrm{M}$ st., $p_{\\mathrm{edge}}=0.48\\%$)\n$\\Delta E_1=1.785$ ($0.31\\%$), $\\omega_J=4.85t$\n$\\langle\\cos B_{1..4}\\rangle=[0.672,0.672,0.672,0.671]$",
         transform=ax2.transAxes, fontsize=5.55,
         bbox=dict(boxstyle="round,pad=0.20", fc="#f4f7fb", ec="#b0c4de", lw=0.7))

fig.savefig(os.path.join(FIG_DIR, "fig3_3d_magnetic_chiral_smg.pdf"))
plt.close(fig)

# ==============================================================================
# FIG 4: a_t-Invariant 4D Glass Matching & Hyper-K Fork + Tetrahedral PMNS
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.90), gridspec_kw={"wspace": 0.34})

# Panel (a): a_t-Invariant 4D Binary Ice Couplings & 1-Loop MSbar Matched SU(2)/SU(4)
cats = ["4D Cubic\n(z=8)", "4D Diam.\n(z=6)", "4D Glass\n(bare)", "4D Glass\nSU(2) MS", "4D Glass\nSU(4) MS"]
vals = [39.16, 64.40, 44.29, 41.92, 38.76]
cols4 = ["#7f8c8d", "#95a5a6", "#2980b9", "#1b7837", "#d95f02"]
x4 = np.arange(len(cats))
ax1.bar(x4, vals, width=0.56, color=cols4, edgecolor="#222222", lw=0.6, alpha=0.88)
ax1.axhline(42.16, color="#1b7837", lw=1.2, ls="--", label=r"Paper 5 RG $\alpha_U^{-1}=42.16$")
ax1.set_xticks(x4)
ax1.set_xticklabels(cats, fontsize=6.7)
ax1.set_ylabel(r"Inverse coupling $4\pi K_{\mathrm{iso}}$ or $\alpha^{-1}(\pi/a)$")
ax1.set_title(r"(a) $a_t$-Invariant 4D Ice & 1-Loop $\overline{\mathrm{MS}}$", pad=6)
ax1.set_ylim(0, 84)
ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.5)
ax1.text(0.45, 0.68, "$\\alpha_{2L}^{-1}=41.92$ ($0.6\\%$)\n$\\Delta_{24}=+3.16$ split:\nPS ($\\tau_p=\\infty$) vs.\n$\\mathrm{SO}(10)$ ($10^{35}$ yr)",
         transform=ax1.transAxes, fontsize=6.3,
         bbox=dict(boxstyle="round,pad=0.22", fc="#f4faf4", ec="#88b888", lw=0.7))

# Panel (b): Zero-Knob PMNS Neutrino Mixing + Honest Tension with Melted Glass
obs_names = [r"$\sin^2\theta_{12}$", r"$\sin^2\theta_{23}$", r"$10\times\sin^2\theta_{13}$"]
x2 = np.arange(3)
nufit_val = np.array([0.307, 0.572, 0.2203])
nufit_err = np.array([0.012, 0.020, 0.0056])
tbm_val   = np.array([1.0/3.0, 0.500, 0.000])
ps_qlc    = np.array([0.319, 0.487, 0.2500])

w2 = 0.24
ax2.errorbar(x2 - w2, nufit_val, yerr=nufit_err, fmt="ko", ms=4.8, capsize=3.0, label="NuFIT 5.3 (2024)", zorder=5)
ax2.bar(x2, tbm_val, width=w2, color="#95a5a6", alpha=0.80, label="Ideal $T_d$ Tetrahedron")
ax2.bar(x2 + w2, ps_qlc, width=w2, color="#1f5aa6", alpha=0.88, label=r"+ Pati-Salam $\sqrt{m_d/m_s}$")
ax2.scatter([2 + w2], [0.85], marker="^", s=38, color="#c0392b", zorder=6)
ax2.annotate("Melted glass:\n$10s_{13}^2=1.39$\n(tension!)", xy=(2 + w2, 0.83), xytext=(1.58, 0.56),
             arrowprops=dict(arrowstyle="->", lw=0.8, color="#c0392b"), fontsize=6.4, color="#c0392b")
ax2.set_xticks(x2)
ax2.set_xticklabels(obs_names, fontsize=7.8)
ax2.set_ylabel("Mixing parameter (scaled)")
ax2.set_title(r"(b) $T_d=S_4$ PMNS & Glass Tension", pad=6)
ax2.set_ylim(0.0, 0.94)
ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.4)

fig.savefig(os.path.join(FIG_DIR, "fig4_so10_msbar_instanton_flavor.pdf"))
plt.close(fig)

print("Regenerated all 4 audited vector PDF figures for Paper 7 cleanly!")
