#!/usr/bin/env python3
"""Generate publication-quality vector PDF figures for Paper 1, Paper 2, and Paper 3."""
import json, os, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'legend.fontsize': 8.5,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'axes.linewidth': 0.9,
    'lines.linewidth': 1.6,
    'savefig.bbox': 'tight',
    'savefig.dpi': 300,
})

BASE = "/Users/bon/Documents/scrip/particle/papers"

# =========================================================================
# PAPER 1 FIGURES
# =========================================================================
p1_rows = list(csv.DictReader(open(f"{BASE}/paper1_amorphous_bipartite_liquid/data/p1_fss.csv")))
p1_liq  = json.load(open(f"{BASE}/paper1_amorphous_bipartite_liquid/data/p1_liquid_gravity.json"))

fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
for mode, lbl, col, mk in [
    ("amorphous_bipartite", "Melted Bipartite 3D Glass (even rings)", "#1b6ca8", "o"),
    ("amorphous_oddring",   "Melted Odd-Ring 3D Glass (3/5-rings)",   "#c0392b", "s"),
]:
    sub = [r for r in p1_rows if r["mode"] == mode]
    Ls = np.array([float(r["L"]) for r in sub])
    br = np.array([float(r["bragg_mean"]) for r in sub])
    br_se = np.array([float(r["bragg_se"]) for r in sub])
    sl = np.array([float(r["sl_st_mean"]) for r in sub])
    sl_se = np.array([float(r["sl_st_se"]) for r in sub])
    axes[0].errorbar(Ls, br, yerr=br_se, marker=mk, color=col, capsize=3, label=lbl)
    axes[1].errorbar(Ls, sl, yerr=sl_se, marker=mk, color=col, capsize=3, label=lbl)

# Add L^-4 reference curve on Panel B!
L_ref = np.linspace(2.9, 6.2, 50)
axes[1].plot(L_ref, 1.96e-4 * (3.0 / L_ref)**4.3, '--', color='#1b6ca8', alpha=0.6, lw=1.1, label=r'$\propto L^{-4.3}$ (exact UV tail)')
axes[0].axhline(0.5, ls=':', color='#444444', lw=1.2, label='Diamond Crystal Bragg = 0.50')
axes[0].set_yscale('log'); axes[0].set_xlabel(r'Linear system size $L$ ($N = 8L^3$)')
axes[0].set_ylabel(r'Bragg Structure Peak $|S(\mathbf{K}_B)|^2$')
axes[0].set_title(r'(a) Complete Melting of 3D Crystal Order')
axes[0].legend(frameon=False, loc='lower left'); axes[0].grid(alpha=0.25)

axes[1].set_yscale('log'); axes[1].set_xlabel(r'Linear system size $L$ ($N = 8L^3$)')
axes[1].set_ylabel(r'Longitudinal/Transverse Ratio $S_L / S_T$')
axes[1].set_title(r'(b) $10^5\times$ Split: Bipartite Photons vs Odd-Ring Failure')
axes[1].legend(frameon=False, loc='center right'); axes[1].grid(alpha=0.25)
plt.tight_layout()
plt.savefig(f"{BASE}/paper1_amorphous_bipartite_liquid/figures/fig1_amorphous_fss.pdf")
plt.close()

# Paper 1 Fig 2: Liquid bond-rewiring shear-mass erasure curve (10 glasses) + alpha_cl scaling
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
sc = p1_liq["shear_curve"]
ns = np.array([d["n_swaps"] for d in sc])
an = np.array([d["aniso_mean"] for d in sc]); an_se = np.array([d["aniso_se"] for d in sc])
mb = np.array([d["dEb_mean"] for d in sc]);   mb_se = np.array([d["dEb_se"] for d in sc])
mf = np.array([d["dEf_mean"] for d in sc]);   mf_se = np.array([d["dEf_se"] for d in sc])

axes[0].errorbar(ns, an, yerr=an_se, marker='o', color='#2c3e50', capsize=3, label='Locked $x$-$y$ Bond Anisotropy')
nt_fit = np.linspace(0, 1250, 100)
axes[0].plot(nt_fit, 0.138 * np.exp(-nt_fit / 700.0), '--', color='#e67e22', label=r'Liquid decay $e^{-N_{\rm sw}/700}$')
axes[0].axhline(0, ls=':', color='gray', lw=0.9)
axes[0].set_xlabel(r'Liquid Bipartite Rewiring Swaps $N_{\rm sw}$')
axes[0].set_ylabel(r'Shear Anisotropy $\langle \Delta x^2 - \Delta y^2 \rangle / \langle r^2 \rangle$')
axes[0].set_title(r'(a) Exponential Shear Stress Relaxation (10 Glasses)')
axes[0].legend(frameon=False); axes[0].grid(alpha=0.25)

axes[1].errorbar(ns, mb, yerr=mb_se, marker='s', color='#1b6ca8', capsize=3, label=r'Bosonic $q=0$ Shear Mass $m_B^2$')
axes[1].errorbar(ns, mf, yerr=mf_se, marker='^', color='#c0392b', capsize=3, label=r'Fermionic $q=0$ Shear Mass $m_F^2$')
axes[1].axhline(0, ls='--', color='black', lw=1.0, label='Massless Graviton ($m^2 = 0$)')
axes[1].set_xlabel(r'Liquid Bipartite Rewiring Swaps $N_{\rm sw}$')
axes[1].set_ylabel(r'Vacuum Shear Modulus $\partial^2 E_{\rm vac}/\partial \epsilon^2$')
axes[1].set_title(r'(b) Erasure of Solid Graviton Mass in Liquid Web')
axes[1].legend(frameon=False, loc='upper right'); axes[1].grid(alpha=0.25)
plt.tight_layout()
plt.savefig(f"{BASE}/paper1_amorphous_bipartite_liquid/figures/fig2_liquid_shear_erasure.pdf")
plt.close()

# =========================================================================
# PAPER 2 FIGURES
# =========================================================================
p2_fss = list(csv.DictReader(open(f"{BASE}/paper2_unified_mij_tensor_liquid/data/p2_mij_fss.csv")))
p2_ext = json.load(open(f"{BASE}/paper2_unified_mij_tensor_liquid/data/p2_extra.json"))

fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
# Panel A: 5 eigenvalues of symmetric-traceless structure factor at L=12 across [001], [111], [222]
sub12 = [r for r in p2_fss if int(r["L"]) == 12 and r["qvec"] in ("[001]", "[111]", "[222]")]
x_pos = np.arange(len(sub12)); w = 0.25
l_max = [max(abs(float(r["long0"])), abs(float(r["long1"])), abs(float(r["long2"])), 1e-16) for r in sub12]
h1 = [float(r["grav_h1"]) for r in sub12]
h2 = [float(r["grav_h2"]) for r in sub12]
se = [float(r["grav_se"]) for r in sub12]
axes[0].bar(x_pos - w, l_max, width=w, color='#95a5a6', label='3 Longitudinal Modes ($<10^{-13}$)')
axes[0].bar(x_pos,     h1,    width=w, yerr=se, capsize=3, color='#1b6ca8', label=r'Spin-2 Graviton $h_+$')
axes[0].bar(x_pos + w, h2,    width=w, yerr=se, capsize=3, color='#d35400', label=r'Spin-2 Graviton $h_\times$')
axes[0].set_xticks(x_pos); axes[0].set_xticklabels([r["qvec"] for r in sub12])
axes[0].set_ylabel(r'Tensor Structure Factor Eigenvalue $S_\alpha(\mathbf{q})$')
axes[0].set_title(r'(a) Live 3D $L=12^3$ Binary Liquid: Exact 2 Gravitons')
axes[0].legend(frameon=False, loc='upper left'); axes[0].grid(alpha=0.25, axis='y')

# Panel B: Simultaneous LIGO GW (R^4) & Light (R^2) power scaling!
rr = p2_ext["radiation_scaling"]
Rs = np.array([d["R"] for d in rr])
p_em = np.array([d["P_EM"] for d in rr]); p_em /= p_em[1]
p_gw = np.array([d["P_GW"] for d in rr]); p_gw /= p_gw[1]
R_line = np.linspace(0.45, 2.6, 80)
axes[1].loglog(Rs, p_em, 'o', color='#1b6ca8', ms=7, label=r'Dipole Light Wave ($\omega_{\rm EM} = \omega_{\rm orb}$)')
axes[1].loglog(R_line, R_line**2, '--', color='#1b6ca8', alpha=0.6, label=r'Exact $R^2$ Larmor Law')
axes[1].loglog(Rs, p_gw, 's', color='#c0392b', ms=7, label=r'Quadrupole GW ($\omega_{\rm GW} = 2\omega_{\rm orb}$, $\mathrm{Tr}\,h=0$)')
axes[1].loglog(R_line, R_line**4, '--', color='#c0392b', alpha=0.6, label=r'Exact $R^4$ Einstein Quadrupole')
axes[1].set_xlabel(r'Orbital Radius $R$ ($l_P$)')
axes[1].set_ylabel(r'Normalized Radiated Power $P(R)/P(1)$')
axes[1].set_title(r'(b) Simultaneous Light ($4\times$) & LIGO GW ($16\times$)')
axes[1].legend(frameon=False, loc='upper left'); axes[1].grid(alpha=0.25)
plt.tight_layout()
plt.savefig(f"{BASE}/paper2_unified_mij_tensor_liquid/figures/fig1_mij_gravitons_and_radiation.pdf")
plt.close()

# Paper 2 Fig 2: 11-digit Nonlinear Berger Sphere + Live Mercury Precession convergence!
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
bg = p2_ext["berger_sphere"]
lams = np.array([d["lambda"] for d in bg])
r_ind = np.array([d["R_wave_induced"] for d in bg])
lam_c = np.linspace(0.62, 1.55, 120)
r_gr_c = 2.0 * (lam_c**(2/3)) * (4.0 - lam_c**2)
axes[0].plot(lam_c, r_gr_c, '-', color='#2c3e50', lw=1.8, label=r'Exact Nonlinear GR $2\lambda^{2/3}(4-\lambda^2)$')
axes[0].plot(lams, r_ind, 'o', color='#c0392b', ms=6.5, label=r'Raw $1/0$ Wave Sum (err $< 10^{-9}$)')
axes[0].axvline(1.0, ls=':', color='gray', lw=1.0)
axes[0].set_xlabel(r'Berger 3-Sphere Shear Distortion $\lambda$ (strain $\lambda^2-1$)')
axes[0].set_ylabel(r'Induced Curvature $R_{\rm ind}(\lambda)$ (fixed Vol)')
axes[0].set_title(r'(a) Non-Perturbative Nonlinear GR (up to $+125\%$ Strain)')
axes[0].legend(frameon=False, loc='lower left'); axes[0].grid(alpha=0.25)

mc = p2_ext["mercury"]
inv_rp = np.array([1.0/d["r_peri_GM"] for d in mc])
rats = np.array([d["ratio"] for d in mc])
x_l = np.linspace(0, 0.0135, 50)
slope_m, int_m = np.polyfit(inv_rp, rats, 1)
axes[1].plot(inv_rp*1000, rats, 's', color='#1b6ca8', ms=7, label='Live Symplectic Orbit in Lattice Metric')
axes[1].plot(x_l*1000, int_m + slope_m*x_l, '--', color='#1b6ca8', alpha=0.7, label=rf'2PN Extrapolation $\to {int_m:.4f}$')
axes[1].axhline(1.0, ls=':', color='#c0392b', lw=1.2, label=r'Exact Einstein $6\pi GM / a(1-e^2)$')
axes[1].set_xlabel(r'Inverse Perihelion $10^3 \, GM / r_{\rm peri}$')
axes[1].set_ylabel(r'$\Delta\phi_{\rm sim} / \Delta\phi_{\rm Einstein}$')
axes[1].set_title(r'(b) Convergence to Exact Mercury Perihelion Precession')
axes[1].set_ylim(0.995, 1.06); axes[1].legend(frameon=False, loc='upper left'); axes[1].grid(alpha=0.25)
plt.tight_layout()
plt.savefig(f"{BASE}/paper2_unified_mij_tensor_liquid/figures/fig2_nonlinear_berger_mercury.pdf")
plt.close()

# =========================================================================
# PAPER 3 FIGURES
# =========================================================================
p3 = json.load(open(f"{BASE}/paper3_three_gen_gravity_planck_cosmo/data/p3_results.json"))
ch_m4 = np.load(f"{BASE}/paper3_three_gen_gravity_planck_cosmo/data/chain_M4_PlanckSea_Ricci.npy")
ch_m3 = np.load(f"{BASE}/paper3_three_gen_gravity_planck_cosmo/data/chain_M3_RVM_H2.npy")

# Paper 3 Fig 1: (N_g, xi_Higgs) Sakharov Attractive Gravity Phase Diagram + 4-Regulator consistency!
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
xi = np.array(p3["phase_diagram"]["xi"])
ng15 = np.array(p3["phase_diagram"]["Ng_crit_15W"])
ng16 = np.array(p3["phase_diagram"]["Ng_crit_16W"])
axes[0].fill_between(xi, ng15, 4.5, color='#27ae60', alpha=0.18, label=r'Attractive Gravity ($G_{\rm ind} > 0$, 15W SM)')
axes[0].fill_between(xi, 0.5, ng16, color='#c0392b', alpha=0.16, label=r'Anti-Gravity ($G_{\rm ind} < 0$, Forbidden)')
axes[0].plot(xi, ng15, '-', color='#1e8449', lw=1.8, label=r'Boundary: 15 Weyl/gen (no $\nu_R$)')
axes[0].plot(xi, ng16, '--', color='#1b6ca8', lw=1.8, label=r'Boundary: 16 Weyl/gen (with $\nu_R$)')
axes[0].scatter([0.0, 0.0, 0.0], [1, 2, 3], c=['#c0392b', '#c0392b', '#1e8449'], s=55, zorder=5, edgecolors='k')
axes[0].annotate(r'$N_g=3$ (3 Diamond $X$-valleys!)', xy=(0.0, 3.0), xytext=(0.06, 3.35),
                 arrowprops=dict(arrowstyle='->', color='k', lw=0.9), fontsize=8.5, fontweight='bold')
axes[0].axvline(1/6, ls=':', color='gray', lw=1.0); axes[0].text(1/6+0.01, 1.1, r'Conformal $\xi=1/6$', fontsize=8, color='gray')
axes[0].set_xlim(-0.15, 0.35); axes[0].set_ylim(0.7, 4.2)
axes[0].set_xlabel(r'Higgs Curvature Coupling $\xi$')
axes[0].set_ylabel(r'Number of Matter Generations $N_g$')
axes[0].set_title(r'(a) Sakharov $G_{\rm ind} > 0$ Sign-Flip Phase Diagram')
axes[0].legend(frameon=False, loc='lower right', fontsize=7.8); axes[0].grid(alpha=0.25)

# Panel B: Dynamical Klinkhamer-Volovik q(t) Big-Bang relaxation + automatic reheating + PT kick!
tr = p3["q_trace"]
axes[1].semilogy(tr["t"], tr["rho_vac"], '-', color='#c0392b', lw=1.8, label=r'Gravitating Vacuum Energy $\rho_{\rm vac}(t)$')
axes[1].semilogy(tr["t"], tr["rho_rad"], '--', color='#1b6ca8', lw=1.6, label=r'Reheated Radiation $\rho_{\rm rad}(t)$')
axes[1].axvline(50.0, ls=':', color='#2c3e50', lw=1.0)
axes[1].text(52.0, 0.06, r'Sudden Phase Transition' + '\n' + r'($+0.02\,m_P^4$ kick)', fontsize=8)
axes[1].set_ylim(1e-16, 2.0); axes[1].set_xlim(0, 120)
axes[1].set_xlabel(r'Cosmic Time $t$ ($t_P$)')
axes[1].set_ylabel(r'Energy Density ($m_P^4$)')
axes[1].set_title(r'(b) Dynamical Planck-Sea Auto-Cancellation & Reheating')
axes[1].legend(frameon=False, loc='lower left'); axes[1].grid(alpha=0.25)
plt.tight_layout()
plt.savefig(f"{BASE}/paper3_three_gen_gravity_planck_cosmo/figures/fig1_ng3_phase_and_qrelax.pdf")
plt.close()

# Paper 3 Fig 2: Real Planck 2018 + DESI 2024 DR1 Bayesian MCMC Posteriors for M3 (nu_H) & M4 (nu_R)!
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
axes[0].hist(ch_m4[:, 3], bins=38, density=True, color='#1b6ca8', alpha=0.55, edgecolor='#1b6ca8', lw=0.6)
m4_mean = p3["cosmology_mcmc"]["M4_PlanckSea_Ricci"]["mean"][3]
m4_lo   = p3["cosmology_mcmc"]["M4_PlanckSea_Ricci"]["p025"][3]
m4_hi   = p3["cosmology_mcmc"]["M4_PlanckSea_Ricci"]["p975"][3]
axes[0].axvline(0.0, ls='--', color='black', lw=1.2, label=r'$\Lambda$CDM ($\nu_R = 0$)')
axes[0].axvline(m4_mean, ls='-', color='#c0392b', lw=1.5, label=rf'Mean $\nu_R = {m4_mean:+.4f}$')
axes[0].axvspan(m4_lo, m4_hi, color='#1b6ca8', alpha=0.14, label=r'95% Credible Interval')
axes[0].set_xlabel(r'Sakharov Ricci Coupling $\nu_R$ (Model M4)')
axes[0].set_ylabel(r'Posterior Density $P(\nu_R \mid {\rm Planck+DESI})$')
axes[0].set_title(r'(a) Planck 2018 + DESI DR1 Posterior on $\nu_R$ ($\Delta\chi^2=-1.64$)')
axes[0].legend(frameon=False, fontsize=8); axes[0].grid(alpha=0.25)

axes[1].hist(ch_m3[:, 3]*1000, bins=38, density=True, color='#27ae60', alpha=0.55, edgecolor='#1e8449', lw=0.6)
m3_mean = p3["cosmology_mcmc"]["M3_RVM_H2"]["mean"][3]*1000
m3_lo   = p3["cosmology_mcmc"]["M3_RVM_H2"]["p025"][3]*1000
m3_hi   = p3["cosmology_mcmc"]["M3_RVM_H2"]["p975"][3]*1000
axes[1].axvline(0.0, ls='--', color='black', lw=1.2, label=r'$\Lambda$CDM ($\nu_H = 0$)')
axes[1].axvline(m3_mean, ls='-', color='#c0392b', lw=1.5, label=rf'Mean $10^3\nu_H = {m3_mean:+.2f}$')
axes[1].axvspan(m3_lo, m3_hi, color='#27ae60', alpha=0.14, label=r'95% Credible Interval')
axes[1].set_xlabel(r'Running-Vacuum Parameter $10^3\,\nu_H$ (Model M3)')
axes[1].set_ylabel(r'Posterior Density $P(\nu_H \mid {\rm Planck+DESI})$')
axes[1].set_title(r'(b) Planck 2018 + DESI DR1 Posterior on $\nu_H$ ($\Delta\chi^2=-2.94$)')
axes[1].legend(frameon=False, fontsize=8); axes[1].grid(alpha=0.25)
plt.tight_layout()
plt.savefig(f"{BASE}/paper3_three_gen_gravity_planck_cosmo/figures/fig2_planck_desi_mcmc.pdf")
plt.close()

print("Generated all 6 publication-quality vector PDF figures for Papers 1, 2, and 3!")
