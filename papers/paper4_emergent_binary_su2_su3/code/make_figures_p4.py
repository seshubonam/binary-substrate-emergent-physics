#!/usr/bin/env python3
"""Generate publication-quality vector PDF figures for Paper 4."""
import csv, json, os, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'legend.fontsize': 8.3,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'axes.linewidth': 0.9,
    'lines.linewidth': 1.6,
    'savefig.bbox': 'tight',
    'savefig.dpi': 300,
})

BASE = "/Users/bon/Documents/scrip/particle/papers/paper4_emergent_binary_su2_su3"
os.makedirs(f"{BASE}/figures", exist_ok=True)

# Load DQMC data (L=4, 6 and optionally L=8)
dqmc_rows = list(csv.DictReader(open(f"{BASE}/data/p4_dqmc.csv")))
l8_path = f"{BASE}/data/p4_dqmc_L8.csv"
if os.path.exists(l8_path) and os.path.getsize(l8_path) > 50:
    l8_rows = list(csv.DictReader(open(l8_path)))
    existing_Ls = {int(r["L"]) for r in dqmc_rows}
    for r in l8_rows:
        if int(r["L"]) not in existing_Ls:
            dqmc_rows.append(r)

su3_rows = list(csv.DictReader(open(f"{BASE}/data/p4_su3_4d.csv")))
p4_exact = json.load(open(f"{BASE}/data/p4_exact.json"))

Ls_avail = sorted({int(r["L"]) for r in dqmc_rows})

# =========================================================================
# FIGURE 1: SIGN-PROBLEM-FREE BINARY DQMC (L = 4, 6[, 8])
# =========================================================================
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.95))
palette = {4: ("#1b6ca8", "o"), 6: ("#d35400", "s"), 8: ("#1e8449", "^")}

# Panel (a): Double occupancy D(U/t) and local gauge moment m^2(U/t)
ax = axes[0]
for L in Ls_avail:
    sub = sorted([r for r in dqmc_rows if int(r["L"]) == L], key=lambda x: float(x["U_t"]))
    Us = np.array([float(r["U_t"]) for r in sub])
    docc = np.array([float(r["docc"]) for r in sub])
    docc_se = np.array([float(r["docc_se"]) for r in sub])
    m2 = np.array([float(r["m2_local"]) for r in sub])
    m2_se = np.array([float(r["m2_se"]) for r in sub])
    col, mk = palette[L]
    ax.errorbar(Us, docc, yerr=docc_se, marker=mk, color=col, capsize=3,
                label=rf'$D$ ($L={L}$, $N={L*L}$)')
    ax.errorbar(Us, m2, yerr=m2_se, marker=mk, color=col, ls='--', alpha=0.82, capsize=3,
                label=rf'$m^2$ (dashed, $L={L}$)' if L == Ls_avail[-1] else None)

ax.axhline(1.0, ls=':', color='#555555', lw=1.0, label=r'Exact $n_i=1$ balance ($m^2=1$)')
ax.text(0.73, 0.34, r'$\langle\mathrm{sgn}\rangle = +1.000000$' + '\n' + r'exact $\forall\, U/t, L$',
        transform=ax.transAxes, fontsize=8.3, ha='center',
        bbox=dict(boxstyle='round,pad=0.3', fc='#f4f8fb', ec='#1b6ca8', lw=0.8))
ax.set_xlabel(r'Binary balance penalty $U/t$ ($\beta t = 4.0$)')
ax.set_ylabel(r'Double occupancy $D$ / Local moment $m^2$')
ax.set_ylim(0.0, 1.07)
ax.set_title(r'(a) Sign-Free DQMC: Charge $\to$ Gauge', fontsize=10.5)
ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(0.0, 0.98), fontsize=7.6)
ax.grid(alpha=0.25)

# Panel (b): Staggered structure factor S_AF(pi, pi) & singlet bond inset
ax = axes[1]
for L in Ls_avail:
    sub = sorted([r for r in dqmc_rows if int(r["L"]) == L], key=lambda x: float(x["U_t"]))
    Us = np.array([float(r["U_t"]) for r in sub])
    saf = np.array([float(r["S_AF"]) for r in sub])
    saf_se = np.array([float(r["S_AF_se"]) for r in sub])
    col, mk = palette[L]
    if L == 8:
        ax.errorbar(Us[:-1], saf[:-1], yerr=saf_se[:-1], marker=mk, color=col, capsize=3,
                    label=rf'$S_{{\mathrm{{AF}}}}(\pi,\pi)$ ($L={L}$)')
        ax.errorbar(Us[-1:], saf[-1:], yerr=saf_se[-1:], marker=mk, color=col, mfc='white', capsize=3,
                    ls='none')
        ax.annotate(r'HS slowing' + '\n(4 chains)', xy=(7.95, saf[-1]), xytext=(6.25, 0.45),
                    fontsize=7.3, color=col, arrowprops=dict(arrowstyle='->', color=col, lw=0.8))
    else:
        ax.errorbar(Us, saf, yerr=saf_se, marker=mk, color=col, capsize=3,
                    label=rf'$S_{{\mathrm{{AF}}}}(\pi,\pi)$ ($L={L}$)')

ax.set_xlabel(r'Binary balance penalty $U/t$ ($\beta t = 4.0$)')
ax.set_ylabel(r'Staggered structure factor $S_{\mathrm{AF}}(\pi,\pi)$')
ax.set_title(r'(b) Emergent Singlet Growth vs. $L$', fontsize=10.5)
ax.legend(frameon=False, loc='upper left', fontsize=8.0)
ax.grid(alpha=0.25)

# Inset showing nearest-neighbor singlet bond -<S_i . S_j> approaching 2D Heisenberg 0.3346
ax_in = ax.inset_axes([0.16, 0.41, 0.40, 0.35])
for L in Ls_avail:
    sub = sorted([r for r in dqmc_rows if int(r["L"]) == L], key=lambda x: float(x["U_t"]))
    Us = np.array([float(r["U_t"]) for r in sub])
    bond = -np.array([float(r["bond_singlet"]) for r in sub])
    bond_se = np.array([float(r["bond_se"]) for r in sub])
    col, mk = palette[L]
    ax_in.errorbar(Us, bond, yerr=bond_se, marker=mk, markersize=3.2, lw=1.1, color=col, capsize=2)
ax_in.axhline(0.3346, ls=':', color='#444444', lw=0.9)
ax_in.text(0.4, 0.348, '2D Heis.', fontsize=6.8, color='#444444')
ax_in.set_ylabel(r'$-\langle \mathbf{S}_i\!\cdot\!\mathbf{S}_j\rangle$', fontsize=7.5, labelpad=1.5)
ax_in.set_xlabel(r'$U/t$', fontsize=7.5, labelpad=1.5)
ax_in.tick_params(labelsize=6.8)
ax_in.set_ylim(0.0, 0.41)
ax_in.grid(alpha=0.2)

plt.tight_layout(w_pad=2.2)
plt.savefig(f"{BASE}/figures/fig1_dqmc_signfree.pdf")
plt.close()

# =========================================================================
# FIGURE 2: 4D CONTINUOUS EMERGENT SU(3) QCD SCALING & MULTI-STRAND COUPLING
# =========================================================================
betas = np.array([float(r["beta"]) for r in su3_rows])
P_m   = np.array([float(r["P_mean"]) for r in su3_rows])
P_se  = np.array([float(r["P_se"]) for r in su3_rows])
c22   = np.array([float(r["chi22_mean"]) for r in su3_rows])
c22_s = np.array([float(r["chi22_se"]) for r in su3_rows])
c33   = np.array([float(r["chi33_mean"]) for r in su3_rows])
c33_s = np.array([float(r["chi33_se"]) for r in su3_rows])

fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.95))

# Panel (a): Creutz ratios chi(2,2) & chi(3,3) vs beta + 1-loop QCD Asymptotic Freedom slope
ax = axes[0]
m22 = np.isfinite(c22) & (c22 > 0)
m33 = np.isfinite(c33) & (c33 > 0) & (betas >= 5.4)
ax.errorbar(betas[m22], c22[m22], yerr=c22_s[m22], marker='o', color='#1b6ca8', capsize=3,
            label=r'$\chi(2,2)$ ($6^4$ emergent $SU(3)$)')
ax.errorbar(betas[m33], c33[m33], yerr=c33_s[m33], marker='s', color='#c0392b', capsize=3,
            label=r'$\chi(3,3)$ ($6^4$ emergent $SU(3)$)')

# Fit measured WLS slope on chi(3,3) for beta in [5.4, 6.2]
fit_mask = m33 & (betas >= 5.4) & (betas <= 6.2)
b_fit = betas[fit_mask]
y_fit = np.log(c33[fit_mask])
sy_fit = c33_s[fit_mask] / c33[fit_mask]
coef = np.polyfit(b_fit, y_fit, 1, w=1.0 / sy_fit)
slope_meas = -coef[0]
b_ref = np.linspace(5.35, 6.28, 60)
slope_1loop = 8.0 * math.pi * math.pi / 33.0
c_anchor = c33[np.argmin(np.abs(betas - 5.8))]
ax.plot(b_ref, c_anchor * np.exp(-slope_1loop * (b_ref - 5.8)), '--', color='#222222', lw=1.4,
        label=rf'1-loop QCD slope $8\pi^2/33 = {slope_1loop:.2f}$')

# Mark discrete Sigma(1080) freezing wall at beta_c = 3.93!
ax.axvline(3.93, ls=':', color='#7d3c98', lw=1.4)
ax.text(4.02, 0.44, r'Discrete $\Sigma(1080)$' + '\n' + r'freezing wall' + '\n' + r'$\beta_c = 3.93$',
        fontsize=7.7, color='#7d3c98')
ax.axvspan(5.4, 6.25, color='#eef6ee', alpha=0.55, zorder=0)
ax.text(5.82, 0.92, 'QCD scaling\nwindow', fontsize=7.7, color='#1e8449', ha='center')

ax.set_yscale('log')
ax.set_xlim(2.85, 6.35)
ax.set_ylim(0.055, 2.5)
ax.set_xlabel(r'Inverse gauge coupling $\beta = 6 / g_0^2$')
ax.set_ylabel(r'Creutz ratio $\chi(R, R) \simeq \sigma a^2$')
ax.set_title(r'(a) 4D Emergent $SU(3)$: Past $\Sigma(1080)$ Wall', fontsize=10.5)
ax.legend(frameon=False, loc='lower left', fontsize=7.6)
ax.grid(alpha=0.25)

# Panel (b): Average plaquette <P(beta)> + multi-strand bare coupling 1/alpha_0(M) inset
ax = axes[1]
ax.errorbar(betas, P_m, yerr=P_se, marker='o', color='#1b6ca8', capsize=3,
            label=r'4D $6^4$ continuous emergent $SU(3)$ $\langle P\rangle$')
b_wc = np.linspace(5.0, 6.3, 60)
ax.plot(b_wc, 1.0 - 2.0 / b_wc - 1.2 / (b_wc ** 2), '--', color='#c0392b', lw=1.2,
        label=r'Weak-coupling $1 - 2/\beta - O(\beta^{-2})$')
b_sc = np.linspace(2.9, 4.5, 40)
ax.plot(b_sc, b_sc / 18.0, ':', color='#555555', lw=1.2, label=r'Strong-coupling $\beta / 18$')
ax.axvline(3.93, ls=':', color='#7d3c98', lw=1.3)
ax.text(4.00, 0.36, r'$\Sigma(1080)$' + '\n' + r'wall', fontsize=7.5, color='#7d3c98')
ax.set_xlabel(r'Inverse gauge coupling $\beta = 6 / g_0^2$')
ax.set_ylabel(r'Average plaquette $\langle P \rangle = \frac{1}{3}\mathrm{Re}\,\mathrm{Tr}\,U_{p}$')
ax.set_xlim(2.85, 6.35)
ax.set_ylim(0.16, 0.69)
ax.set_title(r'(b) Smooth Plaquette Crossover & Strands', fontsize=10.5)
ax.legend(frameon=False, loc='upper left', fontsize=7.6)
ax.grid(alpha=0.25)

# Inset: M-strand binary edge bare coupling 1/alpha_0(M) vs GUT ~ 42
ax_in = ax.inset_axes([0.57, 0.13, 0.40, 0.38])
ms = [r["M_strands"] for r in p4_exact["multistrand_scaling"]]
inva = [r["inv_alpha_0"] for r in p4_exact["multistrand_scaling"]]
ax_in.bar(ms, inva, color=['#85c1e9', '#5dade2', '#3498db', '#1e8449', '#2e86c1'], width=0.58, edgecolor='#222', lw=0.6)
ax_in.axhline(42.0, ls='--', color='#c0392b', lw=1.0)
ax_in.text(0.85, 44.5, r'$\alpha_{\mathrm{GUT}}^{-1}\approx 42$', fontsize=6.8, color='#c0392b')
ax_in.set_xlabel(r'Strands $M$', fontsize=7.3, labelpad=1.5)
ax_in.set_ylabel(r'$\alpha_0^{-1}(M)$', fontsize=7.3, labelpad=1.5)
ax_in.set_xticks(ms)
ax_in.tick_params(labelsize=6.8)
ax_in.set_ylim(0, 60)

plt.tight_layout(w_pad=2.2)
plt.savefig(f"{BASE}/figures/fig2_4d_su3_vs_discrete.pdf")
plt.close()

print(f"Generated Paper 4 figures cleanly (DQMC Ls={Ls_avail}, weighted chi33 slope={slope_meas:.3f} vs 1-loop={slope_1loop:.3f})")
