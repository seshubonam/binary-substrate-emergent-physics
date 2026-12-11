#!/usr/bin/env python3
"""Generate publication-quality vector PDF figures for Paper 5."""
import csv, json, os, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 10.5,
    'axes.titlesize': 10.5,
    'legend.fontsize': 7.8,
    'xtick.labelsize': 8.8,
    'ytick.labelsize': 8.8,
    'axes.linewidth': 0.9,
    'lines.linewidth': 1.6,
    'savefig.bbox': 'tight',
    'savefig.dpi': 300,
})

BASE = "/Users/bon/Documents/scrip/particle/papers/paper5_chiral_smg_patisalam_predictions"
os.makedirs(f"{BASE}/figures", exist_ok=True)

smg_rows = list(csv.DictReader(open(f"{BASE}/data/p5_smg_65k.csv")))
unif_data = json.load(open(f"{BASE}/data/p5_unif_and_preds.json"))
gal_txt = open(f"{BASE}/data/p5_galileo_48.txt").read()

# Parse 48^3 Galileo back-reaction numbers cleanly from p5_galileo_48.txt
r_vals, a_live, a_newt = [], [], []
for m in re.finditer(r'r0\s*=\s*(\d+):\s*live a_r\s*=\s*([-\d.e+]+)\s*vs exact Newton -GM/r\^2\s*=\s*([-\d.e+]+)', gal_txt):
    r_vals.append(float(m.group(1)))
    a_live.append(abs(float(m.group(2))))
    a_newt.append(abs(float(m.group(3))))
gal_m, gal_a = [], []
for m in re.finditer(r'Mass m\s*=\s*([\d.]+):\s*free-fall acceleration a_r\s*=\s*([-\d.e+]+)', gal_txt):
    gal_m.append(float(m.group(1)))
    gal_a.append(abs(float(m.group(2))) * 1e5)

# =========================================================================
# FIGURE 1: 65,536-STATE PROPAGATING SMG & 48^3 LIVE GALILEO BACK-REACTION
# =========================================================================
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.95))

# Panel (a): 65,536-state SMG gaps + zero bilinear order parameter
ax = axes[0]
vs = np.array([float(r["V_t"]) for r in smg_rows])
ge = np.array([float(r["gap_even"]) for r in smg_rows])
go = np.array([float(r["gap_odd"]) for r in smg_rows])
ax.plot(vs, ge, 'o-', color='#1b6ca8', label=r'Even-parity gap $\Delta E_{\mathrm{even}}$')
ax.plot(vs, go, 's--', color='#c0392b', label=r'Odd-parity gap $\Delta E_{\mathrm{odd}}$')
ax.fill_between(vs, 0, ge, color='#1b6ca8', alpha=0.08)
ax.text(0.47, 0.06, r'Full $2^{16}=65{,}536$-state chain' + '\n' +
        r'Unique $\mathrm{deg}=1$ for $V/t>0$' + '\n' +
        r'$\max|\langle i\gamma_a\gamma_b\rangle| < 2\times 10^{-14}$',
        transform=ax.transAxes, fontsize=7.6,
        bbox=dict(boxstyle='round,pad=0.3', fc='#f4f8fb', ec='#1b6ca8', lw=0.8))
ax.set_xlabel(r'Pure 4-body binary SMG coupling $V_{\mathrm{SMG}}/t$')
ax.set_ylabel(r'Many-body excitation gap $\Delta E / t$')
ax.set_title(r'(a) $65{,}536$-State Propagating Binary SMG', fontsize=10.5)
ax.legend(frameon=False, loc='upper left')
ax.grid(alpha=0.25)

# Panel (b): 48^3 Live Back-Reaction Free-Fall + Galileo Inset
ax = axes[1]
r_ref = np.linspace(5.5, 13.0, 60)
gm_scale = a_newt[1] * (r_vals[1] ** 2)
ax.plot(r_ref, gm_scale / (r_ref ** 2) * 1e5, '--', color='#333333', lw=1.3,
        label=r'Exact Newton $G_{\mathrm{eff}} M / r^2$')
ax.plot(r_vals, np.array(a_live) * 1e5, 'o-', color='#1e8449', markersize=6,
        label=r'Live $48^3$ binary wavepacket $|a_r|$')
ax.set_xlabel(r'Initial drop distance $r_0$ (lattice cells)')
ax.set_ylabel(r'Free-fall acceleration $|a_r| \times 10^5$')
ax.set_title(r'(b) $48^3$ Live Back-Reaction & Galileo Test', fontsize=10.5)
ax.legend(frameon=False, loc='lower left')
ax.grid(alpha=0.25)

# Inset: Galileo Equivalence Principle across 4x mass range (m = 0.5, 1.0, 2.0)
ax_in = ax.inset_axes([0.46, 0.44, 0.50, 0.46])
bars = ax_in.bar(range(len(gal_m)), gal_a, color=['#5dade2', '#2e86c1', '#1b4f72'], width=0.52, edgecolor='#222', lw=0.6)
ax_in.set_xticks(range(len(gal_m)))
ax_in.set_xticklabels([str(m) for m in gal_m])
ax_in.axhline(np.mean(gal_a), ls=':', color='#c0392b', lw=1.0)
ax_in.set_ylim(0, 1.48)
ax_in.set_xlabel(r'Probe mass $m$ ($r_0=8$)', fontsize=7.2, labelpad=1.5)
ax_in.set_ylabel(r'$|a_r|\times 10^5$', fontsize=7.2, labelpad=1.5)
ax_in.set_title(r'Galileo spread $2.36\%$', fontsize=7.4, pad=2.5)
ax_in.tick_params(labelsize=6.8)

plt.tight_layout(w_pad=2.2)
plt.savefig(f"{BASE}/figures/fig1_smg65k_and_galileo48.pdf")
plt.close()

# =========================================================================
# FIGURE 2: z=4 PATI-SALAM 3-FORCE UNIFICATION & CALM-SEA HIGGS CRITICALITY
# =========================================================================
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.95))

# Panel (a): Exact zero-SUSY 3-force RG running via z=4 Pati-Salam
ax = axes[0]
ps = unif_data["pati_salam"]
ax.plot(ps["sm_grid"], ps["sm_a1"], '-', color='#1b6ca8', label=r'$\alpha_1^{-1}$ / $\alpha_{2R}^{-1}$')
ax.plot(ps["sm_grid"], ps["sm_a2"], '-', color='#1e8449', label=r'$\alpha_2^{-1}$ / $\alpha_{2L}^{-1}$')
ax.plot(ps["sm_grid"], ps["sm_a3"], '-', color='#c0392b', label=r'$\alpha_3^{-1}$ / $\alpha_{4C}^{-1}$')
# Pure SM missed crossing (faint dotted)
ax.plot(ps["sm_cont_grid"], ps["smc_a1"], ':', color='#1b6ca8', alpha=0.45, lw=1.1)
ax.plot(ps["sm_cont_grid"], ps["smc_a2"], ':', color='#1e8449', alpha=0.45, lw=1.1)
ax.plot(ps["sm_cont_grid"], ps["smc_a3"], ':', color='#c0392b', alpha=0.45, lw=1.1)
# Pati-Salam unified crossing (solid)
ax.plot(ps["ps_grid"], ps["ps_a2r"], '-', color='#1b6ca8', lw=2.0)
ax.plot(ps["ps_grid"], ps["ps_a2l"], '-', color='#1e8449', lw=2.0)
ax.plot(ps["ps_grid"], ps["ps_a4"],  '-', color='#c0392b', lw=2.0)
ax.axvline(ps["log10_M_PS"], ls='--', color='#7d3c98', lw=1.1)
ax.text(ps["log10_M_PS"] + 0.22, 11.0, r'$M_{\mathrm{PS}}$' + '\n' + r'$10^{11.9}$ GeV',
        fontsize=7.3, color='#7d3c98', ha='left')
ax.axhline(42.68, ls='-.', color='#d35400', lw=1.1, label=r'$z=4$ diamond $\alpha_0^{-1}=42.7$')
ax.plot(ps["log10_M_U"], ps["alpha_U_inv"], '*', color='#111111', markersize=10, zorder=10,
        label=rf'Exact crossing $\alpha_U^{{-1}}={ps["alpha_U_inv"]:.1f}$')
ax.set_xlabel(r'Energy scale $\log_{10}(\mu / \mathrm{GeV})$')
ax.set_ylabel(r'Inverse gauge coupling $\alpha_i^{-1}(\mu)$')
ax.set_xlim(1.8, 16.5)
ax.set_ylim(5, 64)
ax.set_title(r'(a) Zero-SUSY $z=4$ Pati–Salam Unification', fontsize=10.5)
ax.legend(frameon=True, facecolor='white', framealpha=0.92, edgecolor='#cccccc', loc='lower right', fontsize=7.1)
ax.grid(alpha=0.25)

# Panel (b): Calm-sea lambda(M_P)=0 Higgs-Top criticality curve
ax = axes[1]
hc = unif_data["higgs_criticality"]
mts = np.array([r["M_t_GeV"] for r in hc])
mhs = np.array([r["m_H_pole_GeV"] for r in hc])
ax.plot(mts, mhs, 'o-', color='#1b6ca8', lw=2.0, label=r'Calm-sea $\lambda(M_P)=0$ (2-loop SM)')
ax.axhspan(125.25 - 0.17, 125.25 + 0.17, color='#1e8449', alpha=0.35, label=r'LHC $m_H = 125.25\pm 0.17$ GeV')
ax.axhline(125.25, ls='--', color='#1e8449', lw=1.0)
ax.axvspan(172.57 - 0.29, 172.57 + 0.29, color='#c0392b', alpha=0.18, label=r'PDG $M_t^{\mathrm{MC}} = 172.57\pm 0.29$ GeV')
ax.axvline(170.89, ls=':', color='#d35400', lw=1.3, label=r'FCC-ee target $M_t^{\mathrm{pole}}=170.89$ GeV')
ax.fill_between(mts, mhs, 131.5, color='#1b6ca8', alpha=0.06)
ax.text(170.96, 129.8, 'Absolute stability', fontsize=7.6, color='#1b6ca8')
ax.text(171.85, 126.3, 'Metastable\nEW vacuum', fontsize=7.6, color='#666666')
ax.set_xlabel(r'Top-quark pole mass $M_t^{\mathrm{pole}}$ (GeV)')
ax.set_ylabel(r'Higgs pole mass $m_H^{\mathrm{pole}}$ (GeV)')
ax.set_xlim(170.4, 173.2)
ax.set_ylim(123.0, 131.0)
ax.set_title(r'(b) Calm-Sea $\lambda(M_P)=0$ Higgs–Top Target', fontsize=10.5)
ax.legend(frameon=True, facecolor='white', framealpha=0.92, edgecolor='#cccccc', loc='lower right', fontsize=7.0)
ax.grid(alpha=0.25)

plt.tight_layout(w_pad=2.2)
plt.savefig(f"{BASE}/figures/fig2_z4_unification_and_predictions.pdf")
plt.close()
print("Generated Paper 5 figures cleanly!")
