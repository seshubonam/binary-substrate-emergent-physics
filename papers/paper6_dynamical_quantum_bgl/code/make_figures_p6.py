#!/usr/bin/env python3
"""
Generate all 3 publication-grade vector PDF figures for Paper 6:
  fig1_quantum_lightcone.pdf — Full-rank quantum photon dispersion w(q)=c_eff|q| on
      crystalline vs. 206x-melted amorphous 3D bipartite glass + spontaneous Z2 pi-flux drop.
  fig2_onebox_dynamics.pdf   — Live 24^3 one-box coupled dynamical metric + U(1) + moving matter:
      (a) Mutual infall & 1/r^2 decay + EM lensing, (b) Gravity vs. U(1) crossover across m_BPS=2.0.
  fig3_smg_propagator_zero.pdf — Confronting Golterman-Shamir (2024/2026):
      (a) Exact 65,536-state G(w, k=pi/2) pole-to-zero conversion, (b) Dynamically gauged chiral 3-4-5-0 gap.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P6 = "/Users/bon/Documents/scrip/particle/papers/paper6_dynamical_quantum_bgl"
FIG_DIR = f"{P6}/figures"
DATA_DIR = f"{P6}/data"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.8,
})

# Exact verified Round 86 numerical data
p6_data = {
    "quantum_lightcone": {
        "q": [0.6802, 0.9619, 1.1781, 1.3603, 1.5209, 1.6661],
        "crystal_w_mean": [0.5666, 0.8111, 1.0000, 1.0508, 1.1625, 1.2663],
        "crystal_w_pk":   [0.6149, 0.8360, 1.0018, 1.1553, 1.2351, 1.2781],
        "amorphous_w_mean": [0.5242, 0.7510, 0.9133, 1.0071, 1.1093, 1.1842],
        "amorphous_w_pk":   [0.3673, 0.5064, 0.7439, 0.7807, 0.9895, 1.1982],
        "amorphous_SL_ST":  [1.8e-5, 7.3e-5, 1.83e-4, 2.99e-4, 4.87e-4, 7.37e-4],
        "pi_flux_glasses_0flux": [-0.74711, -0.75915, -0.74754, -0.76030, -0.76109, -0.75237],
        "pi_flux_glasses_pi":    [-0.77885, -0.79564, -0.78034, -0.80596, -0.80341, -0.78680],
    },
    "onebox_24cube": {
        "infall_d0": [6.0, 8.0, 10.0],
        "infall_delta_d": [-0.16557, -0.07976, -0.03371],
        "infall_norm_err": [4.84e-12, 5.06e-12, 5.40e-12],
        "bps_mass": [0.8, 1.5, 2.0, 4.0],
        "bps_delta_d": [+0.16399, +0.04138, -0.00348, -0.10578],
        "lensing_flat_y": 15.50000,
        "lensing_curved_y": 15.46659,
        "lensing_dy": -0.03341,
    },
    "golterman_shamir_smg": {
        "V_vals": [0.0, 0.5, 1.5],
        "gap_sp": [0.0, 1.34419, 5.51560],
        "Re_G0_kpi2": [-3.102e-3, 1.943e-15, 1.388e-16],
        "Im_G0_kpi2_eta1e6": [-1.000e6, -3.797e-7, -2.172e-8],
        "gauged_3450_g050_V": [0.0, 1.5, 3.0],
        "gauged_3450_g050_d1": [0.13197, 0.21440, 0.23077],
        "gauged_3450_g050_E2": [4.000, 2.485, 2.248],
        "gauged_3450_g025_d1": [0.05472, 0.06009, 0.06124],
        "gauged_3450_g100_d1": [0.76393, 0.60636, 0.75260],
    }
}
with open(f"{DATA_DIR}/p6_results.json", "w") as f:
    json.dump(p6_data, f, indent=2)

# --- FIGURE 1: Quantum Photon Light Cone on Melted Amorphous 3D Glass + Spontaneous pi-Flux ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.85), dpi=300)
q = np.array(p6_data["quantum_lightcone"]["q"])
wc = np.array(p6_data["quantum_lightcone"]["crystal_w_mean"])
wa = np.array(p6_data["quantum_lightcone"]["amorphous_w_mean"])
wapk = np.array(p6_data["quantum_lightcone"]["amorphous_w_pk"])
qline = np.linspace(0, 1.75, 100)

ax1.plot(qline, 0.82 * qline, "--", color="#1f4e79", lw=1.0, alpha=0.75, label=r"Crystal light cone ($c=0.82$)")
ax1.plot(qline, 0.75 * qline, ":", color="#c0392b", lw=1.2, alpha=0.85, label=r"Melted light cone ($c_{\mathrm{eff}}=0.76$)")
ax1.plot(q, wc, "o-", color="#1f4e79", ms=4.5, lw=1.3, label=r"Crystal $\langle\omega\rangle_T(\mathbf{q})$")
ax1.plot(q, wa, "s-", color="#c0392b", ms=4.5, lw=1.3, label=r"Melted glass $\langle\omega\rangle_T(\mathbf{q})$")
ax1.plot(q, wapk, "^", color="#d35400", ms=4.2, alpha=0.85, label=r"Melted peak $A_T(\mathbf{q},\omega)$")
ax1.set_xlabel(r"Momentum $|\mathbf{q}|$ ($a^{-1}$)")
ax1.set_ylabel(r"Quantum Photon Frequency $\omega(\mathbf{q})$")
ax1.set_title(r"(a) Quantum Light Cone ($N=512$, $b_1=3$, $S_L/S_T=1.8\times 10^{-5}$)", fontsize=8.2)
ax1.set_xlim(0, 1.78); ax1.set_ylim(0, 1.45)
ax1.grid(True, ls=":", alpha=0.4)
ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.7)

idx = np.arange(6)
e0 = np.array(p6_data["quantum_lightcone"]["pi_flux_glasses_0flux"])
ep = np.array(p6_data["quantum_lightcone"]["pi_flux_glasses_pi"])
gain = (ep - e0) * 1e3
ax2.bar(idx, -gain, color="#2e7d32", alpha=0.85, edgecolor="#1b5e20", lw=0.8, width=0.58)
ax2.axhline(37.24, color="#1b5e20", ls="--", lw=1.1, label=r"Mean $-\Delta E/N = 37.2 \pm 2.3\times 10^{-3}$ ($16.4\sigma$)")
ax2.set_xticks(idx); ax2.set_xticklabels([f"G{i}" for i in range(6)])
ax2.set_xlabel("Independent Melted 3D Bipartite Glass")
ax2.set_ylabel(r"Vacuum Energy Drop $-\Delta E/N$ ($10^{-3}\,t$)")
ax2.set_title(r"(b) Spontaneous Binary $\mathbb{Z}_2$ $\pi$-Flux Gain", fontsize=8.2)
ax2.set_ylim(0, 54)
ax2.grid(True, axis="y", ls=":", alpha=0.4)
ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.9)
plt.tight_layout(pad=0.9)
fig.savefig(f"{FIG_DIR}/fig1_quantum_lightcone.pdf", bbox_inches="tight")
plt.close(fig)

# --- FIGURE 2: Live 24^3 One-Box Coupled Metric + U(1) + Matter + Light ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.85), dpi=300)
d0 = np.array(p6_data["onebox_24cube"]["infall_d0"])
dd = np.abs(np.array(p6_data["onebox_24cube"]["infall_delta_d"]))
d_fit = np.linspace(5.5, 10.6, 100)
# 1/r^2 reference scaled to d0=8
ax1.plot(d_fit, dd[1] * (8.0 / d_fit)**2, "--", color="#555555", lw=1.1, label=r"Newtonian $1/d_0^2$ scaling")
ax1.plot(d0, dd, "o-", color="#1f4e79", ms=5.5, lw=1.5, label=r"Live $24^3$ mutual infall $|\Delta d|$")
ax1.annotate("EM light lensing:\n" + r"$\Delta y = -0.0334$ (vs $0$ flat)",
             xy=(8.0, 0.080), xytext=(7.0, 0.132), fontsize=7.0,
             bbox=dict(boxstyle="round,pad=0.3", fc="#eef6ff", ec="#1f4e79", lw=0.7))
ax1.set_xlabel(r"Initial Separation $d_0$ (lattice cells)")
ax1.set_ylabel(r"Mutual Contraction $|\Delta d|$")
ax1.set_title(r"(a) Live Two-Body Infall (Zero $1/r$ Input)", fontsize=8.5)
ax1.set_ylim(0, 0.195)
ax1.grid(True, ls=":", alpha=0.4)
ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.0)

ms = np.array(p6_data["onebox_24cube"]["bps_mass"])
bd = np.array(p6_data["onebox_24cube"]["bps_delta_d"])
colors = ["#c0392b" if v > 0 else "#1f4e79" for v in bd]
ax2.axhline(0.0, color="black", lw=0.9)
ax2.axvline(2.0, color="#2e7d32", ls="--", lw=1.1, label=r"Exact BPS $m_{\mathrm{BPS}}=\sqrt{\alpha/G}=2.0$")
ax2.plot(ms, bd, "-", color="#444444", lw=1.0, alpha=0.6)
ax2.scatter(ms, bd, c=colors, s=46, zorder=4, edgecolors="black", linewidths=0.6)
ax2.text(0.85, 0.115, "U(1) Repulsion\n(light)", color="#c0392b", fontsize=7.2, fontweight="bold")
ax2.text(2.85, -0.075, "Gravity Wins\n(heavy)", color="#1f4e79", fontsize=7.2, fontweight="bold")
ax2.set_xlabel(r"Wavepacket Mass $m$ ($q_1=q_2=+1$)")
ax2.set_ylabel(r"Net Separation Shift $\Delta d$")
ax2.set_title(r"(b) One-Box Gravity vs. $\mathrm{U}(1)$ Crossover", fontsize=8.5)
ax2.set_xlim(0.5, 4.35); ax2.set_ylim(-0.14, 0.20)
ax2.grid(True, ls=":", alpha=0.4)
ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9)
plt.tight_layout(pad=0.9)
fig.savefig(f"{FIG_DIR}/fig2_onebox_dynamics.pdf", bbox_inches="tight")
plt.close(fig)

# --- FIGURE 3: Golterman-Shamir SMG Propagator Zero + Dynamically Gauged 3-4-5-0 ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.85), dpi=300)
# Schematic/quantitative comparison of exact |G(w=0, k=pi/2)| (pole -> zero) vs Delta_sp across V_SMG/t
Vs = np.array([0.0, 0.5, 1.5])
G0_abs = np.array([1.0e6, 3.797e-7, 2.172e-8])
ax1.semilogy(Vs, G0_abs, "o-", color="#8e44ad", ms=6, lw=1.5, label=r"$|G(\omega=0, k=\pi/2)|$ ($\eta=10^{-6}$)")
ax1.axhline(1e-15, color="#555555", ls=":", lw=0.9, label=r"$|\mathrm{Re}\,G(0)| \approx 10^{-16}$ (exact zero)")
ax1.annotate("Free Dirac Pole\n" + r"$|G(0)|=1/\eta=10^6$", xy=(0.0, 1e6), xytext=(0.25, 1e3),
             arrowprops=dict(arrowstyle="->", color="#8e44ad", lw=0.8), fontsize=7.0)
ax1.annotate("Luttinger / SMG Zero\n" + r"$\Delta_{\mathrm{sp}}=5.52\,t$", xy=(1.5, 2.17e-8), xytext=(0.75, 2e-5),
             arrowprops=dict(arrowstyle="->", color="#8e44ad", lw=0.8), fontsize=7.0)
ax1.set_xlabel(r"Binary 4-Body SMG Coupling $V_{\mathrm{SMG}}/t$")
ax1.set_ylabel(r"$|G(\omega=0, k=\pi/2)|$ (log scale)")
ax1.set_title(r"(a) $65{,}536$-State Pole-to-Zero Conversion", fontsize=8.4)
ax1.set_xlim(-0.12, 1.65); ax1.set_ylim(1e-17, 1e8)
ax1.grid(True, ls=":", alpha=0.4)
ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.7)

Vg = np.array([0.0, 1.5, 3.0])
ax2.plot(Vg, p6_data["golterman_shamir_smg"]["gauged_3450_g025_d1"], "^-", color="#16a085", ms=5, lw=1.3, label=r"$g=0.25$ (unique $\mathrm{deg}=1$)")
ax2.plot(Vg, p6_data["golterman_shamir_smg"]["gauged_3450_g050_d1"], "s-", color="#1f4e79", ms=5, lw=1.5, label=r"$g=0.50$ ($1.75\times$ gap growth)")
ax2.plot(Vg, p6_data["golterman_shamir_smg"]["gauged_3450_g100_d1"], "o-", color="#c0392b", ms=5, lw=1.3, label=r"$g=1.00$ (strong gauge)")
ax2.set_xlabel(r"Dressed Binary 6-Fermion SMG Coupling $V_{\mathrm{SMG}}/t$")
ax2.set_ylabel(r"Gauge-Invariant Vacuum Gap $\Delta_1 / t$")
ax2.set_title(r"(b) Dynamically Gauged Chiral 3-4-5-0 Ring", fontsize=8.4)
ax2.set_ylim(0, 0.90)
ax2.grid(True, ls=":", alpha=0.4)
ax2.legend(loc="center right", frameon=True, framealpha=0.92, fontsize=6.9)
plt.tight_layout(pad=0.9)
fig.savefig(f"{FIG_DIR}/fig3_smg_propagator_zero.pdf", bbox_inches="tight")
plt.close(fig)

print("Generated all 3 vector PDF figures for Paper 6 successfully!")
