# Binary Gauge Liquid (BGL) — Emergent Gauge Fields, Gravity, Chiral Fermions, and Cosmology

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25087668.svg)](https://doi.org/10.5281/zenodo.25087668)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0004--0940--8499-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0004-0940-8499)

**Author:** Seshagiri Rao Bonam (`seshu.bonam@gmail.com`) — Independent Researcher  
**ORCID:** [`0009-0004-0940-8499`](https://orcid.org/0009-0004-0940-8499)  
**Permanent Zenodo Code & Data Archive (Concept DOI):** [`10.5281/zenodo.25087668`](https://doi.org/10.5281/zenodo.25087668)

This repository archives the complete, reproducible C/OpenMP, Python, and PyTorch GPU simulation codebase, raw numerical datasets, vector PDF figures, compiled LaTeX manuscripts, and ready-to-upload arXiv source packages for the six-paper **Binary Gauge Liquid (BGL)** research program studying emergent physics on minimal binary ($b_e \in \{0, 1\}$) count-balance networks.

## Quick Verification (`33/33` Pillars in ~12s)

```bash
pip install numpy scipy
python3 core_theory/verify_core.py
```

Expected output: `ALL 33/33 PILLARS PASSED (ZERO ERRORS).`

## Six-Paper Suite & Standalone CERN/Zenodo Preprints

| Paper | Title, Preprint DOI & Directory | Core Verified Results |
| :--- | :--- | :--- |
| **Paper 1** | **Emergent 3D U(1) Coulomb Phases and Shear-Mass Erasure on Melted Amorphous Bipartite Networks**<br>Preprint DOI: [`10.5281/zenodo.25210695`](https://doi.org/10.5281/zenodo.25210695) · [`papers/paper1_amorphous_bipartite_liquid/`](papers/paper1_amorphous_bipartite_liquid/) | 112 disordered 3D networks ($L=3$–$6$, $N\le 1{,}728$): $2{,}420\times$ Bragg melting preserves $S_L/S_T = 9.85(14)\times 10^{-6}$ ($10^5\times$ vs. odd rings), exact `alt2`/`alt3` topological invariants, and $82\%$ shear-anisotropy / $q=0$ graviton shear-mass erasure under dynamic bipartite liquid rewiring. |
| **Paper 2** | **Unsymmetrized Rank-2 Binary Tensor Gauge Liquids: Coexisting Spin-2 Gravitons, Photons, and Induced Curvature**<br>Preprint DOI: [`10.5281/zenodo.25210767`](https://doi.org/10.5281/zenodo.25210767) · [`papers/paper2_unified_mij_tensor_liquid/`](papers/paper2_unified_mij_tensor_liquid/) | Unsymmetrized $3\times 3$ binary tensor liquid ($\partial_i M_{ij}=0$): exact $[-2,-1,0,0,+1,+2]$ helicities, $L=6$–$12$ Cotton–Einstein + sheet MC ($<10^{-13}$ longitudinal extinction), GW170817 dispersion $67$ orders below bound, simultaneous $R^2$ dipole light ($1\omega$) + $R^4$ quadrupole GW ($2\omega$), and $10$–$12$ digit nonlinear Berger-sphere curvature & Mercury precession. |
| **Paper 3** | **Three-Generation Induced-Gravity Threshold and Planck 2018 + DESI 2024 Constraints on Self-Equilibrating Vacuum Energy**<br>Preprint DOI: [`10.5281/zenodo.25211719`](https://doi.org/10.5281/zenodo.25211719) · [`papers/paper3_three_gen_gravity_planck_cosmo/`](papers/paper3_three_gen_gravity_planck_cosmo/) | 4-regulator audit proving attractive Sakharov gravity turns on at $N_g = 3$ ($\xi=0$) + full $(N_g,\xi)$ phase diagram, diamond $X$-valley BCS hierarchies, dynamical $q(t)$ auto-cancellation ($10^{11}$–$10^{12}\times$) with reheating, and 60,000-step Planck 2018 + all 7 DESI 2024 DR1 BAO + BBN MCMC. |
| **Paper 4** | **Emergent Continuous SU(2) and SU(3) Gauge Fields and Sign-Free Quantum Monte Carlo from Binary Tracks**<br>Preprint DOI: [`10.5281/zenodo.25211905`](https://doi.org/10.5281/zenodo.25211905) · [`papers/paper4_emergent_binary_su2_su3/`](papers/paper4_emergent_binary_su2_su3/) | Continuous polar-projected $\mathrm{SU}(2)/\mathrm{SU}(3)$ binary links ($\le 1.8\times 10^{-15}$), $100\%$ $R+G+B$ baryon singlet ($\Delta E = 1.44 t$), ergodic 8-chain global-move UDV sign-free DQMC ($\langle\mathrm{sgn}\rangle=+1.000000$, $L=4,6,8$, $21.6\%$ global column acceptance), $6^4$ & $8^4$ ($16{,}384$-link) 4D $\mathrm{SU}(3)$ resolving $\chi(3,3)$ & $\chi(4,4)$ past $\Sigma(1080)$, bosonic-to-fermionic $-1$ dyon swap, and turnkey GPU Colab notebook. |
| **Paper 5** | **Propagating Binary Symmetric Mass Generation, Non-Supersymmetric Pati–Salam Unification, and Joint Cosmological Constraints**<br>Preprint DOI: [`10.5281/zenodo.25212714`](https://doi.org/10.5281/zenodo.25212714) · [`papers/paper5_chiral_smg_patisalam_predictions/`](papers/paper5_chiral_smg_patisalam_predictions/) | $65{,}536$-state spatially-propagating binary SMG (unique $\mathrm{deg}=1$ across even/odd parity, $<2\times 10^{-14}$ bilinear condensates; $\mathbb{Z}_{16}$ requires $\nu_R$), $48^3$ live back-reaction & Galileo test ($2.36\%$ spread), non-SUSY $z=4$ Pati–Salam unification ($\alpha_U^{-1}=45.11$, Hyper-K $\tau_p\sim 10^{34}$–$10^{35}\,\mathrm{yr}$), calm-sea $\lambda(M_P)=0$ Higgs criticality, 16-point Planck+DESI+BBN+Pantheon+ scorecard ($M_4$ wins, $\Delta\chi^2=-1.60$), and 6 falsifiable observational targets. |
| **Paper 6** | **Quantum Photon Light Cones, Coupled Metric–Gauge Dynamics, and Propagator Zeros in Binary Gauge Liquids**<br>[`papers/paper6_dynamical_quantum_bgl/`](papers/paper6_dynamical_quantum_bgl/) | Full-rank angle-plaquette quantum photon light cone on $206\times$-melted amorphous 3D glass ($b_1(T^3)=3$, $\|DC^T\|=0$, $S_L/S_T=1.8\times 10^{-5}$, $c_{\mathrm{eff}}=0.76\pm 0.02$ vs. crystal $0.82$) + $16.4\sigma$ spontaneous $\mathbb{Z}_2$ $\pi$-flux gain; live $24^3$ one-box coupled dynamical metric + $\mathrm{U}(1)$ + moving matter + EM lensing (zero put-in $1/r$); and direct Golterman–Shamir audit proving $65{,}536$-state pole-to-zero conversion ($\mathrm{Re}\,G(0,\pi/2)=1.39\times 10^{-16}$) + dynamically gauged chiral $3$-$4$-$5$-$0$ unique ($\mathrm{deg}=1$) vacuum. |

## Supporting Documents
- [`papers/LITERATURE_AUDIT.md`](papers/LITERATURE_AUDIT.md) — Prior-art mapping & 2024–2026 literature context (including Golterman–Shamir propagator-zero constraints on gauged SMG).
- [`papers/SUBMISSION_GUIDE.md`](papers/SUBMISSION_GUIDE.md) — Journal submission strategy, cover letters, arXiv endorsement workflow, standalone Zenodo Preprint DOIs, and Colab GPU scaling instructions.

## License
- Simulation code and scripts: **MIT License** (see `LICENSE`).
- Manuscripts, figures, and datasets: **CC BY 4.0**.
