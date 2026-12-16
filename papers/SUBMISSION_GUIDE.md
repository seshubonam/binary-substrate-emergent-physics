# Publication, Peer-Review Acceptance & Archival Guide — Binary Gauge Liquid (BGL) 7-Paper Suite

**Author:** Seshagiri Rao Bonam (`seshu.bonam@gmail.com`)  
**ORCID:** [`0009-0004-0940-8499`](https://orcid.org/0009-0004-0940-8499)  
**Permanent Zenodo Code & Data Concept DOI (all versions):** [`10.5281/zenodo.25087668`](https://doi.org/10.5281/zenodo.25087668)  
**Standalone Zenodo Preprint DOIs (CERN, `CC BY 4.0`):**
- **Paper 1 (SUBMITTED to *Physical Review B*, Dec 15, 2026):** [`10.5281/zenodo.25210695`](https://doi.org/10.5281/zenodo.25210695) (Concept: `10.5281/zenodo.25210694`)
- **Paper 2:** [`10.5281/zenodo.25210767`](https://doi.org/10.5281/zenodo.25210767) (Concept: `10.5281/zenodo.25210766`)
- **Paper 3:** [`10.5281/zenodo.25211719`](https://doi.org/10.5281/zenodo.25211719) (Concept: `10.5281/zenodo.25211718`)
- **Paper 4:** [`10.5281/zenodo.25211905`](https://doi.org/10.5281/zenodo.25211905) (Concept: `10.5281/zenodo.25211904`)
- **Paper 5:** [`10.5281/zenodo.25212714`](https://doi.org/10.5281/zenodo.25212714) (Concept: `10.5281/zenodo.25212713`)  
- **Paper 6:** [`10.5281/zenodo.25249378`](https://doi.org/10.5281/zenodo.25249378) (Concept: `10.5281/zenodo.25249377`)  
- **Paper 7 (v2):** [`10.5281/zenodo.25263110`](https://doi.org/10.5281/zenodo.25263110) (Concept: `10.5281/zenodo.25260318`)  
**Public Code & Data Repository:** `https://github.com/seshubonam/binary-substrate-emergent-physics`

This guide documents all **7 peer-reviewed-grade Binary Gauge Liquid (BGL) manuscripts** (`papers/paper1_*` through `papers/paper7_*`), their clean xattr-free **arXiv source tarballs** (`papers/arxiv_packages/`), and the **100% live 46-pillar verification suite** (`core_theory/verify_core.py`, release `v1.3.1`) submitted to *Physical Review B* and *Physical Review D* ($0 traditional subscription route).

---

## 1. Complete 7-Paper Publication Matrix (Round 95 `v1.3.1` Audited)

| Paper | Tightened Journal-Ready Title | PDF & arXiv Tarball | Target Journals ($0 Standard Route First) | arXiv Class | Submission Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Paper 1** | *Emergent 3D $\mathrm{U}(1)$ Coulomb Phases and Shear-Mass Erasure on Melted Amorphous Bipartite Networks* | `paper1_amorphous_bipartite_liquid/manuscript.pdf` (`paper1_arxiv.tar.gz`) | *Phys. Rev. B* ($0), *SciPost Physics* | `cond-mat.str-el` (cross: `hep-th`) | **SUBMITTED to *PRB*** (`es2026dec15_642`) · Zenodo `10.5281/zenodo.25210695` |
| **Paper 2** | *Unsymmetrized Rank-2 Binary Tensor Gauge Liquids: Coexisting Spin-2 Gravitons, Photons, and Induced Curvature* | `paper2_unified_mij_tensor_liquid/manuscript.pdf` (`paper2_arxiv.tar.gz`) | *Phys. Rev. D* ($0), *Phys. Rev. B* ($0), *CQG* | `gr-qc` (cross: `cond-mat.str-el`, `hep-th`) | **SUBMITTED to *PRD*** (`es2026dec15_1018`) · Zenodo `10.5281/zenodo.25210767` |
| **Paper 3** | *Three-Generation Induced-Gravity Threshold and Planck 2018 + DESI DR2 Constraints on Self-Equilibrating Vacuum Energy* | `paper3_three_gen_gravity_planck_cosmo/manuscript.pdf` (`paper3_arxiv.tar.gz`) | *Phys. Rev. D* ($0), *JCAP* | `gr-qc` (cross: `astro-ph.CO`) | **SUBMITTED to *PRD*** (`es2026dec15_1103`) · Zenodo `10.5281/zenodo.25211719` |
| **Paper 4** | *Emergent Continuous $\mathrm{SU}(2)$ and $\mathrm{SU}(3)$ Gauge Fields and Sign-Free Quantum Monte Carlo from Binary Tracks* | `paper4_emergent_binary_su2_su3/manuscript.pdf` (`paper4_arxiv.tar.gz`) | *Phys. Rev. D* ($0), *SciPost Physics* | `hep-lat` (cross: `cond-mat.str-el`) | **SUBMITTED to *PRD*** (`es2026dec15_1111`) · Zenodo `10.5281/zenodo.25211905` |
| **Paper 5** | *Propagating Binary Symmetric Mass Generation, Non-Supersymmetric Pati–Salam Unification, and Joint Cosmological Constraints* | `paper5_chiral_smg_patisalam_predictions/manuscript.pdf` (`paper5_arxiv.tar.gz`) | *Phys. Rev. D* ($0), *SciPost Physics Core* | `hep-ph` (cross: `hep-lat`, `astro-ph.CO`) | **SUBMITTED to *PRD*** (`es2026dec15_1118`) · Zenodo `10.5281/zenodo.25212714` |
| **Paper 6** | *Quantum Graviton–Photon Light Cones, Unified Four-Force Dirac Dynamics, and Large-Volume Gauged Chiral SMG in Binary Gauge Liquids* | `paper6_dynamical_quantum_bgl/manuscript.pdf` (`paper6_arxiv.tar.gz`) | *Phys. Rev. D* ($0), *SciPost Physics* | `cond-mat.str-el` (cross: `hep-lat`, `gr-qc`) | **SUBMITTED to *PRD*** (`es2026dec15_1138`) · Zenodo `10.5281/zenodo.25249378` |
| **Paper 7** | *Scalar Elimination, Causal-Diamond Horizons, Coupled Two-Wall and 3+1D Gauged Chiral SMG, and 4D Melted-Glass Matching in Binary Gauge Liquids* | `paper7_4d_quantum_gravity_flavor_chiral_bgl/manuscript.pdf` (`paper7_arxiv.tar.gz`) | *Phys. Rev. D* ($0), *SciPost Physics* | `hep-lat` (cross: `gr-qc`, `hep-ph`) | **SUBMITTED to *PRD*** (`es2026dec15_1211`) · Zenodo v2 `10.5281/zenodo.25263110` |

---

## 2. Anti-Desk-Rejection Playbook (Audited Against *SciPost* / *APS* / *JCAP*)

1. **Concrete Mainstream Open Problems (Never "Alternative ToE"):**
   - Every paper uses the grounded technical framework name **Binary Gauge Liquid (BGL)** and stands completely on its own inside its subfield (`cond-mat.str-el`, `hep-lat`, `gr-qc`/`astro-ph.CO`, `hep-ph`), citing mainstream predecessors accurately (see `papers/LITERATURE_AUDIT.md`).
2. **Cite 2024–2026 Skeptics & Active Debates Upfront:**
   - Paper 5 explicitly cites **Golterman & Shamir (*PRL* 2024; *PRD* 2026)** on SMG propagator-zero constraints, **Brout et al. / Pantheon+ (2022)** (which honestly disfavors our event-horizon `M5` candidate while confirming `M4`), **DESI Collaboration (2025)**, and **Super-K / Hyper-K** proton decay limits.
3. **Tight 11–15 Word Titles & Zero Compilation Warnings:**
   - Zero hype wording or exclamation marks; concise abstracts (`< 300` words); all 5 PDFs compile with **zero LaTeX errors and zero warnings**; wide tables use clean two-column `table*` formatting.
4. **Full Reproducibility, ORCID & Permanent Zenodo DOI:**
   - Every manuscript embeds **ORCID `0009-0004-0940-8499`**, permanent Zenodo Concept DOI **`10.5281/zenodo.25087668`**, and the automated 30-pillar verification suite (`core_theory/verify_core.py`).

---

## 3. Step-by-Step Submission Workflow

### Step 1 — Code Archive & Zenodo Concept DOI (COMPLETED)
- Public GitHub repository live: `https://github.com/seshubonam/binary-substrate-emergent-physics`
- Permanent Zenodo Concept DOI live: `https://doi.org/10.5281/zenodo.25087668`
- `.zenodo.json` sets proper scholarly metadata (`Bonam, Seshagiri Rao`, `Independent Researcher`, ORCID `0009-0004-0940-8499`).

### Step 2 — Obtain arXiv Endorsement (Start With Paper 1 in `cond-mat.str-el`)
Send a brief, respectful, zero-hype email attaching `paper1_amorphous_bipartite_liquid/manuscript.pdf` and the Zenodo DOI link to 2–3 active `cond-mat.str-el` researchers whose work is accurately cited in Paper 1 (quantum spin ice / amorphous spin liquids):

> **Subject:** Brief arXiv endorsement request (`cond-mat.str-el`) — Emergent 3D `U(1)` Coulomb Phases on Melted Amorphous Bipartite Networks
>
> Dear Prof. [Name],
>
> I am an independent researcher preparing to submit a numerical study to `cond-mat.str-el` (and subsequently *SciPost Physics* / *Phys. Rev. B*) titled *"Emergent 3D U(1) Coulomb Phases and Shear-Mass Erasure on Melted Amorphous Bipartite Networks"*. Building on Hermele–Fisher–Balents and Cassella et al., we perform open-closed worm Monte Carlo up to `N = 1,728` sites across 112 disordered 3D networks comparing melted amorphous bipartite graphs against odd-ring glasses (`10^5×` contrast in `S_L/S_T`), prove exact `alt2`/`alt3` topological invariants, and measure shear-anisotropy relaxation under dynamic bipartite rewiring—while noting explicitly the flat-`q^2` non-relativistic limitation.
>
> The compiled PDF is attached, and all C/Python code and CSV datasets are archived permanently on Zenodo (`https://doi.org/10.5281/zenodo.25087668`). If you find the manuscript appropriate for `cond-mat.str-el`, would you consider endorsing my arXiv submission (endorsement code `[CODE]`, URL `https://arxiv.org/auth/endorse?x=[CODE]`)?
>
> Best regards,  
> Seshagiri Rao Bonam  
> Independent Researcher | ORCID: `https://orcid.org/0009-0004-0940-8499`

Once Paper 1 is posted on arXiv, upload Papers 4, 3, 2, and 5 using the verified source tarballs in `papers/arxiv_packages/`.

### Step 3 — Ready-to-Use Journal Cover Letters

#### Cover Letter Template A — Paper 1 (*SciPost Physics* / *Phys. Rev. B*)
> Dear Editors,  
> Please consider our manuscript *"Emergent 3D U(1) Coulomb Phases and Shear-Mass Erasure on Melted Amorphous Bipartite Networks"* for publication in *SciPost Physics* [or *Physical Review B*, Section: Strongly Correlated Systems].  
> **Gap addressed:** While 3D `U(1)` Coulomb phases are well established on crystalline pyrochlore/diamond lattices and 2D chiral amorphous Kitaev liquids have recently been demonstrated, whether 3D transverse emergent photons survive complete topological melting (`2,420×` Bragg suppression) and how dynamic network rewiring affects the `q=0` elastic shear modulus remained open quantitatively.  
> **Key advance:** Across 112 disordered 3D networks (`L = 3..6`), we establish bipartiteness as the sharp `10^5×` criterion for 3D emergent Maxwell conservation, prove exact `alt2`/`alt3` anti-freezing constants, and quantify `82%` shear-anisotropy and `q=0` shear-mass erasure under dynamic rewiring, with all C/Python codes and raw datasets archived permanently at Zenodo (`10.5281/zenodo.25087668`).

#### Cover Letter Template B — Paper 4 (*SciPost Physics* / *Phys. Rev. D* — Lattice Field Theory)
> Dear Editors,  
> Please consider *"Emergent Continuous SU(2) and SU(3) Gauge Fields and Sign-Free Quantum Monte Carlo from Binary Tracks"* for *Phys. Rev. D* (Lattice Field Theory) [or *SciPost Physics*].  
> **Gap addressed:** Discrete crystal subgroups of `SU(3)` such as `Σ(1080)` freeze at `β_c = 3.93` before reaching 4D asymptotic scaling, while interacting lattice matter-gauge models typically face severe sign problems.  
> **Key advance:** We show polar-projected multi-track binary links bypass `Σ(1080)` cleanly into 4D `SU(3)` scaling on `6^4` (`WLS χ(3,3)` slope `2.04 ± 0.27` vs. 1-loop `2.393`), verify a UDV-stabilized sign-free DQMC solver (`<sgn> = +1.000000`, `3×10⁻¹⁴` self-test, `L = 4, 6, 8`), and archive all codes plus a turnkey GPU PyTorch replication notebook at Zenodo (`10.5281/zenodo.25087668`).

#### Cover Letter Template C — Paper 3 (*JCAP* / *Phys. Rev. D* — Cosmology & Gravitation)
> Dear Editors,  
> Please consider *"Three-Generation Induced-Gravity Threshold and Planck 2018 + DESI 2024 Constraints on Self-Equilibrating Vacuum Energy"* for *JCAP* [or *Phys. Rev. D*].  
> **Key advance:** We audit the one-loop Sakharov induced-gravity sign threshold across four UV regulators (mapping the exact `(N_g, ξ)` boundary) and perform a 60,000-step Bayesian MCMC confrontation of Klinkhamer–Volovik `q`-theory + running vacuum models against official Planck 2018 compressed priors, all seven DESI 2024 DR1 BAO bins, and BBN, showing Ricci-coupled running (`M4`) preserves exact zero BBN shift while mildly improving upon `ΛCDM` (`Δχ² = -1.64`), with all MCMC chains archived at Zenodo (`10.5281/zenodo.25087668`).

#### Cover Letter Template D — Paper 2 (*Phys. Rev. D* / *Class. Quantum Grav.*)
> Dear Editors,  
> Please consider *"Unsymmetrized Rank-2 Binary Tensor Gauge Liquids: Coexisting Spin-2 Gravitons, Photons, and Induced Curvature"* for *Phys. Rev. D* (Gravitation) [or *Class. Quantum Grav.*].  
> **Key advance:** Dropping the symmetry restriction `E_{ij} = E_{ji}` in rank-2 tensor gauge models unifies helicities `[-2,-1,0,0,+1,+2]` under one linear Gauss law `∂_i M_{ij} = 0`, verified up to `L = 12` (`<10⁻¹³` longitudinal suppression), bounded `67` orders below GW170817, and connected to 10–12 digit nonlinear Berger-sphere curvature and Mercury perihelion convergence, with all codes archived at Zenodo (`10.5281/zenodo.25087668`).

#### Cover Letter Template E — Paper 5 (*Phys. Rev. Research* / *SciPost Physics Core* / *Phys. Rev. D*)
> Dear Editors,  
> Please consider *"Propagating Binary Symmetric Mass Generation, Non-Supersymmetric Pati–Salam Unification, and Joint Cosmological Constraints"* for *Physical Review Research* [or *SciPost Physics Core* / *Phys. Rev. D*].  
> **Key advance:** We report exact sparse-Lanczos results on a `65,536`-state spatially-propagating binary SMG chain (`deg = 1` across both parity sectors, `<2×10⁻¹⁴` bilinear condensates, while transparently discussing Golterman–Shamir 2024–2026 gauged propagator-zero constraints), a `48³` live back-reaction Galileo equivalence test, non-supersymmetric `z=4` Pati–Salam unification (`τ_p ~ 10³⁴–10³⁵ yr` in Hyper-K reach), a 16-point Planck+DESI+BBN+Pantheon+ model comparison, and six quantitative falsification targets, with all codes and 30-pillar verification archived at Zenodo (`10.5281/zenodo.25087668`).

---

## 4. Scaling Further on Google Colab GPUs

Full publication-grade datasets are already archived for all 5 papers. If referees request larger lattice volumes for Paper 4, upload `papers/paper4_emergent_binary_su2_su3/colab_dqmc_gpu.ipynb` across your 2 Google Colab accounts in parallel:
- **Colab Account 1 (T4/L4/A100 GPU):** Run Part A (`L = 8, 10` GPU-batched sign-free `DQMC` with `8` parallel chains).
- **Colab Account 2 (T4/L4/A100 GPU):** Run Part B (`8^4` or `12^4` 4D `SU(3)` Yang-Mills extracting `χ(4,4)`).

*(Note: If an APS journal requests REVTeX 4.2 formatting upon acceptance, simply replace `\documentclass[10pt,twocolumn,letterpaper]{article}` with `\documentclass[aps,prd,twocolumn,superscriptaddress]{revtex4-2}` — all equations, `booktabs` tables, `natbib` citations, and vector PDF figures are already REVTeX-compatible.)*
