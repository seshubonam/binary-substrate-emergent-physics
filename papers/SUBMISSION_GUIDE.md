# Publication, Peer-Review Acceptance & Archival Guide — Complete 5-Paper Suite

This guide prepares all **5 peer-reviewed-grade manuscripts** (`papers/paper1_*` through `papers/paper5_*`), their ready-to-upload **arXiv source tarballs** (`papers/arxiv_packages/`), and the **30-pillar verification suite** (`core_theory/verify_core.py`) for maximum acceptance probability at *SciPost Physics*, *Physical Review B/D/Research*, *JCAP*, and *Classical and Quantum Gravity*.

---

## 1. Complete 5-Paper Publication Matrix

| Paper | Compiled PDF & arXiv Tarball | Target Journals (Priority Order) | arXiv Class | Best First Submission? |
| :--- | :--- | :--- | :--- | :--- |
| **Paper 1** | `paper1_amorphous_bipartite_liquid/manuscript.pdf` (`paper1_arxiv.tar.gz`) | *SciPost Physics*, *Phys. Rev. B*, *Phys. Rev. Research* | `cond-mat.str-el` (cross: `hep-th`) | **YES — Submit #1** (clean numerical spin-liquid theorem; easiest arXiv endorsement!) |
| **Paper 4** | `paper4_emergent_binary_su2_su3/manuscript.pdf` (`paper4_arxiv.tar.gz`) | *SciPost Physics*, *Phys. Rev. D* (Lattice), *Phys. Rev. Research* | `hep-lat` (cross: `cond-mat.str-el`) | **YES — Submit #2** (exact `3×10⁻¹⁴` UDV DQMC + 4D `SU(3)` scaling) |
| **Paper 3** | `paper3_three_gen_gravity_planck_cosmo/manuscript.pdf` (`paper3_arxiv.tar.gz`) | *JCAP*, *Phys. Rev. D* (Cosmology/Grav.) | `gr-qc` (cross: `astro-ph.CO`) | **Submit #3** (timely Planck 2018 + DESI 2024 DR1 MCMC + 4-regulator audit) |
| **Paper 2** | `paper2_unified_mij_tensor_liquid/manuscript.pdf` (`paper2_arxiv.tar.gz`) | *Phys. Rev. D* (Grav.), *Class. Quantum Grav.*, *Phys. Rev. Research* | `gr-qc` (cross: `cond-mat.str-el`, `hep-th`) | **Submit #4** (tensor-gauge liquid `∂_i M_{ij}=0` + GW170817 + Berger-sphere GR) |
| **Paper 5** | `paper5_chiral_smg_patisalam_predictions/manuscript.pdf` (`paper5_arxiv.tar.gz`) | *Phys. Rev. D*, *SciPost Physics Core*, *Phys. Rev. Research* | `hep-ph` (cross: `hep-lat`, `astro-ph.CO`) | **Submit #5** (`65,536`-state SMG, non-SUSY Pati–Salam + Hyper-K, 16-pt cosmo, 2026–2035 matrix) |

---

## 2. What We Learned From Top Published Papers (Anti-Desk-Rejection Playbook)

Approximately 30–35% of theoretical physics submissions to *PRB*/*PRD*—and an even higher fraction from independent researchers—are desk-rejected before reaching external referees. Every manuscript in this suite has been audited against the **exact screening criteria** of *SciPost Physics*, *APS (PRB/PRD)*, and *JCAP*:

1. **Frame Around a Concrete Mainstream Open Problem (Never "Alternative ToE"):**
   - Each paper stands completely on its own inside its subfield (`cond-mat.str-el`, `hep-lat`, `gr-qc`/`astro-ph.CO`, `hep-ph`), explicitly stating the specific literature gap it advances and citing mainstream predecessors accurately (see `papers/LITERATURE_AUDIT.md`).
2. **Cite 2024–2026 Skeptics & Active Debates Upfront:**
   - Referees immediately check whether an author knows the latest counterarguments. Paper 5 explicitly cites **Golterman & Shamir (*PRL* 2024; *PRD* 2026)** on SMG propagator-zero constraints, **Brout et al. / Pantheon+ (2022)** (which honestly disfavors our event-horizon `M5` candidate while confirming `M4`), **DESI Collaboration (2025)**, and **Super-K / Hyper-K** proton decay limits.
3. **Cool, Authoritative Academic Tone & Zero Compilation Warnings:**
   - Zero exclamation marks or hype wording in prose across all 5 papers; abstracts stay concise (`< 300` words, well under APS's 500-word cap); all 5 PDFs compile with **zero LaTeX errors and zero warnings**; every wide table spans two columns cleanly (`table*`) with zero margin overflow.
4. **Reproducibility & Permanent Code DOI (Huge Credibility Multiplier for Independent Authors):**
   - *SciPost Physics* and *APS* heavily reward independent papers whose C/Python code and raw CSV/JSON data are publicly archived on GitHub + Zenodo with a citable DOI and an automated test suite (`core_theory/verify_core.py`, `30/30` pillars green).
5. **Independent Researcher Metadata:**
   - Register a free **ORCID iD** (`https://orcid.org`), use a clean personal/professional email address, and list your affiliation cleanly as `Independent Researcher` (already formatted across Papers 1–5).

---

## 3. Step-by-Step Submission Workflow

### Step 1 — Publish Code & Mint Zenodo DOI First
1. Push ONLY `core_theory/` and `papers/` (excluding private/unrelated workspace files; verify with `git status`) to a clean public GitHub repo (e.g., `binary-substrate-emergent-physics`).
2. Link the repo on **Zenodo** (`https://zenodo.org`), create GitHub Release `v1.0.0`, and copy the minted DOI (`10.5281/zenodo.XXXXXXX`) into the **Data and Code Availability** section of each `manuscript.tex`.
3. Re-run `papers/package_arxiv.sh` to refresh `papers/arxiv_packages/paper{1..5}_arxiv.tar.gz`.

### Step 2 — Obtain arXiv Endorsement (Start With Paper 1 in `cond-mat.str-el`)
Send a brief, respectful, zero-hype email attaching `paper1_amorphous_bipartite_liquid/manuscript.pdf` and your Zenodo/GitHub link to 2–3 active `cond-mat.str-el` researchers whose work is accurately cited in Paper 1 (quantum spin ice / amorphous spin liquids):

> **Subject:** Brief arXiv endorsement request (`cond-mat.str-el`) — Amorphous 3D Bipartite `U(1)` Spin-Liquid Networks
>
> Dear Prof. [Name],
>
> I am an independent researcher preparing to submit a numerical study to `cond-mat.str-el` (and subsequently *SciPost Physics* / *PRB*) titled *"Survival of Emergent 3D U(1) Photons, Topological Anti-Freezing Invariants, and Liquid Shear-Mass Erasure on Melted Amorphous Bipartite Networks"*. Building on Hermele–Fisher–Balents and Cassella et al., we run open-closed worm Monte Carlo up to `N = 1,728` sites across 112 disordered 3D networks comparing amorphous bipartite vs. odd-ring glasses (`10^5×` contrast in `S_L/S_T`), prove exact `alt2`/`alt3` topological constants, and measure shear-anisotropy relaxation under dynamic rewiring—while noting explicitly the flat-`q^2` non-relativistic limitation.
>
> The compiled PDF is attached, and all C/Python code and CSV datasets are archived at [Zenodo/GitHub URL]. If you find the manuscript appropriate for `cond-mat.str-el`, would you consider endorsing my arXiv submission (endorsement code `[CODE]`)?
>
> Best regards,  
> Seshu Bonam ([ORCID])

Once Paper 1 is posted on arXiv, upload Papers 4, 3, 2, and 5 using the verified source tarballs in `papers/arxiv_packages/`.

### Step 3 — Ready-to-Use Journal Cover Letters (Crucial to Pass APS/SciPost Desk Screen!)

#### Cover Letter Template A — Paper 1 (*SciPost Physics* / *Phys. Rev. B*)
> Dear Editors,  
> Please consider our manuscript *"Survival of Emergent 3D U(1) Photons, Topological Anti-Freezing Invariants, and Liquid Shear-Mass Erasure on Melted Amorphous Bipartite Networks"* for publication in *SciPost Physics* [or *Physical Review B*, Section: Strongly Correlated Systems].  
> **Gap addressed:** While 3D `U(1)` Coulomb phases are well established on crystalline pyrochlore/diamond lattices and 2D chiral amorphous Kitaev liquids have recently been demonstrated, whether 3D transverse emergent photons survive complete topological melting (`2,420×` Bragg suppression) and how dynamic network rewiring affects the `q=0` elastic shear modulus remained open quantitatively.  
> **Key advance:** Across 112 disordered 3D networks (`L = 3..6`), we establish bipartiteness as the sharp `10^5×` criterion for 3D emergent Maxwell conservation, prove exact `alt2`/`alt3` anti-freezing constants, and quantify `82%` shear-anisotropy and `q=0` shear-mass erasure under dynamic rewiring, with all C/Python codes archived on Zenodo.

#### Cover Letter Template B — Paper 4 (*SciPost Physics* / *Phys. Rev. D* — Lattice Field Theory)
> Dear Editors,  
> Please consider *"Emergent Continuous SU(2) and SU(3) Gauge Fields, Sign-Problem-Free Quantum Monte Carlo, and Fermionic Statistics from a Pure Binary Planck Substrate"* for *Phys. Rev. D* (Lattice Field Theory) [or *SciPost Physics*].  
> **Gap addressed:** Discrete crystal subgroups of `SU(3)` such as `Σ(1080)` freeze at `β_c = 3.93` before reaching 4D asymptotic scaling, while interacting lattice matter-gauge models typically face severe sign problems.  
> **Key advance:** We show polar-projected multi-track binary links bypass `Σ(1080)` cleanly into 4D `SU(3)` scaling on `6^4` (`WLS χ(3,3)` slope `2.04 ± 0.27` vs. 1-loop `2.393`), verify a UDV-stabilized sign-free DQMC solver (`<sgn> = +1.000000`, `3×10⁻¹⁴` self-test, `L = 4, 6, 8`), and provide a full GPU PyTorch replication notebook.

#### Cover Letter Template C — Paper 3 (*JCAP* / *Phys. Rev. D* — Cosmology & Gravitation)
> Dear Editors,  
> Please consider *"Induced-Gravity Sign-Flip Threshold at N_g = 3 Matter Generations, Diamond-Valley Mass Hierarchies, and Planck 2018 + DESI 2024 Constraints on Self-Equilibrating Planck-Sea Dark Energy"* for *JCAP* [or *Phys. Rev. D*].  
> **Key advance:** We audit the one-loop Sakharov induced-gravity sign threshold across four UV regulators (mapping the exact `(N_g, ξ)` boundary) and perform a 60,000-step Bayesian MCMC confrontation of Klinkhamer–Volovik `q`-theory + running vacuum models against official Planck 2018 compressed priors, all seven DESI 2024 DR1 BAO bins, and BBN, showing Ricci-coupled running (`M4`) preserves exact zero BBN shift while mildly improving upon `ΛCDM` (`Δχ² = -1.64`).

#### Cover Letter Template D — Paper 2 (*Phys. Rev. D* / *Class. Quantum Grav.*)
> Dear Editors,  
> Please consider *"A Unified 3×3 Binary Tensor Gauge Liquid (∂_i M_{ij} = 0): Coexisting Spin-2 Gravitons, Spin-1 Photons, Simultaneous Quadrupole–Dipole Radiation, and Non-Perturbative Induced Nonlinear Gravity"* for *Phys. Rev. D* (Gravitation) [or *Class. Quantum Grav.*].  
> **Key advance:** Dropping the symmetry restriction `E_{ij} = E_{ji}` in rank-2 tensor gauge models unifies helicities `[-2,-1,0,0,+1,+2]` under one constraint, verified up to `L = 12` (`<10⁻¹³` longitudinal suppression), bounded `67` orders below GW170817, and connected to 10–12 digit nonlinear Berger-sphere curvature and Mercury perihelion convergence.

#### Cover Letter Template E — Paper 5 (*Phys. Rev. D* / *SciPost Physics Core* / *Phys. Rev. Research*)
> Dear Editors,  
> Please consider *"Binary Symmetric Mass Generation, Non-Supersymmetric z = 4 Pati–Salam Unification, Unified Three-Track Back-Reaction, and Falsifiable 2026–2035 Predictions"* for *Phys. Rev. D* [or *Phys. Rev. Research* / *SciPost Physics Core*].  
> **Key advance:** We report exact sparse-Lanczos results on a `65,536`-state spatially-propagating binary SMG chain (`deg = 1` across both parity sectors, `<2×10⁻¹⁴` bilinear condensates, while transparently discussing Golterman–Shamir 2024–2026 gauged propagator-zero constraints), a `48³` live back-reaction Galileo equivalence test, non-supersymmetric `z=4` Pati–Salam unification (`τ_p ~ 10³⁴–10³⁵ yr` in Hyper-K reach), a 16-point Planck+DESI+BBN+Pantheon+ model comparison, and six quantitative 2026–2035 falsification targets.

---

## 4. Scaling Further on Your 2 Google Colab GPU Accounts

Our remote multi-core CPU servers already generated full publication-grade datasets for all 5 papers. If referees request larger lattice volumes for Paper 4, upload `papers/paper4_emergent_binary_su2_su3/colab_dqmc_gpu.ipynb` across your 2 Google Colab accounts in parallel:
- **Colab Account 1 (T4/L4/A100 GPU):** Run Part A (`L = 8, 10` GPU-batched sign-free `DQMC` with `8` parallel chains).
- **Colab Account 2 (T4/L4/A100 GPU):** Run Part B (`8^4` or `12^4` 4D `SU(3)` Yang-Mills extracting `χ(4,4)`).

*(Note: If an APS journal requests REVTeX 4.2 formatting upon acceptance, simply replace `\documentclass[10pt,twocolumn,letterpaper]{article}` with `\documentclass[aps,prd,twocolumn,superscriptaddress]{revtex4-2}` — all equations, `booktabs` tables, `natbib` citations, and vector PDF figures are already REVTeX-compatible.)*
