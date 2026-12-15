#!/usr/bin/env bash
# Package clean, ready-to-upload arXiv source tarballs for all 5 papers!
# Each tarball contains ONLY manuscript.tex + figures/*.pdf (exact arXiv best practice).
set -euo pipefail
BASE="/Users/bon/Documents/scrip/particle/papers"
OUT="$BASE/arxiv_packages"
mkdir -p "$OUT"

SPECS=(
  "paper1_arxiv.tar.gz:paper1_amorphous_bipartite_liquid"
  "paper2_arxiv.tar.gz:paper2_unified_mij_tensor_liquid"
  "paper3_arxiv.tar.gz:paper3_three_gen_gravity_planck_cosmo"
  "paper4_arxiv.tar.gz:paper4_emergent_binary_su2_su3"
  "paper5_arxiv.tar.gz:paper5_chiral_smg_patisalam_predictions"
  "paper6_arxiv.tar.gz:paper6_dynamical_quantum_bgl"
)

for entry in "${SPECS[@]}"; do
  tarname="${entry%%:*}"
  dir="${entry##*:}"
  COPYFILE_DISABLE=1 tar --no-xattrs -czf "$OUT/$tarname" -C "$BASE/$dir" manuscript.tex figures
  sz=$(ls -lh "$OUT/$tarname" | awk '{print $5}')
  echo "Packaged $tarname ($sz) <- $dir/{manuscript.tex, figures/}"
done
