#!/usr/bin/env bash
# Packs the large processed files (everything under data/processed/ that git ignores) into the archives of the
# GitHub release. Each group is one tar archive, compressed with xz and cut into parts of 1.9 GB, because a release
# file must stay under 2 GB. fetch_release.sh downloads the parts and unpacks them.
# Run from the repository root: bash src/pack_release.sh [output directory, default release/]
# Needs git, tar, xz, split, and sha256sum. Takes about 10 minutes and writes about 12 GB.
set -euo pipefail
OUT=${1:-release}
mkdir -p "$OUT"
LIST=$(mktemp)
git ls-files --others --ignored --exclude-standard -- data/processed | sort > "$LIST"
test -s "$LIST" || { echo "ERROR: no ignored files under data/processed" >&2; exit 1; }
for group in arrays enformer preds models; do
    grep "^data/processed/$group/" "$LIST" | tar -cf - -T - | xz -T0 -1 | split -b 1900M -d - "$OUT/processed_$group.tar.xz.part"
    echo "packed $group"
done
# everything else: the parquet tables, the large peak tables, the bootstrap files, and the MethylSeqNet outputs
grep -v -E "^data/processed/(arrays|enformer|preds|models)/" "$LIST" | tar -cf - -T - | xz -T0 -1 | split -b 1900M -d - "$OUT/processed_tables.tar.xz.part"
echo "packed tables"
rm "$LIST"
(cd "$OUT" && sha256sum processed_*.part* > SHA256SUMS && cat SHA256SUMS)
du -sh "$OUT"
