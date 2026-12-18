#!/usr/bin/env bash
# Downloads the large processed files from the GitHub release and unpacks them into data/processed/.
# Run from the repository root: bash src/fetch_release.sh
# Downloads about 12 GB into release/ (resumable), checks the SHA-256 sums, and unpacks about 13 GB. Existing files
# under data/processed/ with the same names are overwritten. The small result tables in git are not in the archives.
# Needs curl, tar, xz, and sha256sum. With the GitHub CLI installed, gh is used instead of curl, which also works
# while the repository is private. The release is made with pack_release.sh.
set -euo pipefail
REPO=sebseager/tumor-atac-imputation
TAG=v1.0
OUT=release
mkdir -p "$OUT"
if command -v gh > /dev/null; then
    gh release download "$TAG" --repo "$REPO" --dir "$OUT" --skip-existing
else
    base=https://github.com/$REPO/releases/download/$TAG
    curl -fL -o "$OUT/SHA256SUMS" "$base/SHA256SUMS"
    for f in $(awk '{print $2}' "$OUT/SHA256SUMS"); do
        curl -fL -C - -o "$OUT/$f" "$base/$f"
    done
fi
(cd "$OUT" && sha256sum -c SHA256SUMS)
for group in arrays enformer preds models tables; do
    cat "$OUT"/processed_$group.tar.xz.part* | xz -dc -T0 | tar -xf -
    echo "unpacked $group"
done
echo "done. The downloaded parts in $OUT/ can be deleted."
