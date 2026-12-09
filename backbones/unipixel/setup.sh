#!/usr/bin/env bash
# SPARROW on UniPixel-3B: clones UniPixel-3B at the commit SPARROW was built on, then applies sparrow.patch.
# Usage: bash setup.sh [target directory, default ./UniPixel]
set -euo pipefail
patch="$(cd "$(dirname "$0")" && pwd)/sparrow.patch"
dest="${1:-UniPixel}"
git clone https://github.com/PolyU-ChenLab/UniPixel.git "$dest"
cd "$dest"
git checkout -q -b sparrow bb15fce5e4197484157b0bcee12cf44ea18e2deb
git apply --whitespace=nowarn "$patch"
echo "SPARROW on UniPixel-3B is ready in $(pwd)"
