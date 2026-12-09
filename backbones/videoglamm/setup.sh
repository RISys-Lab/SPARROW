#!/usr/bin/env bash
# SPARROW on VideoGLaMM: clones VideoGLaMM at the commit SPARROW was built on, then applies sparrow.patch.
# Usage: bash setup.sh [target directory, default ./VideoGLaMM]
set -euo pipefail
patch="$(cd "$(dirname "$0")" && pwd)/sparrow.patch"
dest="${1:-VideoGLaMM}"
git clone https://github.com/mbzuai-oryx/VideoGLaMM.git "$dest"
cd "$dest"
git checkout -q -b sparrow 7e8aba263179941b831807351d88928e543af492
git apply --whitespace=nowarn "$patch"
echo "SPARROW on VideoGLaMM is ready in $(pwd)"
