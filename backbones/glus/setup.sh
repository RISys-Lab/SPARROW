#!/usr/bin/env bash
# SPARROW on GLUS: clones GLUS at the commit SPARROW was built on, then applies sparrow.patch.
# Usage: bash setup.sh [target directory, default ./GLUS]
set -euo pipefail
patch="$(cd "$(dirname "$0")" && pwd)/sparrow.patch"
dest="${1:-GLUS}"
git clone https://github.com/GLUS-video/GLUS.git "$dest"
cd "$dest"
git checkout -q -b sparrow 8fd138badfe09d0426299a6dbf063eaddfc58782
git apply --whitespace=nowarn "$patch"
echo "SPARROW on GLUS is ready in $(pwd)"
