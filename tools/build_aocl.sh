#!/usr/bin/env bash
# Build AMD's AOCL-BLAS, AOCL-Utils and AOCL-LAPACK from their GitHub sources
# and install them under one prefix (#1113). The AOCL CI lane runs it, and it
# is the Linux recipe in docs/getting-started/build-options.md.
#
#   tools/build_aocl.sh [version] [prefix]
#
# version is the release tag the three repositories share (default 6.0.0);
# prefix defaults to $HOME/aocl/install. JOBS sets the parallel build jobs
# (default 4). AOCL-BLAS is built for amdzen (every Zen generation, chosen at
# run time) with OpenMP threads and the CBLAS interface, as libblis-mt;
# AOCL-LAPACK is libflame, linked to that AOCL-BLAS. Then configure MTL5 with
#
#   cmake -B build -DMTL5_WITH_BLAS=ON -DMTL5_WITH_LAPACK=ON -DBLA_VENDOR=AOCL_mt \
#         -DCMAKE_PREFIX_PATH=<prefix>
#
# and put <prefix>/lib on LD_LIBRARY_PATH: libflame.so finds its own
# libaoclutils.so only through it.
set -euo pipefail

version="${1:-6.0.0}"
prefix="${2:-$HOME/aocl/install}"
jobs="${JOBS:-4}"

# Absolute, since each component is built from its own directory.
mkdir -p "$prefix"
prefix="$(cd "$prefix" && pwd)"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

for repo in blis aocl-utils libflame; do
    git clone --quiet --depth 1 --branch "$version" "https://github.com/amd/$repo" "$work/$repo"
done

# AOCL-BLAS
(
    cd "$work/blis"
    ./configure --prefix="$prefix" --enable-cblas --enable-threading=openmp \
        --enable-shared --enable-static amdzen
    make -j"$jobs"
    make install
)

# AOCL-Utils, which AOCL-LAPACK needs
# Into lib, not lib64 where GNUInstallDirs would put it on Fedora or RHEL:
# AOCL-LAPACK is pointed at lib below, and the docs put lib on LD_LIBRARY_PATH.
cmake -S "$work/aocl-utils" -B "$work/aocl-utils/build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib
cmake --build "$work/aocl-utils/build" -j"$jobs"
cmake --install "$work/aocl-utils/build"

# AOCL-LAPACK, calling the AOCL-BLAS above
cmake -S "$work/libflame" -B "$work/libflame/build" -DCMAKE_BUILD_TYPE=Release \
    -DENABLE_AMD_FLAGS=ON -DENABLE_AOCL_BLAS=ON -DAOCL_ROOT="$prefix" \
    -DLIBAOCLUTILS_INCLUDE_PATH="$prefix/include" \
    -DLIBAOCLUTILS_LIBRARY_PATH="$prefix/lib/libaoclutils.so" \
    -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib
cmake --build "$work/libflame/build" -j"$jobs"
cmake --install "$work/libflame/build"

echo "AOCL $version installed in $prefix"
