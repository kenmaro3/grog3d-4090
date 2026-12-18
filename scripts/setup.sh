#!/usr/bin/env bash
# Clone upstream Grog3D at the tested commit, apply the low-VRAM patch, create the conda env
# inside ./env and build the CUDA extensions. Run from the root of this repository.
#
#   bash scripts/setup.sh            # needs conda, git, an NVIDIA driver for CUDA 12.8
#
# Environment: TORCH_CUDA_ARCH_LIST (default 8.9 = RTX 40xx), MAX_JOBS (default 8).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UPSTREAM_COMMIT=0522624e62ed656937bc6124c1ad338ef4ed14f0
cd "$ROOT"

if [[ ! -d grog3d ]]; then
    git clone https://github.com/facebookresearch/grog3d.git grog3d
fi
PATCH="$ROOT/patches/0001-low-vram-24gb.patch"
if git -C grog3d apply --check -R "$PATCH" 2>/dev/null; then
    echo "patch already applied"
else
    git -C grog3d checkout -q "$UPSTREAM_COMMIT"
    git -C grog3d apply "$PATCH"   # fails (and stops the script) if it does not apply cleanly
fi

if [[ ! -d env ]]; then
    conda env create -p "$ROOT/env" -f grog3d/environment.yml
fi
# flash-attn 2.8.2 does not build with gcc 15 + CUDA 12.8, and older system gcc can clash with
# the glibc math headers; a conda gcc 13 with its own sysroot avoids both.
conda install -y -p "$ROOT/env" -c conda-forge gcc_linux-64=13 gxx_linux-64=13 sysroot_linux-64=2.28

export CONDA_PREFIX="$ROOT/env" PATH="$ROOT/env/bin:$PATH"
GXX="$ROOT/env/bin/x86_64-conda-linux-gnu-g++"
export CC="$ROOT/env/bin/x86_64-conda-linux-gnu-gcc" CXX="$GXX" CUDAHOSTCXX="$GXX" NVCC_CCBIN="$GXX"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}" MAX_JOBS="${MAX_JOBS:-8}"
# flash-attn's kernels are built for sm_80, which also runs on sm_86/sm_89 (and takes ~35 min
# instead of hours for every arch).
export FLASH_ATTN_CUDA_ARCHS="${FLASH_ATTN_CUDA_ARCHS:-80}"
(cd grog3d && bash install.sh)
"$ROOT/env/bin/python" -m pip install nvidia-ml-py   # only for tools/bench.py
echo "setup done"
