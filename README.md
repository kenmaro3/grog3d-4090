# grog3d-4090: run Grog3D on a 24 GB GPU (RTX 4090)

A small patch for [Grog3D](https://github.com/facebookresearch/grog3d) (Meta FAIR:
*3D Grounded Generation of Complete Scenes from Sparse Views*) so that inference runs on a
24 GB consumer GPU such as an RTX 4090. Upstream keeps every network on the GPU and
recommends 48 GB or more; on a 24 GB card it runs out of memory in the first sampling stage.
With `--low-vram` the full pipeline, including texture, peaks at **9.6 GiB** of PyTorch memory
and takes **99 s** end to end on an RTX 4090 (4 views, model loading included;
`results/bench_lite_room4.json`).

Source: upstream code [facebookresearch/grog3d](https://github.com/facebookresearch/grog3d),
paper [arXiv:2612.16782](https://arxiv.org/abs/2612.16782). Noncommercial research use only
(FAIR Noncommercial Research License, see [`LICENSE`](LICENSE)). Not affiliated with or endorsed by Meta.

This repository holds **only a patch, scripts and measurements**. It contains no Grog3D source
files and no model weights: you clone upstream, apply the patch and download the weights from
Meta's Hugging Face repo yourself.

![numbers](results/numbers.png)

## What the patch changes

Three changes, all inference-only, all behind the new `--low-vram` flag (without it the code
path is the upstream one):

| Change | Where | Memory it saves (4 views, RTX 4090; development measurements¹) |
|---|---|---|
| **Per-network CPU offload.** Every network stays in pinned host RAM; a forward pre-hook moves one network to the GPU when it is called and drops the previous one. Weights and dtypes are unchanged. | `grog3d/inference/offload.py` (new), `pipeline.py`, `texture.py`, `encoders.py` | Resident weights 16.6 GiB → one network at a time (≤ 5 GiB). With this alone the SS stage peaks at 11.2 GiB, but the Geo stage still runs out of memory. |
| **Chunked point encoder.** The per-voxel point encoder (4 cross-attention blocks over every input point × 1024 channels) runs on groups of whole voxels, ≤ 2^18 points per call. | `grog3d/models/point_conditioning.py` | Geo encoder 15.4 → 3.6 GiB; SS encoder 6.3 → 3.4 GiB. The Geo stage then peaks at 8.6 GiB. |
| **Cached point encoding.** The encoding depends only on the input points, not on the noisy latent or the time step, so it is computed once per sampling run instead of at every step (12 steps × guidance). | `grog3d/models/point_conditioning.py` | No memory change; with chunking, the SS stage went from 6.7 to 4.1 s. |

¹ The per-change figures in this table come from single development runs with `tools/bench.py` and
`tools/parity_encode.py`; their raw logs are not part of this repository. The end-to-end numbers
under *Results* are backed by the JSON files in `results/`.

Not needed: lower resolution, fewer images, fp16 weights. The quality-preserving changes were
enough, so the resolution and image count are the upstream defaults.

**Numerics.** Offloading moves weights without touching them, so it changes no result. Chunking
changes the shapes of the bf16 matrix products, so the point encoding matches upstream only up to
bf16 rounding (in development checks, max abs diff 0.25–0.38 on values up to 26–38), and meshes
are not bit-identical to an all-resident run. Two `--low-vram` runs with the same seed were not
bit-identical to each other either (see *Quality*); an all-resident upstream run could not be
repeated on this GPU because it runs out of memory.

## Results

Authors' 4-view example (`assets/examples/room`) and its first view alone, seed 0, default
settings, RTX 4090 24 GB, CUDA 12.8, torch 2.8.0. Memory = `torch.cuda.max_memory_allocated`,
reset per stage. "GPU total" = whole-device use from NVML minus the idle baseline (CUDA context,
the bake subprocess and other non-PyTorch memory included).

| Run | Views | Texture | Result | PyTorch peak | GPU total | Wall time (incl. model load) |
|---|---|---|---|---|---|---|
| Upstream, all resident | 4 | yes | **OOM** in SS sampling (22.4 GiB in use, +1 GiB requested) | — | — | — |
| `--low-vram` | 4 | yes | ok | **9.61 GiB** | 10.8–12.3 GiB | **99 s / 97 s** (run A / run B; 38 s without the 44 s + 18 s model loads) |
| `--low-vram` | 1 | yes | ok | 9.22 GiB | 10.4 GiB | 83 s (32 s without the model loads) |
| `--low-vram` | 4 | no | ok | 8.61 GiB | 10.2 GiB | 53 s (14 s without the model load) |
| HF Space (upstream code) | 4 | yes | ok | ~28 GB resident (Space README) | — | 171 s² |
| HF Space (upstream code) | 4 | no | ok | — | — | GPU call 27 s / 23 s (Space's own timer) |

² One run reported in a post on 12/17, as seen from a browser: it includes upload, queueing on the
shared ZeroGPU hardware, texture and download, on a different GPU. No raw log exists, so it is not a
like-for-like comparison with the local runs; it is given as the user-facing reference only.

Runs A and B used the patch before its last change, which frees the cached point encoding when its
network is offloaded. A rerun with the final patch (`results/bench_lite_room4_final_patch.json`):
99.3 s, PyTorch peak 9.33 GiB (texture sampling no longer carries the Geo encoding), GPU total
10.5 GiB; its mesh vs run A: Chamfer-L1 ×10³ 2.29, F@0.5% 0.98, the same as A vs B.

Estimated upstream need: 16.6 GiB of resident geometry networks + 15.4 GiB for the Geo point
encoder ≈ 32 GiB, before the texture networks.

Per stage, `--low-vram`, 4 views with texture (`results/bench_lite_room4.json`):

| Stage | s | PyTorch peak GiB |
|---|---|---|
| load models (to host RAM) | 43.6 | 0 |
| VGGT-Ω | 0.7 | 5.27 |
| DINOv3 | 0.4 | 4.36 |
| SS sampling | 4.1 | 8.33 |
| SS decode | 0.2 | 5.30 |
| Geo sampling | 4.6 | 8.61 |
| mesh decode | 0.8 | 5.52 |
| repair + write | 2.2 | 3.74 |
| load texture models | 17.9 | 1.36 |
| shape encode | 0.3 | 3.38 |
| texture sampling | 3.7 | 9.61 |
| bake (subprocess) | 19.7 | GPU total ≈ 10 |

Host RAM: about 30 GB free is needed for the pinned copies of the weights (estimate from the
checkpoint sizes). Tested on one machine: one RTX 4090, CUDA 12.8, torch 2.8.0, Python 3.11, on the
authors' example scene only.

### Quality

Geometry was compared with the Space's output for the same images and seed (Chamfer-L1 and
F-score on 300k surface samples, distances divided by the cube side). Grog3D is generative, so
two runs differ even on the same platform; the seed-to-seed spread of the Space itself is the
yardstick.

| Pair (4 views, repaired mesh) | Chamfer-L1 ×10³ ↓ | F@0.5% ↑ | F@1% ↑ |
|---|---|---|---|
| `--low-vram` run A vs run B (same seed, same GPU) | 2.29 | 0.98 | 1.00 |
| Space seed 0 vs Space seed 1 | 5.38 | 0.71 | 0.88 |
| `--low-vram` vs Space seed 1 | 6.29 | 0.64 | 0.85 |
| `--low-vram` vs Space seed 0 | 7.39 | 0.52 | 0.79 |
| 1 view: `--low-vram` vs Space seed 0 | 3.23 | 0.90 | 0.98 |

With 4 views the difference to the Space is a little larger than the Space's own seed-to-seed
spread. A likely part of it: the scene cube fitted to the VGGT-Ω points, which is computed
before any patched code runs, already differs (side 1.3085 here vs 1.3726 on the Space;
`results/cube_sides.json`), so the two pipelines start from slightly different points. On this GPU the
scene preparation with all networks resident and with `--low-vram` gives the same cube (1.3085)
and bitwise-identical DINOv3 conditioning and cube points (`results/check_cube.json`; the per-view
point maps differ in the last bits, which does not reach the cube or the conditioning). So the gap
is not caused by offloading in scene preparation; GPU/kernel differences between the Space and this
card are the likely cause (not measured directly). With 1 view the cubes agree (1.0808 vs 1.0812)
and the meshes are close (F@0.5% 0.90). Visually the room layout, walls and furniture agree; see
`results/compare.mp4` (Space seed 0 vs `--low-vram` seed 0; "same seed" does not mean the same
mesh across platforms, see above), `results/compare_room4.png` and `results/compare_room1.png`.

## Use

```bash
bash scripts/setup.sh              # clone upstream at 0522624, apply the patch, build ./env
bash scripts/download_weights.sh   # ~30 GB download into ./weights (Meta's HF repo; see its licenses)
export GROG3D_WEIGHTS=$PWD/weights
env/bin/python grog3d/run.py --low-vram --texture --out out/room \
    grog3d/assets/examples/room/*.jpg
```

Build notes (`scripts/setup.sh` does all of this):

- flash-attn 2.8.2 has no wheel for torch 2.8 + Python 3.11 and must be compiled. With gcc 15 it
  fails, and with an older system gcc the glibc math headers clash with CUDA 12.8's. A conda
  gcc/g++ 13 with `sysroot_linux-64=2.28` builds it.
- `FLASH_ATTN_CUDA_ARCHS=80` builds flash-attn for sm_80 only, which runs on sm_86/89 and takes
  about 35 min instead of several hours.

Tools (`tools/`): `bench.py` (per-stage time and memory), `compare.py` (Chamfer/F-score),
`render.py` and `orbit_video.py` (normal-shaded stills and the comparison video), `numbers_png.py`,
`parity_encode.py` (chunked vs full point encoder), `check_cube.py`, `space_call.py` (the public
Space, for a reference mesh).

## Prior art

[toastmanAu/grog3d-rocm](https://github.com/toastmanAu/grog3d-rocm) ports Grog3D to ROCm and a
24 GB Radeon RX 7900 XTX, also as patches only, with a `--vram-budget` mode (peaks of 11–14 GB).
This patch was written independently for CUDA; it shares no code with that project.

## License and attribution

The patch modifies Grog3D, which is © Meta Platforms, Inc. and affiliates and licensed under the
**FAIR Noncommercial Research License** (copy in [`LICENSE`](LICENSE)). The patch, as a derivative
work, is distributed under the same license: **noncommercial research use only**, subject to the
FAIR Acceptable Use Policy (included at the end of [`LICENSE`](LICENSE)). If you publish results obtained with it, acknowledge Grog3D (citation
below).

This repository does **not** contain or redistribute any model weights. The checkpoints come from
[huggingface.co/facebook/grog3d](https://huggingface.co/facebook/grog3d) under their own terms:
Grog3D (FAIR Noncommercial Research License), VGGT-Ω (FAIR Noncommercial Research License),
DINOv3 (DINOv3 License) and the TRELLIS.2 VAE (MIT); see the `licenses/` folder there. The build
also installs third-party packages under their own licenses (e.g. nvdiffrast: NVIDIA Source Code
License, noncommercial).

Not affiliated with or endorsed by Meta.

```bibtex
@article{talegaonkar2026grog3d,
  title   = {Grog3D: 3D Grounded Generation of Complete Scenes from Sparse Views},
  author  = {Talegaonkar, Chinmay and Shapovalov, Roman and Vedaldi, Andrea and Monnier, Tom},
  journal = {arXiv preprint arXiv:2612.16782},
  year    = {2026}
}
```
