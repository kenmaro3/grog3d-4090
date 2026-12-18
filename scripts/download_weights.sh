#!/usr/bin/env bash
# Download the Grog3D checkpoints from https://huggingface.co/facebook/grog3d into ./weights
# (about 30 GB). The weights are not part of this repository and are not redistributed here:
# they come from Meta's model repo under its own licenses (see weights/licenses/).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p weights && cd weights
for f in LICENSE README.md config.json \
    dinov3-vitl16-pretrain-lvd1689m/config.json dinov3-vitl16-pretrain-lvd1689m/model.safetensors \
    dinov3-vitl16-pretrain-lvd1689m/preprocessor_config.json \
    licenses/DINOv3-LICENSE.md licenses/TRELLIS-LICENSE.txt licenses/VGGT-Omega-LICENSE.txt \
    geo_flow.pt ss_flow.pt tex_flow.pt vggt_omega_1b_512.pt \
    shape_dec_next_dc_f16c32_fp16.json shape_dec_next_dc_f16c32_fp16.safetensors \
    shape_enc_next_dc_f16c32_fp16.json shape_enc_next_dc_f16c32_fp16.safetensors \
    ss_dec_conv3d_16l8_fp16.json ss_dec_conv3d_16l8_fp16.safetensors \
    tex_dec_next_dc_f16c32_fp16.json tex_dec_next_dc_f16c32_fp16.safetensors; do
    mkdir -p "$(dirname "$f")"
    echo "== $f"
    curl -sSL --fail -C - -o "$f" "https://huggingface.co/facebook/grog3d/resolve/main/$f" \
        || echo "   curl exit $? (a file that is already complete also ends here)"
done
