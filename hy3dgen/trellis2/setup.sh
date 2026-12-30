#!/usr/bin/env bash
# Installs the optional TRELLIS.2 shape engine (Apple silicon) beside the project. About 11 GB, most of it weights.
#   bash hy3dgen/trellis2/setup.sh
# Another place: TRELLIS2_HOME=/path/to/folder (set it for the app as well). Safe to run again after an interruption.
#
# Downloads, each under its own licence:
#   TRELLIS.2 code and weights   MIT, Microsoft
#   trellis-mac patches          MIT
#   DINOv3 ViT-L image encoder   DINOv3 License, Meta (read it before commercial use)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${TRELLIS2_HOME:-$HOME/.cache/hy3dgen/trellis2}"
MAC_REV=d58628f4f5b9c3de8274cb110074154f4b31cef2
TRELLIS_REV=75fbf0183001ed9876c8dbb35de6b68552ee08bd
UTILS3D_REV=9a4eb15e4021b67b12c460c7057d642626897ec8
PYTHON="${PYTHON:-python3}"
"$PYTHON" -c 'import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 13))' \
  || { echo "Python 3.10 to 3.13 is needed; set PYTHON=/path/to/python"; exit 1; }
mkdir -p "$ROOT/weights"
cd "$ROOT"

fetch() {  # url folder revision
  if [ ! -d "$2/.git" ]; then git init -q "$2"; git -C "$2" remote add origin "$1"; fi
  if [ "$(git -C "$2" rev-parse -q --verify HEAD || true)" != "$3" ]; then
    git -C "$2" fetch -q --depth 1 origin "$3"
    git -C "$2" checkout -q --force "$3"
  fi
}
echo "== code -> $ROOT"
fetch https://github.com/shivampkumar/trellis-mac.git trellis-mac "$MAC_REV"
fetch https://github.com/microsoft/TRELLIS.2.git trellis-mac/TRELLIS.2 "$TRELLIS_REV"
fetch https://github.com/EasternJournalist/utils3d.git trellis-mac/deps/utils3d "$UTILS3D_REV"

echo "== Python packages"
cd trellis-mac
[ -x .venv/bin/python ] || "$PYTHON" -m venv .venv
.venv/bin/python -m pip --version >/dev/null 2>&1 || .venv/bin/python -m ensurepip -q
.venv/bin/python -m pip install -q --disable-pip-version-check \
  torch==2.16.0 torchvision==0.29.2 transformers==5.27.1 accelerate==1.16.0 huggingface_hub==2.8.0 safetensors==0.8.0 \
  timm==1.0.32 numpy==2.4.6 scipy==1.17.1 pillow==13.0.0 trimesh==5.2.6 tqdm==4.70.2 easydict==1.15 kornia==0.10.0 \
  imageio==2.39.0 opencv-python-headless==5.1.0.95 ./deps/utils3d
.venv/bin/python patches/mps_compat.py
cp "$HERE/overrides/conv_none.py" TRELLIS.2/trellis2/modules/sparse/conv/conv_none.py
cp "$HERE/overrides/o_voxel_override_convert.py" stubs/o_voxel_override_convert.py

echo "== weights (9.4 GB)"
HF_HUB_DISABLE_TELEMETRY=1 .venv/bin/python - "$ROOT/weights" <<'PY'
import sys
from huggingface_hub import snapshot_download as get
w = sys.argv[1]
get('microsoft/TRELLIS.2-4B', local_dir=w + '/TRELLIS.2-4B', token=False,
    allow_patterns=['*.json', 'README.md', 'ckpts/ss_flow*', 'ckpts/shape_dec*', 'ckpts/slat_flow_img2shape*'])
get('microsoft/TRELLIS-image-large', local_dir=w + '/TRELLIS-image-large', token=False,
    allow_patterns=['ckpts/ss_dec*', 'README.md'])
get('timm/vit_large_patch16_dinov3.lvd1689m', local_dir=w + '/dinov3', token=False,
    allow_patterns=['*.json', '*.md', 'model.safetensors'])
PY
echo "TRELLIS.2 is ready. Restart the app; it is selected there as the shape model."
