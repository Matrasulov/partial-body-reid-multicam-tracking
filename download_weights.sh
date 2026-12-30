#!/usr/bin/env bash
# Download the two models into weights/ (about 550 MB). Re-running skips finished files.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p weights
YOLO="https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11m-pose.pt"
# ViT-CLIP-ReID trained on MSMT17, linked from https://github.com/Syliz517/CLIP-ReID
CLIP_REID_ID="1BVaZo93kOksYLjFNH3Gf7JxIbPlWSkcO"
CLIP_REID_SHA256="9974ef57c418e8c88e59581f66f3f53fbe02f879311f7438009f84fd150b1c63"

sha256() { python3 -c 'import hashlib,sys; print(hashlib.file_digest(open(sys.argv[1],"rb"),"sha256").hexdigest())' "$1"; }

if [ ! -s weights/yolo11m-pose.pt ]; then
  curl -fL -sS --retry 3 -o weights/yolo11m-pose.pt.part "$YOLO"
  mv weights/yolo11m-pose.pt.part weights/yolo11m-pose.pt
fi
if [ ! -s weights/clipreid_vit_msmt17.pth ]; then
  python3 -m gdown "$CLIP_REID_ID" -O weights/clipreid_vit_msmt17.pth.part
  if [ "$(sha256 weights/clipreid_vit_msmt17.pth.part)" != "$CLIP_REID_SHA256" ]; then
    rm -f weights/clipreid_vit_msmt17.pth.part
    echo "The CLIP-ReID file is not the expected one. Download it by hand from the" >&2
    echo "CLIP-ReID page (ViT-CLIP-ReID, MSMT17) to weights/clipreid_vit_msmt17.pth" >&2
    exit 1
  fi
  mv weights/clipreid_vit_msmt17.pth.part weights/clipreid_vit_msmt17.pth
fi
echo "weights/ is ready"
