#!/usr/bin/env bash
# Fetch the D-NeRF synthetic dataset (8 scenes, ~4 GB) into data/dnerf.
# Source: the official D-NeRF release (albertpumarola/D-NeRF), the same
# archive the RT-4DGS and 4DGaussians baselines train on.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="$ROOT/data"
URL="https://www.dropbox.com/s/0bf6fl0ye2vz3vr/data.zip?dl=1"

mkdir -p "$DEST"
if [ -d "$DEST/dnerf/lego" ]; then
    echo "D-NeRF data already present at $DEST/dnerf"
    exit 0
fi

echo "Downloading D-NeRF synthetic dataset (~4 GB)..."
wget -O "$DEST/dnerf_data.zip" "$URL"
unzip -q "$DEST/dnerf_data.zip" -d "$DEST/dnerf_tmp"
# The archive unpacks as data/<scene>; normalize to data/dnerf/<scene>.
if [ -d "$DEST/dnerf_tmp/data" ]; then
    mv "$DEST/dnerf_tmp/data" "$DEST/dnerf"
else
    mv "$DEST/dnerf_tmp" "$DEST/dnerf"
fi
rm -rf "$DEST/dnerf_tmp" "$DEST/dnerf_data.zip"
ls "$DEST/dnerf"
echo "Done."
