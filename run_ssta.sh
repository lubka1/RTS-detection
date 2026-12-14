#!/bin/bash
# SSTA onboard model on the GPU server. Run from the folder that holds data_fixed/ and these scripts:
#     bash run_ssta.sh 2>&1 | tee ssta_log.txt
# Channels: Sentinel-2 B02 B03 B04 B08 B8A B11 B12 + NDVI + ArcticDEM slope (no Sentinel-1: optical satellite).
set -e
cd "$(dirname "$0")"
if [ ! -f arrays/data_test.npz ]; then
  python prepare_arrays.py --src data_fixed --out arrays \
    --channels B02 B03 B04 B08 B8A B11 B12 NDVI slope_deg
fi
python ssta_train.py --data arrays --out runs/relu_s0
