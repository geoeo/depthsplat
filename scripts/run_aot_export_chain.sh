#!/usr/bin/env bash
# Run dataset export, AOT compile, and package inference without debugpy.
set -euo pipefail

usage="Usage: bash scripts/run_aot_export_chain.sh [--precision {fp32|tf32|fp16}]"
precision=fp32
if [[ $# -eq 1 && ( "$1" == -h || "$1" == --help ) ]]; then
    echo "$usage"
    exit 0
elif [[ $# -eq 2 && "$1" == --precision ]]; then
    case "$2" in
        fp32|tf32|fp16) precision="$2" ;;
        *) echo "$usage" >&2; exit 2 ;;
    esac
elif [[ $# -ne 0 ]]; then
    echo "$usage" >&2
    exit 2
fi

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python="${PYTHON:-/opt/conda/envs/depthsplat/bin/python}"
suffix=""
if [[ "$precision" != fp32 ]]; then
    suffix="_$precision"
fi
dataset_pt2="$repo_root/outputs/dataset_cfg_with_reference_100m_s$suffix.pt2"
export CUDA_VISIBLE_DEVICES=0

if ! "$python" -c 'import torch; torch.empty(1, device="cuda")'; then
    echo "CUDA preflight failed. For driver error 803, see 'AOT export chain' in README.md." >&2
    exit 1
fi

echo "[1/3] Export Dataset (.pt2)"
"$python" "$repo_root/scripts/export_dataset.py" \
    --dataset realm_2_100m_w_tandem \
    --offset 0 \
    --count 3 \
    --precision "$precision" \
    --output "$dataset_pt2"

echo "[2/3] AOT Compile Depth: $precision"
"$python" "$repo_root/scripts/aot_compile_depth.py" \
    --dataset-pt2 "$dataset_pt2" \
    --precision "$precision" \
    --clean

echo "[3/3] Run Depth Package: $precision"
"$python" "$repo_root/scripts/run_depth_aoti.py" \
    --package "$repo_root/outputs/aoti/$precision/depth_predictor_$precision.pt2" \
    --dataset-pt2 "$dataset_pt2" \
    --precision "$precision" \
    --benchmark --iters 8 \
    --compare-eager \
    --save-cam-images \
    --output-dir "$repo_root/outputs/so_depths$suffix"