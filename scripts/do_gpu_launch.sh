#!/usr/bin/env bash
# Bootstrap and launch cinema-narrative-gnn pipelines on a DigitalOcean GPU Droplet
# (1x NVIDIA RTX 6000 Ada 48 GB VRAM, $1.57/hr) or a local CUDA workstation.
#
# Usage:
#   ./scripts/do_gpu_launch.sh setup     # Install uv, PyTorch CUDA, and vLLM
#   ./scripts/do_gpu_launch.sh corpus    # Download IMDb + MovieSum/STAGE & run prepare_real_corpus.py (with vLLM)
#   ./scripts/do_gpu_launch.sh train     # Run PyTorch NarrativeTGN M3 experiments on CUDA
#   ./scripts/do_gpu_launch.sh validate  # Run M4 video conditioning & Narrative Critic benchmark
#   ./scripts/do_gpu_launch.sh all       # Run setup -> corpus -> train -> validate end-to-end
#
# Environment overrides:
#   CONFIG_PATH    Path to TOML config (default: configs/do_rtx6000_ada.toml)
#   DATA_DIR       Raw IMDb/screenplay download dir (default: data/raw)
#   CORPUS_DIR     Output JSONL corpus dir (default: data/real_corpus)
#   OUT_DIR        Training/validation output dir (default: runs/do_rtx6000_ada)
#   USE_LLM        1 to launch local vLLM for corpus extraction, 0 for heuristic-only (default: 1)
#   VLLM_MODEL     HF model ID for vLLM (default: Qwen/Qwen2.5-32B-Instruct-AWQ)
#   VLLM_PORT      Local vLLM HTTP port (default: 8000)
#   INSTALL_VLLM   1 to install vllm during setup, 0 to skip (default: 1)
#   TRAIN_SOURCE   auto | real | synthetic (default: auto)
#
# IMPORTANT: DigitalOcean bills GPU Droplets even when powered off.
# Copy out runs/ and data/ and destroy the Droplet immediately when finished.

set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

MODE="${1:-all}"
CONFIG_PATH="${CONFIG_PATH:-configs/do_rtx6000_ada.toml}"
DATA_DIR="${DATA_DIR:-data/raw}"
CORPUS_DIR="${CORPUS_DIR:-data/real_corpus}"
OUT_DIR="${OUT_DIR:-runs/do_rtx6000_ada}"
USE_LLM="${USE_LLM:-1}"
VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen2.5-32B-Instruct-AWQ}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.85}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-16384}"
INSTALL_VLLM="${INSTALL_VLLM:-1}"
TRAIN_SOURCE="${TRAIN_SOURCE:-auto}"

VLLM_PID=""

cleanup_vllm() {
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "Stopping local vLLM server (PID ${VLLM_PID}) to release GPU VRAM..."
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
    VLLM_PID=""
  fi
}
trap cleanup_vllm EXIT

ensure_uv() {
  if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
}

run_setup() {
  ensure_uv
  echo "Syncing cinema-narrative-gnn environment with PyTorch CUDA support..."
  uv sync --frozen --extra dev --extra torch

  if [[ "${INSTALL_VLLM}" == "1" ]]; then
    echo "Installing vLLM into uv environment..."
    uv pip install --upgrade vllm
  fi

  echo "Verifying CUDA GPU visibility..."
  uv run python -c "
import torch
print('torch:', torch.__version__, 'cuda_available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('device:', torch.cuda.get_device_name(0))
    free_b, total_b = torch.cuda.mem_get_info(0)
    print(f'vram: {free_b / 1e9:.2f} GB free / {total_b / 1e9:.2f} GB total')
"
}

start_vllm_server() {
  mkdir -p "${OUT_DIR}"
  local log_file="${OUT_DIR}/vllm_server.log"
  echo "Starting vLLM server (${VLLM_MODEL}) on 127.0.0.1:${VLLM_PORT}..."
  uv run vllm serve "${VLLM_MODEL}" \
    --host 127.0.0.1 \
    --port "${VLLM_PORT}" \
    --quantization awq \
    --dtype half \
    --gpu-memory-utilization "${VLLM_GPU_MEM_UTIL}" \
    --max-model-len "${VLLM_MAX_MODEL_LEN}" \
    >"${log_file}" 2>&1 &
  VLLM_PID=$!

  local health_url="http://127.0.0.1:${VLLM_PORT}/v1/models"
  echo "Waiting for vLLM readiness at ${health_url}..."
  for attempt in $(seq 1 90); do
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "vLLM exited prematurely. Last 40 log lines:" >&2
      tail -n 40 "${log_file}" >&2 || true
      return 1
    fi
    if curl -fsS "${health_url}" >/dev/null 2>&1; then
      echo "vLLM is ready (attempt ${attempt})."
      return 0
    fi
    sleep 2
  done

  echo "Timed out waiting for vLLM server at ${health_url}." >&2
  return 1
}

run_corpus() {
  ensure_uv
  mkdir -p "${DATA_DIR}" "${CORPUS_DIR}"

  local llm_args=()
  if [[ "${USE_LLM}" == "1" ]]; then
    start_vllm_server
    llm_args+=(--llm-base-url "http://127.0.0.1:${VLLM_PORT}/v1" --llm-model "${VLLM_MODEL}")
  fi

  echo "Preparing real IMDb + MovieSum/STAGE corpus -> ${CORPUS_DIR}..."
  uv run python scripts/prepare_real_corpus.py \
    --download \
    --data-dir "${DATA_DIR}" \
    --out-dir "${CORPUS_DIR}" \
    "${llm_args[@]}"

  cleanup_vllm
}

run_train() {
  ensure_uv
  mkdir -p "${OUT_DIR}"

  local train_args=()
  case "${TRAIN_SOURCE}" in
    real)
      train_args+=(--corpus-dir "${CORPUS_DIR}")
      ;;
    synthetic)
      train_args+=(--synthetic)
      ;;
    auto)
      if [[ -f "${CORPUS_DIR}/train.jsonl" ]]; then
        train_args+=(--corpus-dir "${CORPUS_DIR}")
      else
        echo "No ${CORPUS_DIR}/train.jsonl found; falling back to --synthetic benchmark."
        train_args+=(--synthetic)
      fi
      ;;
    *)
      echo "Invalid TRAIN_SOURCE='${TRAIN_SOURCE}' (expected auto|real|synthetic)" >&2
      exit 2
      ;;
  esac

  echo "Running M3 PyTorch NarrativeTGN experiments (${train_args[*]})..."
  uv run python scripts/run_m3_experiments.py \
    "${train_args[@]}" \
    --out-dir "${OUT_DIR}/m3_experiments"
}

run_validate() {
  ensure_uv
  mkdir -p "${OUT_DIR}"
  echo "Running M4 video conditioning & Narrative Critic benchmark..."
  uv run python scripts/validate_video_conditioning.py \
    --output-dir "${OUT_DIR}/video_conditioning"
}

case "${MODE}" in
  setup)
    run_setup
    ;;
  corpus)
    run_corpus
    ;;
  train)
    run_train
    ;;
  validate)
    run_validate
    ;;
  all)
    run_setup
    run_corpus
    run_train
    run_validate
    ;;
  *)
    echo "Unknown mode: ${MODE} (expected 'setup', 'corpus', 'train', 'validate', or 'all')" >&2
    exit 2
    ;;
esac

echo "Done (${MODE}). Remember: DO bills GPU Droplets even when powered off — copy out runs/ and destroy when finished."
