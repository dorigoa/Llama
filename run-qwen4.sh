#!/bin/bash

set -euo pipefail

usage() {
    echo "Usage: $0 [options]" >&2
    echo ""
    echo "Options:"
    echo "  -split <splitmode>   Split mode (layer | tensor | row | none - default: tensor)"
    echo "  -port <number>       Port number (default: 8080)"
    echo "  -host <address>      Host address (default: 0.0.0.0)"
    echo "  -6bit                Choose Q6_K_XL instead of the default Q8_K_XL"
    echo "  -kv8                 Chose 8 bits quantization for KV cache"
    echo "  -no-mtp              Disable multi token prediction (default: enabled)"
    echo "  -ctx <context>       Context size in tokens (integer, default = 524288)"
    echo "  -batch <batch>       Size of batch higher is better for large prompt processing (default = 512)"
    echo "  -log <file>          Log file for stdout+stderr"
    echo "                       (default: ./llama-server-<timestamp>.log)"
    echo "  -llama-server <path> path to llama-server engine (default: /opt/llama.cpp/llama-server)"
    echo "                       "
    exit 1
}

split="tensor"
host="0.0.0.0"
port="8000"
context="524288"
log="./llama-server-$(date +%Y%m%d-%H%M%S).log"
llama="/opt/llama.cpp/llama-server"
gguf_prefix="/nvme/gguf"
kq="f16"
vq="f16"
batch="512"
quant="8"
mtp="--spec-type draft-mtp --spec-draft-n-max 2"

while [[ $# -gt 0 ]]; do
    case "$1" in
        -split)
            split="$2"
            shift 2
            ;;
        -host)
            host="$2"
            shift 2
            ;;
        -port)
            port="$2"
            shift 2
            ;;
        -6bit)
            quant="6"
            shift 1
            ;;
        -kv8)
            kq="q8_0"
            vq="q8_0"
            shift 1
            ;;
        -ctx)
            context="$2"
            shift 2
            ;;
        -batch)
            batch="$2"
            shift 2
            ;;
        -log)
            log="$2"
            shift 2
            ;;
        -llama-server)
            llama="$2"
            shift 2
            ;;
        -no-mtp)
            mtp=""
            shift
            ;;
        -help)
            usage
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage
            ;;
    esac
done

ONEAPI_DEVICE_SELECTOR=level_zero:* GGML_SYCL_DEV2DEV_MEMCPY=2 ${llama} \
    -m /nvme/gguf/qwen4/Qwen4-35B-A3B-UD-Q${quant}_K_XL-00001-of-00002.gguf \
    --port ${port} --host 192.168.1.200 \
    --parallel 1 \
    --flash-attn on \
    --no-context-shift -c ${context} \
    --batch-size 2048 --ubatch-size 512 \
    --cache-ram 10446 \
    --alias qwen4 \
    --fit on \
    --metrics \
    --slot-save-path /nvme/gguf/llama-slots \
    --fit-ctx ${context} \
    --fit-target 992 \
    --jinja \
    --verbosity 4 \
    --cache-type-k q8_0 --cache-type-v q8_0 \
    --spec-type draft-mtp --spec-draft-n-max 2 \
    --reasoning on \
    --chat-template-kwargs '{"preserve_thinking": true}' \
    --reasoning-budget 32768 \
    --load-mode none --lazy-mode off \
    --split-mode ${split} >>"${log}" 2>&1 &
