#!/bin/bash

set -euo pipefail

ONEAPI_DEVICE_SELECTOR=level_zero:* GGML_SYCL_DEV2DEV_MEMCPY=2 /opt/llama.cpp/llama-server -m /nvme/gguf/qwen4/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf --port 8000 --host 192.168.1.200 --parallel 1 --flash-attn on --no-context-shift -c 524288 --batch-size 2048 --ubatch-size 512 --cache-ram 10446 --video-fps 1 --video-timestamp-interval 2000 --alias qwen4 --fit on --metrics --slot-save-path /nvme/gguf/llama-slots --fit-ctx 524288 --fit-target 992 --jinja --verbosity 4 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-mtp --spec-draft-n-max 2 --reasoning on --chat-template-kwargs '{"preserve_thinking": true}' --reasoning-budget 32768 --load-mode none --lazy-mode off --split-mode tensor >>"llama-server.log" 2>&1 &
