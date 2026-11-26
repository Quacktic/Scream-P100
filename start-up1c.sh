#!/bin/bash
# start-up1c.sh: upstream ink2_1c (one P100) + ink2_server.py on 8090. systemd front.
# Production pack: GSQ IQ3_XS (switched 2026-11-26): decode ~2x NVFP4, 10.6 GB pack.
# The server starts only after the engine socket exists, so no request can hit a loading engine (that gives a 500).
set -uo pipefail
cd /data/up1c/engine-inkling2
B=$PWD; D=/data/inkling2; SOCK=$D/ink2-8090.sock
MODEL=$D/Inkling-2-Mini-GSQ-RCO-IQ3_XS.gguf
MTP=$D/gsq-dspark-Inkling-2-Mini-Q8_0.gguf
export CUDA_VISIBLE_DEVICES=0 INK2_1C_PLAN=$B/data/plan_1c.txt INK2_1C_CACHE_MB=1536 INK2_1C_MARGIN_MB=150
export INK2_XSPLIT=8 INK2_TILE_S=0 INK2_PF_CHUNK=3072 INK2_DS_ROWS=3 INK2_DS_PMIN=0.6
rm -f "$SOCK"
"$B/build/ink2_1c.src1c" --model "$MODEL" --mtp "$MTP" --serve "$SOCK" --ctx 65536 &
EP=$!
trap "kill $EP 2>/dev/null; true" EXIT INT TERM
for i in $(seq 1 300); do [ -S "$SOCK" ] && break; kill -0 $EP 2>/dev/null || { echo "engine ended while loading" >&2; exit 1; }; sleep 1; done
[ -S "$SOCK" ] || { echo "no engine socket after 300 s" >&2; exit 1; }
echo "ink2: engine pid $EP ready after ${i}s, socket $SOCK"
python3 serve/ink2_server.py --port 8090 --host 0.0.0.0 --sock "$SOCK" --ctx 65536 --model "$MODEL" \
  --tokenizer "$B/build/llama.cpp/build/bin/llama-tokenize" --gguf-py "$B/build/llama.cpp/gguf-py" &
SP=$!
trap "kill $SP $EP 2>/dev/null; true" EXIT INT TERM
wait $SP
