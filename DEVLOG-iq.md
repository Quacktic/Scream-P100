# DEVLOG-iq — native IQ blocks in ink2_1c (branch up1c-iq)

## 2026-11-26 — the port (stage 1: native IQ read, window-path prefill)

Files (all under engine-inkling2/):
- src-1c/ink2_iq.cuh  NEW, from fork native-iq src/ink2_iq.cuh, adapted: the four k_*_rows3 kernels now take the p30 base
  table (const uint8_t* const* ET = L.gu_t / L.dn_t) instead of W + estride, so resident/cache/RAM experts address through
  the same table the NVFP4 kernels use. k_iq_f32b kept (pf dequant helper, unused while the chunked path is shut).
- src-1c/iq_tables.cuh  NEW, verbatim from the fork (iqt:: host + iqtd:: __device__ tables).
- src-1c/ink2_v1.cu  the iq3 namespace (file-layout constants, ggml CPU reference decoders, fp4_enc, Norm/conv/Conv
  re-encode), gguf_min type constants use, LW gu_kind/dn_kind, native expert loading (raw blocks into the tier), the
  decode/window dispatch (k_iq2xs_rows3<8>, k_iq2s_rows3<8>, k_mxfp4_rows3<288/(FF_C/64)>, k_q2_0_rows3<same>), the
  Q6_K re-encode of token_embd (Engine::tokn, tok points at the Q8_0 view), tget() so every f32/q8/q8_pick/q8cat reader
  takes packed tensors, and the reading-path gate: any_native() sets ilv=true and pf_min=1<<30, so prefill runs in
  windows (~80-110 tok/s). INK2_IQ_PF=1 opens the gate anyway (the old engine showed garbage answers that way).
- src/gguf_min.hpp / src/gguf_min.cpp  Q6_K, IQ2_XS, IQ2_S, MXFP4, Q2_0 join the type table (block sizes from ggml).
- build.sh  ink2_1c links libggml-base from GGML_DIR=/data/llama.cpp-master/build-cpu (rpath set), for the reference
  decoders the loader uses for Q6_K embeddings and re-encoded layers.

Design notes:
- Layers whose gate_up/down are not (IQ2_XS|IQ2_S)+MXFP4|Q2_0 (the pack has 2x IQ3_XXS gate_up, 1x IQ4_NL down) go
  through iq3::Conv: CPU re-encode to NVFP4, planar pool, kind 2, rows7/rows6 as before. Mixed packs work per layer.
- escale is one float an expert for native layers (the blocks carry their own scales); the scale tensors of a native
  pack are skipped, the re-encoded layers take the scales cv computed.
- NVFP4 and Q8 packs: tget() returns the file tensor untouched (conv returns nullptr when the type already matches),
  kind stays 2, pf_min untouched => byte-for-byte the old code paths.

## Gates
- G0 build: PASS. HOST_CXX=g++-13 bash build.sh, RC=0, build/ink2_1c 5445656 B, no errors. (fixed on the way:
  GTensor::data is a field not a method; tokn had to be an Engine member, the lookup reads tok->data per token.)
