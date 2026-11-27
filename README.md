# 🔬 Scream-P100, single P100, native IQ3 (`up1c-iq`)

This branch runs Thinking Machines' **Inkling 2 Mini** on **one** Tesla P100 16 GB.
It reads the GSQ **IQ3_XS** and **IQ3_S** packs natively — no load-time re-encode — with
kernels of its own (`engine-inkling2/src-1c/ink2_iq.cuh`).
The 10.6 GB IQ3_XS pack sits mostly in VRAM; the experts that do not fit stream from pinned RAM.

**Headline numbers, 2026-11-27, one P100 at 150 W:** read **490.8 tok/s** (13.5k prompt), write **44.1 tok/s**
(12.6k depth), **38.1 tok/s** at 35k depth, decode **52.4 tok/s** at a **131,072-token** context with int8 KV.
That is nearly **2× the writing speed** of the 19.6 GB NVFP4 pack on the same card.

Upstream this fork sits on [Megla123/Scream-P100](https://github.com/Megla123/Scream-P100) branch
[`inkling2`](https://github.com/Megla123/Scream-P100/tree/inkling2), the two-P100 `ink2` engine.
That engine runs two cards, keeps the whole model in VRAM, and every sum is exact. What we did here
targets a single card and the IQ3 packs. The parent project ports Strata's split engine to the P100;
`ink2` itself is its own engine (kernels, GGUF reader, server; llama.cpp only for the tokenizer and
the picture encoder). See upstream for the two-card story, the Flash-Next and Edge0 numbers, and the
full [guide](docs/GUIDE.md).

## Speed

Measured 2026-11-26/27 on one machine: Dell Precision 5820, one Tesla P100 16 GB (reflashed to
graphics mode, 150 W cap), pinned-RAM expert streaming, `gsq-dspark` MTP drafter, greedy, temperature 0.
Write = the strict `comp=400` decode probe after a prompt of that depth. Read = a 465-paragraph
prompt rebuild. The engine runs at `--ctx 131072` with int8 KV (`INK2_KV8=1 INK2_KV8_F16=8192`);
the 35k / 62k columns were measured on the 65,536-token engine and have not been re-run at 131k.

| Pack | read 13.5k | read 35k | read 62k | write 12.6k | write 2.7k | write 35k | write 62k | pack size |
|---|---|---|---|---|---|---|---|---|
| **GSQ IQ3_XS** (production default) | 490.8 | 415.7 | 359 | **44.1** | 47.1 | **38.1** | **35.2** | 10.6 GB |
| AD IQ3_S (native kind-4, own plan) | 498.9 | – | – | 34.1 | 47.1 | – | – | 13.3 GB |
| NVFP4-Q8_0 (upstream pack) | **598.5** | 492.6 | **416** | 22.0 | 25.8 | 21.5 | 16.7 | 19.6 GB |

At the full context: a 129,073-token prompt read at about **360 tok/s**; short-context decode
**52.4 tok/s**. VRAM stays at 15.20 / 15.20 GiB — the int8 KV costs expert residency (6.22 → 5.97 GiB),
not headroom.

IQ3 writes nearly twice as fast as NVFP4 because each token touches 8 experts and IQ3 moves fewer
bytes per pick. NVFP4 keeps the reading crown because its tiles amortize the PCIe streaming over a
whole chunk. The P100 has no reachable tensor cores for this work (ptxas rejects wmma/mma at sm_60),
so these numbers sit on the fp32 SIMT roof.

Day-to-day prefill drift on this box is ±8 %; only same-day A/B numbers are comparable.

## What we added here

1. **Native IQ3 kernels.** `ink2_iq.cuh` + `iq_tables.cuh`: `k_iq_gemm5<IKIND>` reads IQ2_XS / IQ2_S /
   MXFP4 / Q2_0 / IQ3_S expert blocks straight from VRAM through ET tables, in both the decode path
   and the chunked prefill path. Bit-exact against the ggml reference. The IQ3 loader fix that made
   this work: `q8cat()` converts each tensor part (`iq3::conv`) instead of slicing the raw GGUF bytes,
   because the IQ3 packs keep `attn_sink_proj` / `attn_k_conv_proj` / `attn_v_conv_proj` as F32.
2. **Chunked IQ prefill is the default.** `k_iq_gemm5` in the reading path replaced the window path
   for IQ layers: IQ3_XS prefill 85.5 → **411.3 tok/s** (NVFP4 same day: 386.7). `INK2_IQ_PF_OFF=1`
   restores the window path; `INK2_NO_IQ=1` shuts native decode off.
3. **Hot-expert residency plan.** `INK2_ROUTLOG=1` records live routing counts; the histogram shows a
   25-30× hotspot skew per layer. A plan file (`data/plan_1c.txt`) ranks residents by heat and a
   weighted slot cache (`ECache`) streams the rest. Per-pack plans come from your own traffic.
4. **`INK2_RING=4096`** so a chunk plus its attention window fits the ring; reads at 35k-64k were
   +15 % over ring 2048. `build.sh` builds `ink2_1c` that way now.
5. **131,072-token context in production** with int8 KV from row 8192 (`INK2_KV8=1 INK2_KV8_F16=8192`);
   the engine default only switches at 262,144, so the flags are required.
6. **Live prefill progress.** The engine emits `pf` lines (tokens read / still to read);
   `serve/ink2_server.py` publishes the measured read rate in `/slots` (`n_prefilled`), and the
   dashboard shows it.
7. **Upstream write-side kernels merged** (p38-p72): `ink2_kern.cuh` adopted whole, `att_pv` dispatch
   ported, native IQ3 kept through 10 conflict resolutions. Measured on the same day: write 12.6k
   43.1 → 44.1, deep write 36.8 → 38.1, reads at parity, NVFP4 at parity. Upstream's bigger write
   claims were tuned at 185 W and do not reproduce at our 150 W.
8. **DFlash 2 drafter ported** (`ink2_df2.cuh`, opt-in: `--mtp inkling2-dflash2-Q8_0.gguf`). It works
   but is not yet faster than the tuned DSpark on this engine (900-token prose: DSpark 21.1 s, DFlash
   20.8-28.1 s), so production keeps DSpark.

## Run it

```bash
HOST_CXX=g++-13 bash build.sh          # builds engine-inkling2/build/ink2_1c (sm_60, INK2_NC=1)
INK2_ROUTLOG=1 ./ink2_1c --model Inkling-2-Mini-GSQ-RCO-IQ3_XS.gguf ...   # record routing, build a plan
bash start-up1c.sh                     # production launcher: ctx 131072, int8 KV, plan, dspark drafter
```

Production on our box is two `systemd` units: `ink2.service` (engine + the OpenAI-compatible front
`serve/ink2_server.py` on `0.0.0.0:8090`) and `ink2-stat.service` (live dashboard on `:8091`).
Champion env: `XSPLIT=8 TILE_S=0 PF_CHUNK=3072 DS_ROWS=3 DS_PMIN=0.6`, `plan_1c`,
`INK2_1C_CACHE_MB=1536`, `INK2_LOOP_TURNS=2`. Engine load takes about 30 s.

## Quality checks

Every speed change on this branch went through three gates, all exact:

- The native IQ3 decode output is bit-identical to the two-card fork oracle (state dumps at layer 0).
- A 5.2k-token needle-in-a-haystack probe answers exactly as the golden run (7/7 positions at 64k).
- "The capital of Australia is …" returns `Canberra.` on every pack and every merged build.

## Known limits

- The 35k / 62k speed columns predate the 131k context switch; the deep numbers at 131k are not measured yet.
- `INK2_MAXT=32` silently corrupts; keep 16.
- Two engines on this card at once do not fit (15.05 GiB each); stop `ink2.service` before test runs.
- AD IQ3_S reads marginally faster but writes slower at 12.6k (34.1 vs 44.1), so IQ3_XS stays the default.

## Credits

Everything not listed under "What we added here" comes from upstream: the `ink2` engine, its
server, and the two-P100 story from [Megla123/Scream-P100](https://github.com/Megla123/Scream-P100);
Strata / sFNX / ggml lineage and the model work are credited there and in [NOTICE.md](NOTICE.md).
MIT licensed, like upstream.
