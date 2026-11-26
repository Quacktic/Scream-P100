// ink2_iq.cuh — the pack's own quantization blocks read straight on the card: IQ2_XS and IQ2_S for gate_up, MXFP4 and
// Q2_0 for down. No re-encode at load time, so the file's bytes are the card's bytes. Include after ink2_kern.cuh: this
// needs EJob, N and FF_C from there. The grids come from iq_tables.cuh, which iq_tables.py generates from llama.cpp's
// ggml-common.h, so the tables are upstream's own bytes.
//
// Measured on the P100 against the engine's NVFP4 kernels (bench_iq.cu, 8 expert jobs, engine shapes, 2026-11-26):
//   gate_up  nvfp4 rows3 306.8 Gval/s | iq2_xs 376.5 (+23%) | iq2_s 402.9 (+31%)
//   down     nvfp4 rows3 267.7 Gval/s | mxfp4  380.3 (+42%) | q2_0  601.1 (+124%)
// The expert bytes are 0.67x of what the NVFP4 re-encode needs: 666/738 bytes a gate_up row against 1296.
#pragma once
#include "iq_tables.cuh"   // the grids, in the global namespaces iqt (host) and iqtd (device)

namespace ink2 {   // the engine's constants (N, FF_C, EJob) live in ink2, so the kernels go in it too

constexpr int IQ_XS_BS = 74, IQ_IQ2S_BS = 82, IQ_MX_BS = 17, IQ_Q2_BS = 18, IQ_IQ3S_BS = 110;   // block_iq2_xs, block_iq2_s, block_mxfp4, block_q2_0, block_iq3_s
constexpr int IQ_NBLK_GU = N / 64, IQ_NBLK_DN = FF_C / 64;                    // 36 and 18 sixty-four-value blocks a row

// the sub-block scale of the iq formats: d * (0.5 + nibble) * 0.25, the way ggml-quants.c computes it
static __device__ __forceinline__ float iq_sc4(float d, unsigned nib) { return d * (0.5f + (float) nib) * 0.25f; }

// The gate_up kernels keep the shape of k_fp4_rows3: a warp owns a tile of R rows and IQ_NBLK_GU blocks a row (288 blocks),
// lane l takes blocks l, l + 32, ... of the tile. A block is a 64-value quarter of a superblock: 256 values in 74 (IQ2_XS)
// or 82 (IQ2_S) bytes. So the superblock of a block is (gb >> 2) and its quarter is (gb & 3), where gb numbers the tile's
// blocks row-major. A lane decodes 8 codes (2 per 16-value group) and multiplies one x tile read from shared memory.
// The experts come through the p30 base table ET (L.gu_t / L.dn_t): every expert's bytes live wherever the tier put them
// (VRAM, a cache slot, mapped page-locked RAM) and ET[jb.e] is where this forward pass reads them from. escale stays 1.0 a
// expert (the iq blocks carry their own scales); the argument mirrors k_fp4_rows3's launch.

template <int R>
__global__ void __launch_bounds__(128) k_iq2xs_rows3(const uint8_t* const* ET, int rows, const float* x, int ldx,
                                                     int xbyjob, const float* escale, const EJob* jobs, float* y, int ldy) {
    constexpr int NBLK = IQ_NBLK_GU, WPB = 4;
    static_assert(NBLK * R == 288, "a warp's tile is 9 blocks a lane");
    __shared__ float xs[NBLK * 65];
    __shared__ float part[WPB][288];
    const EJob jb = jobs[blockIdx.y];
    const float* xr = x + (size_t) (xbyjob ? blockIdx.y : jb.t) * ldx;
    for (int i = threadIdx.x; i < NBLK * 64; i += blockDim.x) xs[(i >> 6) * 65 + (i & 63)] = xr[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * WPB + warp) * R;
    if (row0 >= rows) return;
    const uint8_t* tile = ET[jb.e] + (size_t) row0 * (N / 256) * IQ_XS_BS;
#pragma unroll 3
    for (int k = 0; k < 9; ++k) {
        const int gb = k * 32 + lane, bl = gb % NBLK;
        const uint8_t* sb = tile + (size_t) (gb >> 2) * IQ_XS_BS;
        const int q = gb & 3;
        const uint16_t* codes = (const uint16_t*) (sb + 2 + 16 * q);           // 32 codes a superblock, 8 a quarter
        const unsigned sc = *(const uint16_t*) (sb + 66 + 2 * q);              // two scale bytes, 4-bit scales a 32-value sub-block
        const float d = __half2float(*(const __half*) sb);
        const float* xv = xs + bl * 65;
        float acc = 0;
#pragma unroll
        for (int g = 0; g < 4; ++g) {                                          // four 16-value groups, two codes each
            const float dd = iq_sc4(d, (sc >> (8 * (g >> 1) + 4 * (g & 1))) & 0xFu);
            float a = 0;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const unsigned code = codes[2 * g + c];
                const uint64_t gr = iqtd::iq2xs_grid[code & 511];              // 8 magnitudes, one byte each
                const unsigned sg = iqtd::ksigns_iq2xs[code >> 9];             // 8 sign bits, one per magnitude
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const unsigned m = (unsigned) ((gr >> (8 * j)) & 0xFFu);
                    const float v = (float) m * ((sg >> j) & 1u ? -1.f : 1.f);
                    a += v * xv[(2 * g + c) * 8 + j];
                }
            }
            acc += a * dd;
        }
        part[warp][gb] = acc;
    }
    __syncwarp();
    if (lane < R) {
        float v = 0;
#pragma unroll
        for (int b = 0; b < NBLK; ++b) v += part[warp][lane * NBLK + b];
        const int r = row0 + lane;
        if (r < rows) y[(size_t) blockIdx.y * ldy + r] = escale ? v * escale[jb.e] : v;
    }
}

// gate_up, block_iq2_s (82 bytes): half d, 64 bytes qs (the first 32 are grid-index low bytes, the last 32 are sign bytes),
// 8 bytes qh (the 2 high bits of a 32-value sub-block's 10-bit grid index), 8 scale bytes. The grid index of a code is
// its qs byte OR two qh bits, and qh is read two bytes a quarter at 66 + 2*q, the byte of sub-block 2q + (i2 >> 2).
template <int R>
__global__ void __launch_bounds__(128) k_iq2s_rows3(const uint8_t* const* ET, int rows, const float* x, int ldx,
                                                    int xbyjob, const float* escale, const EJob* jobs, float* y, int ldy) {
    constexpr int NBLK = IQ_NBLK_GU, WPB = 4;
    static_assert(NBLK * R == 288, "a warp's tile is 9 blocks a lane");
    __shared__ float xs[NBLK * 65];
    __shared__ float part[WPB][288];
    const EJob jb = jobs[blockIdx.y];
    const float* xr = x + (size_t) (xbyjob ? blockIdx.y : jb.t) * ldx;
    for (int i = threadIdx.x; i < NBLK * 64; i += blockDim.x) xs[(i >> 6) * 65 + (i & 63)] = xr[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * WPB + warp) * R;
    if (row0 >= rows) return;
    const uint8_t* tile = ET[jb.e] + (size_t) row0 * (N / 256) * IQ_IQ2S_BS;
#pragma unroll 3
    for (int k = 0; k < 9; ++k) {
        const int gb = k * 32 + lane, bl = gb % NBLK;
        const uint8_t* sb = tile + (size_t) (gb >> 2) * IQ_IQ2S_BS;
        const int q = gb & 3;
        const uint8_t* gi = sb + 2 + 8 * q;                                    // grid-index low bytes
        const uint8_t* sg = sb + 2 + 32 + 8 * q;                               // sign bytes
        const uint16_t qh = *(const uint16_t*) (sb + 66 + 2 * q);
        const unsigned sc = *(const uint16_t*) (sb + 74 + 2 * q);
        const float d = __half2float(*(const __half*) sb);
        const float* xv = xs + bl * 65;
        float acc = 0;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float dd = iq_sc4(d, (sc >> (8 * (g >> 1) + 4 * (g & 1))) & 0xFu);
            float a = 0;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int i2 = 2 * g + c;                                      // code index in the quarter: sub-block = 2q + i2/4, l = i2 % 4
                const unsigned qhb = (i2 >> 2) ? (qh >> 8) : (qh & 0xFFu);
                const unsigned idx = gi[i2] | ((qhb << (8 - 2 * (i2 & 3))) & 0x300u);
                const uint64_t gr = iqtd::iq2s_grid[idx];
                const unsigned sgn = sg[i2];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const unsigned m = (unsigned) ((gr >> (8 * j)) & 0xFFu);
                    const float v = (float) m * ((sgn >> j) & 1u ? -1.f : 1.f);
                    a += v * xv[(2 * g + c) * 8 + j];
                }
            }
            acc += a * dd;
        }
        part[warp][gb] = acc;
    }
    __syncwarp();
    if (lane < R) {
        float v = 0;
#pragma unroll
        for (int b = 0; b < NBLK; ++b) v += part[warp][lane * NBLK + b];
        const int r = row0 + lane;
        if (r < rows) y[(size_t) blockIdx.y * ldy + r] = escale ? v * escale[jb.e] : v;
    }
}

// gate_up, block_iq3_s (110 bytes a 256-value superblock): half d, 64 bytes qs (grid-index low bytes, 8 a sub-superblock),
// 8 bytes qh (the ninth bit of each sub-superblock's codes), 32 bytes signs (4 a sub-superblock), 4 scale bytes (two
// nibbles, a nibble per sub-superblock). db = d * (1 + 2*nibble); the 512-entry iq3s_grid gives four 8-bit magnitudes a
// nine-bit index. Structurally like k_iq2s_rows3: a warp owns R rows and IQ_NBLK_GU 64-value blocks, lane takes blocks
// l, l + 32, ...; the lane's block is quarter q = sub-superblocks 2q and 2q+1, decoded in the value order of the reference.
template <int R>
__global__ void __launch_bounds__(128) k_iq3s_rows3(const uint8_t* const* ET, int rows, const float* x, int ldx,
                                                    int xbyjob, const float* escale, const EJob* jobs, float* y, int ldy) {
    constexpr int NBLK = IQ_NBLK_GU, WPB = 4;
    static_assert(NBLK * R == 288, "a warp's tile is 9 blocks a lane");
    __shared__ float xs[NBLK * 65];
    __shared__ float part[WPB][288];
    const EJob jb = jobs[blockIdx.y];
    const float* xr = x + (size_t) (xbyjob ? blockIdx.y : jb.t) * ldx;
    for (int i = threadIdx.x; i < NBLK * 64; i += blockDim.x) xs[(i >> 6) * 65 + (i & 63)] = xr[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * WPB + warp) * R;
    if (row0 >= rows) return;
    const uint8_t* tile = ET[jb.e] + (size_t) row0 * (N / 256) * IQ_IQ3S_BS;
#pragma unroll 3
    for (int k = 0; k < 9; ++k) {
        const int gb = k * 32 + lane, bl = gb % NBLK;
        const uint8_t* sb = tile + (size_t) (gb >> 2) * IQ_IQ3S_BS;
        const int q = gb & 3;
        const float d = __half2float(*(const __half*) sb);
        const float* xv = xs + bl * 65;
        float acc = 0;
#pragma unroll
        for (int s = 0; s < 2; ++s) {                                   // the lane's 64 values = sub-superblocks 2q and 2q+1
            const int ib = 2 * q + s;
            const uint8_t* qb = sb + 2 + 8 * ib;                         // grid low bytes qs[2l], qs[2l+1] of this sub-superblock
            const unsigned qhb = (unsigned) sb[66 + ib];                 // the ninth bit of this sub-superblock's codes
            const uint8_t* sgb = sb + 74 + 4 * ib;                       // signs[l] of this sub-superblock
            const unsigned scb = (unsigned) sb[106 + (ib >> 1)];         // one scale byte covers two sub-superblocks
            const unsigned nib = (ib & 1) ? (scb >> 4) : (scb & 0xFu);
            const float db = d * (float) (1 + 2 * nib);
            const int t0 = s * 32;                                       // local value offset of this sub-superblock in the quarter
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const unsigned i1 = qb[2 * l] | ((qhb << (8 - 2 * (l & 3))) & 256u);
                const unsigned i2 = qb[2 * l + 1] | ((qhb << (7 - 2 * (l & 3))) & 256u);
                const uint32_t g1 = iqtd::iq3s_grid[i1], g2 = iqtd::iq3s_grid[i2];
                const unsigned sg = sgb[l];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned m1 = (unsigned) ((g1 >> (8 * j)) & 0xFFu);
                    const unsigned m2 = (unsigned) ((g2 >> (8 * j)) & 0xFFu);
                    acc += (float) m1 * ((sg >> j) & 1u ? -1.f : 1.f) * db * xv[t0 + 8 * l + j];
                    acc += (float) m2 * ((sg >> (j + 4)) & 1u ? -1.f : 1.f) * db * xv[t0 + 8 * l + j + 4];
                }
            }
        }
        part[warp][gb] = acc;
    }
    __syncwarp();
    if (lane < R) {
        float v = 0;
#pragma unroll
        for (int b = 0; b < NBLK; ++b) v += part[warp][lane * NBLK + b];
        const int r = row0 + lane;
        if (r < rows) y[(size_t) blockIdx.y * ldy + r] = escale ? v * escale[jb.e] : v;
    }
}

// down, block_mxfp4 (17 bytes a 32-value block): an E8M0 exponent byte, then 16 code bytes. A lane's 64-value position is
// two whole blocks (34 bytes), so the tile is IQ_NBLK_DN positions a row. The value of a nibble is kvalues_mxfp4 times
// 2^(exp - 127) / 2, the way ggml computes it.
template <int R>
__global__ void __launch_bounds__(128) k_mxfp4_rows3(const uint8_t* const* ET, int rows, const float* x, int ldx,
                                                     int xbyjob, const float* escale, const EJob* jobs, float* y, int ldy) {
    constexpr int NBLK = IQ_NBLK_DN, WPB = 4;
    static_assert(NBLK * R == 288, "a warp's tile is 9 blocks a lane");
    __shared__ float xs[NBLK * 65];
    __shared__ float part[WPB][288];
    __shared__ float tab[16], sct[256];
    const EJob jb = jobs[blockIdx.y];
    const float* xr = x + (size_t) (xbyjob ? blockIdx.y : jb.t) * ldx;
    for (int i = threadIdx.x; i < NBLK * 64; i += blockDim.x) xs[(i >> 6) * 65 + (i & 63)] = xr[i];
    if (threadIdx.x < 16) tab[threadIdx.x] = (float) iqtd::kvalues_mxfp4[threadIdx.x];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sct[i] = ldexpf(0.5f, i - 127);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * WPB + warp) * R;
    if (row0 >= rows) return;
    const uint8_t* tile = ET[jb.e] + (size_t) row0 * (size_t) NBLK * (2 * IQ_MX_BS);
#pragma unroll 3
    for (int k = 0; k < 9; ++k) {
        const int gb = k * 32 + lane, bl = gb % NBLK;
        const uint8_t* b0 = tile + (size_t) gb * (2 * IQ_MX_BS);
        const float* xv = xs + bl * 65;
        float acc = 0;
#pragma unroll
        for (int hw = 0; hw < 2; ++hw) {                                       // the two 32-value blocks of the lane's 64 values
            const uint8_t* bp = b0 + hw * IQ_MX_BS;
            const float d = sct[__ldg(bp)];
            float a = 0;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const unsigned c = __ldg(bp + 1 + j);
                a += tab[c & 15] * xv[hw * 32 + j] + tab[c >> 4] * xv[hw * 32 + 16 + j];
            }
            acc += a * d;
        }
        part[warp][gb] = acc;
    }
    __syncwarp();
    if (lane < R) {
        float v = 0;
#pragma unroll
        for (int b = 0; b < NBLK; ++b) v += part[warp][lane * NBLK + b];
        const int r = row0 + lane;
        if (r < rows) y[(size_t) blockIdx.y * ldy + r] = escale ? v * escale[jb.e] : v;
    }
}

// down, block_q2_0 (18 bytes a 64-value block): half d, 16 bytes of 2-bit codes, value = (code - 1) * d. No table at all.
template <int R>
__global__ void __launch_bounds__(128) k_q2_0_rows3(const uint8_t* const* ET, int rows, const float* x, int ldx,
                                                    int xbyjob, const float* escale, const EJob* jobs, float* y, int ldy) {
    constexpr int NBLK = IQ_NBLK_DN, WPB = 4;
    static_assert(NBLK * R == 288, "a warp's tile is 9 blocks a lane");
    __shared__ float xs[NBLK * 65];
    __shared__ float part[WPB][288];
    const EJob jb = jobs[blockIdx.y];
    const float* xr = x + (size_t) (xbyjob ? blockIdx.y : jb.t) * ldx;
    for (int i = threadIdx.x; i < NBLK * 64; i += blockDim.x) xs[(i >> 6) * 65 + (i & 63)] = xr[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * WPB + warp) * R;
    if (row0 >= rows) return;
    const uint8_t* tile = ET[jb.e] + (size_t) row0 * (size_t) NBLK * IQ_Q2_BS;
#pragma unroll 3
    for (int k = 0; k < 9; ++k) {
        const int gb = k * 32 + lane, bl = gb % NBLK;
        const uint8_t* b = tile + (size_t) gb * IQ_Q2_BS;
        const float d = __half2float(*(const __half*) b);
        const float* xv = xs + bl * 65;
        float acc = 0;
#pragma unroll
        for (int by = 0; by < 16; ++by) {
            const unsigned c = __ldg(b + 2 + by);
#pragma unroll
            for (int j = 0; j < 4; ++j) acc += ((float) ((int) ((c >> (2 * j)) & 3u) - 1)) * xv[by * 4 + j];
        }
        part[warp][gb] = acc * d;
    }
    __syncwarp();
    if (lane < R) {
        float v = 0;
#pragma unroll
        for (int b = 0; b < NBLK; ++b) v += part[warp][lane * NBLK + b];
        const int r = row0 + lane;
        if (r < rows) y[(size_t) blockIdx.y * ldy + r] = escale ? v * escale[jb.e] : v;
    }
}

// p41 B1: multi-token jobs for the native iq formats. k_mt_jobs (ink2_kern.cuh) groups a T>1 window's T * TOPK picks by
// expert, so a job streams one expert's tile once for up to MT=4 picks; MTP verify rows are consecutive positions and
// consecutive tokens share experts heavily (the pf tiles' whole premise). Each pick's sums stay in k_*_rows3's exact
// order (same decode, same accumulation, same part[] reduction), only the weight bytes and the dequant pass are shared.
// gate_up takes its input rows by token (pair / TOPK), down by pair (the HH rows are pair-major), like the rows3 twins.

template <int R>
__global__ void __launch_bounds__(128) k_iq2xs_mt(const uint8_t* const* ET, int rows, const float* x, int ldx,
                                                  int xbypair, const float* escale, const MJob* jobs, const int* njobs, float* y, int ldy) {
    constexpr int NBLK = IQ_NBLK_GU, WPB = 4;
    static_assert(NBLK * R == 288, "a warp's tile is 9 blocks a lane");
    __shared__ float part[WPB][MT][288];   // no xs staging here: 4 input rows would not fit beside four parts, x comes from L1
    if (blockIdx.y >= *njobs) return;
    const MJob jb = jobs[blockIdx.y];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * WPB + warp) * R;
    if (row0 >= rows) return;
    const uint8_t* tile = ET[jb.e] + (size_t) row0 * (N / 256) * IQ_XS_BS;
#pragma unroll 3
    for (int k = 0; k < 9; ++k) {
        const int gb = k * 32 + lane, bl = gb % NBLK;
        const uint8_t* sb = tile + (size_t) (gb >> 2) * IQ_XS_BS;
        const int q = gb & 3;
        const uint16_t* codes = (const uint16_t*) (sb + 2 + 16 * q);
        const unsigned sc = *(const uint16_t*) (sb + 66 + 2 * q);
        const float d = __half2float(*(const __half*) sb);
        const float* xb[MT];
#pragma unroll
        for (int jj = 0; jj < MT; ++jj) xb[jj] = x + (size_t) (xbypair ? jb.pair[jj] : jb.pair[jj] / TOPK) * ldx + bl * 64;
        float acc[MT];
#pragma unroll
        for (int jj = 0; jj < MT; ++jj) acc[jj] = 0;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float dd = iq_sc4(d, (sc >> (8 * (g >> 1) + 4 * (g & 1))) & 0xFu);
            float a[MT];
#pragma unroll
            for (int jj = 0; jj < MT; ++jj) a[jj] = 0;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const unsigned code = codes[2 * g + c];
                const uint64_t gr = iqtd::iq2xs_grid[code & 511];
                const unsigned sg = iqtd::ksigns_iq2xs[code >> 9];
#pragma unroll
                for (int jj = 0; jj < MT; ++jj) {
                    if (jj >= jb.n) break;
                    const float4 x0 = __ldg((const float4*) (xb[jj] + (2 * g + c) * 8)), x1 = __ldg((const float4*) (xb[jj] + (2 * g + c) * 8 + 4));
                    const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const unsigned m = (unsigned) ((gr >> (8 * j)) & 0xFFu);
                        const float v = (float) m * ((sg >> j) & 1u ? -1.f : 1.f);
                        a[jj] += v * xv[j];
                    }
                }
            }
#pragma unroll
            for (int jj = 0; jj < MT; ++jj) acc[jj] += a[jj] * dd;
        }
#pragma unroll
        for (int jj = 0; jj < MT; ++jj) if (jj < jb.n) part[warp][jj][gb] = acc[jj];
    }
    __syncwarp();
#pragma unroll
    for (int jj = 0; jj < MT; ++jj) {
        if (jj >= jb.n) break;
        if (lane < R) {
            float v = 0;
#pragma unroll
            for (int b = 0; b < NBLK; ++b) v += part[warp][jj][lane * NBLK + b];
            const int r = row0 + lane;
            if (r < rows) y[(size_t) jb.pair[jj] * ldy + r] = escale ? v * escale[jb.e] : v;
        }
    }
}

template <int R>
__global__ void __launch_bounds__(128) k_iq2s_mt(const uint8_t* const* ET, int rows, const float* x, int ldx,
                                                 int xbypair, const float* escale, const MJob* jobs, const int* njobs, float* y, int ldy) {
    constexpr int NBLK = IQ_NBLK_GU, WPB = 4;
    static_assert(NBLK * R == 288, "a warp's tile is 9 blocks a lane");
    __shared__ float part[WPB][MT][288];
    if (blockIdx.y >= *njobs) return;
    const MJob jb = jobs[blockIdx.y];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * WPB + warp) * R;
    if (row0 >= rows) return;
    const uint8_t* tile = ET[jb.e] + (size_t) row0 * (N / 256) * IQ_IQ2S_BS;
#pragma unroll 3
    for (int k = 0; k < 9; ++k) {
        const int gb = k * 32 + lane, bl = gb % NBLK;
        const uint8_t* sb = tile + (size_t) (gb >> 2) * IQ_IQ2S_BS;
        const int q = gb & 3;
        const uint8_t* gi = sb + 2 + 8 * q;
        const uint8_t* sg = sb + 2 + 32 + 8 * q;
        const uint16_t qh = *(const uint16_t*) (sb + 66 + 2 * q);
        const unsigned sc = *(const uint16_t*) (sb + 74 + 2 * q);
        const float d = __half2float(*(const __half*) sb);
        const float* xb[MT];
#pragma unroll
        for (int jj = 0; jj < MT; ++jj) xb[jj] = x + (size_t) (xbypair ? jb.pair[jj] : jb.pair[jj] / TOPK) * ldx + bl * 64;
        float acc[MT];
#pragma unroll
        for (int jj = 0; jj < MT; ++jj) acc[jj] = 0;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float dd = iq_sc4(d, (sc >> (8 * (g >> 1) + 4 * (g & 1))) & 0xFu);
            float a[MT];
#pragma unroll
            for (int jj = 0; jj < MT; ++jj) a[jj] = 0;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int i2 = 2 * g + c;
                const unsigned qhb = (i2 >> 2) ? (qh >> 8) : (qh & 0xFFu);
                const unsigned idx = gi[i2] | ((qhb << (8 - 2 * (i2 & 3))) & 0x300u);
                const uint64_t gr = iqtd::iq2s_grid[idx];
                const unsigned sgn = sg[i2];
#pragma unroll
                for (int jj = 0; jj < MT; ++jj) {
                    if (jj >= jb.n) break;
                    const float4 x0 = __ldg((const float4*) (xb[jj] + (2 * g + c) * 8)), x1 = __ldg((const float4*) (xb[jj] + (2 * g + c) * 8 + 4));
                    const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const unsigned m = (unsigned) ((gr >> (8 * j)) & 0xFFu);
                        const float v = (float) m * ((sgn >> j) & 1u ? -1.f : 1.f);
                        a[jj] += v * xv[j];
                    }
                }
            }
#pragma unroll
            for (int jj = 0; jj < MT; ++jj) acc[jj] += a[jj] * dd;
        }
#pragma unroll
        for (int jj = 0; jj < MT; ++jj) if (jj < jb.n) part[warp][jj][gb] = acc[jj];
    }
    __syncwarp();
#pragma unroll
    for (int jj = 0; jj < MT; ++jj) {
        if (jj >= jb.n) break;
        if (lane < R) {
            float v = 0;
#pragma unroll
            for (int b = 0; b < NBLK; ++b) v += part[warp][jj][lane * NBLK + b];
            const int r = row0 + lane;
            if (r < rows) y[(size_t) jb.pair[jj] * ldy + r] = escale ? v * escale[jb.e] : v;
        }
    }
}

template <int R>
__global__ void __launch_bounds__(128) k_mxfp4_mt(const uint8_t* const* ET, int rows, const float* x, int ldx,
                                                  int xbypair, const float* escale, const MJob* jobs, const int* njobs, float* y, int ldy) {
    constexpr int NBLK = IQ_NBLK_DN, WPB = 4;
    static_assert(NBLK * R == 288, "a warp's tile is 9 blocks a lane");
    __shared__ float xs[MT * NBLK * 65];
    __shared__ float part[WPB][MT][288];
    __shared__ float tab[16], sct[256];
    if (blockIdx.y >= *njobs) return;
    const MJob jb = jobs[blockIdx.y];
    for (int jj = 0; jj < jb.n; ++jj) {
        const float* xr = x + (size_t) (xbypair ? jb.pair[jj] : jb.pair[jj] / TOPK) * ldx;
        for (int i = threadIdx.x; i < NBLK * 64; i += blockDim.x) xs[jj * NBLK * 65 + (i >> 6) * 65 + (i & 63)] = xr[i];
    }
    if (threadIdx.x < 16) tab[threadIdx.x] = (float) iqtd::kvalues_mxfp4[threadIdx.x];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sct[i] = ldexpf(0.5f, i - 127);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * WPB + warp) * R;
    if (row0 >= rows) return;
    const uint8_t* tile = ET[jb.e] + (size_t) row0 * (size_t) NBLK * (2 * IQ_MX_BS);
#pragma unroll 3
    for (int k = 0; k < 9; ++k) {
        const int gb = k * 32 + lane, bl = gb % NBLK;
        const uint8_t* b0 = tile + (size_t) gb * (2 * IQ_MX_BS);
        float acc[MT];
#pragma unroll
        for (int jj = 0; jj < MT; ++jj) acc[jj] = 0;
#pragma unroll
        for (int hw = 0; hw < 2; ++hw) {
            const uint8_t* bp = b0 + hw * IQ_MX_BS;
            const float d = sct[__ldg(bp)];
            float a[MT];
#pragma unroll
            for (int jj = 0; jj < MT; ++jj) a[jj] = 0;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const unsigned c = __ldg(bp + 1 + j);
                const float lo = tab[c & 15], hi = tab[c >> 4];
#pragma unroll
                for (int jj = 0; jj < MT; ++jj) {
                    if (jj >= jb.n) break;
                    const float* xv = xs + jj * NBLK * 65 + bl * 65;
                    a[jj] += lo * xv[hw * 32 + j] + hi * xv[hw * 32 + 16 + j];
                }
            }
#pragma unroll
            for (int jj = 0; jj < MT; ++jj) acc[jj] += a[jj] * d;
        }
#pragma unroll
        for (int jj = 0; jj < MT; ++jj) if (jj < jb.n) part[warp][jj][gb] = acc[jj];
    }
    __syncwarp();
#pragma unroll
    for (int jj = 0; jj < MT; ++jj) {
        if (jj >= jb.n) break;
        if (lane < R) {
            float v = 0;
#pragma unroll
            for (int b = 0; b < NBLK; ++b) v += part[warp][jj][lane * NBLK + b];
            const int r = row0 + lane;
            if (r < rows) y[(size_t) jb.pair[jj] * ldy + r] = escale ? v * escale[jb.e] : v;
        }
    }
}

template <int R>
__global__ void __launch_bounds__(128) k_q2_0_mt(const uint8_t* const* ET, int rows, const float* x, int ldx,
                                                 int xbypair, const float* escale, const MJob* jobs, const int* njobs, float* y, int ldy) {
    constexpr int NBLK = IQ_NBLK_DN, WPB = 4;
    static_assert(NBLK * R == 288, "a warp's tile is 9 blocks a lane");
    __shared__ float xs[MT * NBLK * 65];
    __shared__ float part[WPB][MT][288];
    if (blockIdx.y >= *njobs) return;
    const MJob jb = jobs[blockIdx.y];
    for (int jj = 0; jj < jb.n; ++jj) {
        const float* xr = x + (size_t) (xbypair ? jb.pair[jj] : jb.pair[jj] / TOPK) * ldx;
        for (int i = threadIdx.x; i < NBLK * 64; i += blockDim.x) xs[jj * NBLK * 65 + (i >> 6) * 65 + (i & 63)] = xr[i];
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * WPB + warp) * R;
    if (row0 >= rows) return;
    const uint8_t* tile = ET[jb.e] + (size_t) row0 * (size_t) NBLK * IQ_Q2_BS;
#pragma unroll 3
    for (int k = 0; k < 9; ++k) {
        const int gb = k * 32 + lane, bl = gb % NBLK;
        const uint8_t* b = tile + (size_t) gb * IQ_Q2_BS;
        const float d = __half2float(*(const __half*) b);
        float acc[MT];
#pragma unroll
        for (int jj = 0; jj < MT; ++jj) acc[jj] = 0;
#pragma unroll
        for (int by = 0; by < 16; ++by) {
            const unsigned c = __ldg(b + 2 + by);
#pragma unroll
            for (int jj = 0; jj < MT; ++jj) {
                if (jj >= jb.n) break;
                const float* xv = xs + jj * NBLK * 65 + bl * 65;
                float a = acc[jj];
#pragma unroll
                for (int j = 0; j < 4; ++j) a += ((float) ((int) ((c >> (2 * j)) & 3u) - 1)) * xv[by * 4 + j];
                acc[jj] = a;
            }
        }
#pragma unroll
        for (int jj = 0; jj < MT; ++jj) if (jj < jb.n) part[warp][jj][gb] = acc[jj] * d;
    }
    __syncwarp();
#pragma unroll
    for (int jj = 0; jj < MT; ++jj) {
        if (jj >= jb.n) break;
        if (lane < R) {
            float v = 0;
#pragma unroll
            for (int b = 0; b < NBLK; ++b) v += part[warp][jj][lane * NBLK + b];
            const int r = row0 + lane;
            if (r < rows) y[(size_t) jb.pair[jj] * ldy + r] = escale ? v * escale[jb.e] : v;
        }
    }
}

// The reading path dequantizes a pool of expert slots to f32 and lets cuBLAS do the math (INK2_PF_DEQ). k_fp4_f32b does
// that for NVFP4; k_iq_f32b does it for the pack's own formats. One value a thread: the reads stay in one block per warp
// and the f32 writes coalesce, which is what this path is bound by. KIND: 0 = iq2_xs, 1 = iq2_s, 2 = mxfp4, 3 = q2_0.
template <int KIND>
__global__ void k_iq_f32b(const uint8_t* __restrict__ W, size_t rows, int cols, float* __restrict__ out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x, n = rows * (size_t) cols;
    if (i >= n) return;
    const size_t r = i / (size_t) cols;
    const int c = (int) (i % (size_t) cols);
    float v = 0;
    if (KIND == 0 || KIND == 1) {                                    // a row is cols/256 superblocks of 256 values
        const int BS = KIND ? IQ_IQ2S_BS : IQ_XS_BS;
        const uint8_t* b = W + r * (size_t) (cols / 256) * BS + (size_t) (c >> 8) * BS;
        const int w = c & 255, ip = w >> 3, j = w & 7;                // ip = the code index in the superblock, j = the value in it
        const int q = (w >> 6) & 3, i2 = ip & 7, g = (w >> 4) & 3;    // q = the 64-value quarter, i2 = the code in it, g = its 16-value group
        const float d = __half2float(*(const __half*) b);
        // the same scale words the row kernels read: 16 bits at 66 + 2q (IQ2_XS) or 74 + 2q (IQ2_S), the nibble of group g
        // at bits 8*(g/2) + 4*(g%2). Measured: the naive 32-value-half rule got every other value's scale wrong.
        const unsigned sc = *(const uint16_t*) (b + (KIND ? 74 : 66) + 2 * q);
        const float dd = iq_sc4(d, (sc >> (8 * (g >> 1) + 4 * (g & 1))) & 0xFu);
        uint64_t gr;
        int sgn;
        if (KIND == 0) {
            const unsigned code = (unsigned) b[2 + 2 * ip] | ((unsigned) b[3 + 2 * ip] << 8);
            gr = iqtd::iq2xs_grid[code & 511];
            sgn = iqtd::ksigns_iq2xs[code >> 9];
        } else {
            const unsigned qh = *(const uint16_t*) (b + 66 + 2 * q);
            const unsigned byte = (i2 >> 2) ? (qh >> 8) : (qh & 0xFFu);   // the two high bits of the 10-bit grid index
            const unsigned idx = (unsigned) b[2 + ip] | ((byte << (8 - 2 * (i2 & 3))) & 0x300u);
            gr = iqtd::iq2s_grid[idx];
            sgn = b[2 + 32 + ip];
        }
        const unsigned mag = (unsigned) ((gr >> (8 * j)) & 0xFFu);
        v = (float) mag * dd * ((sgn >> j) & 1 ? -1.f : 1.f);
    } else if (KIND == 2) {                                           // a row is cols/32 blocks of 32 values
        const uint8_t* b = W + r * (size_t) (cols / 32) * IQ_MX_BS + (size_t) (c >> 5) * IQ_MX_BS;
        const int w = c & 31;
        const float d = ldexpf(0.5f, (int) b[0] - 127);
        const unsigned nib = w < 16 ? (unsigned) b[1 + w] & 15u : (unsigned) b[1 + w - 16] >> 4;
        v = (float) iqtd::kvalues_mxfp4[nib] * d;
    } else {                                                          // a row is cols/64 blocks of 64 values
        const uint8_t* b = W + r * (size_t) (cols / 64) * IQ_Q2_BS + (size_t) (c >> 6) * IQ_Q2_BS;
        const int w = c & 63;
        const float d = __half2float(*(const __half*) b);
        v = ((float) ((int) ((b[2 + (w >> 2)] >> (2 * (w & 3))) & 3u) - 1)) * d;
    }
    out[i] = v;
}

}  // namespace ink2
