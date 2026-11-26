#pragma once
// ink2_tp.cuh - p37: INK2_TPROF. Where a request's GPU milliseconds go: prefill's projections, attention, o, MoE,
// head against the writing path's head, projections, post, attention, o, MoE, and the drafter. One event pair per
// section, a ring of pairs per card, pairs summed as they retire (no waits in the hot paths). Without the variable
// the whole thing is one bool test per section.
#include <cuda_runtime.h>
#include <cstdio>

namespace tp {

constexpr int NSECT = 16, NCARD = 2, RINGM = 2048;   // a ring of 2048 pairs a card, about 4096 events = 18 MiB
enum {
    T_PF_EMB = 0, T_PF_PROJ, T_PF_ATTN, T_PF_O, T_PF_MOE, T_PF_HEAD, T_PF_HOT,
    T_DE_EMB, T_DE_HEAD, T_DE_PROJ, T_DE_POST, T_DE_ATTN, T_DE_O, T_DE_MOE,
    T_DRAFT, T_NONE
};
static const char* names[NSECT] = {
    "pf.emb", "pf.proj", "pf.attn", "pf.o", "pf.moe", "pf.head", "pf.hot",
    "de.emb", "de.head", "de.proj", "de.post", "de.attn", "de.o", "de.moe", "draft", "-"
};

static bool on = false, ready = false;
static int card = 0;
static cudaEvent_t evA[NCARD][RINGM], evB[NCARD][RINGM];
static int ringc[NCARD], head[NCARD], tail[NCARD];
static signed char sect[NCARD][RINGM];
static bool open_[NCARD][NSECT];
static int openi[NCARD][NSECT];
static double acc[NSECT];
static long cnt[NSECT], lost;

static void setup(void) {
    for (int c = 0; c < NCARD; ++c) {
        ringc[c] = RINGM;
        for (int i = 0; i < RINGM; ++i) {
            evA[c][i] = evB[c][i] = nullptr;
            if (cudaEventCreate(&evA[c][i]) != cudaSuccess || cudaEventCreate(&evB[c][i]) != cudaSuccess) {
                if (evA[c][i]) { cudaEventDestroy(evA[c][i]); evA[c][i] = nullptr; }
                ringc[c] = i;
                break;
            }
        }
    }
    ready = true;
}

static inline void set_card(int c) { card = c; }

// sum the pairs the GPU has already passed
static void drain(int c) {
    while (tail[c] != head[c]) {
        const int j = tail[c] % ringc[c];
        if (cudaEventQuery(evB[c][j]) != cudaSuccess) break;
        const int s = sect[c][j];
        float ms = 0.0f;
        if (s >= 0 && cudaEventElapsedTime(&ms, evA[c][j], evB[c][j]) == cudaSuccess) { acc[s] += ms; ++cnt[s]; }
        sect[c][j] = -1;
        ++tail[c];
    }
}

static inline void beg(cudaStream_t st, int s) {
    if (!on || !ready) return;
    const int c = card;
    drain(c);
    if (open_[c][s] || head[c] - tail[c] >= ringc[c]) { ++lost; return; }
    const int i = head[c]++ % ringc[c];
    sect[c][i] = (signed char) s;
    open_[c][s] = true;
    openi[c][s] = i;
    cudaEventRecord(evA[c][i], st);
}

static inline void end(cudaStream_t st) {
    if (!on || !ready) return;
    const int c = card;
    for (int s = 0; s < NSECT; ++s)
        if (open_[c][s]) {
            open_[c][s] = false;
            cudaEventRecord(evB[c][openi[c][s]], st);
            return;
        }
}

static void report(const char* tag) {
    if (!on || !ready) return;
    for (int c = 0; c < NCARD; ++c) drain(c);
    double tot = 0.0;
    for (int s = 0; s < NSECT; ++s) tot += acc[s];
    std::printf("tprof %s total %.0f ms", tag, tot);
    for (int s = 0; s < NSECT; ++s)
        if (cnt[s]) std::printf(" | %s %.0f ms/%ld", names[s], acc[s], cnt[s]);
    if (lost) std::printf(" | lost %ld", lost);
    std::printf("\n");
    std::fflush(stdout);
    for (int s = 0; s < NSECT; ++s) { acc[s] = 0.0; cnt[s] = 0; }
    lost = 0;
}

static void start_request(void) {
    if (!on) return;
    if (!ready) setup();
    for (int c = 0; c < NCARD; ++c) {
        head[c] = tail[c] = 0;
        for (int s = 0; s < NSECT; ++s) open_[c][s] = false;
        for (int i = 0; i < RINGM; ++i) sect[c][i] = -1;
    }
}

}  // namespace tp
