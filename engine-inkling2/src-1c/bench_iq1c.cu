// bench_iq1c.cu — does src-1c's k_iq2xs_rows3 / k_q2_0_rows3 decode the pack's own blocks right?
// One expert (e=0), one token (t=0), the file's real bytes, a fixed x. Reference = ggml's CPU dequantizers.
//   nvcc -O2 -std=c++17 -arch=sm_60 -ccbin g++-13 -o /tmp/bench_iq1c bench_iq1c.cu \
//     src/gguf_min.cpp -L/data/llama.cpp-master/build-cpu/bin -Xlinker -rpath -Xlinker /data/llama.cpp-master/build-cpu/bin -lggml-base
// Run: /tmp/bench_iq1c /data/inkling2/Inkling-2-Mini-GSQ-RCO-IQ3_XS.gguf
#include "ink2_kern.cuh"
#include "iq_tables.cuh"
#include "ink2_iq.cuh"
#include "gguf_min.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

extern "C" void dequantize_row_iq2_xs(const void* x, float* y, int64_t k);
extern "C" void dequantize_row_iq2_s(const void* x, float* y, int64_t k);
extern "C" void dequantize_row_q2_0(const void* x, float* y, int64_t k);
extern "C" void dequantize_row_mxfp4(const void* x, float* y, int64_t k);

using namespace ink2;

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "/data/inkling2/Inkling-2-Mini-GSQ-RCO-IQ3_XS.gguf";
    const int L = argc > 2 ? atoi(argv[2]) : 0;
    char bn[64]; std::snprintf(bn, sizeof bn, "blk.%d.", L);
    std::string b = bn;
    GgufMin* gp = nullptr;
    try { gp = new GgufMin(path); } catch (const std::exception& e) { std::printf("open failed: %s\n", e.what()); return 1; }
    GgufMin& g = *gp;
    const GTensor& gu = g.t(b + "ffn_gate_up_exps.weight");
    const GTensor& dn = g.t(b + "ffn_down_exps.weight");
    std::printf("layer %d: gu type %d rbg %zu | dn type %d rbd %zu\n", L, (int) gu.type, gu.row_bytes(), (int) dn.type, dn.row_bytes());
    const bool gxs = gu.type == G_IQ2_XS, g2s = gu.type == G_IQ2_S;
    const bool dq2 = dn.type == G_Q2_0, dmx = dn.type == G_MXFP4;
    if (!gxs && !g2s) { std::printf("gu type not native-testable (%d)\n", (int) gu.type); return 3; }
    if (!dq2 && !dmx) { std::printf("dn type not native-testable (%d)\n", (int) dn.type); return 3; }

    // expert 0: gate_up = 2*FF_C rows; down = N rows (a row's bytes come from the tensor)
    const size_t rbg = gu.row_bytes();
    const size_t rbd = dn.row_bytes();
    std::vector<uint8_t> wgu((size_t) 2 * FF_C * rbg), wdn((size_t) N * rbd);
    std::memcpy(wgu.data(), gu.data, wgu.size());
    std::memcpy(wdn.data(), dn.data, wdn.size());

    std::vector<float> x(N);
    for (int i = 0; i < N; ++i) x[i] = std::sin(0.001f * i + 1.0f) * 0.37f;

    uint8_t *dgu, *ddn; float* dx; void* dt1; void* dt2;
    cudaMalloc(&dgu, wgu.size()); cudaMemcpy(dgu, wgu.data(), wgu.size(), cudaMemcpyHostToDevice);
    cudaMalloc(&ddn, wdn.size()); cudaMemcpy(ddn, wdn.data(), wdn.size(), cudaMemcpyHostToDevice);
    cudaMalloc(&dx, sizeof(float) * N); cudaMemcpy(dx, x.data(), sizeof(float) * N, cudaMemcpyHostToDevice);
    const uint8_t* host_t[1] = { dgu };
    cudaMalloc(&dt1, 8); cudaMemcpy(dt1, host_t, 8, cudaMemcpyHostToDevice);
    const uint8_t* host_t2[1] = { ddn };
    cudaMalloc(&dt2, 8); cudaMemcpy(dt2, host_t2, 8, cudaMemcpyHostToDevice);

    EJob job; job.t = 0; job.k = 0; job.e = 0;
    EJob* dj; cudaMalloc(&dj, sizeof(EJob)); cudaMemcpy(dj, &job, sizeof(EJob), cudaMemcpyHostToDevice);
    float* dgu_s; cudaMalloc(&dgu_s, 4); float one = 1.0f; cudaMemcpy(dgu_s, &one, 4, cudaMemcpyHostToDevice);

    const int nj = 1;
    float *dyg, *dyd;
    cudaMalloc(&dyg, sizeof(float) * 2 * FF_C); cudaMemset(dyg, 0, sizeof(float) * 2 * FF_C);
    cudaMalloc(&dyd, sizeof(float) * N); cudaMemset(dyd, 0, sizeof(float) * N);
    if (gxs) k_iq2xs_rows3<8><<<dim3(2 * FF_C / 32, nj), 128>>>((const uint8_t* const*) dt1, 2 * FF_C, dx, N, 0, nullptr, dj, dyg, 2 * FF_C);
    else     k_iq2s_rows3<8><<<dim3(2 * FF_C / 32, nj), 128>>>((const uint8_t* const*) dt1, 2 * FF_C, dx, N, 0, nullptr, dj, dyg, 2 * FF_C);
    if (dq2) k_q2_0_rows3<288 / (FF_C / 64)><<<dim3(N / (4 * (288 / (FF_C / 64))), nj), 128>>>((const uint8_t* const*) dt2, N, dx, FF_C, 1, nullptr, dj, dyd, N);
    else     k_mxfp4_rows3<288 / (FF_C / 64)><<<dim3(N / (4 * (288 / (FF_C / 64))), nj), 128>>>((const uint8_t* const*) dt2, N, dx, FF_C, 1, nullptr, dj, dyd, N);
    cudaDeviceSynchronize();
    std::vector<float> yg((size_t) 2 * FF_C), yd((size_t) N);
    cudaMemcpy(yg.data(), dyg, sizeof(float) * 2 * FF_C, cudaMemcpyDeviceToHost);
    cudaMemcpy(yd.data(), dyd, sizeof(float) * N, cudaMemcpyDeviceToHost);
    if (cudaGetLastError()) { std::printf("kernel error: %s\n", cudaGetErrorString(cudaGetLastError())); return 1; }

    // CPU reference: row r of gate_up = sum_n deq(row r)[n] * x[n]
    std::vector<float> w(N);
    double worst_g = 0, worst_d = 0; int bg = 0, bd = 0;
    for (int r = 0; r < 64; ++r) {                       // first 64 gate_up rows
        if (gxs) dequantize_row_iq2_xs(wgu.data() + (size_t) r * rbg, w.data(), N);
        else     dequantize_row_iq2_s(wgu.data() + (size_t) r * rbg, w.data(), N);
        double acc = 0; for (int i = 0; i < N; ++i) acc += w[i] * x[i];
        double ref = acc, got = yg[r];
        double rel = std::fabs(ref) > 1e-3 ? std::fabs(got - ref) / std::fabs(ref) : std::fabs(got - ref);
        if (rel > worst_g) { worst_g = rel; bg = r; }
    }
    for (int r = 0; r < 64; ++r) {                       // first 64 down rows (x spans FF_C)
        if (dq2) dequantize_row_q2_0(wdn.data() + (size_t) r * rbd, w.data(), FF_C);
        else     dequantize_row_mxfp4(wdn.data() + (size_t) r * rbd, w.data(), FF_C);
        double acc = 0; for (int i = 0; i < FF_C; ++i) acc += w[i] * x[i];
        double ref = acc, got = yd[r];
        double rel = std::fabs(ref) > 1e-3 ? std::fabs(got - ref) / std::fabs(ref) : std::fabs(got - ref);
        if (rel > worst_d) { worst_d = rel; bd = r; }
    }
    std::printf("gate_up: worst rel %g at row %d (row0 ref %.4f got %.4f)\n", worst_g, bg,
                [&]{ double a = 0; static std::vector<float> ww(N);
                     if (gxs) dequantize_row_iq2_xs(wgu.data(), ww.data(), N); else dequantize_row_iq2_s(wgu.data(), ww.data(), N);
                     for (int i = 0; i < N; ++i) a += ww[i] * x[i]; return a; }(), yg[0]);
    std::printf("down:    worst rel %g at row %d (row0 ref %.4f got %.4f)\n", worst_d, bd,
                [&]{ double a = 0; static std::vector<float> ww(FF_C);
                     if (dq2) dequantize_row_q2_0(wdn.data(), ww.data(), FF_C); else dequantize_row_mxfp4(wdn.data(), ww.data(), FF_C);
                     for (int i = 0; i < FF_C; ++i) a += ww[i] * x[i]; return a; }(), yd[0]);
    return (worst_g < 2e-3 && worst_d < 2e-3) ? 0 : 2;
}
