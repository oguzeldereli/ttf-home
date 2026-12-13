// test-tq-metal: GGML_OP_MUL_MAT with TQ1_P/TQ1_0 weights against a
// double-precision oracle over the dequantized weights, on the CPU backend
// and on the Metal backend. Error is relative RMS over all outputs.
// Strict cases assert the MUL_MAT node was placed on the requested backend,
// so a gate regression cannot silently fall back to CPU. The CPU path
// quantizes F32 activations to Q8_0 internally; its error against the oracle
// is around 1e-2 relative RMS, against 1e-7 for the Metal mat-vec kernel and
// around 1e-4 for the mat-mat kernel (half tiles).
// Usage: test-tq-metal [metal_tol] [cpu_tol]
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-metal.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

extern "C" void dequantize_row_tq1_0(const void * x, float * y, int64_t k);

namespace {

struct Case {
    ggml_type type;
    int64_t  K, N, T, B2, B3;
    ggml_type act;    // GGML_TYPE_F32 or GGML_TYPE_F16
    bool     strict;  // the MUL_MAT node must land on the requested backend
    double   ctol;    // CPU tolerance override (0 = default)
};

bool run_mul_mat(ggml_backend_t be, ggml_backend_t cpu, const Case & cs, const std::vector<uint8_t> & wb,
                 const std::vector<float> & x, std::vector<float> & out) {
    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context *   ctx = ggml_init(ip);
    ggml_tensor *    w = ggml_new_tensor_4d(ctx, cs.type, cs.K, cs.N, 1, 1);
    ggml_tensor *    tx = ggml_new_tensor_4d(ctx, cs.act, cs.K, cs.T, cs.B2, cs.B3);
    ggml_tensor *    y = ggml_mul_mat(ctx, w, tx);
    ggml_cgraph *    gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_t backends[2] = { be, cpu };
    const int nb = be == cpu ? 1 : 2; // the scheduler requires CPU last
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, nb, ggml_graph_overhead(), true, true);
    ggml_backend_sched_alloc_graph(sched, gf);
    if (cs.strict && ggml_backend_sched_get_tensor_backend(sched, y) != be) {
        std::printf("placement: MUL_MAT not on requested backend (strict case)\n");
        ggml_backend_sched_free(sched);
        ggml_free(ctx);
        return false;
    }
    ggml_backend_tensor_set(w, wb.data(), 0, wb.size());
    if (cs.act == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> xh(x.size());
        ggml_fp32_to_fp16_row(x.data(), xh.data(), (int64_t) x.size());
        ggml_backend_tensor_set(tx, xh.data(), 0, x.size() * sizeof(ggml_fp16_t));
    } else {
        ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
    }
    const ggml_status st = ggml_backend_sched_graph_compute(sched, gf);
    out.assign((size_t) cs.N * (size_t) cs.T * (size_t) cs.B2 * (size_t) cs.B3, 0.0f);
    if (st == GGML_STATUS_SUCCESS) {
        ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
    }
    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    return st == GGML_STATUS_SUCCESS;
}

int check_case(const char * name, ggml_backend_t be, ggml_backend_t cpu, double tol, const Case & cs,
               const std::vector<float> & wref, const std::vector<uint8_t> & wb, const std::vector<float> & x) {
    std::vector<float> got;
    if (!run_mul_mat(be, cpu, cs, wb, x, got)) {
        std::printf("%s type=%s K=%lld N=%lld T=%lld B=%lldx%lld act=%s compute FAILED\n", name,
                    ggml_type_name(cs.type), (long long) cs.K, (long long) cs.N, (long long) cs.T,
                    (long long) cs.B2, (long long) cs.B3, ggml_type_name(cs.act));
        return 1;
    }
    double se = 0.0, sr = 0.0;
    const int64_t B = cs.B2 * cs.B3;
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t t = 0; t < cs.T; ++t) {
            for (int64_t n = 0; n < cs.N; ++n) {
                double ref = 0.0;
                for (int64_t k = 0; k < cs.K; ++k) {
                    ref += (double) wref[(size_t) n * (size_t) cs.K + (size_t) k] *
                           (double) x[((size_t) b * (size_t) cs.T + (size_t) t) * (size_t) cs.K + (size_t) k];
                }
                const double g = got[((size_t) b * (size_t) cs.T + (size_t) t) * (size_t) cs.N + (size_t) n];
                se += (g - ref) * (g - ref);
                sr += ref * ref;
            }
        }
    }
    const double rel = std::sqrt(se) / (std::sqrt(sr) > 0.0 ? std::sqrt(sr) : 1.0);
    std::printf("%s type=%s K=%lld N=%lld T=%lld tol=%.1e rel=%.3e %s\n", name, ggml_type_name(cs.type),
                (long long) cs.K, (long long) cs.N, (long long) cs.T, tol, rel, rel <= tol ? "PASS" : "FAIL");
    return rel <= tol ? 0 : 1;
}

std::vector<float> rand_x(std::mt19937 & rng, size_t n) {
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> x(n);
    for (auto & v : x) {
        v = d(rng);
    }
    return x;
}

} // namespace

int main(int argc, char ** argv) {
    const double metal_tol = argc > 1 ? std::atof(argv[1]) : 1e-3;
    const double cpu_tol   = argc > 2 ? std::atof(argv[2]) : 3e-2;
    int fails = 0;

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t metal = ggml_backend_metal_init();
    if (!metal) {
        std::printf("no Metal backend\n");
        return 1;
    }

    std::mt19937 rng(12345);
    std::uniform_int_distribution<int> trit_dist(-1, 1);

    const Case cases[] = {
        { GGML_TYPE_TQ1_P, 3200, 37, 1,  1, 1, GGML_TYPE_F32, true,  0 },
        { GGML_TYPE_TQ1_P, 3200, 37, 3,  1, 1, GGML_TYPE_F32, true,  0 },
        { GGML_TYPE_TQ1_P, 3200, 64, 17, 1, 1, GGML_TYPE_F32, true,  0 },
        { GGML_TYPE_TQ1_P, 3200, 37, 17, 1, 1, GGML_TYPE_F16, true,  0 },
        { GGML_TYPE_TQ1_P, 5120, 33, 1,  1, 1, GGML_TYPE_F32, true,  0 },
        { GGML_TYPE_TQ1_P,  160, 1,  1,  1, 1, GGML_TYPE_F32, true,  0.25 }, // one block: CPU Q8 error is larger here
        { GGML_TYPE_TQ1_P,  320, 5,  3,  2, 2, GGML_TYPE_F32, true,  0 },
    };
    for (const Case & cs : cases) {
        const size_t row_bytes = ggml_row_size(cs.type, cs.K);
        std::vector<uint8_t> wb((size_t) cs.N * row_bytes, 0);
        std::vector<float> wref((size_t) cs.N * (size_t) cs.K);
        std::vector<float> row((size_t) cs.K);
        for (int64_t n = 0; n < cs.N; ++n) {
            for (int64_t k = 0; k < cs.K; ++k) {
                row[(size_t) k] = (float) trit_dist(rng);
                wref[(size_t) n * (size_t) cs.K + (size_t) k] = row[(size_t) k];
            }
            ggml_quantize_chunk(cs.type, row.data(), wb.data() + (size_t) n * row_bytes, 0, 1, (size_t) cs.K, nullptr);
        }
        const std::vector<float> x = rand_x(rng, (size_t) cs.B2 * (size_t) cs.B3 * (size_t) cs.T * (size_t) cs.K);
        fails += check_case("metal", metal, cpu, cs.strict ? metal_tol : cpu_tol, cs, wref, wb, x);
        if (cs.act == GGML_TYPE_F32) { // the CPU backend has no TQ1_P/TQ1_0 x F16 path
            fails += check_case("cpu  ", cpu, cpu, cs.ctol > 0.0 ? cs.ctol : cpu_tol, cs, wref, wb, x);
        }
    }

    // TQ1_0: rows are scaled per 256-block by 0.01..100 across blocks, so a
    // kernel that reads the wrong block scale cannot pass. The oracle
    // dequantizes the packed rows with the CPU dequantizer.
    const Case cases0[] = {
        { GGML_TYPE_TQ1_0, 2560, 37, 1,  1, 1, GGML_TYPE_F32, true, 0 },
        { GGML_TYPE_TQ1_0, 2560, 64, 17, 1, 1, GGML_TYPE_F32, true, 0 },
        { GGML_TYPE_TQ1_0, 2560, 37, 17, 1, 1, GGML_TYPE_F16, true, 0 },
        { GGML_TYPE_TQ1_0, 5120, 33, 1,  1, 1, GGML_TYPE_F32, true, 0 },
        { GGML_TYPE_TQ1_0,  256, 1,  1,  1, 1, GGML_TYPE_F32, true, 0.25 },
    };
    for (const Case & cs : cases0) {
        const size_t row_bytes = ggml_row_size(cs.type, cs.K);
        std::vector<uint8_t> wb((size_t) cs.N * row_bytes, 0);
        std::vector<float> wref((size_t) cs.N * (size_t) cs.K);
        std::vector<float> row((size_t) cs.K);
        for (int64_t n = 0; n < cs.N; ++n) {
            for (int64_t k = 0; k < cs.K; ++k) {
                static const float scales[5] = { 0.01f, 0.1f, 1.0f, 10.0f, 100.0f };
                row[(size_t) k] = rand_x(rng, 1)[0] * scales[(k / 256) % 5];
            }
            ggml_quantize_chunk(cs.type, row.data(), wb.data() + (size_t) n * row_bytes, 0, 1, (size_t) cs.K, nullptr);
            dequantize_row_tq1_0(wb.data() + (size_t) n * row_bytes, wref.data() + (size_t) n * (size_t) cs.K, cs.K);
        }
        const std::vector<float> x = rand_x(rng, (size_t) cs.T * (size_t) cs.K);
        fails += check_case("metal", metal, cpu, metal_tol, cs, wref, wb, x);
        if (cs.act == GGML_TYPE_F32) {
            fails += check_case("cpu  ", cpu, cpu, cs.ctol > 0.0 ? cs.ctol : cpu_tol, cs, wref, wb, x);
        }
    }

    ggml_backend_free(cpu);
    ggml_backend_free(metal);
    std::printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
    return fails ? 1 : 0;
}
