// test-tq-metal: GGML_OP_MUL_MAT with a TQ1_P weight against a double-precision
// oracle (trits dot activations), on the CPU backend and on the Metal backend.
// The CPU path quantizes activations to Q8_0 internally, so its error against
// the oracle is larger; the Metal path must stay within the tighter tolerance
// passed on the command line (default 3e-2 for both, see PR history).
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

namespace {

std::vector<float> run_mul_mat(ggml_backend_t be, ggml_backend_t cpu, int64_t K, int64_t N, int64_t T,
                              const std::vector<uint8_t> & wb, const std::vector<float> & x) {
    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context *   ctx = ggml_init(ip);
    ggml_tensor *    w = ggml_new_tensor_2d(ctx, GGML_TYPE_TQ1_P, K, N);
    ggml_tensor *    tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
    ggml_tensor *    y = ggml_mul_mat(ctx, w, tx);
    ggml_cgraph *    gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    // the scheduler places each op on the first backend that supports it, so an
    // unsupported op on Metal falls back to the CPU instead of reaching Metal
    ggml_backend_t backends[2] = { be, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, be == cpu ? 1 : 2,
                                                        ggml_graph_overhead(), true, true);
    ggml_backend_sched_alloc_graph(sched, gf);
    ggml_backend_tensor_set(w, wb.data(), 0, wb.size());
    ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_sched_graph_compute(sched, gf);
    std::vector<float> out((size_t) N * (size_t) T);
    ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    return out;
}

int check_case(const char * name, ggml_backend_t be, ggml_backend_t cpu, double tol, int64_t K, int64_t N, int64_t T,
               const std::vector<int8_t> & trits, const std::vector<uint8_t> & wb,
               const std::vector<float> & x) {
    const std::vector<float> got = run_mul_mat(be, cpu, K, N, T, wb, x);
    double worst = 0.0;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t n = 0; n < N; ++n) {
            double ref = 0.0;
            double scale = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                const double xv = x[(size_t) t * (size_t) K + (size_t) k];
                ref += (double) trits[(size_t) n * (size_t) K + (size_t) k] * xv;
                scale += std::fabs(xv);
            }
            const double err = std::fabs((double) got[(size_t) t * (size_t) N + (size_t) n] - ref) /
                               (scale > 0.0 ? scale : 1.0);
            worst = std::max(worst, err);
        }
    }
    std::printf("%s K=%lld N=%lld T=%lld tol=%.1e worst=%.3e %s\n", name, (long long) K,
                (long long) N, (long long) T, tol, worst, worst <= tol ? "PASS" : "FAIL");
    return worst <= tol ? 0 : 1;
}

} // namespace

int main(int argc, char ** argv) {
    const double metal_tol = argc > 1 ? std::atof(argv[1]) : 3e-2;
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
    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);

    const int64_t cases[][3] = { { 3200, 37, 1 }, { 3200, 37, 3 }, { 3200, 64, 17 }, { 5120, 33, 1 } };
    for (const auto & cs : cases) {
        const int64_t K = cs[0], N = cs[1], T = cs[2];
        std::vector<int8_t> trits((size_t) N * (size_t) K);
        for (auto & v : trits) {
            v = (int8_t) trit_dist(rng);
        }
        std::vector<float> x((size_t) T * (size_t) K);
        for (auto & v : x) {
            v = x_dist(rng);
        }
        // pack each row of trits into TQ1_P blocks (K is a multiple of 160)
        const size_t row_bytes = (size_t) (K / 160) * 32;
        std::vector<uint8_t> wb((size_t) N * row_bytes, 0);
        std::vector<float> row((size_t) K);
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t k = 0; k < K; ++k) {
                row[(size_t) k] = (float) trits[(size_t) n * (size_t) K + (size_t) k];
            }
            ggml_quantize_chunk(GGML_TYPE_TQ1_P, row.data(), wb.data() + (size_t) n * row_bytes, 0, 1, (size_t) K, nullptr);
        }
        fails += check_case("metal", metal, cpu, metal_tol, K, N, T, trits, wb, x);
        fails += check_case("cpu  ", cpu, cpu, cpu_tol, K, N, T, trits, wb, x);
    }

    ggml_backend_free(cpu);
    ggml_backend_free(metal);
    std::printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
    return fails ? 1 : 0;
}
