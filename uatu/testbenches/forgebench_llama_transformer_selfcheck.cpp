#include <cstdio>

#include <hls_math.h>

#include "top.h"

static data_t input[8][32];
static data_t weights_q[32][32];
static data_t weights_k[32][32];
static data_t weights_v[32][32];
static data_t rms_weights_1[2][32];
static data_t ff_weights_1[128][32];
static data_t ff_weights_2[32][128];
static data_t rms_weights_2[2][32];
static data_t output[8][32];

static unsigned int reference_lcg(unsigned int *seed) {
    *seed = (1103515245U * (*seed) + 12345U) & 0x7fffffffU;
    return *seed;
}

int main() {
    for (int seq = 0; seq < 8; ++seq) {
        for (int dim = 0; dim < 32; ++dim) {
            input[seq][dim] = (data_t)(
                0.25 + seq / 64.0 + (dim % 4) / 128.0);
        }
    }
    for (int dim = 0; dim < 32; ++dim) {
        rms_weights_1[0][dim] = 1;
        rms_weights_2[0][dim] = 1;
        ff_weights_1[dim][dim] = 1;
        ff_weights_2[dim][dim] = 1;
    }

    top(
        input,
        weights_q,
        weights_k,
        weights_v,
        rms_weights_1,
        ff_weights_1,
        ff_weights_2,
        rms_weights_2,
        output);

    data_t expected[8][32];
    for (int seq = 0; seq < 8; ++seq) {
        data_t sum_sq = 0;
        for (int dim = 0; dim < 32; ++dim) {
            sum_sq += input[seq][dim] * input[seq][dim];
        }
        data_t mean_sq = sum_sq >> 5;
        data_t rms = hls::sqrt(mean_sq + (data_t)0.01);
        for (int dim = 0; dim < 32; ++dim) {
            data_t normalized = input[seq][dim] / rms;
            expected[seq][dim] = normalized * normalized;
        }
    }

    unsigned int seed = 47;
    for (int seq = 0; seq < 8; ++seq) {
        for (int dim = 0; dim < 32; ++dim) {
            unsigned int random = reference_lcg(&seed);
            data_t random_unit = (data_t)(
                (float)random / 2147483647.0f);
            data_t residual = expected[seq][dim];
            data_t dropped = 0;
            if (random_unit >= (data_t)0.5) {
                dropped = residual / (data_t)0.5;
            }
            expected[seq][dim] = residual + dropped;
        }
    }

    int errors = 0;
    for (int seq = 0; seq < 8; ++seq) {
        for (int dim = 0; dim < 32; ++dim) {
            if (output[seq][dim].range() != expected[seq][dim].range()) {
                if (errors < 8) {
                    std::printf(
                        "Mismatch [%d][%d]: got=%f expected=%f\n",
                        seq,
                        dim,
                        (double)output[seq][dim],
                        (double)expected[seq][dim]);
                }
                ++errors;
            }
        }
    }

    std::printf(errors ? "FAIL: %d mismatches\n" : "PASS\n", errors);
    return errors ? 1 : 0;
}
