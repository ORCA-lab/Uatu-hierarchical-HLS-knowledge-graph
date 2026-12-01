#include <cstdio>

#include "top.h"

static data_t input[8][256];
static data_t weights_q[256][256];
static data_t weights_k[256][256];
static data_t weights_v[256][256];
static data_t output[8][256];

int main() {
    for (int seq = 0; seq < 8; ++seq) {
        for (int dim = 0; dim < 256; ++dim) {
            input[seq][dim] = (data_t)(
                (seq + 1) / 16.0 + (dim % 7) / 64.0);
        }
    }
    for (int dim = 0; dim < 256; ++dim) {
        weights_v[dim][dim] = 1;
    }

    top(input, weights_q, weights_k, weights_v, output);

    int errors = 0;
    for (int seq = 0; seq < 8; ++seq) {
        for (int dim = 0; dim < 256; ++dim) {
            data_t expected_sum = 0;
            for (int token = 0; token < 8; ++token) {
                expected_sum += input[token][dim];
            }
            data_t expected = expected_sum / (data_t)8;
            if (output[seq][dim].range() != expected.range()) {
                if (errors < 8) {
                    std::printf(
                        "Mismatch [%d][%d]: got=%f expected=%f\n",
                        seq,
                        dim,
                        (double)output[seq][dim],
                        (double)expected);
                }
                ++errors;
            }
        }
    }

    std::printf(errors ? "FAIL: %d mismatches\n" : "PASS\n", errors);
    return errors ? 1 : 0;
}
