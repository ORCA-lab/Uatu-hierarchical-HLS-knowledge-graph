#include <cmath>
#include <cstdio>

extern "C" {
#include "utilities/polybench.h"
#include "2mm.h"
}

static DATA_TYPE tmp[NI][NJ];
static DATA_TYPE reference_tmp[NI][NJ];
static DATA_TYPE a[NI][NK];
static DATA_TYPE b[NK][NJ];
static DATA_TYPE c[NJ][NL];
static DATA_TYPE actual[NI][NL];
static DATA_TYPE expected[NI][NL];

static bool close_enough(DATA_TYPE lhs, DATA_TYPE rhs) {
    const double error = std::fabs((double)lhs - (double)rhs);
    return error <= 1e-10 + 1e-9 * std::fabs((double)rhs);
}

int main() {
    const DATA_TYPE alpha = (DATA_TYPE)1.25;
    const DATA_TYPE beta = (DATA_TYPE)-0.5;
    for (int i = 0; i < NI; ++i) {
        for (int k = 0; k < NK; ++k) {
            a[i][k] = (DATA_TYPE)(((i * 3 + k * 5) % 17 - 8) / 64.0);
        }
    }
    for (int k = 0; k < NK; ++k) {
        for (int j = 0; j < NJ; ++j) {
            b[k][j] = (DATA_TYPE)(((k * 7 + j * 2) % 19 - 9) / 64.0);
        }
    }
    for (int j = 0; j < NJ; ++j) {
        for (int l = 0; l < NL; ++l) {
            c[j][l] = (DATA_TYPE)(((j * 11 + l) % 13 - 6) / 64.0);
        }
    }
    for (int i = 0; i < NI; ++i) {
        for (int l = 0; l < NL; ++l) {
            actual[i][l] = (DATA_TYPE)(((i + l * 11) % 13 - 6) / 32.0);
            expected[i][l] = actual[i][l];
        }
    }

    kernel_2mm(NI, NJ, NK, NL, alpha, beta, tmp, a, b, c, actual);

    for (int i = 0; i < NI; ++i) {
        for (int j = 0; j < NJ; ++j) {
            reference_tmp[i][j] = 0;
            for (int k = 0; k < NK; ++k) {
                reference_tmp[i][j] += alpha * a[i][k] * b[k][j];
            }
        }
    }
    for (int i = 0; i < NI; ++i) {
        for (int l = 0; l < NL; ++l) {
            expected[i][l] *= beta;
            for (int j = 0; j < NJ; ++j) {
                expected[i][l] += reference_tmp[i][j] * c[j][l];
            }
        }
    }

    int errors = 0;
    for (int i = 0; i < NI; ++i) {
        for (int l = 0; l < NL; ++l) {
            if (!close_enough(actual[i][l], expected[i][l])) {
                if (errors < 8) {
                    std::printf(
                        "Mismatch [%d][%d]: got=%g expected=%g\n",
                        i, l, (double)actual[i][l], (double)expected[i][l]);
                }
                ++errors;
            }
        }
    }
    std::printf(errors ? "FAIL: %d mismatches\n" : "PASS\n", errors);
    return errors ? 1 : 0;
}
