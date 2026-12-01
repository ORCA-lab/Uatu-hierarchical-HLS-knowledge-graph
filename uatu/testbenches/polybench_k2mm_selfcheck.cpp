#include <cmath>
#include <cstdio>

extern "C" {
#include "src/k2mm.h"
}

static DATA_TYPE a[N][N];
static DATA_TYPE b[N][N];
static DATA_TYPE c[N][N];
static DATA_TYPE d[N][N];
static DATA_TYPE actual[N][N];
static DATA_TYPE expected[N][N];
static DATA_TYPE tmp[N][N];

static bool close_enough(DATA_TYPE lhs, DATA_TYPE rhs) {
    const double error = std::fabs((double)lhs - (double)rhs);
    return error <= 1e-5 + 1e-4 * std::fabs((double)rhs);
}

int main() {
    const DATA_TYPE alpha = (DATA_TYPE)1.25;
    const DATA_TYPE beta = (DATA_TYPE)-0.5;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            a[i][j] = (DATA_TYPE)(((i * 3 + j * 5) % 17 - 8) / 64.0);
            b[i][j] = (DATA_TYPE)(((i * 7 + j * 2) % 19 - 9) / 64.0);
            c[i][j] = (DATA_TYPE)(((i * 11 + j) % 13 - 6) / 64.0);
            d[i][j] = (DATA_TYPE)(((i + j * 11) % 13 - 6) / 32.0);
            tmp[i][j] = 0;
            expected[i][j] = 0;
        }
    }

    k2mm(alpha, beta, a, b, c, d, actual);

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            for (int k = 0; k < N; ++k) {
                tmp[i][j] += alpha * a[i][k] * b[k][j];
            }
        }
    }
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            for (int k = 0; k < N; ++k) {
                expected[i][j] += tmp[i][k] * c[k][j];
            }
            expected[i][j] += beta * d[i][j];
        }
    }

    int errors = 0;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            if (!close_enough(actual[i][j], expected[i][j])) {
                if (errors < 8) {
                    std::printf(
                        "Mismatch [%d][%d]: got=%g expected=%g\n",
                        i, j, (double)actual[i][j], (double)expected[i][j]);
                }
                ++errors;
            }
        }
    }
    std::printf(errors ? "FAIL: %d mismatches\n" : "PASS\n", errors);
    return errors ? 1 : 0;
}
