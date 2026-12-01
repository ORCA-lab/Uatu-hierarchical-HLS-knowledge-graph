#include <cmath>
#include <cstdio>

extern "C" {
#include "atax.h"
}

static DATA_TYPE a[N][N];
static DATA_TYPE x[N];
static DATA_TYPE actual[N];
static DATA_TYPE expected[N];
static DATA_TYPE tmp[N];

static bool close_enough(DATA_TYPE lhs, DATA_TYPE rhs) {
    const double error = std::fabs((double)lhs - (double)rhs);
    return error <= 1e-5 + 1e-4 * std::fabs((double)rhs);
}

int main() {
    for (int i = 0; i < N; ++i) {
        x[i] = (DATA_TYPE)((i % 11 - 5) / 32.0);
        for (int j = 0; j < N; ++j) {
            a[i][j] = (DATA_TYPE)(((i * 7 + j * 3) % 19 - 9) / 64.0);
        }
    }

    atax(a, x, actual);

    for (int i = 0; i < N; ++i) {
        tmp[i] = 0;
        for (int j = 0; j < N; ++j) {
            tmp[i] += a[i][j] * x[j];
        }
    }
    for (int j = 0; j < N; ++j) {
        expected[j] = 0;
        for (int i = 0; i < N; ++i) {
            expected[j] += a[i][j] * tmp[i];
        }
    }

    int errors = 0;
    for (int i = 0; i < N; ++i) {
        if (!close_enough(actual[i], expected[i])) {
            if (errors < 8) {
                std::printf(
                    "Mismatch [%d]: got=%g expected=%g\n",
                    i, (double)actual[i], (double)expected[i]);
            }
            ++errors;
        }
    }
    std::printf(errors ? "FAIL: %d mismatches\n" : "PASS\n", errors);
    return errors ? 1 : 0;
}
