#include <cmath>
#include <cstdio>

extern "C" {
#include "src/gesummv.h"
}

static DATA_TYPE a[N][N];
static DATA_TYPE b[N][N];
static DATA_TYPE x[N];
static DATA_TYPE actual[N];
static DATA_TYPE expected[N];

static bool close_enough(DATA_TYPE lhs, DATA_TYPE rhs) {
    const double error = std::fabs((double)lhs - (double)rhs);
    return error <= 1e-5 + 1e-4 * std::fabs((double)rhs);
}

int main() {
    const DATA_TYPE alpha = (DATA_TYPE)1.25;
    const DATA_TYPE beta = (DATA_TYPE)-0.5;
    for (int i = 0; i < N; ++i) {
        x[i] = (DATA_TYPE)((i % 11 - 5) / 32.0);
        for (int j = 0; j < N; ++j) {
            a[i][j] = (DATA_TYPE)(((i * 3 + j * 5) % 17 - 8) / 64.0);
            b[i][j] = (DATA_TYPE)(((i * 7 + j * 2) % 19 - 9) / 64.0);
        }
    }

    gesummv(alpha, beta, a, b, x, actual);

    for (int i = 0; i < N; ++i) {
        DATA_TYPE first = 0;
        DATA_TYPE second = 0;
        for (int j = 0; j < N; ++j) {
            first += alpha * a[i][j] * x[j];
            second += beta * b[i][j] * x[j];
        }
        expected[i] = first + second;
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
