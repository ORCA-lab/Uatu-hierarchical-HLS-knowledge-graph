#include <cmath>
#include <cstdio>

extern "C" {
#include "bicg.h"
}

static DATA_TYPE a[N][N];
static DATA_TYPE p[N];
static DATA_TYPE r[N];
static DATA_TYPE actual_s[N];
static DATA_TYPE actual_q[N];
static DATA_TYPE expected_s[N];
static DATA_TYPE expected_q[N];

static bool close_enough(DATA_TYPE lhs, DATA_TYPE rhs) {
    const double error = std::fabs((double)lhs - (double)rhs);
    return error <= 1e-5 + 1e-4 * std::fabs((double)rhs);
}

int main() {
    for (int i = 0; i < N; ++i) {
        p[i] = (DATA_TYPE)((i % 13 - 6) / 32.0);
        r[i] = (DATA_TYPE)((i % 9 - 4) / 32.0);
        for (int j = 0; j < N; ++j) {
            a[i][j] = (DATA_TYPE)(((i * 5 + j * 7) % 23 - 11) / 64.0);
        }
    }

    bicg(a, p, r, actual_s, actual_q);

    for (int i = 0; i < N; ++i) {
        expected_s[i] = 0;
        expected_q[i] = 0;
    }
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            expected_s[j] += a[i][j] * r[i];
            expected_q[i] += a[i][j] * p[j];
        }
    }

    int errors = 0;
    for (int i = 0; i < N; ++i) {
        if (!close_enough(actual_s[i], expected_s[i])
            || !close_enough(actual_q[i], expected_q[i])) {
            if (errors < 8) {
                std::printf(
                    "Mismatch [%d]: s=%g/%g q=%g/%g\n",
                    i,
                    (double)actual_s[i], (double)expected_s[i],
                    (double)actual_q[i], (double)expected_q[i]);
            }
            ++errors;
        }
    }
    std::printf(errors ? "FAIL: %d mismatches\n" : "PASS\n", errors);
    return errors ? 1 : 0;
}
