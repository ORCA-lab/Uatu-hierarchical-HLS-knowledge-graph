#include <cstdio>
#include <cmath>
#include <ap_fixed.h>

typedef ap_fixed<16, 5> data_t;

#define MAX_C 128
#define MAX_H 28
#define MAX_W 28
#define KSIZE 3

extern void top(
    data_t[MAX_C][MAX_H][MAX_W], data_t[MAX_C][MAX_C][KSIZE][KSIZE], data_t[MAX_C], data_t[MAX_C][MAX_H][MAX_W],
    data_t[MAX_C][MAX_H][MAX_W], data_t[MAX_C][MAX_C][KSIZE][KSIZE], data_t[MAX_C], data_t[MAX_C][MAX_H][MAX_W],
    data_t[MAX_C][MAX_H][MAX_W], data_t[MAX_C][MAX_C][KSIZE][KSIZE], data_t[MAX_C], data_t[MAX_C][MAX_H][MAX_W]);

static data_t in_a[MAX_C][MAX_H][MAX_W], w_a[MAX_C][MAX_C][KSIZE][KSIZE], b_a[MAX_C], out_a[MAX_C][MAX_H][MAX_W];
static data_t in_b[MAX_C][MAX_H][MAX_W], w_b[MAX_C][MAX_C][KSIZE][KSIZE], b_b[MAX_C], out_b[MAX_C][MAX_H][MAX_W];
static data_t in_c[MAX_C][MAX_H][MAX_W], w_c[MAX_C][MAX_C][KSIZE][KSIZE], b_c[MAX_C], out_c[MAX_C][MAX_H][MAX_W];

int main() {
    for (int c = 0; c < MAX_C; ++c) {
        b_a[c] = (data_t)0.25;
        b_b[c] = (data_t)0.50;
        b_c[c] = (data_t)0.75;
    }
    top(in_a, w_a, b_a, out_a, in_b, w_b, b_b, out_b, in_c, w_c, b_c, out_c);
    int errors = 0;
    if (std::fabs((double)(out_a[0][0][0] - (data_t)0.25)) > 0.03125) ++errors;
    if (std::fabs((double)(out_a[63][13][13] - (data_t)0.25)) > 0.03125) ++errors;
    if (std::fabs((double)(out_b[0][0][0] - (data_t)0.50)) > 0.03125) ++errors;
    if (std::fabs((double)(out_c[0][0][0] - (data_t)0.75)) > 0.03125) ++errors;
    std::printf(errors ? "FAIL: conv_module mismatches=%d\n" : "PASS: conv_module bias-only self-check\n", errors);
    return errors ? 1 : 0;
}
