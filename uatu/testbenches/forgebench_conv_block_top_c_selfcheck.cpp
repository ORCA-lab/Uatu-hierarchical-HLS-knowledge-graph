#include <cstdio>
#include <cmath>
#include <ap_fixed.h>

typedef ap_fixed<16, 5> data_t;

#define MAX_C 256
#define MAX_H 56
#define MAX_W 56
#define KSIZE 3

extern void top_C(data_t[MAX_C][MAX_H][MAX_W], data_t[MAX_C][MAX_C][1][1], data_t[MAX_C],
                  data_t[4][MAX_C], data_t[MAX_C][MAX_C][KSIZE][KSIZE], data_t[MAX_C],
                  data_t[4][MAX_C], data_t[MAX_C][MAX_C][1][1], data_t[MAX_C],
                  data_t[4][MAX_C], data_t[MAX_C][MAX_H][MAX_W]);

static data_t input[MAX_C][MAX_H][MAX_W];
static data_t output[MAX_C][MAX_H][MAX_W];
static data_t zero_w1x1[MAX_C][MAX_C][1][1];
static data_t zero_w3x3[MAX_C][MAX_C][KSIZE][KSIZE];
static data_t zero_bias[MAX_C];
static data_t identity_bn[4][MAX_C];

static void init_bn() {
    for (int c = 0; c < MAX_C; ++c) {
        identity_bn[0][c] = 1;
        identity_bn[1][c] = 0;
        identity_bn[2][c] = 0;
        identity_bn[3][c] = 1;
    }
}

int main() {
    init_bn();
    for (int c = 0; c < MAX_C; ++c)
        for (int h = 0; h < MAX_H; ++h)
            for (int w = 0; w < MAX_W; ++w) {
                input[c][h][w] = (data_t)0.125;
                output[c][h][w] = (data_t)-7;
            }

    top_C(input, zero_w1x1, zero_bias, identity_bn, zero_w3x3, zero_bias,
          identity_bn, zero_w1x1, zero_bias, identity_bn, output);

    int errors = 0;
    if (std::fabs((double)(output[0][0][0] - (data_t)0.125)) > 0.03125) ++errors;
    if (std::fabs((double)(output[17][8][9] - (data_t)0.125)) > 0.03125) ++errors;
    std::printf(errors ? "FAIL: conv_block top_C mismatches=%d\n" : "PASS: conv_block top_C analytic self-check\n", errors);
    return errors ? 1 : 0;
}
