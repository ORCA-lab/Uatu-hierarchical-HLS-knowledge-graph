#include <cstdio>
#include <cmath>
#include <ap_fixed.h>

typedef ap_fixed<16, 5> data_t;

#define MAX_C 256
#define MAX_H 56
#define MAX_W 56
#define KSIZE 3

extern void top_A(data_t[MAX_C][MAX_H][MAX_W], data_t[MAX_C][MAX_C][KSIZE][KSIZE], data_t[MAX_C],
                  data_t[MAX_C][MAX_C][KSIZE][KSIZE], data_t[MAX_C],
                  data_t[MAX_C][MAX_C][KSIZE][KSIZE], data_t[MAX_C],
                  data_t[MAX_C][MAX_C][KSIZE][KSIZE], data_t[MAX_C],
                  data_t[MAX_C][MAX_H][MAX_W]);

static data_t input[MAX_C][MAX_H][MAX_W];
static data_t output[MAX_C][MAX_H][MAX_W];
static data_t zero_w3x3[MAX_C][MAX_C][KSIZE][KSIZE];
static data_t zero_bias[MAX_C], final_bias[MAX_C];

int main() {
    for (int c = 0; c < MAX_C; ++c) {
        zero_bias[c] = 0;
        final_bias[c] = (data_t)0.25;
    }
    for (int c = 0; c < MAX_C; ++c)
        for (int h = 0; h < MAX_H; ++h)
            for (int w = 0; w < MAX_W; ++w)
                output[c][h][w] = (data_t)-7;

    top_A(input, zero_w3x3, zero_bias, zero_w3x3, zero_bias,
          zero_w3x3, zero_bias, zero_w3x3, final_bias, output);

    int errors = 0;
    if (std::fabs((double)(output[0][0][0] - (data_t)0.25)) > 0.03125) ++errors;
    if (std::fabs((double)(output[7][3][5] - (data_t)0.25)) > 0.03125) ++errors;
    std::printf(errors ? "FAIL: conv_block top_A mismatches=%d\n" : "PASS: conv_block top_A analytic self-check\n", errors);
    return errors ? 1 : 0;
}
