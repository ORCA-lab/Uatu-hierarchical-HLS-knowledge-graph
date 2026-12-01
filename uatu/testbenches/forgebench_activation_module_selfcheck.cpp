#include <cstdio>
#include <cmath>
#include <ap_fixed.h>
#include <hls_math.h>

typedef ap_fixed<16, 5> data_t;

#define C 64
#define H 28
#define W 28

extern void top(
    data_t input_sigmoid[C][H][W],
    data_t output_sigmoid[C][H][W],
    data_t input_tanh[C][H][W],
    data_t output_tanh[C][H][W],
    data_t input_elu[C][H][W],
    data_t output_elu[C][H][W]);

static data_t input_sigmoid[C][H][W];
static data_t output_sigmoid[C][H][W];
static data_t input_tanh[C][H][W];
static data_t output_tanh[C][H][W];
static data_t input_elu[C][H][W];
static data_t output_elu[C][H][W];

static int check_close(const char *name, double got, double expected) {
    const double err = std::fabs(got - expected);
    if (err > 0.015625) {
        std::printf("FAIL: %s got %.8f expected %.8f\n", name, got, expected);
        return 1;
    }
    return 0;
}

int main() {
    for (int c = 0; c < C; ++c) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                input_sigmoid[c][h][w] = (data_t)0;
                input_tanh[c][h][w] = (data_t)0;
                input_elu[c][h][w] = (data_t)0;
            }
        }
    }

    top(input_sigmoid, output_sigmoid, input_tanh, output_tanh, input_elu, output_elu);

    int errors = 0;
    errors += check_close("sigmoid[0][0][0]", (double)output_sigmoid[0][0][0], 0.5);
    errors += check_close("sigmoid[63][27][27]", (double)output_sigmoid[63][27][27], 0.5);
    errors += check_close("tanh[0][0][0]", (double)output_tanh[0][0][0], 0.0);
    errors += check_close("tanh[63][27][27]", (double)output_tanh[63][27][27], 0.0);
    errors += check_close("elu[0][0][0]", (double)output_elu[0][0][0], 0.0);
    errors += check_close("elu[63][27][27]", (double)output_elu[63][27][27], 0.0);

    std::printf(errors ? "FAIL: activation_module self-check mismatches=%d\n"
                       : "PASS: activation_module analytic self-check\n",
                errors);
    return errors ? 1 : 0;
}
