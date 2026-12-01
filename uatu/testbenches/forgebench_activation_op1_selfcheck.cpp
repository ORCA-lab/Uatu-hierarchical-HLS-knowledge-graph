#include <cstdio>
#include <cmath>
#include <ap_fixed.h>

typedef ap_fixed<16, 5> data_t;

#define C 64
#define H 28
#define W 28

extern void top(data_t[C][H][W], data_t[C][H][W], data_t[C][H][W],
                data_t[C][H][W], data_t[C][H][W], data_t[C][H][W]);

static data_t in_a[C][H][W], out_a[C][H][W], in_b[C][H][W], out_b[C][H][W], in_c[C][H][W], out_c[C][H][W];

int main() {
    for (int c = 0; c < C; ++c)
        for (int h = 0; h < H; ++h)
            for (int w = 0; w < W; ++w)
                in_a[c][h][w] = in_b[c][h][w] = in_c[c][h][w] = (data_t)0;
    top(in_a, out_a, in_b, out_b, in_c, out_c);
    int errors = 0;
    const double expected = 0.5;
    const int points[2][3] = {{0, 0, 0}, {63, 27, 27}};
    for (int p = 0; p < 2; ++p) {
        double got = (double)out_a[points[p][0]][points[p][1]][points[p][2]];
        if (std::fabs(got - expected) > 0.015625) {
            std::printf("FAIL: sigmoid point %d got %.8f expected %.8f\n", p, got, expected);
            ++errors;
        }
    }
    std::printf(errors ? "FAIL: activation_op1 mismatches=%d\n" : "PASS: activation_op1 sigmoid self-check\n", errors);
    return errors ? 1 : 0;
}
