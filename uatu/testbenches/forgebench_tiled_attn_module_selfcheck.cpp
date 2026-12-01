#include <cstdio>
#include <cmath>
#include <ap_fixed.h>

typedef ap_fixed<16, 5> data_t;

extern void top(data_t[8][256], data_t[256][256], data_t[256][256], data_t[256][256], data_t[8][256],
                data_t[8][256], data_t[64][256], data_t[64][256], data_t[64][256], data_t[8][64]);

static data_t a1[8][256], a2[256][256], a3[256][256], a4[256][256], a5[8][256];
static data_t b1[8][256], b2[64][256], b3[64][256], b4[64][256], b5[8][64];

int main() {
    for (int i = 0; i < 8; ++i) {
        for (int d = 0; d < 256; ++d) {
            a1[i][d] = b1[i][d] = (data_t)(0.25 + i / 16.0 + (d % 8) / 128.0);
        }
    }
    for (int d = 0; d < 256; ++d) a4[d][d] = (data_t)1;
    for (int d = 0; d < 64; ++d) b4[d][d] = (data_t)1;
    top(a1, a2, a3, a4, a5, b1, b2, b3, b4, b5);
    int errors = 0;
    for (int d = 0; d < 64; ++d) {
        data_t expected = 0;
        for (int i = 0; i < 8; ++i) expected += b1[i][d];
        expected = expected / (data_t)8;
        if (std::fabs((double)(b5[0][d] - expected)) > 0.03125) {
            if (errors < 8) std::printf("FAIL: b5[0][%d] got %.8f expected %.8f\n", d, (double)b5[0][d], (double)expected);
            ++errors;
        }
    }
    std::printf(errors ? "FAIL: tiled_attn_module mismatches=%d\n" : "PASS: tiled_attn_module analytic self-check\n", errors);
    return errors ? 1 : 0;
}
