#include <cstdio>
#include <cmath>
#include <ap_fixed.h>

typedef ap_fixed<16, 5> data_t;

extern void top(data_t[96][512], data_t[512][128], data_t[96][128], data_t[96][128],
                data_t[128][256], data_t[256][64], data_t[128][64], data_t[128][64],
                data_t[256][128], data_t[128][192], data_t[256][192], data_t[256][192]);

static data_t A1[96][512], A2[512][128], A3[96][128], A4[96][128];
static data_t B1[128][256], B2[256][64], B3[128][64], B4[128][64];
static data_t C1[256][128], C2[128][192], C3[256][192], C4[256][192];

int main() {
    for (int i = 0; i < 96; ++i) {
        for (int j = 0; j < 512; ++j) A1[i][j] = 0;
        for (int k = 0; k < 128; ++k) A3[i][k] = (data_t)((i + k) % 5) / (data_t)8;
    }
    for (int i = 0; i < 128; ++i) {
        for (int j = 0; j < 256; ++j) B1[i][j] = 0;
        for (int k = 0; k < 64; ++k) B3[i][k] = (data_t)((i + k) % 7) / (data_t)8;
    }
    for (int i = 0; i < 256; ++i) {
        for (int j = 0; j < 128; ++j) C1[i][j] = 0;
        for (int k = 0; k < 192; ++k) C3[i][k] = (data_t)((i + k) % 3) / (data_t)4;
    }
    top(A1, A2, A3, A4, B1, B2, B3, B4, C1, C2, C3, C4);
    int errors = 0;
    if (std::fabs((double)(A4[3][4] - A3[3][4])) > 0.03125) ++errors;
    if (std::fabs((double)(B4[5][6] - B3[5][6])) > 0.03125) ++errors;
    if (std::fabs((double)(C4[7][8] - C3[7][8])) > 0.03125) ++errors;
    std::printf(errors ? "FAIL: diff_dims_module mismatches=%d\n" : "PASS: diff_dims_module bias-preservation self-check\n", errors);
    return errors ? 1 : 0;
}
