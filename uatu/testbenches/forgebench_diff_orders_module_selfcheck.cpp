#include <cstdio>
#include <cmath>
#include <ap_fixed.h>

typedef ap_fixed<16, 5> data_t;

extern void top(data_t[64][128], data_t[128][64], data_t[64][64], data_t[64][64],
                data_t[32][128], data_t[128][32], data_t[32][32], data_t[32][32],
                data_t[64][128], data_t[128][128], data_t[64][128], data_t[64][128]);

static data_t A1[64][128], A2[128][64], A3[64][64], A4[64][64];
static data_t B1[32][128], B2[128][32], B3[32][32], B4[32][32];
static data_t C1[64][128], C2[128][128], C3[64][128], C4[64][128];

int main() {
    for (int i = 0; i < 64; ++i) {
        for (int j = 0; j < 128; ++j) {
            A1[i][j] = C1[i][j] = (i == j % 64) ? (data_t)1 : (data_t)0;
            C3[i][j] = (data_t)-4;
        }
        for (int j = 0; j < 64; ++j) A3[i][j] = (data_t)-4;
    }
    for (int i = 0; i < 32; ++i) {
        for (int j = 0; j < 128; ++j) B1[i][j] = (i == j % 32) ? (data_t)1 : (data_t)0;
        for (int j = 0; j < 32; ++j) B3[i][j] = (data_t)-4;
    }
    for (int i = 0; i < 128; ++i) {
        for (int j = 0; j < 64; ++j) A2[i][j] = (i % 64 == j) ? (data_t)1 : (data_t)0;
        for (int j = 0; j < 32; ++j) B2[i][j] = (i % 32 == j) ? (data_t)1 : (data_t)0;
        for (int j = 0; j < 128; ++j) C2[i][j] = (i == j) ? (data_t)1 : (data_t)0;
    }
    top(A1, A2, A3, A4, B1, B2, B3, B4, C1, C2, C3, C4);
    int errors = 0;
    if (std::fabs((double)(A4[0][0] - (data_t)2)) > 0.03125) ++errors;
    if (std::fabs((double)(A4[0][1])) > 0.03125) ++errors;
    if (std::fabs((double)(B4[0][0] - (data_t)4)) > 0.03125) ++errors;
    if (std::fabs((double)(C4[0][0] - (data_t)1)) > 0.03125) ++errors;
    std::printf(errors ? "FAIL: diff_orders_module mismatches=%d\n" : "PASS: diff_orders_module analytic self-check\n", errors);
    return errors ? 1 : 0;
}
