#include <cstdio>
#include <cmath>
#include <ap_fixed.h>

typedef ap_fixed<16, 5> data_t;

extern void top(data_t[16][64], data_t[64], data_t[16], data_t[16],
                data_t[64][16], data_t[64], data_t[16], data_t[16]);

static data_t A1[16][64], A2[64], A3[16], A4[16];
static data_t B1[64][16], B2[64], B3[16], B4[16];

int main() {
    for (int i = 0; i < 16; ++i) {
        A3[i] = B3[i] = (data_t)-5;
        for (int j = 0; j < 64; ++j) A1[i][j] = (i == j % 16) ? (data_t)1 : (data_t)0;
    }
    for (int j = 0; j < 64; ++j) {
        A2[j] = B2[j] = (j % 16 == 0) ? (data_t)1 : (data_t)0;
        for (int i = 0; i < 16; ++i) B1[j][i] = (i == j % 16) ? (data_t)1 : (data_t)0;
    }
    top(A1, A2, A3, A4, B1, B2, B3, B4);
    int errors = 0;
    for (int i = 0; i < 16; ++i) {
        data_t expected = (i == 0) ? (data_t)4 : (data_t)0;
        if (std::fabs((double)(A4[i] - expected)) > 0.03125) {
            if (errors < 8) std::printf("FAIL: A4[%d] got %.8f expected %.8f\n", i, (double)A4[i], (double)expected);
            ++errors;
        }
        if (std::fabs((double)(B4[i] - expected)) > 0.03125) {
            if (errors < 8) std::printf("FAIL: B4[%d] got %.8f expected %.8f\n", i, (double)B4[i], (double)expected);
            ++errors;
        }
    }
    std::printf(errors ? "FAIL: vec_mtx_module mismatches=%d\n" : "PASS: vec_mtx_module analytic self-check\n", errors);
    return errors ? 1 : 0;
}
