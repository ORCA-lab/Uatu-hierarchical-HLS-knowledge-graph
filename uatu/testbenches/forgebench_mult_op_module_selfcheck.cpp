#include <cstdio>
#include <cmath>
#include <ap_fixed.h>

typedef ap_fixed<16, 5> data_t;

extern void top(data_t[16][64], data_t[64][32], data_t[16][32], data_t[16][32],
                data_t[16][64], data_t[64], data_t[16], data_t[16],
                data_t[64], data_t[64], data_t[1], data_t[1]);

static data_t A1[16][64], A2[64][32], A3[16][32], A4[16][32];
static data_t B1[16][64], B2[64], B3[16], B4[16];
static data_t C1[64], C2[64], C3[1], C4[1];

int main() {
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 64; ++j) {
            A1[i][j] = B1[i][j] = (i == j % 16) ? (data_t)1 : (data_t)0;
        }
        B3[i] = (data_t)-3;
    }
    for (int j = 0; j < 64; ++j) {
        B2[j] = (j % 16 == 0) ? (data_t)1 : (data_t)0;
        C1[j] = (j == 0) ? (data_t)1 : (data_t)0;
        C2[j] = (j == 0) ? (data_t)1 : (data_t)0;
        for (int k = 0; k < 32; ++k) A2[j][k] = (j % 16 == k % 16) ? (data_t)1 : (data_t)0;
    }
    C3[0] = (data_t)-3;
    top(A1, A2, A3, A4, B1, B2, B3, B4, C1, C2, C3, C4);

    int errors = 0;
    for (int i = 0; i < 16; ++i) {
        for (int k = 0; k < 32; ++k) {
            data_t expected = (i == k % 16) ? (data_t)4 : (data_t)0;
            if (std::fabs((double)(A4[i][k] - expected)) > 0.03125) {
                if (errors < 8) std::printf("FAIL: A4[%d][%d] got %.8f expected %.8f\n", i, k, (double)A4[i][k], (double)expected);
                ++errors;
            }
        }
        data_t expected_b = (i == 0) ? (data_t)4 : (data_t)0;
        if (std::fabs((double)(B4[i] - expected_b)) > 0.03125) {
            if (errors < 8) std::printf("FAIL: B4[%d] got %.8f expected %.8f\n", i, (double)B4[i], (double)expected_b);
            ++errors;
        }
    }
    if (std::fabs((double)(C4[0] - (data_t)1)) > 0.03125) {
        std::printf("FAIL: C4 got %.8f expected 1\n", (double)C4[0]);
        ++errors;
    }
    std::printf(errors ? "FAIL: mult_op_module mismatches=%d\n" : "PASS: mult_op_module analytic self-check\n", errors);
    return errors ? 1 : 0;
}
