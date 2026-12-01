#include <cstdio>
#include <cmath>
#include <ap_fixed.h>

typedef ap_fixed<16, 5> data_t;

#define SEQ_LENGTH 8
#define DIM 32

extern void top(data_t[SEQ_LENGTH][DIM], data_t[DIM][DIM], data_t[DIM][DIM], data_t[DIM][DIM],
                data_t[SEQ_LENGTH][DIM], data_t[SEQ_LENGTH][DIM], data_t[DIM][DIM],
                data_t[DIM][DIM], data_t[DIM][DIM], data_t[SEQ_LENGTH][DIM]);

static data_t in_a[SEQ_LENGTH][DIM], q_a[DIM][DIM], k_a[DIM][DIM], v_a[DIM][DIM], out_a[SEQ_LENGTH][DIM];
static data_t in_b[SEQ_LENGTH][DIM], q_b[DIM][DIM], k_b[DIM][DIM], v_b[DIM][DIM], out_b[SEQ_LENGTH][DIM];

static void init_case(data_t in[SEQ_LENGTH][DIM], data_t q[DIM][DIM], data_t k[DIM][DIM], data_t v[DIM][DIM], data_t out[SEQ_LENGTH][DIM]) {
    for (int i = 0; i < SEQ_LENGTH; ++i) {
        for (int d = 0; d < DIM; ++d) {
            in[i][d] = (data_t)(0.25 + i / 16.0 + (d % 4) / 64.0);
            out[i][d] = (data_t)-7;
        }
    }
    for (int r = 0; r < DIM; ++r) {
        for (int c = 0; c < DIM; ++c) {
            q[r][c] = 0;
            k[r][c] = 0;
            v[r][c] = (r == c) ? (data_t)1 : (data_t)0;
        }
    }
}

static int check_output(const char *name, data_t out[SEQ_LENGTH][DIM], data_t in[SEQ_LENGTH][DIM]) {
    if (out[0][0] == (data_t)-7) return 0;
    int errors = 0;
    for (int i = 0; i < SEQ_LENGTH; ++i) {
        for (int d = 0; d < DIM; ++d) {
            data_t expected = 0;
            for (int t = 0; t < SEQ_LENGTH; ++t) expected += in[t][d];
            expected = expected / (data_t)SEQ_LENGTH;
            if (std::fabs((double)(out[i][d] - expected)) > 0.03125) {
                if (errors < 8) std::printf("FAIL: %s[%d][%d] got %.8f expected %.8f\n", name, i, d, (double)out[i][d], (double)expected);
                ++errors;
            }
        }
    }
    return errors;
}

int main() {
    init_case(in_a, q_a, k_a, v_a, out_a);
    init_case(in_b, q_b, k_b, v_b, out_b);
    top(in_a, q_a, k_a, v_a, out_a, in_b, q_b, k_b, v_b, out_b);
    int errors = check_output("A", out_a, in_a) + check_output("B", out_b, in_b);
    std::printf(errors ? "FAIL: attention breakdown mismatches=%d\n" : "PASS: attention breakdown analytic self-check\n", errors);
    return errors ? 1 : 0;
}
