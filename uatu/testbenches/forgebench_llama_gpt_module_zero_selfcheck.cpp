#include <cstdio>
#include <cmath>
#include <ap_fixed.h>

typedef ap_fixed<16, 5> data_t;

#define SEQ_LENGTH 8
#define DIM 32

extern void top(data_t[SEQ_LENGTH][DIM], data_t[DIM][DIM], data_t[DIM][DIM], data_t[DIM][DIM], data_t[2][DIM], data_t[4 * DIM][DIM], data_t[DIM][4 * DIM], data_t[2][DIM], data_t[SEQ_LENGTH][DIM],
                data_t[SEQ_LENGTH][DIM], data_t[DIM][DIM], data_t[DIM][DIM], data_t[DIM][DIM], data_t[2][DIM], data_t[4 * DIM][DIM], data_t[DIM][4 * DIM], data_t[2][DIM], data_t[SEQ_LENGTH][DIM]);

static data_t in_gpt[SEQ_LENGTH][DIM], q_gpt[DIM][DIM], k_gpt[DIM][DIM], v_gpt[DIM][DIM], ln1[2][DIM], ff1_gpt[4 * DIM][DIM], ff2_gpt[DIM][4 * DIM], ln2[2][DIM], out_gpt[SEQ_LENGTH][DIM];
static data_t in_llama[SEQ_LENGTH][DIM], q_llama[DIM][DIM], k_llama[DIM][DIM], v_llama[DIM][DIM], rms1[2][DIM], ff1_llama[4 * DIM][DIM], ff2_llama[DIM][4 * DIM], rms2[2][DIM], out_llama[SEQ_LENGTH][DIM];

int main() {
    for (int d = 0; d < DIM; ++d) {
        ln1[0][d] = ln2[0][d] = rms1[0][d] = rms2[0][d] = 1;
        ln1[1][d] = ln2[1][d] = rms1[1][d] = rms2[1][d] = 0;
    }
    top(in_gpt, q_gpt, k_gpt, v_gpt, ln1, ff1_gpt, ff2_gpt, ln2, out_gpt,
        in_llama, q_llama, k_llama, v_llama, rms1, ff1_llama, ff2_llama, rms2, out_llama);
    int errors = 0;
    for (int s = 0; s < SEQ_LENGTH; ++s) {
        for (int d = 0; d < DIM; ++d) {
            if (std::fabs((double)out_gpt[s][d]) > 0.03125) ++errors;
            if (std::fabs((double)out_llama[s][d]) > 0.03125) ++errors;
        }
    }
    std::printf(errors ? "FAIL: Llama_GPT_module zero-reference mismatches=%d\n" : "PASS: Llama_GPT_module zero-reference self-check\n", errors);
    return errors ? 1 : 0;
}
