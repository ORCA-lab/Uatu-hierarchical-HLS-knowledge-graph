#include <cmath>
#include <cstdio>
#include <ap_fixed.h>

typedef ap_fixed<32, 16> F_TYPE;
typedef ap_fixed<32, 16> W_TYPE;

extern "C" void fpga_gin_qm9_top(
    F_TYPE node_feature_table_input[300][11],
    int edge_list_input[300][2],
    F_TYPE model_output[19],
    int num_of_nodes,
    int num_of_edges,
    int copy_parameters_flag,
    W_TYPE mlp_head_linear_layers_0_weight_fixed_in[64][192],
    W_TYPE mlp_head_linear_layers_0_bias_fixed_in[64],
    W_TYPE mlp_head_linear_layers_1_weight_fixed_in[64][64],
    W_TYPE mlp_head_linear_layers_1_bias_fixed_in[64],
    W_TYPE gnn_convs_0_mlp_linear_0_weight_fixed_in[64][11],
    W_TYPE gnn_convs_0_mlp_linear_0_bias_fixed_in[64],
    W_TYPE gnn_convs_0_mlp_linear_1_weight_fixed_in[64][64],
    W_TYPE gnn_convs_0_mlp_linear_1_bias_fixed_in[64],
    W_TYPE gnn_convs_1_mlp_linear_0_weight_fixed_in[64][64],
    W_TYPE gnn_convs_1_mlp_linear_0_bias_fixed_in[64],
    W_TYPE gnn_convs_1_mlp_linear_1_weight_fixed_in[64][64],
    W_TYPE gnn_convs_1_mlp_linear_1_bias_fixed_in[64],
    W_TYPE gnn_convs_2_mlp_linear_0_weight_fixed_in[64][64],
    W_TYPE gnn_convs_2_mlp_linear_0_bias_fixed_in[64],
    W_TYPE gnn_convs_2_mlp_linear_1_weight_fixed_in[64][64],
    W_TYPE gnn_convs_2_mlp_linear_1_bias_fixed_in[64]);

static F_TYPE node_features[300][11];
static int edge_list[300][2];
static F_TYPE output[19];
static W_TYPE mlp0_w[64][192], mlp0_b[64];
static W_TYPE mlp1_w[64][64], mlp1_b[64];
static W_TYPE gin0_l0_w[64][11], gin0_l0_b[64];
static W_TYPE gin0_l1_w[64][64], gin0_l1_b[64];
static W_TYPE gin1_l0_w[64][64], gin1_l0_b[64];
static W_TYPE gin1_l1_w[64][64], gin1_l1_b[64];
static W_TYPE gin2_l0_w[64][64], gin2_l0_b[64];
static W_TYPE gin2_l1_w[64][64], gin2_l1_b[64];

int main() {
    for (int i = 0; i < 19; ++i) output[i] = (F_TYPE)1;

    fpga_gin_qm9_top(
        node_features, edge_list, output, 1, 0, 1,
        mlp0_w, mlp0_b, mlp1_w, mlp1_b,
        gin0_l0_w, gin0_l0_b, gin0_l1_w, gin0_l1_b,
        gin1_l0_w, gin1_l0_b, gin1_l1_w, gin1_l1_b,
        gin2_l0_w, gin2_l0_b, gin2_l1_w, gin2_l1_b);

    int errors = 0;
    for (int i = 0; i < 19; ++i) {
        double got = (double)output[i];
        if (std::fabs(got) > 1e-6) {
            std::printf("mismatch[%d]: got=%f expected=0\n", i, got);
            ++errors;
        }
    }
    std::printf(errors ? "FAIL: fpga_gin_qm9 zero self-check mismatches=%d\n"
                       : "PASS: fpga_gin_qm9 zero self-check\n",
                errors);
    return errors ? 1 : 0;
}
