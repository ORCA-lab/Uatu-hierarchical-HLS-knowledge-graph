#include <cmath>
#include <cstdio>
#include <ap_fixed.h>

typedef ap_fixed<32, 16> F_TYPE;
typedef ap_fixed<32, 16> W_TYPE;

extern "C" void fpga_pna_qm9_top(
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
    W_TYPE mlp_head_linear_layers_2_weight_fixed_in[64][64],
    W_TYPE mlp_head_linear_layers_2_bias_fixed_in[64],
    W_TYPE mlp_head_linear_layers_3_weight_fixed_in[64][64],
    W_TYPE mlp_head_linear_layers_3_bias_fixed_in[64],
    W_TYPE mlp_head_linear_layers_4_weight_fixed_in[19][64],
    W_TYPE mlp_head_linear_layers_4_bias_fixed_in[19],
    W_TYPE gnn_convs_0_conv_pre_nns_0_0_weight_fixed_in[11][22],
    W_TYPE gnn_convs_0_conv_pre_nns_0_0_bias_fixed_in[11],
    W_TYPE gnn_convs_0_conv_post_nns_0_0_weight_fixed_in[128][143],
    W_TYPE gnn_convs_0_conv_post_nns_0_0_bias_fixed_in[128],
    W_TYPE gnn_convs_0_conv_lin_weight_fixed_in[128][128],
    W_TYPE gnn_convs_0_conv_lin_bias_fixed_in[128],
    W_TYPE gnn_convs_1_conv_pre_nns_0_0_weight_fixed_in[128][256],
    W_TYPE gnn_convs_1_conv_pre_nns_0_0_bias_fixed_in[128],
    W_TYPE gnn_convs_1_conv_post_nns_0_0_weight_fixed_in[64][1664],
    W_TYPE gnn_convs_1_conv_post_nns_0_0_bias_fixed_in[64],
    W_TYPE gnn_convs_1_conv_lin_weight_fixed_in[64][64],
    W_TYPE gnn_convs_1_conv_lin_bias_fixed_in[64]);

static F_TYPE node_features[300][11];
static int edge_list[300][2];
static F_TYPE output[19];
static W_TYPE mlp0_w[64][192], mlp0_b[64];
static W_TYPE mlp1_w[64][64], mlp1_b[64];
static W_TYPE mlp2_w[64][64], mlp2_b[64];
static W_TYPE mlp3_w[64][64], mlp3_b[64];
static W_TYPE mlp4_w[19][64], mlp4_b[19];
static W_TYPE pna0_pre_w[11][22], pna0_pre_b[11];
static W_TYPE pna0_post_w[128][143], pna0_post_b[128];
static W_TYPE pna0_lin_w[128][128], pna0_lin_b[128];
static W_TYPE pna1_pre_w[128][256], pna1_pre_b[128];
static W_TYPE pna1_post_w[64][1664], pna1_post_b[64];
static W_TYPE pna1_lin_w[64][64], pna1_lin_b[64];

int main() {
    for (int i = 0; i < 19; ++i) output[i] = (F_TYPE)1;
    edge_list[0][0] = 0;
    edge_list[0][1] = 0;

    fpga_pna_qm9_top(
        node_features, edge_list, output, 1, 1, 1,
        mlp0_w, mlp0_b, mlp1_w, mlp1_b, mlp2_w, mlp2_b,
        mlp3_w, mlp3_b, mlp4_w, mlp4_b,
        pna0_pre_w, pna0_pre_b, pna0_post_w, pna0_post_b,
        pna0_lin_w, pna0_lin_b, pna1_pre_w, pna1_pre_b,
        pna1_post_w, pna1_post_b, pna1_lin_w, pna1_lin_b);

    int errors = 0;
    for (int i = 0; i < 19; ++i) {
        double got = (double)output[i];
        if (std::fabs(got) > 1e-6) {
            std::printf("mismatch[%d]: got=%f expected=0\n", i, got);
            ++errors;
        }
    }
    std::printf(errors ? "FAIL: fpga_pna_qm9 zero self-check mismatches=%d\n"
                       : "PASS: fpga_pna_qm9 zero self-check\n",
                errors);
    return errors ? 1 : 0;
}
