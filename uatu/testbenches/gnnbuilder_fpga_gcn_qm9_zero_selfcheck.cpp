#include <cmath>
#include <cstdio>
#include <ap_fixed.h>

typedef ap_fixed<32, 16> F_TYPE;
typedef ap_fixed<32, 16> W_TYPE;

extern void fpga_gcn_qm9_top(
    F_TYPE node_feature_table_input[600][11],
    int edge_list_input[600][2],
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
    W_TYPE gnn_convs_0_conv_bias_fixed_in[128],
    W_TYPE gnn_convs_0_conv_lin_weight_fixed_in[128][11],
    W_TYPE gnn_convs_1_conv_bias_fixed_in[128],
    W_TYPE gnn_convs_1_conv_lin_weight_fixed_in[128][128],
    W_TYPE gnn_convs_2_conv_bias_fixed_in[128],
    W_TYPE gnn_convs_2_conv_lin_weight_fixed_in[128][128],
    W_TYPE gnn_convs_3_conv_bias_fixed_in[128],
    W_TYPE gnn_convs_3_conv_lin_weight_fixed_in[128][128],
    W_TYPE gnn_convs_4_conv_bias_fixed_in[128],
    W_TYPE gnn_convs_4_conv_lin_weight_fixed_in[128][128],
    W_TYPE gnn_convs_5_conv_bias_fixed_in[64],
    W_TYPE gnn_convs_5_conv_lin_weight_fixed_in[64][128]);

static F_TYPE node_features[600][11];
static int edge_list[600][2];
static F_TYPE output[19];
static W_TYPE mlp0_w[64][192], mlp0_b[64];
static W_TYPE mlp1_w[64][64], mlp1_b[64];
static W_TYPE mlp2_w[64][64], mlp2_b[64];
static W_TYPE mlp3_w[64][64], mlp3_b[64];
static W_TYPE mlp4_w[19][64], mlp4_b[19];
static W_TYPE conv0_b[128], conv0_w[128][11];
static W_TYPE conv1_b[128], conv1_w[128][128];
static W_TYPE conv2_b[128], conv2_w[128][128];
static W_TYPE conv3_b[128], conv3_w[128][128];
static W_TYPE conv4_b[128], conv4_w[128][128];
static W_TYPE conv5_b[64], conv5_w[64][128];

int main() {
    for (int i = 0; i < 19; ++i) output[i] = (F_TYPE)1;

    fpga_gcn_qm9_top(
        node_features, edge_list, output, 1, 0, 1,
        mlp0_w, mlp0_b, mlp1_w, mlp1_b, mlp2_w, mlp2_b,
        mlp3_w, mlp3_b, mlp4_w, mlp4_b,
        conv0_b, conv0_w, conv1_b, conv1_w, conv2_b, conv2_w,
        conv3_b, conv3_w, conv4_b, conv4_w, conv5_b, conv5_w);

    int errors = 0;
    for (int i = 0; i < 19; ++i) {
        double got = (double)output[i];
        if (std::fabs(got) > 1e-6) {
            std::printf("mismatch[%d]: got=%f expected=0\n", i, got);
            ++errors;
        }
    }
    std::printf(errors ? "FAIL: fpga_gcn_qm9 zero self-check mismatches=%d\n"
                       : "PASS: fpga_gcn_qm9 zero self-check\n",
                errors);
    return errors ? 1 : 0;
}
