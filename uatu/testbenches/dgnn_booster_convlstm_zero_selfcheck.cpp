#include <cmath>
#include <cstdio>
#include <ap_fixed.h>

#define NUM_NODE 3783
#define SUB_GRAPH_EDGE_NUM 1800
#define INPUTDIM 67
#define OUTPUTDIM 67

typedef ap_fixed<32, 10> FM_TYPE;
typedef ap_fixed<32, 10> WT_TYPE;

void DGNN_Booster_convLSTM(
    int edge_list_in[SUB_GRAPH_EDGE_NUM * 2],
    int node_number_time[192],
    int edge_number_time[192],
    WT_TYPE gnn_update_weight_W_fixed[INPUTDIM * OUTPUTDIM],
    WT_TYPE gnn_update_weight_U_fixed[INPUTDIM * OUTPUTDIM],
    WT_TYPE gnn_update_weight_bias_fixed[OUTPUTDIM],
    WT_TYPE gnn_reset_weight_W_fixed[INPUTDIM * OUTPUTDIM],
    WT_TYPE gnn_reset_weight_U_fixed[INPUTDIM * OUTPUTDIM],
    WT_TYPE gnn_reset_weight_bias_fixed[OUTPUTDIM],
    WT_TYPE gnn_htilda_weight_W_fixed[INPUTDIM * OUTPUTDIM],
    WT_TYPE gnn_htilda_weight_U_fixed[INPUTDIM * OUTPUTDIM],
    WT_TYPE gnn_htilda_weight_bias_fixed[OUTPUTDIM],
    WT_TYPE gnn_output_weight_W_fixed[INPUTDIM * OUTPUTDIM],
    WT_TYPE gnn_output_weight_U_fixed[INPUTDIM * OUTPUTDIM],
    WT_TYPE gnn_output_weight_bias_fixed[OUTPUTDIM],
    FM_TYPE node_embedding_fixed[NUM_NODE * INPUTDIM],
    FM_TYPE cell_table_fixed[NUM_NODE * INPUTDIM],
    FM_TYPE edge_attr_in_fixed[SUB_GRAPH_EDGE_NUM * INPUTDIM],
    int neighborhood_ref_table_time[NUM_NODE],
    int neighborhood_inverse_ref_table_time[578],
    int time[100]);

static int edge_list[SUB_GRAPH_EDGE_NUM * 2];
static int node_number_time[192];
static int edge_number_time[192];
static WT_TYPE update_w[INPUTDIM * OUTPUTDIM];
static WT_TYPE update_u[INPUTDIM * OUTPUTDIM];
static WT_TYPE update_b[OUTPUTDIM];
static WT_TYPE reset_w[INPUTDIM * OUTPUTDIM];
static WT_TYPE reset_u[INPUTDIM * OUTPUTDIM];
static WT_TYPE reset_b[OUTPUTDIM];
static WT_TYPE htilda_w[INPUTDIM * OUTPUTDIM];
static WT_TYPE htilda_u[INPUTDIM * OUTPUTDIM];
static WT_TYPE htilda_b[OUTPUTDIM];
static WT_TYPE output_w[INPUTDIM * OUTPUTDIM];
static WT_TYPE output_u[INPUTDIM * OUTPUTDIM];
static WT_TYPE output_b[OUTPUTDIM];
static FM_TYPE node_embedding[NUM_NODE * INPUTDIM];
static FM_TYPE cell_table[NUM_NODE * INPUTDIM];
static FM_TYPE edge_attr[SUB_GRAPH_EDGE_NUM * INPUTDIM];
static int neighborhood_ref_table[NUM_NODE];
static int neighborhood_inverse_ref_table[578];
static int time_arg[100];

int main() {
    node_number_time[0] = 1;
    edge_number_time[0] = 0;
    neighborhood_ref_table[0] = 0;
    neighborhood_inverse_ref_table[0] = 0;
    time_arg[0] = 0;
    for (int i = 0; i < INPUTDIM; ++i) {
        node_embedding[i] = (FM_TYPE)1;
        cell_table[i] = (FM_TYPE)1;
    }

    DGNN_Booster_convLSTM(
        edge_list,
        node_number_time,
        edge_number_time,
        update_w,
        update_u,
        update_b,
        reset_w,
        reset_u,
        reset_b,
        htilda_w,
        htilda_u,
        htilda_b,
        output_w,
        output_u,
        output_b,
        node_embedding,
        cell_table,
        edge_attr,
        neighborhood_ref_table,
        neighborhood_inverse_ref_table,
        time_arg);

    int errors = 0;
    const double expected_node = 0.5 * std::tanh(0.5);
    const double expected_cell = 0.5;
    for (int i = 0; i < OUTPUTDIM; ++i) {
        const double node_got = (double)node_embedding[i];
        const double cell_got = (double)cell_table[i];
        if (!std::isfinite(node_got) || std::fabs(node_got - expected_node) > 1e-4) {
            std::printf("node mismatch[%d]: got=%f expected=%f\n", i, node_got, expected_node);
            ++errors;
        }
        if (!std::isfinite(cell_got) || std::fabs(cell_got - expected_cell) > 1e-6) {
            std::printf("cell mismatch[%d]: got=%f expected=%f\n", i, cell_got, expected_cell);
            ++errors;
        }
    }
    std::printf(errors ? "FAIL: DGNN_Booster_convLSTM zero self-check mismatches=%d\n"
                       : "PASS: DGNN_Booster_convLSTM zero self-check\n",
                errors);
    return errors ? 1 : 0;
}
