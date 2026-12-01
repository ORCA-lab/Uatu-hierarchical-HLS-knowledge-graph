#include <cmath>
#include <cstdio>
#include <ap_fixed.h>

#define WEIGHT_LAYER1_INPUTDIM 67
#define WEIGHT_LAYER1_OUTPUTDIM 122
#define TIME_STEP 10
#define NUM_NODE 3783
#define SUB_GRAPH_NODE_NUM 600
#define SUB_GRAPH_EDGE_NUM 1800

typedef ap_fixed<32, 10> FM_TYPE;
typedef ap_fixed<32, 10> WT_TYPE;

void DGNN_booster_evolveGCN(
    int edge_list_in[TIME_STEP][SUB_GRAPH_EDGE_NUM * 2],
    int node_number_time[TIME_STEP],
    int edge_number_time[TIME_STEP],
    int neighborhood_ref_table_time[TIME_STEP][NUM_NODE],
    int neighborhood_reverse_ref_table_time[TIME_STEP][SUB_GRAPH_NODE_NUM],
    WT_TYPE gnn_layer_1_weight_fixed[WEIGHT_LAYER1_INPUTDIM * WEIGHT_LAYER1_OUTPUTDIM],
    WT_TYPE rnn_update_weight_W_fixed[WEIGHT_LAYER1_INPUTDIM * WEIGHT_LAYER1_INPUTDIM],
    WT_TYPE rnn_update_weight_U_fixed[WEIGHT_LAYER1_INPUTDIM * WEIGHT_LAYER1_INPUTDIM],
    WT_TYPE rnn_update_bias_fixed[WEIGHT_LAYER1_INPUTDIM * WEIGHT_LAYER1_OUTPUTDIM],
    WT_TYPE rnn_reset_weight_W_fixed[WEIGHT_LAYER1_INPUTDIM * WEIGHT_LAYER1_INPUTDIM],
    WT_TYPE rnn_reset_weight_U_fixed[WEIGHT_LAYER1_INPUTDIM * WEIGHT_LAYER1_INPUTDIM],
    WT_TYPE rnn_reset_bias_fixed[WEIGHT_LAYER1_INPUTDIM * WEIGHT_LAYER1_OUTPUTDIM],
    WT_TYPE rnn_htilda_weight_W_fixed[WEIGHT_LAYER1_INPUTDIM * WEIGHT_LAYER1_INPUTDIM],
    WT_TYPE rnn_htilda_weight_U_fixed[WEIGHT_LAYER1_INPUTDIM * WEIGHT_LAYER1_INPUTDIM],
    WT_TYPE rnn_htilda_bias_fixed[WEIGHT_LAYER1_INPUTDIM * WEIGHT_LAYER1_OUTPUTDIM],
    FM_TYPE node_embedding_fixed[TIME_STEP * SUB_GRAPH_NODE_NUM * WEIGHT_LAYER1_INPUTDIM],
    FM_TYPE edge_attr_in_fixed[TIME_STEP * SUB_GRAPH_EDGE_NUM * WEIGHT_LAYER1_INPUTDIM],
    FM_TYPE output_fixed[SUB_GRAPH_NODE_NUM * WEIGHT_LAYER1_OUTPUTDIM],
    int step[100]);

static int edge_list_in[TIME_STEP][SUB_GRAPH_EDGE_NUM * 2];
static int node_number_time[TIME_STEP];
static int edge_number_time[TIME_STEP];
static int neighborhood_ref_table_time[TIME_STEP][NUM_NODE];
static int neighborhood_reverse_ref_table_time[TIME_STEP][SUB_GRAPH_NODE_NUM];
static WT_TYPE gnn_layer_1_weight[WEIGHT_LAYER1_INPUTDIM * WEIGHT_LAYER1_OUTPUTDIM];
static WT_TYPE rnn_update_w[WEIGHT_LAYER1_INPUTDIM * WEIGHT_LAYER1_INPUTDIM];
static WT_TYPE rnn_update_u[WEIGHT_LAYER1_INPUTDIM * WEIGHT_LAYER1_INPUTDIM];
static WT_TYPE rnn_update_b[WEIGHT_LAYER1_INPUTDIM * WEIGHT_LAYER1_OUTPUTDIM];
static WT_TYPE rnn_reset_w[WEIGHT_LAYER1_INPUTDIM * WEIGHT_LAYER1_INPUTDIM];
static WT_TYPE rnn_reset_u[WEIGHT_LAYER1_INPUTDIM * WEIGHT_LAYER1_INPUTDIM];
static WT_TYPE rnn_reset_b[WEIGHT_LAYER1_INPUTDIM * WEIGHT_LAYER1_OUTPUTDIM];
static WT_TYPE rnn_htilda_w[WEIGHT_LAYER1_INPUTDIM * WEIGHT_LAYER1_INPUTDIM];
static WT_TYPE rnn_htilda_u[WEIGHT_LAYER1_INPUTDIM * WEIGHT_LAYER1_INPUTDIM];
static WT_TYPE rnn_htilda_b[WEIGHT_LAYER1_INPUTDIM * WEIGHT_LAYER1_OUTPUTDIM];
static FM_TYPE node_embedding[TIME_STEP * SUB_GRAPH_NODE_NUM * WEIGHT_LAYER1_INPUTDIM];
static FM_TYPE edge_attr[TIME_STEP * SUB_GRAPH_EDGE_NUM * WEIGHT_LAYER1_INPUTDIM];
static FM_TYPE output[SUB_GRAPH_NODE_NUM * WEIGHT_LAYER1_OUTPUTDIM];
static int step[100];

int main() {
    node_number_time[0] = 1;
    edge_number_time[0] = 0;
    neighborhood_ref_table_time[0][0] = 0;
    neighborhood_reverse_ref_table_time[0][0] = 0;
    step[0] = 1;
    for (int i = 0; i < SUB_GRAPH_NODE_NUM * WEIGHT_LAYER1_OUTPUTDIM; ++i) {
        output[i] = (FM_TYPE)1;
    }

    DGNN_booster_evolveGCN(
        edge_list_in,
        node_number_time,
        edge_number_time,
        neighborhood_ref_table_time,
        neighborhood_reverse_ref_table_time,
        gnn_layer_1_weight,
        rnn_update_w,
        rnn_update_u,
        rnn_update_b,
        rnn_reset_w,
        rnn_reset_u,
        rnn_reset_b,
        rnn_htilda_w,
        rnn_htilda_u,
        rnn_htilda_b,
        node_embedding,
        edge_attr,
        output,
        step);

    int errors = 0;
    for (int i = 0; i < WEIGHT_LAYER1_OUTPUTDIM; ++i) {
        const double got = (double)output[i];
        if (!std::isfinite(got) || std::fabs(got) > 1e-6) {
            std::printf("mismatch[%d]: got=%f expected=0\n", i, got);
            ++errors;
        }
    }
    std::printf(errors ? "FAIL: DGNN_booster_evolveGCN zero self-check mismatches=%d\n"
                       : "PASS: DGNN_booster_evolveGCN zero self-check\n",
                errors);
    return errors ? 1 : 0;
}
