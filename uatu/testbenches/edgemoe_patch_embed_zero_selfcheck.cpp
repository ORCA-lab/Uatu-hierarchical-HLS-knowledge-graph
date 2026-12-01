#include <cmath>
#include <cstdio>

#include "include/kernel.hpp"

static image_t images[1];
static patch_blocks_t x[1];
static patch_blocks_t tmp1;
static patch_blocks_t tmp2;
static patch_blocks_t tmp3;
static patch_blocks_t tmp4;
static fm_block_t tmp_hidden[NUM_PATCHES * ceildiv(max(VIT_HIDDEN_DIM, EXPERT_HIDDEN_DIM), FEATURE_BLOCK_SIZE)];
static qxk_out_t attn;
static softmax_info_t attn_softmax_info;
static wt_patch_embed_t patch_embed_weights[FEATURE_DIM][INPUT_CHANNELS][PATCH_HEIGHT][PATCH_WIDTH];
static wt_bias_t patch_embed_bias[FEATURE_DIM];
static patch_blocks_t pos_embed;
static wt_linear_t attn_weights[NUM_LAYERS][NUM_ATTN_LINEAR][FEATURE_DIM][FEATURE_DIM];
static wt_attn_bias_t attn_bias[NUM_LAYERS][NUM_ATTN_LINEAR][FEATURE_DIM];
static wt_linear_t moe_w_gate[max(NUM_LAYERS / 2, 1U)][NUM_EXPERTS][FEATURE_DIM];
static wt_linear_t moe_weights_l1[max(NUM_LAYERS / 2, 1U)][NUM_EXPERTS][EXPERT_HIDDEN_DIM][FEATURE_DIM];
static wt_bias_t moe_bias_l1[max(NUM_LAYERS / 2, 1U)][NUM_EXPERTS][EXPERT_HIDDEN_DIM];
static wt_linear_t moe_weights_l2[max(NUM_LAYERS / 2, 1U)][NUM_EXPERTS][FEATURE_DIM][EXPERT_HIDDEN_DIM];
static wt_bias_t moe_bias_l2[max(NUM_LAYERS / 2, 1U)][NUM_EXPERTS][FEATURE_DIM];
static wt_linear_t vit_weights_l1[max((NUM_LAYERS + 1) / 2, 1U)][VIT_HIDDEN_DIM][FEATURE_DIM];
static wt_bias_t vit_bias_l1[max((NUM_LAYERS + 1) / 2, 1U)][VIT_HIDDEN_DIM];
static wt_linear_t vit_weights_l2[max((NUM_LAYERS + 1) / 2, 1U)][FEATURE_DIM][VIT_HIDDEN_DIM];
static wt_bias_t vit_bias_l2[max((NUM_LAYERS + 1) / 2, 1U)][FEATURE_DIM];
static wt_norm_t norm_weights[NUM_LAYERS][NUM_LAYER_NORMS][FEATURE_DIM];
static wt_bias_t norm_bias[NUM_LAYERS][NUM_LAYER_NORMS][FEATURE_DIM];

int main() {
    images[0][0][0][0] = (pixel_t)0.5;
    for (unsigned int patch = 0; patch < NUM_PATCHES; ++patch) {
        for (unsigned int block = 0; block < NUM_FEATURE_BLOCKS; ++block) {
            for (unsigned int offset = 0; offset < FEATURE_BLOCK_SIZE; ++offset) {
                x[0][patch][block][offset] = (fm_t)1;
            }
        }
    }

    ViT_compute(
        1,
        true,
        images,
        x,
        tmp1,
        tmp2,
        tmp3,
        tmp4,
        tmp_hidden,
        attn,
        attn_softmax_info,
        patch_embed_weights,
        patch_embed_bias,
        pos_embed,
        attn_weights,
        attn_bias,
        moe_w_gate,
        moe_weights_l1,
        moe_bias_l1,
        moe_weights_l2,
        moe_bias_l2,
        vit_weights_l1,
        vit_bias_l1,
        vit_weights_l2,
        vit_bias_l2,
        norm_weights,
        norm_bias,
        256);

    int errors = 0;
    for (unsigned int patch = 0; patch < NUM_PATCHES; ++patch) {
        for (unsigned int block = 0; block < NUM_FEATURE_BLOCKS; ++block) {
            for (unsigned int offset = 0; offset < FEATURE_BLOCK_SIZE; ++offset) {
                const double got = (double)x[0][patch][block][offset];
                if (!std::isfinite(got) || std::fabs(got) > 1e-6) {
                    if (errors < 16) {
                        std::printf(
                            "mismatch patch=%u block=%u offset=%u got=%f expected=0\n",
                            patch,
                            block,
                            offset,
                            got);
                    }
                    ++errors;
                }
            }
        }
    }
    std::printf(errors ? "FAIL: Edge-MoE patch-embed zero self-check mismatches=%d\n"
                       : "PASS: Edge-MoE patch-embed zero self-check\n",
                errors);
    return errors ? 1 : 0;
}
