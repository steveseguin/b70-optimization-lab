/* SPDX-License-Identifier: MIT-0 */
/*
 * plateautree_gdn.c — Pure ISO C99, zero-heap reference oracle and simulator
 * for Arcane K8 (PlateauTree MoE pruner + B<=3..4 Wide-MTP gate +
 * CONF_GATE=0.85 hysteresis + 257-float GDN checkpoint/rollback/replay ring).
 */
#include "plateautree_gdn.h"

#include <limits.h>
#include <string.h>

/* =========================================================================
 * Internal Bit / Endian / IEEE 754 Helpers (zero libm, strict-aliasing safe)
 * ========================================================================= */
static uint32_t ptg_f32_to_u32(float x)
{
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static float ptg_u32_to_f32(uint32_t u)
{
    float x = 0.0f;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static uint64_t ptg_f64_to_u64(double x)
{
    uint64_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

bool ptg_f32_is_finite(float x)
{
    uint32_t u = ptg_f32_to_u32(x);
    return ((u >> 23) & 0xFFu) != 0xFFu;
}

bool ptg_f64_is_finite(double x)
{
    uint64_t u = ptg_f64_to_u64(x);
    return ((u >> 52) & 0x7FFu) != 0x7FFu;
}

static void ptg_put_le32(uint8_t *dst, uint32_t v)
{
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t ptg_get_le32(const uint8_t *src)
{
    return ((uint32_t)src[0])
         | ((uint32_t)src[1] << 8)
         | ((uint32_t)src[2] << 16)
         | ((uint32_t)src[3] << 24);
}

static void ptg_put_le64(uint8_t *dst, uint64_t v)
{
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
    dst[4] = (uint8_t)((v >> 32) & 0xFFu);
    dst[5] = (uint8_t)((v >> 40) & 0xFFu);
    dst[6] = (uint8_t)((v >> 48) & 0xFFu);
    dst[7] = (uint8_t)((v >> 56) & 0xFFu);
}

static uint64_t ptg_get_le64(const uint8_t *src)
{
    return ((uint64_t)src[0])
         | ((uint64_t)src[1] << 8)
         | ((uint64_t)src[2] << 16)
         | ((uint64_t)src[3] << 24)
         | ((uint64_t)src[4] << 32)
         | ((uint64_t)src[5] << 40)
         | ((uint64_t)src[6] << 48)
         | ((uint64_t)src[7] << 56);
}

const char *ptg_status_str(ptg_status_t st)
{
    switch (st) {
    case PTG_OK:                return "OK";
    case PTG_ERR_INVALID_ARG:   return "ERR_INVALID_ARG";
    case PTG_ERR_RANGE:         return "ERR_RANGE";
    case PTG_ERR_OVERFLOW:      return "ERR_OVERFLOW";
    case PTG_ERR_NON_FINITE:    return "ERR_NON_FINITE";
    case PTG_ERR_TREE_TOPOLOGY: return "ERR_TREE_TOPOLOGY";
    case PTG_ERR_TREE_CYCLE:    return "ERR_TREE_CYCLE";
    case PTG_ERR_TREE_DEPTH:    return "ERR_TREE_DEPTH";
    case PTG_ERR_TREE_EXPERT_ID:return "ERR_TREE_EXPERT_ID";
    case PTG_ERR_TREE_BUDGET:   return "ERR_TREE_BUDGET";
    case PTG_ERR_TREE_SCORE:    return "ERR_TREE_SCORE";
    case PTG_ERR_TRUNCATED:     return "ERR_TRUNCATED";
    case PTG_ERR_BAD_MAGIC:     return "ERR_BAD_MAGIC";
    case PTG_ERR_BAD_VERSION:   return "ERR_BAD_VERSION";
    case PTG_ERR_BAD_HEADER:    return "ERR_BAD_HEADER";
    case PTG_ERR_BAD_HDR_CRC:   return "ERR_BAD_HDR_CRC";
    case PTG_ERR_BAD_CRC32C:    return "ERR_BAD_CRC32C";
    case PTG_ERR_BAD_FNV64:     return "ERR_BAD_FNV64";
    case PTG_ERR_ABA_MISMATCH:  return "ERR_ABA_MISMATCH";
    case PTG_ERR_GEN_EXHAUSTED: return "ERR_GEN_EXHAUSTED";
    default:                    return "ERR_UNKNOWN";
    }
}

/* =========================================================================
 * Castagnoli CRC-32C (poly 0x82F63B78u) & FNV-1a 64-bit
 * ========================================================================= */
uint32_t ptg_crc32c(const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    size_t i;
    int b;

    if (p == NULL) {
        return 0u;
    }
    for (i = 0u; i < len; ++i) {
        crc ^= (uint32_t)p[i];
        for (b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1) ^ (0x82F63B78u & mask);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

uint64_t ptg_fnv1a64(const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 0xCBF29CE484222325ULL;
    size_t i;

    if (p == NULL) {
        return h;
    }
    for (i = 0u; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 0x100000001B3ULL;
    }
    return h;
}

/* =========================================================================
 * 1. PlateauTree MoE Expert-Fanout Tree Pruner
 * ========================================================================= */
typedef struct ptg_expert_set {
    uint64_t words[PTG_EXPERT_BITSET_WORDS];
    uint32_t count;
} ptg_expert_set_t;

static void ptg_eset_clear(ptg_expert_set_t *s)
{
    memset(s, 0, sizeof(*s));
}

static bool ptg_eset_has(const ptg_expert_set_t *s, uint32_t eid)
{
    return (s->words[eid >> 6] & (1ULL << (eid & 63u))) != 0ULL;
}

static void ptg_eset_add(ptg_expert_set_t *s, uint32_t eid)
{
    uint32_t w = eid >> 6;
    uint64_t bit = 1ULL << (eid & 63u);
    if ((s->words[w] & bit) == 0ULL) {
        s->words[w] |= bit;
        s->count += 1u;
    }
}

static uint32_t ptg_eset_delta(const ptg_expert_set_t *s,
                               const ptg_tree_node_t *node)
{
    ptg_expert_set_t seen_local;
    uint32_t delta = 0u;
    uint32_t e;

    memset(&seen_local, 0, sizeof(seen_local));
    for (e = 0u; e < (uint32_t)node->n_experts; ++e) {
        uint32_t eid = (uint32_t)node->experts[e];
        if (!ptg_eset_has(s, eid) && !ptg_eset_has(&seen_local, eid)) {
            ptg_eset_add(&seen_local, eid);
            delta += 1u;
        }
    }
    return delta;
}

static void ptg_eset_add_node(ptg_expert_set_t *s, const ptg_tree_node_t *node)
{
    uint32_t e;
    for (e = 0u; e < (uint32_t)node->n_experts; ++e) {
        ptg_eset_add(s, (uint32_t)node->experts[e]);
    }
}

static double ptg_eval_step_cost(const ptg_moe_cost_params_t *c,
                                 uint32_t rows,
                                 uint32_t unique_experts)
{
    uint32_t tiles = 0u;
    if (c->tile_align > 0u) {
        uint32_t rem = rows % c->tile_align;
        tiles = (rows / c->tile_align) + ((rem != 0u) ? 1u : 0u);
    }
    return c->c_base
         + c->c_expert * (double)unique_experts
         + c->c_token * (double)rows
         + c->c_tile * (double)tiles;
}

void ptg_tree_cfg_default_qwen4(ptg_tree_cfg_t *cfg, uint32_t unique_expert_cap)
{
    if (cfg == NULL) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    /* Qwen4-35B-A3B geometry: E=256, k=8 (+1 shared accounted in c_base). */
    cfg->num_experts = 256u;
    cfg->max_experts_per_token = 8u;
    cfg->max_depth = 8u;
    cfg->unique_expert_cap = unique_expert_cap;
    cfg->max_kept_nodes = PTG_MAX_NODES;
    cfg->policy = PTG_TREE_POLICY_AUTO;
    cfg->use_caller_score = false;
    cfg->enforce_speedup_guard = true;
    cfg->require_monotone_scores = false;
    cfg->min_speedup_ratio = 1.0;

    /* [MODEL_ASSUMPTION] Synthetic MoE step-cost parameters calibrated so
     * ~2.3x expert fanout (e.g. 8 -> 18.4 experts) raises step cost ~+41.8%,
     * mirroring PlateauTree's Qwen4-35B-A3B MoE fanout regression regime. */
    cfg->cost.c_base = 1.00;
    cfg->cost.c_expert = 0.25;
    cfg->cost.c_token = 0.04;
    cfg->cost.c_tile = 0.08;
    cfg->cost.tile_align = 64u;
}

static ptg_status_t ptg_validate_tree_cfg(const ptg_tree_cfg_t *cfg)
{
    if (cfg == NULL) {
        return PTG_ERR_INVALID_ARG;
    }
    if (cfg->num_experts == 0u || cfg->num_experts > PTG_MAX_EXPERTS) {
        return PTG_ERR_RANGE;
    }
    if (cfg->max_experts_per_token == 0u ||
        cfg->max_experts_per_token > PTG_MAX_TOPK_EXPERTS) {
        return PTG_ERR_RANGE;
    }
    if (cfg->max_depth > PTG_MAX_DEPTH) {
        return PTG_ERR_RANGE;
    }
    if (cfg->unique_expert_cap == 0u ||
        cfg->unique_expert_cap > cfg->num_experts) {
        return PTG_ERR_RANGE;
    }
    if (cfg->max_kept_nodes == 0u || cfg->max_kept_nodes > PTG_MAX_NODES) {
        return PTG_ERR_RANGE;
    }
    if (cfg->policy != PTG_TREE_POLICY_AUTO &&
        cfg->policy != PTG_TREE_POLICY_TREE_CAP &&
        cfg->policy != PTG_TREE_POLICY_LINEAR_ONLY) {
        return PTG_ERR_INVALID_ARG;
    }
    if (!ptg_f64_is_finite(cfg->min_speedup_ratio) ||
        cfg->min_speedup_ratio < 0.0) {
        return PTG_ERR_NON_FINITE;
    }
    if (cfg->enforce_speedup_guard && cfg->min_speedup_ratio < 1.0) {
        return PTG_ERR_RANGE;
    }
    if (!ptg_f64_is_finite(cfg->cost.c_base) ||
        !ptg_f64_is_finite(cfg->cost.c_expert) ||
        !ptg_f64_is_finite(cfg->cost.c_token) ||
        !ptg_f64_is_finite(cfg->cost.c_tile)) {
        return PTG_ERR_NON_FINITE;
    }
    if (cfg->cost.c_base < 0.0 || cfg->cost.c_expert < 0.0 ||
        cfg->cost.c_token < 0.0 || cfg->cost.c_tile < 0.0) {
        return PTG_ERR_RANGE;
    }
    if (cfg->cost.tile_align > 1024u) {
        return PTG_ERR_RANGE;
    }
    return PTG_OK;
}

ptg_status_t ptg_tree_validate(const ptg_tree_node_t *nodes,
                               uint32_t n_nodes,
                               const ptg_tree_cfg_t *cfg)
{
    ptg_status_t st;
    uint32_t i;
    uint32_t e;

    st = ptg_validate_tree_cfg(cfg);
    if (st != PTG_OK) {
        return st;
    }
    if (nodes == NULL || n_nodes == 0u) {
        return PTG_ERR_INVALID_ARG;
    }
    if (n_nodes > PTG_MAX_NODES) {
        return PTG_ERR_OVERFLOW;
    }

    for (i = 0u; i < n_nodes; ++i) {
        const ptg_tree_node_t *nd = &nodes[i];
        int32_t p = nd->parent_idx;

        if (!ptg_f32_is_finite(nd->marginal_prob) ||
            !ptg_f32_is_finite(nd->score)) {
            return PTG_ERR_NON_FINITE;
        }
        if (nd->marginal_prob < 0.0f || nd->marginal_prob > 1.0f ||
            nd->score < 0.0f) {
            return PTG_ERR_TREE_SCORE;
        }

        if (i == 0u) {
            if (p != -1) {
                return PTG_ERR_TREE_TOPOLOGY;
            }
            if (nd->depth != 0u) {
                return PTG_ERR_TREE_DEPTH;
            }
        } else {
            int32_t cur;
            uint32_t hops;

            if (p == (int32_t)i) {
                return PTG_ERR_TREE_CYCLE;
            }
            if (p < 0) {
                return PTG_ERR_TREE_TOPOLOGY; /* orphan or second root */
            }
            if ((uint32_t)p >= n_nodes) {
                return PTG_ERR_TREE_TOPOLOGY; /* out-of-range parent */
            }
            if (p > (int32_t)i) {
                /* Forward reference violates parent-before-child invariant
                 * (may also participate in a cycle). */
                cur = p;
                for (hops = 0u; hops <= n_nodes; ++hops) {
                    if (cur == (int32_t)i) {
                        return PTG_ERR_TREE_CYCLE;
                    }
                    if (cur < 0 || (uint32_t)cur >= n_nodes) {
                        break;
                    }
                    cur = nodes[cur].parent_idx;
                }
                return PTG_ERR_TREE_TOPOLOGY;
            }

            if (nd->depth != (uint16_t)(nodes[p].depth + 1u) ||
                nd->depth > cfg->max_depth) {
                return PTG_ERR_TREE_DEPTH;
            }
            if (cfg->require_monotone_scores && nd->score > nodes[p].score) {
                return PTG_ERR_TREE_SCORE;
            }
        }

        if ((uint32_t)nd->n_experts > cfg->max_experts_per_token ||
            (uint32_t)nd->n_experts > PTG_MAX_TOPK_EXPERTS) {
            return PTG_ERR_TREE_EXPERT_ID;
        }
        for (e = 0u; e < (uint32_t)nd->n_experts; ++e) {
            if ((uint32_t)nd->experts[e] >= cfg->num_experts) {
                return PTG_ERR_TREE_EXPERT_ID;
            }
        }
    }

    return PTG_OK;
}

typedef struct ptg_seq_eval {
    uint32_t order[PTG_MAX_NODES];
    uint32_t len;
    uint32_t best_len;
    double   best_speedup;
    double   best_expected;
    uint32_t best_unique;
    uint32_t budget_skips;
    bool     guard_tripped;
} ptg_seq_eval_t;

static bool ptg_cand_better(double gain_a, uint32_t delta_a,
                            uint16_t depth_a, uint32_t idx_a,
                            double gain_b, uint32_t delta_b,
                            uint16_t depth_b, uint32_t idx_b)
{
    bool a_free = (delta_a == 0u && gain_a > 0.0);
    bool b_free = (delta_b == 0u && gain_b > 0.0);
    double ratio_a;
    double ratio_b;

    if (a_free != b_free) {
        return a_free;
    }
    if (!a_free) {
        ratio_a = (delta_a == 0u) ? 0.0 : (gain_a / (double)delta_a);
        ratio_b = (delta_b == 0u) ? 0.0 : (gain_b / (double)delta_b);
        if (ratio_a != ratio_b) {
            return ratio_a > ratio_b;
        }
    }
    if (gain_a != gain_b) {
        return gain_a > gain_b;
    }
    if (delta_a != delta_b) {
        return delta_a < delta_b;
    }
    if (depth_a != depth_b) {
        return depth_a < depth_b;
    }
    return idx_a < idx_b;
}

static void ptg_build_greedy_seq(const ptg_tree_node_t *nodes,
                                 uint32_t n_nodes,
                                 const ptg_tree_cfg_t *cfg,
                                 const double path_prob[PTG_MAX_NODES],
                                 double ar_cost,
                                 bool linear_only,
                                 ptg_seq_eval_t *seq)
{
    ptg_expert_set_t used;
    uint64_t kept_mask = 1ULL; /* root 0 always kept */
    double exp_tok = 1.0;
    uint32_t tail_node = 0u;
    uint32_t step;

    memset(seq, 0, sizeof(*seq));
    ptg_eset_clear(&used);
    ptg_eset_add_node(&used, &nodes[0]);

    seq->order[0] = 0u;
    seq->len = 1u;
    seq->best_len = 1u;
    seq->best_speedup = 1.0;
    seq->best_expected = 1.0;
    seq->best_unique = used.count;

    for (step = 1u; step < n_nodes && seq->len < cfg->max_kept_nodes; ++step) {
        bool found = false;
        uint32_t best_idx = 0u;
        uint32_t best_delta = 0u;
        double best_gain = 0.0;
        uint16_t best_depth = 0u;
        uint32_t i;
        double step_cost;
        double speedup;

        for (i = 1u; i < n_nodes; ++i) {
            uint64_t bit = 1ULL << i;
            uint32_t p;
            uint32_t delta;
            double gain;

            if ((kept_mask & bit) != 0ULL) {
                continue;
            }
            p = (uint32_t)nodes[i].parent_idx;
            if (linear_only) {
                if (p != tail_node) {
                    continue;
                }
            } else {
                if ((kept_mask & (1ULL << p)) == 0ULL) {
                    continue;
                }
            }

            delta = ptg_eset_delta(&used, &nodes[i]);
            if (used.count + delta > cfg->unique_expert_cap) {
                seq->budget_skips += 1u;
                continue;
            }

            gain = cfg->use_caller_score
                 ? (double)nodes[i].score
                 : path_prob[i];
            if (!found || ptg_cand_better(gain, delta, nodes[i].depth, i,
                                          best_gain, best_delta, best_depth,
                                          best_idx)) {
                found = true;
                best_idx = i;
                best_delta = delta;
                best_gain = gain;
                best_depth = nodes[i].depth;
            }
        }

        if (!found) {
            break;
        }

        kept_mask |= (1ULL << best_idx);
        ptg_eset_add_node(&used, &nodes[best_idx]);
        seq->order[seq->len] = best_idx;
        seq->len += 1u;
        tail_node = best_idx;
        exp_tok += path_prob[best_idx];

        step_cost = ptg_eval_step_cost(&cfg->cost, seq->len, used.count);
        speedup = (step_cost > 0.0) ? ((exp_tok * ar_cost) / step_cost) : 0.0;

        if (!cfg->enforce_speedup_guard) {
            seq->best_len = seq->len;
            seq->best_speedup = speedup;
            seq->best_expected = exp_tok;
            seq->best_unique = used.count;
        } else if (speedup >= cfg->min_speedup_ratio &&
                   (speedup > seq->best_speedup ||
                    (speedup == seq->best_speedup &&
                     exp_tok > seq->best_expected))) {
            seq->best_len = seq->len;
            seq->best_speedup = speedup;
            seq->best_expected = exp_tok;
            seq->best_unique = used.count;
        }
    }

    if (cfg->enforce_speedup_guard && seq->best_len < seq->len) {
        seq->guard_tripped = true;
    }
    if (cfg->enforce_speedup_guard && seq->best_speedup < cfg->min_speedup_ratio) {
        seq->best_len = 1u;
        seq->best_speedup = 1.0;
        seq->best_expected = 1.0;
        seq->best_unique = ptg_eset_delta(&(ptg_expert_set_t){{0}, 0u}, &nodes[0]);
        seq->guard_tripped = true;
    }
}

static bool ptg_selection_has_branch(const ptg_tree_node_t *nodes,
                                     const uint32_t *kept_indices,
                                     uint32_t kept_count)
{
    uint32_t child_cnt[PTG_MAX_NODES];
    uint32_t j;
    memset(child_cnt, 0, sizeof(child_cnt));
    for (j = 1u; j < kept_count; ++j) {
        int32_t p = nodes[kept_indices[j]].parent_idx;
        if (p >= 0 && (uint32_t)p < PTG_MAX_NODES) {
            child_cnt[p] += 1u;
            if (child_cnt[p] > 1u) {
                return true;
            }
        }
    }
    return false;
}

ptg_status_t ptg_tree_prune(const ptg_tree_node_t *nodes,
                            uint32_t n_nodes,
                            const ptg_tree_cfg_t *cfg,
                            ptg_prune_result_t *out)
{
    ptg_status_t st;
    ptg_expert_set_t raw_set;
    ptg_expert_set_t root_set;
    ptg_expert_set_t kept_set;
    double path_prob[PTG_MAX_NODES];
    double raw_expected = 1.0;
    double ar_cost;
    double raw_cost;
    double kept_cost;
    ptg_seq_eval_t tree_seq;
    ptg_seq_eval_t lin_seq;
    const ptg_seq_eval_t *chosen;
    ptg_prune_result_t res;
    int32_t orig_to_new[PTG_MAX_NODES];
    uint32_t i;
    uint32_t j;

    if (out == NULL) {
        return PTG_ERR_INVALID_ARG;
    }
    st = ptg_tree_validate(nodes, n_nodes, cfg);
    if (st != PTG_OK) {
        return st;
    }

    ptg_eset_clear(&root_set);
    ptg_eset_add_node(&root_set, &nodes[0]);
    if (root_set.count > cfg->unique_expert_cap) {
        return PTG_ERR_TREE_BUDGET;
    }

    ar_cost = ptg_eval_step_cost(&cfg->cost, 1u, root_set.count);
    if (!ptg_f64_is_finite(ar_cost) || ar_cost <= 0.0) {
        return PTG_ERR_RANGE;
    }

    ptg_eset_clear(&raw_set);
    path_prob[0] = 1.0;
    ptg_eset_add_node(&raw_set, &nodes[0]);
    for (i = 1u; i < n_nodes; ++i) {
        uint32_t p = (uint32_t)nodes[i].parent_idx;
        path_prob[i] = path_prob[p] * (double)nodes[i].marginal_prob;
        raw_expected += path_prob[i];
        ptg_eset_add_node(&raw_set, &nodes[i]);
    }
    raw_cost = ptg_eval_step_cost(&cfg->cost, n_nodes, raw_set.count);
    if (!ptg_f64_is_finite(raw_cost) || raw_cost <= 0.0) {
        return PTG_ERR_RANGE;
    }

    ptg_build_greedy_seq(nodes, n_nodes, cfg, path_prob, ar_cost, false, &tree_seq);
    ptg_build_greedy_seq(nodes, n_nodes, cfg, path_prob, ar_cost, true, &lin_seq);

    if (cfg->policy == PTG_TREE_POLICY_LINEAR_ONLY) {
        chosen = &lin_seq;
    } else if (cfg->policy == PTG_TREE_POLICY_TREE_CAP) {
        chosen = &tree_seq;
    } else {
        /* AUTO: pick linear chain if it ties or beats branching tree. */
        if (lin_seq.best_speedup >= tree_seq.best_speedup) {
            chosen = &lin_seq;
        } else {
            chosen = &tree_seq;
        }
    }

    memset(&res, 0, sizeof(res));
    for (i = 0u; i < PTG_MAX_NODES; ++i) {
        orig_to_new[i] = -1;
        res.remapped_parent[i] = -1;
    }

    for (j = 0u; j < chosen->best_len; ++j) {
        res.kept_mask |= (1ULL << chosen->order[j]);
    }

    /* Compact in ascending original index order (guarantees parent < child). */
    ptg_eset_clear(&kept_set);
    res.kept_count = 0u;
    res.pruned_expected_tokens = 1.0;
    for (i = 0u; i < n_nodes; ++i) {
        if ((res.kept_mask & (1ULL << i)) == 0ULL) {
            continue;
        }
        orig_to_new[i] = (int32_t)res.kept_count;
        res.kept_indices[res.kept_count] = i;
        if (i == 0u) {
            res.remapped_parent[res.kept_count] = -1;
        } else {
            res.remapped_parent[res.kept_count] = orig_to_new[nodes[i].parent_idx];
            res.pruned_expected_tokens += path_prob[i];
        }
        ptg_eset_add_node(&kept_set, &nodes[i]);
        res.kept_count += 1u;
    }

    kept_cost = ptg_eval_step_cost(&cfg->cost, res.kept_count, kept_set.count);
    res.pruned_count = n_nodes - res.kept_count;
    res.raw_unique_experts = raw_set.count;
    res.unique_experts_total = kept_set.count;
    res.root_unique_experts = root_set.count;
    res.unique_experts_added = kept_set.count - root_set.count;
    res.budget_capped_stops = chosen->budget_skips;
    res.speedup_guard_trips = chosen->guard_tripped ? 1u : 0u;
    res.raw_expected_tokens = raw_expected;
    res.raw_step_cost = raw_cost;
    res.pruned_step_cost = kept_cost;
    res.raw_estimated_speedup = (raw_expected * ar_cost) / raw_cost;
    res.pruned_estimated_speedup = (res.pruned_expected_tokens * ar_cost) / kept_cost;
    res.linear_best_speedup = lin_seq.best_speedup;
    res.fanout_ratio = (root_set.count > 0u)
                     ? ((double)kept_set.count / (double)root_set.count)
                     : 0.0;

    if (res.kept_count <= 1u) {
        res.mode_selected = PTG_TREE_MODE_AR;
    } else if (ptg_selection_has_branch(nodes, res.kept_indices, res.kept_count)) {
        res.mode_selected = PTG_TREE_MODE_TREE;
    } else {
        res.mode_selected = PTG_TREE_MODE_LINEAR;
    }

    *out = res;
    return PTG_OK;
}

ptg_status_t ptg_moe_coupon_collector(uint32_t num_experts,
                                      uint32_t top_k,
                                      uint32_t rows,
                                      double *out_expected_unique)
{
    double p_miss;
    double prod = 1.0;
    uint32_t r;

    if (out_expected_unique == NULL) {
        return PTG_ERR_INVALID_ARG;
    }
    if (num_experts == 0u || top_k > num_experts) {
        return PTG_ERR_RANGE;
    }
    p_miss = 1.0 - ((double)top_k / (double)num_experts);
    for (r = 0u; r < rows; ++r) {
        prod *= p_miss;
    }
    *out_expected_unique = (double)num_experts * (1.0 - prod);
    return PTG_OK;
}

/* =========================================================================
 * 2. B<=3..4 Wide-MTP Batch Gate
 * ========================================================================= */
void ptg_wide_mtp_cfg_default(ptg_wide_mtp_cfg_t *cfg)
{
    if (cfg == NULL) {
        return;
    }
    cfg->max_wide_batch = PTG_WIDE_MTP_DEFAULT_MAX_BATCH; /* 3 (R7 B=4 regresses!) */
    cfg->reenable_batch = PTG_WIDE_MTP_DEFAULT_MAX_BATCH;
    cfg->reenable_dwell = 2u; /* [MODEL_ASSUMPTION] */
    cfg->narrow_mtp_max_batch = 0u;
    cfg->wide_width = PTG_WIDE_MTP_DEFAULT_WIDTH;
    cfg->min_speedup_ratio = 1.02; /* [MODEL_ASSUMPTION] */
    cfg->enabled = true;
}

static ptg_status_t ptg_validate_wide_cfg(const ptg_wide_mtp_cfg_t *cfg)
{
    if (cfg == NULL) {
        return PTG_ERR_INVALID_ARG;
    }
    if (cfg->max_wide_batch > PTG_WIDE_MTP_MAX_CFG_BATCH) {
        return PTG_ERR_RANGE;
    }
    if (cfg->reenable_batch > cfg->max_wide_batch) {
        return PTG_ERR_RANGE;
    }
    if (cfg->wide_width == 0u || cfg->wide_width > 16u) {
        return PTG_ERR_RANGE;
    }
    if (!ptg_f64_is_finite(cfg->min_speedup_ratio) ||
        cfg->min_speedup_ratio < 1.0) {
        return PTG_ERR_RANGE;
    }
    return PTG_OK;
}

ptg_status_t ptg_wide_mtp_gate_init(ptg_wide_mtp_gate_t *gate,
                                    const ptg_wide_mtp_cfg_t *cfg)
{
    ptg_status_t st;
    if (gate == NULL) {
        return PTG_ERR_INVALID_ARG;
    }
    st = ptg_validate_wide_cfg(cfg);
    if (st != PTG_OK) {
        return st;
    }
    memset(gate, 0, sizeof(*gate));
    gate->cfg = *cfg;
    gate->wide_active = cfg->enabled && (cfg->max_wide_batch >= 1u);
    return PTG_OK;
}

static void ptg_fill_fallback(uint32_t batch_size,
                              const ptg_wide_mtp_cfg_t *cfg,
                              uint32_t reason_flags,
                              ptg_wide_mtp_decision_t *dec)
{
    dec->allow_wide_mtp = false;
    dec->reason_flags = reason_flags;
    if (cfg->narrow_mtp_max_batch > 0u &&
        batch_size <= cfg->narrow_mtp_max_batch &&
        (reason_flags & PTG_WMTP_REASON_NON_FINITE) == 0u &&
        (reason_flags & PTG_WMTP_REASON_PERF_REGRESS) == 0u &&
        (reason_flags & PTG_WMTP_REASON_DISABLED) == 0u) {
        dec->recommended_mode = PTG_SPEC_NARROW_MTP;
        dec->draft_width = 1u;
        dec->reason_flags |= PTG_WMTP_REASON_NARROW_FALLBACK;
    } else {
        dec->recommended_mode = PTG_SPEC_STANDARD_AR;
        dec->draft_width = 0u;
    }
}

ptg_status_t ptg_wide_mtp_gate_check(uint32_t batch_size,
                                     double measured_ratio,
                                     bool has_measured_ratio,
                                     const ptg_wide_mtp_cfg_t *cfg,
                                     ptg_wide_mtp_decision_t *out)
{
    ptg_status_t st;
    ptg_wide_mtp_decision_t dec;

    if (out == NULL || batch_size == 0u) {
        return PTG_ERR_INVALID_ARG;
    }
    st = ptg_validate_wide_cfg(cfg);
    if (st != PTG_OK) {
        return st;
    }

    if (!cfg->enabled || cfg->max_wide_batch == 0u) {
        ptg_fill_fallback(batch_size, cfg, PTG_WMTP_REASON_DISABLED, &dec);
        *out = dec;
        return PTG_OK;
    }

    if (has_measured_ratio &&
        (!ptg_f64_is_finite(measured_ratio) || measured_ratio <= 0.0)) {
        ptg_fill_fallback(batch_size, cfg, PTG_WMTP_REASON_NON_FINITE, &dec);
        *out = dec;
        return PTG_ERR_NON_FINITE;
    }

    if (batch_size > cfg->max_wide_batch) {
        ptg_fill_fallback(batch_size, cfg, PTG_WMTP_REASON_BATCH_OVER_GATE, &dec);
        *out = dec;
        return PTG_OK;
    }

    if (has_measured_ratio && measured_ratio < cfg->min_speedup_ratio) {
        ptg_fill_fallback(batch_size, cfg, PTG_WMTP_REASON_PERF_REGRESS, &dec);
        *out = dec;
        return PTG_OK;
    }

    dec.allow_wide_mtp = true;
    dec.draft_width = cfg->wide_width;
    dec.recommended_mode = PTG_SPEC_WIDE_MTP;
    dec.reason_flags = PTG_WMTP_REASON_OK;
    *out = dec;
    return PTG_OK;
}

ptg_status_t ptg_wide_mtp_gate_step(ptg_wide_mtp_gate_t *gate,
                                    uint32_t batch_size,
                                    double measured_ratio,
                                    bool has_measured_ratio,
                                    ptg_wide_mtp_decision_t *out)
{
    ptg_wide_mtp_decision_t raw;
    ptg_status_t st;
    bool prev_active;

    if (gate == NULL || out == NULL || batch_size == 0u) {
        return PTG_ERR_INVALID_ARG;
    }
    st = ptg_wide_mtp_gate_check(batch_size, measured_ratio, has_measured_ratio,
                                 &gate->cfg, &raw);
    prev_active = gate->wide_active;
    gate->last_batch_size = batch_size;

    if (st != PTG_OK) {
        gate->wide_active = false;
        gate->eligible_streak = 0u;
        gate->perf_faults += 1u;
        if (prev_active) {
            gate->transitions += 1u;
            gate->fast_cuts += 1u;
        }
        *out = raw;
        return st;
    }

    if (!raw.allow_wide_mtp) {
        /* Immediate fast-cut on batch-over-gate or perf regression. */
        gate->wide_active = false;
        gate->eligible_streak = 0u;
        if (prev_active) {
            gate->transitions += 1u;
            gate->fast_cuts += 1u;
        }
        *out = raw;
        return PTG_OK;
    }

    if (gate->wide_active) {
        gate->eligible_streak += 1u;
        *out = raw;
        return PTG_OK;
    }

    /* Currently inactive: require B <= reenable_batch for reenable_dwell steps. */
    if (batch_size <= gate->cfg.reenable_batch) {
        gate->eligible_streak += 1u;
        if (gate->eligible_streak >= gate->cfg.reenable_dwell) {
            gate->wide_active = true;
            gate->transitions += 1u;
            *out = raw;
            return PTG_OK;
        }
    } else {
        gate->eligible_streak = 0u;
    }

    ptg_fill_fallback(batch_size, &gate->cfg, PTG_WMTP_REASON_HYSTERESIS_HOLD, out);
    return PTG_OK;
}

/* =========================================================================
 * 3. CONF_GATE=0.85 Confidence Hysteresis State Machine
 * ========================================================================= */
void ptg_conf_cfg_default(ptg_conf_cfg_t *cfg)
{
    if (cfg == NULL) {
        return;
    }
    cfg->enter_linear_thresh = PTG_CONF_GATE_DEFAULT;        /* 0.85f */
    cfg->exit_linear_thresh = PTG_CONF_EXIT_DEFAULT;         /* 0.78f */
    cfg->ema_alpha = 0.0f;                                   /* raw mode */
    cfg->enter_consecutive = PTG_CONF_ENTER_CONSEC_DEFAULT;  /* 2 */
    cfg->exit_consecutive = PTG_CONF_EXIT_CONSEC_DEFAULT;    /* 3 */
    cfg->min_dwell_steps = PTG_CONF_DWELL_DEFAULT;           /* 4 */
    cfg->recover_consecutive = PTG_CONF_RECOVER_CONSEC_DEFAULT; /* 3 */
    cfg->start_linear = false;
}

ptg_status_t ptg_conf_init(ptg_conf_sm_t *sm, const ptg_conf_cfg_t *cfg)
{
    if (sm == NULL || cfg == NULL) {
        return PTG_ERR_INVALID_ARG;
    }
    if (!ptg_f32_is_finite(cfg->enter_linear_thresh) ||
        !ptg_f32_is_finite(cfg->exit_linear_thresh) ||
        !ptg_f32_is_finite(cfg->ema_alpha)) {
        return PTG_ERR_NON_FINITE;
    }
    if (cfg->exit_linear_thresh < 0.0f ||
        cfg->enter_linear_thresh > 1.0f ||
        cfg->exit_linear_thresh >= cfg->enter_linear_thresh) {
        return PTG_ERR_RANGE;
    }
    if (cfg->ema_alpha < 0.0f || cfg->ema_alpha > 1.0f) {
        return PTG_ERR_RANGE;
    }
    if (cfg->enter_consecutive == 0u || cfg->exit_consecutive == 0u ||
        cfg->recover_consecutive == 0u) {
        return PTG_ERR_RANGE;
    }

    memset(sm, 0, sizeof(*sm));
    sm->cfg = *cfg;
    sm->mode = cfg->start_linear ? PTG_CONF_MODE_LINEAR_CHAIN : PTG_CONF_MODE_TREE;
    sm->resume_mode = PTG_CONF_MODE_TREE;
    return PTG_OK;
}

ptg_status_t ptg_conf_update(ptg_conf_sm_t *sm,
                             float confidence,
                             ptg_conf_mode_t *out_mode)
{
    float eff;

    if (sm == NULL) {
        return PTG_ERR_INVALID_ARG;
    }

    sm->last_conf = confidence;
    if (!ptg_f32_is_finite(confidence)) {
        if (sm->mode != PTG_CONF_MODE_FAIL_SAFE_AR) {
            sm->transitions += 1u;
        }
        sm->mode = PTG_CONF_MODE_FAIL_SAFE_AR;
        sm->fault_count += 1u;
        sm->ema_initialized = false;
        sm->consecutive_high = 0u;
        sm->consecutive_low = 0u;
        sm->consecutive_valid_recover = 0u;
        sm->dwell_remaining = sm->cfg.min_dwell_steps;
        if (out_mode != NULL) {
            *out_mode = sm->mode;
        }
        return PTG_ERR_NON_FINITE;
    }
    if (confidence < 0.0f || confidence > 1.0f) {
        if (sm->mode != PTG_CONF_MODE_FAIL_SAFE_AR) {
            sm->transitions += 1u;
        }
        sm->mode = PTG_CONF_MODE_FAIL_SAFE_AR;
        sm->fault_count += 1u;
        sm->ema_initialized = false;
        sm->consecutive_high = 0u;
        sm->consecutive_low = 0u;
        sm->consecutive_valid_recover = 0u;
        sm->dwell_remaining = sm->cfg.min_dwell_steps;
        if (out_mode != NULL) {
            *out_mode = sm->mode;
        }
        return PTG_ERR_RANGE;
    }

    if (sm->cfg.ema_alpha > 0.0f) {
        if (!sm->ema_initialized) {
            sm->ema_conf = confidence;
            sm->ema_initialized = true;
        } else {
            sm->ema_conf = sm->cfg.ema_alpha * confidence
                         + (1.0f - sm->cfg.ema_alpha) * sm->ema_conf;
        }
        eff = sm->ema_conf;
    } else {
        eff = confidence;
    }

    if (sm->mode == PTG_CONF_MODE_FAIL_SAFE_AR) {
        sm->consecutive_valid_recover += 1u;
        if (sm->dwell_remaining > 0u) {
            sm->dwell_remaining -= 1u;
        }
        if (sm->consecutive_valid_recover >= sm->cfg.recover_consecutive &&
            sm->dwell_remaining == 0u) {
            sm->mode = sm->resume_mode;
            sm->transitions += 1u;
            sm->consecutive_valid_recover = 0u;
            sm->consecutive_high = 0u;
            sm->consecutive_low = 0u;
            sm->dwell_remaining = sm->cfg.min_dwell_steps;
        }
        if (out_mode != NULL) {
            *out_mode = sm->mode;
        }
        return PTG_OK;
    }

    if (sm->dwell_remaining > 0u) {
        sm->dwell_remaining -= 1u;
    }

    if (eff >= sm->cfg.enter_linear_thresh) {
        sm->consecutive_high += 1u;
        sm->consecutive_low = 0u;
    } else if (eff <= sm->cfg.exit_linear_thresh) {
        sm->consecutive_low += 1u;
        sm->consecutive_high = 0u;
    } else {
        /* Inside hysteresis deadband: clear directional streaks, hold mode. */
        sm->consecutive_high = 0u;
        sm->consecutive_low = 0u;
    }

    if (sm->dwell_remaining == 0u) {
        if (sm->mode == PTG_CONF_MODE_TREE &&
            sm->consecutive_high >= sm->cfg.enter_consecutive) {
            sm->mode = PTG_CONF_MODE_LINEAR_CHAIN;
            sm->transitions += 1u;
            sm->enter_linear_count += 1u;
            sm->consecutive_high = 0u;
            sm->consecutive_low = 0u;
            sm->dwell_remaining = sm->cfg.min_dwell_steps;
        } else if (sm->mode == PTG_CONF_MODE_LINEAR_CHAIN &&
                   sm->consecutive_low >= sm->cfg.exit_consecutive) {
            sm->mode = PTG_CONF_MODE_TREE;
            sm->transitions += 1u;
            sm->exit_linear_count += 1u;
            sm->consecutive_high = 0u;
            sm->consecutive_low = 0u;
            sm->dwell_remaining = sm->cfg.min_dwell_steps;
        }
    }

    if (out_mode != NULL) {
        *out_mode = sm->mode;
    }
    return PTG_OK;
}

/* =========================================================================
 * 4. 257-Float GDN Recurrent State Checkpoint / Rollback / Replay Ring
 * ========================================================================= */
ptg_status_t ptg_gdn_hdr_encode(const ptg_gdn_hdr_t *hdr,
                                uint8_t out_64[PTG_GDN_HEADER_BYTES])
{
    uint32_t hcrc;
    if (hdr == NULL || out_64 == NULL) {
        return PTG_ERR_INVALID_ARG;
    }
    ptg_put_le32(out_64 + 0u,  hdr->magic);
    ptg_put_le32(out_64 + 4u,  hdr->version);
    ptg_put_le64(out_64 + 8u,  hdr->generation);
    ptg_put_le32(out_64 + 16u, hdr->seq_pos);
    ptg_put_le32(out_64 + 20u, hdr->layer_id);
    ptg_put_le32(out_64 + 24u, hdr->slot_index);
    ptg_put_le32(out_64 + 28u, hdr->payload_floats);
    ptg_put_le32(out_64 + 32u, hdr->payload_bytes);
    ptg_put_le32(out_64 + 36u, hdr->flags);
    ptg_put_le32(out_64 + 40u, hdr->reserved);
    ptg_put_le32(out_64 + 44u, hdr->payload_crc32c);
    ptg_put_le64(out_64 + 48u, hdr->payload_fnv1a64);
    ptg_put_le32(out_64 + 56u, hdr->total_bytes);
    hcrc = ptg_crc32c(out_64, 60u);
    ptg_put_le32(out_64 + 60u, hcrc);
    return PTG_OK;
}

ptg_status_t ptg_gdn_hdr_decode(const uint8_t in_64[PTG_GDN_HEADER_BYTES],
                                ptg_gdn_hdr_t *out_hdr)
{
    if (in_64 == NULL || out_hdr == NULL) {
        return PTG_ERR_INVALID_ARG;
    }
    out_hdr->magic           = ptg_get_le32(in_64 + 0u);
    out_hdr->version         = ptg_get_le32(in_64 + 4u);
    out_hdr->generation      = ptg_get_le64(in_64 + 8u);
    out_hdr->seq_pos         = ptg_get_le32(in_64 + 16u);
    out_hdr->layer_id        = ptg_get_le32(in_64 + 20u);
    out_hdr->slot_index      = ptg_get_le32(in_64 + 24u);
    out_hdr->payload_floats  = ptg_get_le32(in_64 + 28u);
    out_hdr->payload_bytes   = ptg_get_le32(in_64 + 32u);
    out_hdr->flags           = ptg_get_le32(in_64 + 36u);
    out_hdr->reserved        = ptg_get_le32(in_64 + 40u);
    out_hdr->payload_crc32c  = ptg_get_le32(in_64 + 44u);
    out_hdr->payload_fnv1a64 = ptg_get_le64(in_64 + 48u);
    out_hdr->total_bytes     = ptg_get_le32(in_64 + 56u);
    out_hdr->hdr_crc32c      = ptg_get_le32(in_64 + 60u);
    return PTG_OK;
}

ptg_status_t ptg_gdn_ring_init(ptg_gdn_ring_t *ring,
                               ptg_gdn_slot_t *slab,
                               uint32_t capacity)
{
    if (ring == NULL || slab == NULL) {
        return PTG_ERR_INVALID_ARG;
    }
    if (capacity < PTG_GDN_MIN_RING_SLOTS || capacity > PTG_GDN_MAX_RING_SLOTS) {
        return PTG_ERR_RANGE;
    }
    memset(slab, 0, (size_t)capacity * sizeof(*slab));
    ring->slots = slab;
    ring->capacity = capacity;
    ring->write_cursor = 0u;
    ring->valid_count = 0u;
    ring->next_generation = 1u;
    return PTG_OK;
}

ptg_status_t ptg_gdn_ring_save(ptg_gdn_ring_t *ring,
                               uint32_t seq_pos,
                               uint32_t layer_id,
                               uint32_t extra_flags,
                               const float state_257[PTG_GDN_RECORD_FLOATS],
                               ptg_gdn_handle_t *out_handle)
{
    uint8_t tmp_frame[PTG_GDN_FRAME_BYTES];
    ptg_gdn_hdr_t hdr;
    uint32_t allowed_extra = PTG_GDN_FLAG_REPLAY_DERIVED;
    uint32_t slot;
    uint32_t i;

    if (ring == NULL || ring->slots == NULL || state_257 == NULL ||
        out_handle == NULL) {
        return PTG_ERR_INVALID_ARG;
    }
    if (ring->capacity < PTG_GDN_MIN_RING_SLOTS ||
        ring->capacity > PTG_GDN_MAX_RING_SLOTS ||
        ring->write_cursor >= ring->capacity) {
        return PTG_ERR_RANGE;
    }
    if ((extra_flags & ~allowed_extra) != 0u) {
        return PTG_ERR_INVALID_ARG;
    }
    if (ring->next_generation == 0u || ring->next_generation == UINT64_MAX) {
        return PTG_ERR_GEN_EXHAUSTED;
    }

    /* Validate all 257 floats strictly finite BEFORE mutating ring/handle. */
    for (i = 0u; i < PTG_GDN_RECORD_FLOATS; ++i) {
        uint32_t bits = ptg_f32_to_u32(state_257[i]);
        if (((bits >> 23) & 0xFFu) == 0xFFu) {
            return PTG_ERR_NON_FINITE;
        }
        ptg_put_le32(tmp_frame + PTG_GDN_HEADER_BYTES + (size_t)i * 4u, bits);
    }

    slot = ring->write_cursor;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = PTG_GDN_MAGIC;
    hdr.version = PTG_GDN_VERSION;
    hdr.generation = ring->next_generation;
    hdr.seq_pos = seq_pos;
    hdr.layer_id = layer_id;
    hdr.slot_index = slot;
    hdr.payload_floats = PTG_GDN_RECORD_FLOATS;
    hdr.payload_bytes = PTG_GDN_PAYLOAD_BYTES;
    hdr.flags = PTG_GDN_FLAG_COMMITTED | PTG_GDN_FLAG_CHECKPOINT | extra_flags;
    hdr.reserved = 0u;
    hdr.payload_crc32c = ptg_crc32c(tmp_frame + PTG_GDN_HEADER_BYTES,
                                    PTG_GDN_PAYLOAD_BYTES);
    hdr.payload_fnv1a64 = ptg_fnv1a64(tmp_frame + PTG_GDN_HEADER_BYTES,
                                      PTG_GDN_PAYLOAD_BYTES);
    hdr.total_bytes = PTG_GDN_FRAME_BYTES;

    (void)ptg_gdn_hdr_encode(&hdr, tmp_frame);
    hdr.hdr_crc32c = ptg_get_le32(tmp_frame + 60u);

    memcpy(ring->slots[slot].frame, tmp_frame, PTG_GDN_FRAME_BYTES);
    ring->write_cursor = (slot + 1u) % ring->capacity;
    if (ring->valid_count < ring->capacity) {
        ring->valid_count += 1u;
    }
    ring->next_generation += 1u;

    out_handle->generation = hdr.generation;
    out_handle->slot_index = slot;
    out_handle->seq_pos = seq_pos;
    out_handle->layer_id = layer_id;
    return PTG_OK;
}

ptg_status_t ptg_gdn_frame_verify_and_load(
    const uint8_t *frame,
    size_t frame_len,
    const ptg_gdn_handle_t *expected_handle,
    bool check_slot_index,
    uint32_t expected_slot_index,
    float out_state_257[PTG_GDN_RECORD_FLOATS],
    ptg_gdn_hdr_t *out_hdr)
{
    ptg_gdn_hdr_t hdr;
    float tmp_state[PTG_GDN_RECORD_FLOATS];
    const uint8_t *payload;
    uint32_t calc_hcrc;
    uint32_t calc_pcrc;
    uint64_t calc_pfnv;
    uint32_t known_flags = PTG_GDN_FLAG_COMMITTED
                         | PTG_GDN_FLAG_CHECKPOINT
                         | PTG_GDN_FLAG_REPLAY_DERIVED;
    uint32_t i;

    if (frame == NULL || out_state_257 == NULL) {
        return PTG_ERR_INVALID_ARG;
    }
    if (frame_len < PTG_GDN_FRAME_BYTES) {
        return PTG_ERR_TRUNCATED;
    }
    if (frame_len > PTG_GDN_FRAME_BYTES) {
        return PTG_ERR_BAD_HEADER;
    }

    (void)ptg_gdn_hdr_decode(frame, &hdr);
    if (hdr.magic != PTG_GDN_MAGIC) {
        return PTG_ERR_BAD_MAGIC;
    }
    if (hdr.version != PTG_GDN_VERSION) {
        return PTG_ERR_BAD_VERSION;
    }

    calc_hcrc = ptg_crc32c(frame, 60u);
    if (hdr.hdr_crc32c != calc_hcrc) {
        return PTG_ERR_BAD_HDR_CRC;
    }
    if (hdr.payload_floats != PTG_GDN_RECORD_FLOATS ||
        hdr.payload_bytes != PTG_GDN_PAYLOAD_BYTES ||
        hdr.total_bytes != PTG_GDN_FRAME_BYTES ||
        hdr.reserved != 0u ||
        (hdr.flags & PTG_GDN_FLAG_COMMITTED) == 0u ||
        (hdr.flags & ~known_flags) != 0u ||
        hdr.generation == 0u) {
        return PTG_ERR_BAD_HEADER;
    }

    if (check_slot_index && hdr.slot_index != expected_slot_index) {
        return PTG_ERR_ABA_MISMATCH;
    }
    if (expected_handle != NULL) {
        if (expected_handle->generation == 0u ||
            hdr.generation != expected_handle->generation ||
            hdr.slot_index != expected_handle->slot_index ||
            hdr.seq_pos != expected_handle->seq_pos ||
            hdr.layer_id != expected_handle->layer_id) {
            return PTG_ERR_ABA_MISMATCH;
        }
    }

    payload = frame + PTG_GDN_HEADER_BYTES;
    calc_pcrc = ptg_crc32c(payload, PTG_GDN_PAYLOAD_BYTES);
    if (hdr.payload_crc32c != calc_pcrc) {
        return PTG_ERR_BAD_CRC32C;
    }
    calc_pfnv = ptg_fnv1a64(payload, PTG_GDN_PAYLOAD_BYTES);
    if (hdr.payload_fnv1a64 != calc_pfnv) {
        return PTG_ERR_BAD_FNV64;
    }

    for (i = 0u; i < PTG_GDN_RECORD_FLOATS; ++i) {
        uint32_t bits = ptg_get_le32(payload + (size_t)i * 4u);
        if (((bits >> 23) & 0xFFu) == 0xFFu) {
            return PTG_ERR_NON_FINITE;
        }
        tmp_state[i] = ptg_u32_to_f32(bits);
    }

    /* Atomic commit only after every check passed. */
    memcpy(out_state_257, tmp_state, sizeof(tmp_state));
    if (out_hdr != NULL) {
        *out_hdr = hdr;
    }
    return PTG_OK;
}

ptg_status_t ptg_gdn_ring_rollback(const ptg_gdn_ring_t *ring,
                                   const ptg_gdn_handle_t *handle,
                                   float out_state_257[PTG_GDN_RECORD_FLOATS],
                                   ptg_gdn_hdr_t *out_hdr)
{
    if (ring == NULL || ring->slots == NULL || handle == NULL ||
        out_state_257 == NULL) {
        return PTG_ERR_INVALID_ARG;
    }
    if (ring->capacity < PTG_GDN_MIN_RING_SLOTS ||
        ring->capacity > PTG_GDN_MAX_RING_SLOTS) {
        return PTG_ERR_RANGE;
    }
    if (handle->slot_index >= ring->capacity) {
        return PTG_ERR_ABA_MISMATCH;
    }
    return ptg_gdn_frame_verify_and_load(ring->slots[handle->slot_index].frame,
                                         PTG_GDN_FRAME_BYTES,
                                         handle,
                                         true,
                                         handle->slot_index,
                                         out_state_257,
                                         out_hdr);
}

static uint32_t ptg_mix32(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

static float ptg_signed_unit_f32(uint32_t h)
{
    /* Map top 23 bits deterministically to [-1.0f, +1.0f] without libm. */
    uint32_t mant = h >> 9; /* 0 .. 2^23 - 1 */
    float u = (float)mant * (1.0f / 4194304.0f); /* [0, 2) */
    return u - 1.0f;
}

ptg_status_t ptg_gdn_step_apply(float state_257[PTG_GDN_RECORD_FLOATS],
                                const ptg_gdn_replay_step_t *step)
{
    float tmp[PTG_GDN_RECORD_FLOATS];
    uint32_t i;
    float s_decayed;
    float k_i;
    float v_i;
    float err;
    float s_new;
    float tok_term;

    if (state_257 == NULL || step == NULL) {
        return PTG_ERR_INVALID_ARG;
    }
    if (!ptg_f32_is_finite(step->decay) ||
        !ptg_f32_is_finite(step->write_beta) ||
        !ptg_f32_is_finite(step->key_scale) ||
        !ptg_f32_is_finite(step->value_scale)) {
        return PTG_ERR_NON_FINITE;
    }
    if (step->decay < 0.0f || step->decay > 1.0f ||
        step->write_beta < 0.0f || step->write_beta > 2.0f) {
        return PTG_ERR_RANGE;
    }

    for (i = 0u; i < 256u; ++i) {
        if (!ptg_f32_is_finite(state_257[i])) {
            return PTG_ERR_NON_FINITE;
        }
        k_i = ptg_signed_unit_f32(ptg_mix32(step->token_id ^ (i * 0x9E3779B9u)))
            * step->key_scale;
        v_i = ptg_signed_unit_f32(ptg_mix32((step->token_id + 0x517CC1B7u) ^
                                            (i * 0x85EBCA6Bu)))
            * step->value_scale;
        s_decayed = state_257[i] * step->decay;
        err = v_i - (k_i * s_decayed);
        s_new = s_decayed + (step->write_beta * err);
        if (!ptg_f32_is_finite(s_new)) {
            return PTG_ERR_NON_FINITE;
        }
        tmp[i] = s_new;
    }

    if (!ptg_f32_is_finite(state_257[256u])) {
        return PTG_ERR_NON_FINITE;
    }
    tok_term = (float)((step->token_id & 0xFFu) + 1u) * (1.0f / 256.0f);
    tmp[256u] = (state_257[256u] * step->decay) + (step->write_beta * tok_term);
    if (!ptg_f32_is_finite(tmp[256u])) {
        return PTG_ERR_NON_FINITE;
    }

    memcpy(state_257, tmp, sizeof(tmp));
    return PTG_OK;
}

ptg_status_t ptg_gdn_ring_replay(ptg_gdn_ring_t *ring,
                                 const ptg_gdn_handle_t *root_handle,
                                 const ptg_gdn_replay_step_t *steps,
                                 uint32_t n_steps,
                                 float out_state_257[PTG_GDN_RECORD_FLOATS],
                                 ptg_gdn_handle_t *out_new_handle)
{
    float work[PTG_GDN_RECORD_FLOATS];
    ptg_gdn_hdr_t root_hdr;
    ptg_status_t st;
    uint32_t t;

    if (ring == NULL || root_handle == NULL || out_state_257 == NULL) {
        return PTG_ERR_INVALID_ARG;
    }
    if (n_steps > PTG_GDN_MAX_REPLAY_STEPS) {
        return PTG_ERR_OVERFLOW;
    }
    if (n_steps > 0u && steps == NULL) {
        return PTG_ERR_INVALID_ARG;
    }
    if (root_handle->seq_pos > UINT32_MAX - n_steps) {
        return PTG_ERR_OVERFLOW;
    }

    st = ptg_gdn_ring_rollback(ring, root_handle, work, &root_hdr);
    if (st != PTG_OK) {
        return st;
    }

    for (t = 0u; t < n_steps; ++t) {
        st = ptg_gdn_step_apply(work, &steps[t]);
        if (st != PTG_OK) {
            return st;
        }
    }

    if (out_new_handle != NULL) {
        ptg_gdn_handle_t new_h;
        st = ptg_gdn_ring_save(ring,
                               root_hdr.seq_pos + n_steps,
                               root_hdr.layer_id,
                               PTG_GDN_FLAG_REPLAY_DERIVED,
                               work,
                               &new_h);
        if (st != PTG_OK) {
            return st;
        }
        *out_new_handle = new_h;
    }

    memcpy(out_state_257, work, sizeof(work));
    return PTG_OK;
}
