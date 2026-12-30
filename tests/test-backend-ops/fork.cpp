// M1 fork: tests of the kernels and fusions that this fork adds to the Metal backend
// the structs are in an anonymous namespace: fusion.cpp has tests of its own with some of these names

#include "common.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

// M1 fork: first step of the hyper-connection gate of qwen4exp: a q8_0 mat-vec, SCALE of the result, silu of a
// leading view, the tail read later through another view. Metal can run the first three in one kernel.
struct test_mm_scale_view_silu : public test_case {
    const ggml_type type_a;
    const int64_t n_in;
    const int64_t n_all;
    const int64_t n_lo;
    const int64_t nt;
    const float scale;
    const float bias;
    const bool extra_mm_reader;

    ggml_tensor * t_s   = nullptr;
    ggml_tensor * t_h   = nullptr;
    ggml_tensor * t_out = nullptr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MM_SCALE_VIEW_SILU";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR8(type_a, n_in, n_all, n_lo, nt, scale, bias, extra_mm_reader);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_mm_scale_view_silu(ggml_type type_a, int64_t n_in, int64_t n_all, int64_t n_lo, int64_t nt, float scale, float bias, bool extra_mm_reader)
        : type_a(type_a), n_in(n_in), n_all(n_all), n_lo(n_lo), nt(nt), scale(scale), bias(bias), extra_mm_reader(extra_mm_reader) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, type_a, n_in, n_all);
        ggml_set_name(w, "w");
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_in, nt);
        ggml_set_name(x, "x");

        ggml_tensor * a = ggml_mul_mat(ctx, w, x);
        ggml_set_name(a, "a");

        ggml_tensor * s = bias != 0.0f ? ggml_scale_bias(ctx, a, scale, bias) : ggml_scale(ctx, a, scale);
        ggml_set_name(s, "s");

        ggml_tensor * lo = ggml_view_2d(ctx, s, n_lo, nt, s->nb[1], 0);

        ggml_tensor * h = ggml_silu(ctx, lo);
        ggml_set_name(h, "h");

        ggml_tensor * out = h;
        if (n_all > n_lo) {
            ggml_tensor * inj = ggml_view_2d(ctx, s, n_all - n_lo, nt, s->nb[1], n_lo*sizeof(float));
            ggml_tensor * w2  = ggml_scale(ctx, ggml_sigmoid(ctx, inj), 2.0f);
            out = ggml_concat(ctx, h, w2, 0);
        }
        if (extra_mm_reader) {
            out = ggml_concat(ctx, out, ggml_sigmoid(ctx, a), 0);
        }
        ggml_set_name(out, "out");

        t_s = s; t_h = h; t_out = out;

        return out;
    }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return { t_s, t_h, t_out }; }
};

// cpg (perf only): n_gate hyper-connection gates of qwen4exp in a chain, as a layer stack runs them:
// xn -> MUL_MAT (q8_0 8192 -> 260) -> SCALE 1/4 -> silu of the first 256 rows -> MUL_MAT (q8_0 256 -> 8192) -> next gate.
// One run of the graph is timed (op_size is huge so that the perf loop does not repeat the last node).
struct test_gate_chain : public test_case {
    const int64_t nt;
    const int n_gate;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GATE_CHAIN";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR2(nt, n_gate);
    }

    size_t op_size(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return (size_t) 1 << 40;
    }

    test_gate_chain(int64_t nt, int n_gate) : nt(nt), n_gate(n_gate) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * w_down = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 8192, 260);
        ggml_tensor * w_up   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 256, 8192);
        ggml_tensor * x      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8192, nt);
        ggml_set_name(w_down, "w_down"); ggml_set_name(w_up, "w_up"); ggml_set_name(x, "x");

        ggml_tensor * cur = x;
        for (int i = 0; i < n_gate; i++) {
            ggml_tensor * a  = ggml_mul_mat(ctx, w_down, cur);
            ggml_tensor * s  = ggml_scale(ctx, a, 0.25f);
            ggml_tensor * lo = ggml_view_2d(ctx, s, 256, nt, s->nb[1], 0);
            ggml_tensor * h  = ggml_silu(ctx, lo);
            ggml_tensor * g  = ggml_mul_mat(ctx, w_up, h);
            ggml_tensor * inj = ggml_view_2d(ctx, s, 4, nt, s->nb[1], 256*sizeof(float));
            // the inject rows are read later, as in the model
            cur = ggml_add(ctx, ggml_sigmoid(ctx, g), ggml_repeat(ctx, ggml_sum_rows(ctx, inj), g));
        }
        ggml_set_name(cur, "out");

        return cur;
    }
};

// the conv state of a recurrent layer, then silu(ssm_conv), with the nodes in the order of the CUDA graph_optimize
// replay: the window columns gathered from the history, the new columns appended and stored back (build_conv_state_replay)
// else:   the state concatenated with the new columns, the last columns stored back (build_conv_state)
struct test_ssm_conv_state : public test_case {
    const int64_t C, Ts, S;
    const bool    replay;
    const bool    keep; // replay: store the new columns behind the window, else only the last window
    const int64_t n_pend;   // replay: pending columns of the history row (n_rs_seq + 1)
    const bool    in_place; // replay: read the window from the rows that are stored to (else from another tensor)

    static constexpr int64_t n_conv = 3;
    const int64_t n_hist;

    std::vector<ggml_tensor *> verify;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_CONV_STATE";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return verify; }

    std::string vars() override {
        if (n_pend == 4 && in_place) {
            return VARS_TO_STR5(C, Ts, S, replay, keep);
        }
        return VARS_TO_STR7(C, Ts, S, replay, keep, n_pend, in_place);
    }

    test_ssm_conv_state(int64_t C = 1024, int64_t Ts = 4, int64_t S = 1, bool replay = true, bool keep = true,
            int64_t n_pend = 4, bool in_place = true)
        : C(C), Ts(Ts), S(S), replay(replay), keep(keep), n_pend(n_pend), in_place(in_place), n_hist(n_conv + n_pend) {}

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op != GGML_OP_NONE || t->view_src != NULL) {
                continue;
            }
            if (t->type == GGML_TYPE_I32) {
                // the window of each sequence starts at another column
                std::vector<int32_t> cols(n_conv*S);
                for (int64_t i = 0; i < n_conv*S; ++i) {
                    cols[i] = (int32_t) ((i/n_conv) % (n_hist - n_conv + 1) + i % n_conv);
                }
                ggml_backend_tensor_set(t, cols.data(), 0, ggml_nbytes(t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        verify.clear();

        const int64_t n_cols = replay ? n_hist : n_conv;

        // the cells of the ubatch start at cell 1
        ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C*n_cols, S + 2);
        ggml_tensor * x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, Ts, S);
        ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_conv + 1, C);
        ggml_set_name(state, "state");

        ggml_tensor * rows = ggml_view_2d(ctx, state, C*n_cols, S, state->nb[1], state->nb[1]);

        ggml_tensor * conv_x;
        ggml_tensor * st;
        if (replay) {
            ggml_tensor * cols = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_conv, S);
            if (!in_place) {
                // the window comes from other rows (rollback snapshots): not fused on Metal
                ggml_tensor * other = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C*n_cols, S);
                rows = ggml_view_2d(ctx, other, C*n_cols, S, other->nb[1], 0);
            }
            ggml_tensor * hist = ggml_reshape_3d(ctx, rows, C, n_hist, S);
            ggml_tensor * cat  = ggml_concat(ctx, ggml_get_rows(ctx, hist, cols), x, 1);

            const int64_t n_dst = keep ? n_conv + Ts : n_conv;
            GGML_ASSERT(n_dst <= n_hist);

            ggml_tensor * tail     = ggml_view_3d(ctx, cat, C, n_dst, S, cat->nb[1], cat->nb[2], (n_conv + Ts - n_dst)*cat->nb[1]);
            ggml_tensor * hist_all = ggml_reshape_3d(ctx, state, C, n_hist, S + 2);
            ggml_tensor * hist_dst = ggml_view_3d(ctx, hist_all, C, n_dst, S, hist_all->nb[1], hist_all->nb[2], hist_all->nb[2]);
            st     = ggml_cpy(ctx, tail, hist_dst);
            conv_x = ggml_cont(ctx, ggml_transpose(ctx, cat));
        } else {
            conv_x = ggml_concat(ctx, ggml_reshape_3d(ctx, rows, n_conv, C, S), ggml_transpose(ctx, x), 0);

            ggml_tensor * last = ggml_view_3d(ctx, conv_x, n_conv, C, S, conv_x->nb[1], conv_x->nb[2], ggml_row_size(conv_x->type, Ts));
            ggml_tensor * cell = ggml_view_2d(ctx, state, n_conv*C, S, state->nb[1], state->nb[1]);
            st = ggml_cpy(ctx, last, cell);
        }
        if (gf) {
            ggml_build_forward_expand(gf, st);
        }
        verify.push_back(st);

        ggml_tensor * out = ggml_silu(ctx, ggml_ssm_conv(ctx, conv_x, w));
        ggml_set_name(out, "out");
        verify.push_back(out);
        return out;
    }
};

// M1 fork: the pooled key of a k-pool indexer (qwen4exp build_qsa_sel): the raw keys are stored into f16 cache rows,
// then the mean of k cache rows per pool is taken by GET_ROWS + CONT + ADD x (k-1) + SCALE (the Metal kpool mean
// fusion). with tail, the mean is normed, rotated and stored into the pooled half of its rep row, as in the model.
// pattern: 0 = members next to each other, 1 = scattered cells in random order, 2 = the last pool is the padded
// dummy entry of a decode step (one cell k times)
struct test_kpool_mean : public test_case {
    const int64_t ne0;     // key width
    const int64_t k;       // rows per pool
    const int64_t n_new;   // pools
    const int64_t n_tok;   // raw keys stored in this graph
    const int     pattern;
    const bool    tail;

    static constexpr int64_t n_cells = 96;

    std::vector<ggml_tensor *> verify;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "KPOOL_MEAN";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return verify; }

    // without the tail the mean must be the same bits as on the CPU
    double max_err(ggml_backend_t backend) override {
        GGML_UNUSED(backend);
        return tail ? max_nmse_err() : 0.0;
    }
    double err(const float * a, const float * b, size_t n) override {
        if (tail) {
            return nmse(a, b, n);
        }
        size_t bad = 0;
        for (size_t i = 0; i < n; ++i) {
            bad += memcmp(&a[i], &b[i], sizeof(float)) != 0;
        }
        return (double) bad;
    }

    std::string vars() override {
        return VARS_TO_STR6(ne0, k, n_new, n_tok, pattern, tail);
    }

    test_kpool_mean(int64_t ne0 = 128, int64_t k = 4, int64_t n_new = 1, int64_t n_tok = 1, int pattern = 0, bool tail = false)
        : ne0(ne0), k(k), n_new(n_new), n_tok(n_tok), pattern(pattern), tail(tail) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        verify.clear();

        ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 2*ne0, n_cells);
        ggml_set_name(cache, "cache");

        // store the raw keys (key | zero) into their cells
        ggml_tensor * k_raw  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, n_tok);
        ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tok);
        ggml_set_name(k_idxs, "k_idxs");
        ggml_tensor * pzero  = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, n_tok), 0.0f);
        ggml_tensor * st     = ggml_set_rows(ctx, cache, ggml_concat(ctx, k_raw, pzero, 0), k_idxs);
        if (gf) {
            ggml_build_forward_expand(gf, st);
        }

        ggml_tensor * key    = ggml_view_2d(ctx, cache, ne0, n_cells, cache->nb[1], 0);
        ggml_tensor * pooled = ggml_view_2d(ctx, cache, ne0, n_cells, cache->nb[1], ggml_row_size(cache->type, ne0));

        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, n_new);
        ggml_set_name(ids, "pool_ids");
        ggml_tensor * flat = ggml_reshape_1d(ctx, ids, k*n_new);

        ggml_tensor * rows = ggml_get_rows(ctx, key, flat);
        rows = ggml_reshape_3d(ctx, rows, ne0, k, n_new);

        ggml_tensor * mean = nullptr;
        for (int64_t i = 0; i < k; ++i) {
            ggml_tensor * slice = ggml_view_2d(ctx, rows, ne0, n_new, rows->nb[2], i*rows->nb[1]);
            mean = mean ? ggml_add(ctx, mean, slice) : ggml_cont(ctx, slice);
        }
        mean = ggml_scale(ctx, mean, 1.0f/(float) k);
        ggml_set_name(mean, "mean");

        if (!tail) {
            verify.push_back(mean);
            return mean;
        }

        ggml_tensor * w   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
        ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_new);
        ggml_tensor * rep = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_new);
        ggml_set_name(pos, "pos");
        ggml_set_name(rep, "rep");

        ggml_tensor * x = ggml_mul(ctx, ggml_rms_norm(ctx, mean, 1e-6f), w);
        x = ggml_reshape_3d(ctx, x, ne0, 1, n_new);
        x = ggml_rope_ext(ctx, x, pos, nullptr, (int) ne0, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        x = ggml_reshape_2d(ctx, x, ne0, n_new);

        ggml_tensor * out = ggml_set_rows(ctx, pooled, x, rep);
        ggml_set_name(out, "out");
        verify.push_back(out);
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng(0x6b70 + (int) (ne0*131 + k*17 + n_new*7 + pattern));

        // the cells of the raw keys, then the pools: they reuse those cells, so the mean reads rows stored just before
        std::vector<int64_t> cells(n_cells);
        for (int64_t i = 0; i < n_cells; ++i) {
            cells[i] = i;
        }
        if (pattern == 1) {
            std::shuffle(cells.begin(), cells.end(), rng);
        }

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op != GGML_OP_NONE || t->view_src != nullptr) {
                continue;
            }
            if (strcmp(t->name, "k_idxs") == 0) {
                std::vector<int64_t> data(n_tok);
                for (int64_t i = 0; i < n_tok; ++i) {
                    data[i] = cells[(5 + i) % n_cells];
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "pool_ids") == 0) {
                std::vector<int32_t> data(k*n_new);
                for (int64_t j = 0; j < n_new; ++j) {
                    for (int64_t m = 0; m < k; ++m) {
                        const bool pad = pattern == 2 && j == n_new - 1;
                        data[j*k + m] = (int32_t) (pad ? cells[n_cells - 1] : cells[(5 + j*k + m) % n_cells]);
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "rep") == 0) {
                // each pool writes its own row
                std::vector<int64_t> data(n_new);
                for (int64_t j = 0; j < n_new; ++j) {
                    data[j] = cells[(5 + j*k + k - 1) % n_cells];
                }
                if (pattern == 2) {
                    data[n_new - 1] = cells[n_cells - 1];
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "pos") == 0) {
                std::vector<int32_t> data(n_new);
                for (int64_t j = 0; j < n_new; ++j) {
                    data[j] = (int32_t) (j*k + 3);
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "cache") == 0) {
                init_tensor_uniform(t, -4.0f, 4.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// the gated delta net of a recurrent layer and its inputs (build_recurrent_attn), with the nodes in the order of the
// CUDA graph_optimize: q, k = rms_norm + scale of the conv output, the gate = softplus(alpha + dt)*a, beta = sigmoid
// of its logits, the gdn, then the store of the new state and, with replay rollback, of the inputs
struct test_gdn_prologue : public test_case {
    const int64_t head_count; // k heads
    const int     v_repeat;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const bool    replay;
    const bool    keep;
    const bool    merged; // beta and alpha are the rows of one matmul

    static constexpr int64_t S      = 128;
    static constexpr int64_t n_pend = 4;

    std::vector<ggml_tensor *> verify;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GDN_PROLOGUE";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return verify; }

    std::string vars() override {
        return VARS_TO_STR7(head_count, v_repeat, n_seq_tokens, n_seqs, replay, keep, merged);
    }

    test_gdn_prologue(int64_t head_count = 2, int v_repeat = 2, int64_t n_seq_tokens = 4, int64_t n_seqs = 1, bool replay = true, bool keep = true, bool merged = false)
        : head_count(head_count), v_repeat(v_repeat), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs), replay(replay), keep(keep), merged(merged) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        verify.clear();

        const int64_t H_k = head_count;
        const int64_t H   = head_count * v_repeat;
        const int64_t T   = n_seq_tokens;
        const float   eps = 1e-6f;

        ggml_tensor * conv  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, (2*H_k + H)*S, T, n_seqs);
        ggml_tensor * ba    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2*H, T*n_seqs);
        ggml_tensor * am    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T*n_seqs);
        ggml_tensor * bm    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T*n_seqs);
        ggml_tensor * dt    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor * a     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor * pk    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, n_pend,   n_seqs);
        ggml_tensor * pv    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H,   n_pend,   n_seqs);
        ggml_tensor * pgb   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H,   2*n_pend, n_seqs);
        ggml_tensor * n_rep = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
        // the caches, the cells of the ubatch start at cell 1
        ggml_tensor * cs    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S*S*H,        n_seqs + 1);
        ggml_tensor * spk   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S*H_k*n_pend, n_seqs + 1);
        ggml_tensor * spv   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S*H*n_pend,   n_seqs + 1);
        ggml_tensor * spgb  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H*2*n_pend,   n_seqs + 1);
        ggml_set_name(a,     "a");
        ggml_set_name(pk,    "pend_k");
        ggml_set_name(pv,    "pend_v");
        ggml_set_name(pgb,   "pend_gb");
        ggml_set_name(n_rep, "n_rep");
        ggml_set_name(cs,    "cache_s");

        const size_t row = ggml_row_size(GGML_TYPE_F32, S);

        ggml_tensor * q_raw = ggml_view_4d(ctx, conv, S, H_k, T, n_seqs, row, conv->nb[1], conv->nb[2], 0);
        ggml_tensor * k_raw = ggml_view_4d(ctx, conv, S, H_k, T, n_seqs, row, conv->nb[1], conv->nb[2], H_k*row);
        ggml_tensor * v     = ggml_view_4d(ctx, conv, S, H,   T, n_seqs, row, conv->nb[1], conv->nb[2], 2*H_k*row);

        ggml_tensor * alpha;
        ggml_tensor * beta;
        if (merged) {
            beta  = ggml_view_4d(ctx, ba, 1, H, T, n_seqs, ggml_element_size(ba), ba->nb[1], ba->nb[1]*T, 0);
            alpha = ggml_view_3d(ctx, ba, H, T, n_seqs, ba->nb[1], ba->nb[1]*T, ggml_row_size(ba->type, H));
        } else {
            beta  = ggml_reshape_4d(ctx, bm, 1, H, T, n_seqs);
            alpha = ggml_reshape_3d(ctx, am, H, T, n_seqs);
        }

        ggml_tensor * state = ggml_view_2d(ctx, cs, S*S*H, n_seqs, cs->nb[1], cs->nb[1]);
        state = ggml_reshape_4d(ctx, state, S, S, H, n_seqs);

        ggml_tensor * q = ggml_scale(ctx, ggml_rms_norm(ctx, q_raw, eps/S), 1.0f/sqrtf((float) S));
        ggml_tensor * k = ggml_scale(ctx, ggml_rms_norm(ctx, k_raw, eps/S), 1.0f/sqrtf((float) S));
        ggml_tensor * g = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, dt)), a);
        g = ggml_reshape_4d(ctx, g, 1, H, T, n_seqs);
        ggml_tensor * b = ggml_sigmoid(ctx, beta);
        if (gf) {
            for (ggml_tensor * t : { q_raw, k_raw, v, alpha, beta, state, q, k, g, b }) {
                ggml_build_forward_expand(gf, t);
            }
        }

        ggml_tensor * out = replay
            ? ggml_gated_delta_net_ext(ctx, q, k, v, g, b, state, pk, pv, pgb, n_rep, keep)
            : ggml_gated_delta_net_ext(ctx, q, k, v, g, b, state, nullptr, nullptr, nullptr, nullptr, false);

        const auto add_store = [&](ggml_tensor * src, ggml_tensor * dst) {
            ggml_tensor * st = ggml_cpy(ctx, src, dst);
            if (gf) {
                ggml_build_forward_expand(gf, st);
            }
            verify.push_back(st);
        };

        add_store(ggml_view_2d(ctx, out, S*S*H, n_seqs, ggml_row_size(out->type, S*S*H), ggml_row_size(out->type, S*H*T*n_seqs)),
                  ggml_view_2d(ctx, cs, S*S*H, n_seqs, cs->nb[1], cs->nb[1]));

        const int64_t n_st = std::min(T, n_pend);
        const auto store = [&](ggml_tensor * x, ggml_tensor * cache, int64_t n_slots, int64_t t0) {
            ggml_tensor * c = ggml_reshape_4d(ctx, cache, x->ne[0], x->ne[1], n_slots, n_seqs + 1);
            add_store(ggml_view_4d(ctx, x, x->ne[0], x->ne[1], n_st, n_seqs, x->nb[1], x->nb[2], x->nb[3], 0),
                      ggml_view_4d(ctx, c, x->ne[0], x->ne[1], n_st, n_seqs, c->nb[1], c->nb[2], c->nb[3], c->nb[3] + t0*c->nb[2]));
        };
        if (replay) {
            store(k, spk,  n_pend,   0);
            store(v, spv,  n_pend,   0);
            store(g, spgb, 2*n_pend, 0);
            store(b, spgb, 2*n_pend, n_pend);
        }

        ggml_tensor * attn = ggml_view_4d(ctx, out, S, H, T, n_seqs, row, ggml_row_size(out->type, S*H), ggml_row_size(out->type, S*H*T), 0);
        attn = ggml_dup(ctx, attn);
        ggml_set_name(attn, "attn");
        verify.push_back(attn);
        return attn;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng(0x6d4e);
        const int64_t H = head_count * v_repeat;

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op != GGML_OP_NONE || t->view_src != nullptr) {
                continue;
            }
            if (strcmp(t->name, "a") == 0) {
                init_tensor_uniform(t, -2.0f, -0.1f);
            } else if (strcmp(t->name, "cache_s") == 0) {
                init_tensor_uniform(t, -0.1f, 0.1f);
            } else if (strcmp(t->name, "n_rep") == 0) {
                std::vector<int32_t> data(n_seqs);
                for (int64_t i = 0; i < n_seqs; ++i) {
                    data[i] = std::uniform_int_distribution<int32_t>(1, n_pend)(rng);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "pend_k") == 0) {
                // unit rows, as the l2 norm leaves them
                std::vector<float> data(ggml_nelements(t));
                std::uniform_real_distribution<float> u(-1.0f, 1.0f);
                for (int64_t i = 0; i < ggml_nelements(t)/S; ++i) {
                    float n2 = 0.0f;
                    for (int64_t j = 0; j < S; ++j) { data[i*S + j] = u(rng); n2 += data[i*S + j]*data[i*S + j]; }
                    for (int64_t j = 0; j < S; ++j) { data[i*S + j] /= sqrtf(n2); }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else if (strcmp(t->name, "pend_gb") == 0) {
                // the gates < 0, then the betas in [0, 1]
                std::vector<float> data(ggml_nelements(t));
                std::uniform_real_distribution<float> u(0.0f, 1.0f);
                for (int64_t i = 0; i < ggml_nelements(t); ++i) {
                    data[i] = (i/H) % (2*n_pend) < n_pend ? -2.0f*u(rng) - 1e-4f : u(rng);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// M1 fork: the decode indexer of a k-pool model reads its pooled keys from cache rows (raw key | pooled key) picked
// by an index list: GET_ROWS + RESHAPE + LIGHTNING_INDEXER, which the Metal backend runs as one gather kernel.
// order: 0 = every 4th row (evenly spaced), 1 = shuffled, 2 = evenly spaced with one row swapped every 37 keys
struct test_lightning_indexer_gather : public test_case {
    const int64_t nh;
    const int64_t n_pool;
    const int64_t nb;
    const int     order;

    std::string vars() override {
        return VARS_TO_STR4(nh, n_pool, nb, order);
    }

    double max_nmse_err() override {
        return 1e-6;
    }

    test_lightning_indexer_gather(int64_t nh = 4, int64_t n_pool = 1000, int64_t nb = 1, int order = 0)
        : nh(nh), n_pool(n_pool), nb(nb), order(order) {}

    // the backend sees GET_ROWS and the indexer together only in a whole-graph run
    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t dk = 128;

        ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 2*dk, 4*n_pool);
        ggml_set_name(cache, "cache");

        ggml_tensor * rows = ggml_view_2d(ctx, cache, dk, 4*n_pool, cache->nb[1], dk*ggml_element_size(cache));

        ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pool);
        ggml_set_name(idx, "idx");

        ggml_tensor * g = ggml_get_rows(ctx, rows, idx);
        ggml_tensor * k = ggml_reshape_3d(ctx, g, dk, 1, n_pool);

        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dk, nh, nb, 1);
        ggml_set_name(q, "q");

        ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, nh, nb, 1, 1);
        ggml_set_name(w, "w");

        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_pool, nb, 1, 1);
        ggml_set_name(m, "m");

        ggml_tensor * out = ggml_lightning_indexer(ctx, q, k, w, m);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "idx") == 0) {
                std::vector<int32_t> v(n_pool);
                for (int64_t i = 0; i < n_pool; ++i) {
                    v[i] = (int32_t) (4*i + 3);
                }
                if (order == 1) {
                    std::mt19937 gen(1234);
                    std::shuffle(v.begin(), v.end(), gen);
                } else if (order == 2) {
                    for (int64_t i = 0; i + 1 < n_pool; i += 37) {
                        std::swap(v[i], v[i + 1]);
                    }
                }
                ggml_backend_tensor_set(t, v.data(), 0, v.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "m") == 0) {
                init_tensor_kq_mask(t);
            } else if (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16) {
                init_tensor_uniform(t);
            }
        }
    }
};

// cpg: a few wide rows with ties (every row filled). mode 0: m values tied exactly at the k-th place and all of
// them kept; mode 1: values drawn from m levels (ties everywhere, more ties than slots when m is small)
struct test_top_k_rows_ties : public test_top_k {
    const int mode;
    const int m;

    test_top_k_rows_ties(std::array<int64_t, 4> ne, int k, int mode, int m)
        : test_top_k(GGML_TYPE_F32, ne, k, true), mode(mode), m(m) {}

    std::string vars() override {
        return test_top_k::vars() + ",mode=" + std::to_string(mode) + ",m=" + std::to_string(m);
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::random_device rd;
        std::default_random_engine rng(rd());
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            const int64_t n = t->ne[0];
            std::vector<float> data(n);
            for (int64_t r = 0; r < ggml_nrows(t); r++) {
                for (int64_t i = 0; i < n; i++) {
                    if (mode == 0) {
                        data[i] = (i >= n - k && i < n - k + m) ? (float) (n - k) : (float) i;
                    } else {
                        data[i] = (float) (rng() % (unsigned) m);
                    }
                }
                std::shuffle(data.begin(), data.end(), rng);
                ggml_backend_tensor_set(t, data.data(), r * t->nb[1], n * sizeof(float));
            }
        }
    }
};

} // namespace

// whole-graph tests, called by add_eval_cases_fusion
void add_eval_cases_fork_fusion(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // M1 fork: q8_0 mat-vec + SCALE + silu of the leading rows (gate down fold). The first six fuse on Metal,
    // the others must fall back to the plain path
    test_cases.emplace_back(new test_mm_scale_view_silu(GGML_TYPE_Q8_0, 8192, 260, 256, 1, 0.25f, 0.0f, false));
    test_cases.emplace_back(new test_mm_scale_view_silu(GGML_TYPE_Q8_0, 2048, 260, 256, 1, 0.25f, 0.0f, false));
    test_cases.emplace_back(new test_mm_scale_view_silu(GGML_TYPE_Q8_0, 8192, 268, 256, 1, 0.25f, 0.0f, false));
    test_cases.emplace_back(new test_mm_scale_view_silu(GGML_TYPE_Q8_0, 8192, 260, 260, 1, 0.25f, 0.0f, false));
    test_cases.emplace_back(new test_mm_scale_view_silu(GGML_TYPE_Q8_0, 4096, 1028, 1024, 1, 4.0f, 0.0f, false));
    test_cases.emplace_back(new test_mm_scale_view_silu(GGML_TYPE_Q8_0, 1056, 260, 8, 1, 0.5f, 0.0f, false));
    test_cases.emplace_back(new test_mm_scale_view_silu(GGML_TYPE_Q8_0, 8192, 260, 256, 1, 0.3f,  0.0f, false));
    test_cases.emplace_back(new test_mm_scale_view_silu(GGML_TYPE_Q8_0, 8192, 260, 256, 1, 0.25f, 0.1f, false));
    test_cases.emplace_back(new test_mm_scale_view_silu(GGML_TYPE_Q8_0, 8192, 260, 256, 2, 0.25f, 0.0f, false));
    test_cases.emplace_back(new test_mm_scale_view_silu(GGML_TYPE_Q8_0, 1024, 260, 256, 1, 0.25f, 0.0f, false));
    test_cases.emplace_back(new test_mm_scale_view_silu(GGML_TYPE_F16,  8192, 260, 256, 1, 0.25f, 0.0f, false));
    test_cases.emplace_back(new test_mm_scale_view_silu(GGML_TYPE_Q8_0, 8192, 260, 256, 1, 0.25f, 0.0f, true));

    // cpg: the gate fold at 2..8 tokens (few-row MMA kernel + SCALE + silu). 9 tokens and the non-matching forms
    // must fall back to the plain path
    for (int64_t nt : {2, 3, 4, 5, 8, 9}) {
        test_cases.emplace_back(new test_mm_scale_view_silu(GGML_TYPE_Q8_0, 8192, 260, 256, nt, 0.25f, 0.0f, false));
        test_cases.emplace_back(new test_mm_scale_view_silu(GGML_TYPE_Q8_0, 2048, 260, 256, nt, 0.25f, 0.0f, false));
        test_cases.emplace_back(new test_mm_scale_view_silu(GGML_TYPE_Q8_0, 4096, 1028, 1024, nt, 4.0f, 0.0f, false));
        test_cases.emplace_back(new test_mm_scale_view_silu(GGML_TYPE_Q8_0, 8192, 260, 260, nt, 0.25f, 0.0f, false));
        test_cases.emplace_back(new test_mm_scale_view_silu(GGML_TYPE_Q8_0, 1056, 260, 8, nt, 0.5f, 0.0f, false));
    }
    test_cases.emplace_back(new test_mm_scale_view_silu(GGML_TYPE_Q8_0, 8192, 260, 256, 4, 0.3f,  0.0f, false));
    test_cases.emplace_back(new test_mm_scale_view_silu(GGML_TYPE_Q8_0, 8192, 260, 256, 4, 0.25f, 0.1f, false));
    test_cases.emplace_back(new test_mm_scale_view_silu(GGML_TYPE_F16,  8192, 260, 256, 4, 0.25f, 0.0f, false));
    test_cases.emplace_back(new test_mm_scale_view_silu(GGML_TYPE_Q4_0, 8192, 260, 256, 4, 0.25f, 0.0f, false));
    test_cases.emplace_back(new test_mm_scale_view_silu(GGML_TYPE_Q8_0, 8192, 260, 256, 4, 0.25f, 0.0f, true));

    // conv state + store + ssm_conv + silu fusion; with 40 tokens it is not fused
    for (bool keep : { true, false }) {
        test_cases.emplace_back(new test_ssm_conv_state(1024,  1, 1, true, keep));
        test_cases.emplace_back(new test_ssm_conv_state(1024,  4, 1, true, keep));
        test_cases.emplace_back(new test_ssm_conv_state(256,   3, 5, true, keep));
    }
    test_cases.emplace_back(new test_ssm_conv_state(10240, 4, 1, true, true));
    test_cases.emplace_back(new test_ssm_conv_state(1024, 32, 2, true, false));
    test_cases.emplace_back(new test_ssm_conv_state(1024, 40, 1, true, false));
    for (int64_t Ts : { 1, 2, 8, 32, 40 }) {
        test_cases.emplace_back(new test_ssm_conv_state(1024, Ts, 1, false, false));
    }
    test_cases.emplace_back(new test_ssm_conv_state(10240, 1, 1, false, false));
    test_cases.emplace_back(new test_ssm_conv_state(256,   3, 5, false, false));

    // M1 fork: replay conv fusion on Metal (GGML_METAL_SSM_REPLAY_OFF / _VERIFY): channel counts, 1..8 and 32 new
    // columns, both store forms; 33 new columns and a window read from other rows are not fused
    for (int64_t C : { 64, 1000, 6144, 8192 }) {
        for (int64_t Ts : { 1, 2, 3, 4, 5, 6, 7, 8, 32 }) {
            for (bool keep : { true, false }) {
                const int64_t n_pend = keep ? std::max<int64_t>(4, Ts) : 4;
                test_cases.emplace_back(new test_ssm_conv_state(C, Ts, 1, true, keep, n_pend, true));
            }
        }
    }
    test_cases.emplace_back(new test_ssm_conv_state(6144, 4, 3, true, true,  4, true));
    test_cases.emplace_back(new test_ssm_conv_state(6144, 4, 3, true, false, 4, true));
    test_cases.emplace_back(new test_ssm_conv_state(1000, 33, 1, true, false, 4, true));
    test_cases.emplace_back(new test_ssm_conv_state(6144, 4, 1, true, true,  4, false));
    test_cases.emplace_back(new test_ssm_conv_state(6144, 1, 2, true, false, 4, false));

    // M1 fork: k-pool mean fusion (pooled indexer key); k = 5 is not fused
    for (int64_t ne0 : { 128, 64, 32, 100 }) {
        for (int64_t n_new : { 1, 2, 3, 5, 8 }) {
            for (int pattern : { 0, 1, 2 }) {
                test_cases.emplace_back(new test_kpool_mean(ne0, 4, n_new, 4, pattern, false));
            }
        }
    }
    for (int64_t n_new : { 1, 2, 4, 6, 7, 8 }) {
        test_cases.emplace_back(new test_kpool_mean(128, 4, n_new, 1, 2, false));
    }
    for (int64_t k : { 2, 3, 5 }) {
        for (int pattern : { 0, 1, 2 }) {
            test_cases.emplace_back(new test_kpool_mean(128, k, 3, 4, pattern, false));
        }
    }
    test_cases.emplace_back(new test_kpool_mean(256, 4, 2, 8, 1, false));
    for (int64_t n_new : { 1, 2, 8 }) {
        for (int pattern : { 0, 1, 2 }) {
            test_cases.emplace_back(new test_kpool_mean(128, 4, n_new, 4, pattern, true));
        }
    }

    // gdn + its inputs + the stores fusion; with replay and 5 tokens, or without it and 65 tokens, it is not fused
    test_cases.emplace_back(new test_gdn_prologue(2,  2,  4, 1, true,  true,  false));
    test_cases.emplace_back(new test_gdn_prologue(16, 3,  4, 1, true,  true,  false));
    test_cases.emplace_back(new test_gdn_prologue(16, 3,  1, 1, true,  false, false));
    test_cases.emplace_back(new test_gdn_prologue(4,  3,  2, 3, true,  true,  true));
    test_cases.emplace_back(new test_gdn_prologue(4,  1,  3, 2, true,  false, true));
    test_cases.emplace_back(new test_gdn_prologue(2,  2,  5, 1, true,  false, false));
    test_cases.emplace_back(new test_gdn_prologue(16, 3,  1, 1, false, false, false));
    test_cases.emplace_back(new test_gdn_prologue(16, 3,  8, 1, false, false, false));
    test_cases.emplace_back(new test_gdn_prologue(4,  3,  3, 2, false, false, true));
    test_cases.emplace_back(new test_gdn_prologue(16, 3, 65, 1, false, false, false));

    // M1 fork: the gather form of the k-pool decode indexer (pooled keys picked from the cache rows)
    for (int order : { 0, 1, 2 }) {
        for (int64_t n_pool : { 7, 8, 63, 64, 65, 255, 256, 257, 1000, 4103 }) {
            for (int64_t nb : { 1, 2, 3, 4, 5, 8, 9 }) {
                test_cases.emplace_back(new test_lightning_indexer_gather(4, n_pool, nb, order));
            }
        }
    }
    test_cases.emplace_back(new test_lightning_indexer_gather(4, 65537, 1, 0));
    test_cases.emplace_back(new test_lightning_indexer_gather(4, 65537, 4, 0));
    test_cases.emplace_back(new test_lightning_indexer_gather(2, 1000, 3, 0));
    test_cases.emplace_back(new test_lightning_indexer_gather(1, 1000, 3, 2));
}

// called by the group of TOP_K
void add_eval_cases_fork_top_k(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // cpg: two-step top-k of 1..8 wide rows (9 rows keep the single-threadgroup kernel), with and without ties
    for (int64_t nr : {1, 2, 3, 4, 5, 8, 9}) {
        for (int64_t n : {65535, 65536, 65600, 65601, 262400}) {
            for (int k : {33, 512}) {
                test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {n, nr, 1, 1}, k));
                test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {n, nr, 1, 1}, k, true));
                test_cases.emplace_back(new test_top_k_rows_ties({n, nr, 1, 1}, k, 0, 31));
                test_cases.emplace_back(new test_top_k_rows_ties({n, nr, 1, 1}, k, 1, 3));
                test_cases.emplace_back(new test_top_k_rows_ties({n, nr, 1, 1}, k, 1, (int) (n/8)));
            }
        }
    }
}

void add_perf_cases_fork_fusion(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // cpg: 12 gates in a chain (one Qwen 4 token step has 80; 12 fit the 128-tensor test context), 1, 2, 4 and 8 tokens
    for (int64_t nt : {1, 2, 4, 8}) {
        test_cases.emplace_back(new test_gate_chain(nt, 12));
    }
}

void add_perf_cases_fork_top_k(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // cpg: the indexer selection of a draft check pass (1 + n tokens) at depth: 512 of 65536 (262k) and of 250000 (1M)
    // (98304 to 196608: where the two steps for several rows start to pay; 32768 is the smallest width that takes them)
    for (auto cols : {32768, 65536, 98304, 131072, 196608, 250000}) {
        for (auto nrows : {1, 2, 3, 4, 8, 9}) {
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {cols, nrows, 1, 1}, 512));
        }
    }
}
