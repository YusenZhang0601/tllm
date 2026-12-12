#include "qwen4/model.h"
#include "qwen4/thread_pool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace qwen4 {

namespace {

#ifdef _WIN32
static bool set_win_timer_1ms(bool enable) noexcept {
    static HMODULE h_winmm = LoadLibraryA("winmm.dll");
    if (!h_winmm) return false;
    using TimerFn = unsigned int (__stdcall *)(unsigned int);
    static auto fn_begin = reinterpret_cast<TimerFn>(GetProcAddress(h_winmm, "timeBeginPeriod"));
    static auto fn_end   = reinterpret_cast<TimerFn>(GetProcAddress(h_winmm, "timeEndPeriod"));
    if (enable)  return fn_begin ? (fn_begin(1u) == 0u) : false;
    else         return fn_end   ? (fn_end(1u)   == 0u) : false;
}
#endif

inline double now_ms() noexcept {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static std::string blk_name(uint32_t il, const char* suffix) {
    return "blk." + std::to_string(il) + "." + suffix;
}

static void parse_dump_spec(const std::string& spec,
                            bool& dump_all,
                            std::unordered_set<std::string>& out) {
    dump_all = false;
    out.clear();
    if (spec.empty()) return;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t a = 0;
        while (a < item.size() && (item[a] == ' ' || item[a] == '\t')) ++a;
        size_t b = item.size();
        while (b > a && (item[b - 1] == ' ' || item[b - 1] == '\t')) --b;
        if (b <= a) continue;
        std::string tok = item.substr(a, b - a);
        if (tok == "all" || tok == "*") {
            dump_all = true;
        } else {
            out.insert(tok);
        }
    }
}

static void free_weight_gpu(CudaRuntime& cuda, WeightTensor& w) {
    if (w.on_gpu && w.d_ptr != 0) {
        cuda.free_vram(w.d_ptr, static_cast<size_t>(w.desc.nbytes));
        w.d_ptr  = 0;
        w.on_gpu = false;
    }
}

} // namespace

Qwen4Engine::~Qwen4Engine() {
    unload();
}

void Qwen4Engine::unload() {
    // CRITICAL TEARDOWN ORDER: stop async swap worker & CPU doorbell listener & destroy graphs/KV/doorbell/PLE
    // BEFORE freeing VRAM slabs or shutting down CUDA context!
    drain_async_dynamic_swap();
    {
        std::lock_guard<std::mutex> lk(dyn_swap_mu_);
        dyn_swap_stop_ = true;
    }
    dyn_swap_cv_.notify_all();
    if (dyn_swap_worker_.joinable()) {
        dyn_swap_worker_.join();
    }
    dyn_swap_worker_started_ = false;
    dyn_swap_stop_           = false;
    dyn_swap_busy_           = false;
    dyn_swap_ready_.store(false, std::memory_order_release);
    dyn_swap_batch_.clear();

    het_engine_.stop_doorbell_listener();
    het_engine_.shutdown();
    graph_bank_.invalidate_all();
    tiered_kv_.shutdown();
    use_tiered_kv_ = false;
    doorbell_chan_.release();
    ple_.close();
    tok_embd_cache_.close();
    q4pack_.close();

    if (cuda_.is_ready()) {
        if (d_x_buf_)              { cuda_.free_vram(d_x_buf_,              12288 * sizeof(float)); d_x_buf_ = 0; }
        if (d_y_buf_)              { cuda_.free_vram(d_y_buf_,              std::max<size_t>(cfg_.n_vocab, 12288u) * sizeof(float)); d_y_buf_ = 0; }
        if (d_exp_tmp_)            { cuda_.free_vram(d_exp_tmp_,            cfg_.n_embd * sizeof(float)); d_exp_tmp_ = 0; }
        if (d_exp_gate_)           { cuda_.free_vram(d_exp_gate_,           MAX_DECODE_M * cfg_.n_ff_exp * sizeof(float)); d_exp_gate_ = 0; }
        if (d_exp_up_)             { cuda_.free_vram(d_exp_up_,             MAX_DECODE_M * cfg_.n_ff_exp * sizeof(float)); d_exp_up_ = 0; }

        if (d_emb_buf_)            { cuda_.free_vram(d_emb_buf_,            MAX_DECODE_M * 2048 * sizeof(float)); d_emb_buf_ = 0; }
        if (d_res_hc_)             { cuda_.free_vram(d_res_hc_,             MAX_DECODE_M * 8192 * sizeof(float)); d_res_hc_ = 0; }
        if (d_mtp_res_hc_)         { cuda_.free_vram(d_mtp_res_hc_,         2 * 8192 * sizeof(float)); d_mtp_res_hc_ = 0; }
        if (d_hc_xn_)              { cuda_.free_vram(d_hc_xn_,              MAX_DECODE_M * 8192 * sizeof(float)); d_hc_xn_ = 0; }
        if (d_hc_lo_inj_)          { cuda_.free_vram(d_hc_lo_inj_,          MAX_DECODE_M * 264 * sizeof(float));  d_hc_lo_inj_ = 0; }
        if (d_hc_lo_)              { cuda_.free_vram(d_hc_lo_,              MAX_DECODE_M * 256 * sizeof(float));  d_hc_lo_ = 0; }
        if (d_hc_inj_attn_)        { cuda_.free_vram(d_hc_inj_attn_,        MAX_DECODE_M * 4 * sizeof(float));    d_hc_inj_attn_ = 0; }
        if (d_hc_inj_ffn_)         { cuda_.free_vram(d_hc_inj_ffn_,         MAX_DECODE_M * 4 * sizeof(float));    d_hc_inj_ffn_ = 0; }
        if (d_hc_gate_)            { cuda_.free_vram(d_hc_gate_,            MAX_DECODE_M * 8192 * sizeof(float)); d_hc_gate_ = 0; }
        if (d_mixed_)              { cuda_.free_vram(d_mixed_,              MAX_DECODE_M * 2048 * sizeof(float)); d_mixed_ = 0; }
        if (d_block_out_)          { cuda_.free_vram(d_block_out_,          MAX_DECODE_M * 2048 * sizeof(float)); d_block_out_ = 0; }
        if (d_qkvz_)               { cuda_.free_vram(d_qkvz_,               MAX_DECODE_M * 12288 * sizeof(float)); d_qkvz_ = 0; }
        if (d_ba_)                 { cuda_.free_vram(d_ba_,                 MAX_DECODE_M * 64 * sizeof(float));   d_ba_ = 0; }
        if (d_gdn_q_)              { cuda_.free_vram(d_gdn_q_,              2048 * sizeof(float)); d_gdn_q_ = 0; }
        if (d_gdn_k_)              { cuda_.free_vram(d_gdn_k_,              2048 * sizeof(float)); d_gdn_k_ = 0; }
        if (d_gdn_v_)              { cuda_.free_vram(d_gdn_v_,              4096 * sizeof(float)); d_gdn_v_ = 0; }
        if (d_gdn_out_)            { cuda_.free_vram(d_gdn_out_,            MAX_DECODE_M * 4096 * sizeof(float)); d_gdn_out_ = 0; }
        if (d_qsa_idx_k_)          { cuda_.free_vram(d_qsa_idx_k_,          MAX_DECODE_M * 128 * sizeof(float));  d_qsa_idx_k_ = 0; }
        if (d_qsa_idx_q_)          { cuda_.free_vram(d_qsa_idx_q_,          MAX_DECODE_M * 512 * sizeof(float));  d_qsa_idx_q_ = 0; }
        if (d_qsa_q_full_)         { cuda_.free_vram(d_qsa_q_full_,         MAX_DECODE_M * 8192 * sizeof(float)); d_qsa_q_full_ = 0; }
        if (d_qsa_k_)              { cuda_.free_vram(d_qsa_k_,              MAX_DECODE_M * 512 * sizeof(float));  d_qsa_k_ = 0; }
        if (d_qsa_v_)              { cuda_.free_vram(d_qsa_v_,              MAX_DECODE_M * 512 * sizeof(float));  d_qsa_v_ = 0; }
        if (d_router_logits_)      { cuda_.free_vram(d_router_logits_,      MAX_DECODE_M * 256 * sizeof(float));  d_router_logits_ = 0; }

        for (CUdeviceptr_t p : d_ple_hist_slots_) {
            if (p) cuda_.free_vram(p, 9 * 8192 * sizeof(float));
        }
        d_ple_hist_slots_.clear();
        d_ple_hist_ = 0;
        if (d_ple_key_)            { cuda_.free_vram(d_ple_key_,            MAX_DECODE_M * 8192 * sizeof(float)); d_ple_key_ = 0; }
        if (d_ple_val_)            { cuda_.free_vram(d_ple_val_,            MAX_DECODE_M * 2048 * sizeof(float)); d_ple_val_ = 0; }
        if (d_ple_probe_)          { cuda_.free_vram(d_ple_probe_,          8192 * sizeof(float)); d_ple_probe_ = 0; }
        if (d_qsa_q_cur_)          { cuda_.free_vram(d_qsa_q_cur_,          MAX_DECODE_M * 4096 * sizeof(float)); d_qsa_q_cur_ = 0; }
        if (d_qsa_q_gate_)         { cuda_.free_vram(d_qsa_q_gate_,         MAX_DECODE_M * 4096 * sizeof(float)); d_qsa_q_gate_ = 0; }
        if (d_qsa_k_cur_)          { cuda_.free_vram(d_qsa_k_cur_,          MAX_DECODE_M * 512 * sizeof(float));  d_qsa_k_cur_ = 0; }
        if (d_qsa_attn_out_)       { cuda_.free_vram(d_qsa_attn_out_,       MAX_DECODE_M * 4096 * sizeof(float)); d_qsa_attn_out_ = 0; }
        if (d_qsa_scores_)         { cuda_.free_vram(d_qsa_scores_,         d_qsa_scores_bytes_);  d_qsa_scores_ = 0; d_qsa_scores_bytes_ = 0; }
        if (d_qsa_sel_blks_)       { cuda_.free_vram(d_qsa_sel_blks_,       MAX_DECODE_M * 512 * sizeof(uint32_t)); d_qsa_sel_blks_ = 0; }
        if (d_qsa_sel_t1_slots_)   { cuda_.free_vram(d_qsa_sel_t1_slots_,   MAX_DECODE_M * 512 * sizeof(int32_t));  d_qsa_sel_t1_slots_ = 0; }
        if (d_qsa_n_sel_)          { cuda_.free_vram(d_qsa_n_sel_,          MAX_DECODE_M * sizeof(int32_t));        d_qsa_n_sel_ = 0; }
        if (d_qsa_split_scratch_)  { cuda_.free_vram(d_qsa_split_scratch_,  MAX_DECODE_M * 8 * 16 * 258 * sizeof(float)); d_qsa_split_scratch_ = 0; }

        if (d_pend_k_all_)         { cuda_.free_vram(d_pend_k_all_,         d_pend_k_bytes_);    d_pend_k_all_ = 0;    d_pend_k_bytes_ = 0; }
        if (d_pend_v_all_)         { cuda_.free_vram(d_pend_v_all_,         d_pend_v_bytes_);    d_pend_v_all_ = 0;    d_pend_v_bytes_ = 0; }
        if (d_pend_g_all_)         { cuda_.free_vram(d_pend_g_all_,         d_pend_g_bytes_);    d_pend_g_all_ = 0;    d_pend_g_bytes_ = 0; }
        if (d_pend_beta_all_)      { cuda_.free_vram(d_pend_beta_all_,      d_pend_beta_bytes_); d_pend_beta_all_ = 0; d_pend_beta_bytes_ = 0; }
        if (d_pend_conv_all_)      { cuda_.free_vram(d_pend_conv_all_,      d_pend_conv_bytes_); d_pend_conv_all_ = 0; d_pend_conv_bytes_ = 0; }
        if (d_pend_ple_norm_g_)    { cuda_.free_vram(d_pend_ple_norm_g_,    MAX_DECODE_M * 8192 * sizeof(float)); d_pend_ple_norm_g_ = 0; }

        if (d_top_ids_)            { cuda_.free_vram(d_top_ids_,            MAX_DECODE_M * 8 * sizeof(int32_t));  d_top_ids_ = 0; }
        if (d_session_top_ids_)    { cuda_.free_vram(d_session_top_ids_,    static_cast<size_t>(cfg_.n_layer()) * MAX_DECODE_M * 8 * sizeof(int32_t)); d_session_top_ids_ = 0; }
        if (d_top_w_)              { cuda_.free_vram(d_top_w_,              MAX_DECODE_M * 8 * sizeof(float));    d_top_w_ = 0; }
        if (d_shared_gate_)        { cuda_.free_vram(d_shared_gate_,        MAX_DECODE_M * sizeof(float));        d_shared_gate_ = 0; }
        if (d_shared_out_)         { cuda_.free_vram(d_shared_out_,         MAX_DECODE_M * 2048 * sizeof(float)); d_shared_out_ = 0; }
        if (d_hot_gate_list_)      { cuda_.free_vram(d_hot_gate_list_,      MAX_DECODE_M * 8 * sizeof(uint64_t)); d_hot_gate_list_ = 0; }
        if (d_hot_up_list_)        { cuda_.free_vram(d_hot_up_list_,        MAX_DECODE_M * 8 * sizeof(uint64_t)); d_hot_up_list_ = 0; }
        if (d_hot_down_list_)      { cuda_.free_vram(d_hot_down_list_,      MAX_DECODE_M * 8 * sizeof(uint64_t)); d_hot_down_list_ = 0; }
        if (d_hot_tok_list_)       { cuda_.free_vram(d_hot_tok_list_,       MAX_DECODE_M * 8 * sizeof(int32_t));  d_hot_tok_list_ = 0; }
        if (d_hot_slot_list_)      { cuda_.free_vram(d_hot_slot_list_,      MAX_DECODE_M * 8 * sizeof(int32_t));  d_hot_slot_list_ = 0; }
        if (d_hot_out_rank_)       { cuda_.free_vram(d_hot_out_rank_,       MAX_DECODE_M * 8 * sizeof(int32_t));  d_hot_out_rank_ = 0; }
        if (d_n_hot_)              { cuda_.free_vram(d_n_hot_,              sizeof(int32_t));       d_n_hot_ = 0; }
        if (d_slot_cold_job_)      { cuda_.free_vram(d_slot_cold_job_,      MAX_DECODE_M * 8 * sizeof(int32_t));  d_slot_cold_job_ = 0; }
        if (d_seq_counter_)        { cuda_.free_vram(d_seq_counter_,        sizeof(uint64_t));      d_seq_counter_ = 0; }
        if (d_expected_done_)      { cuda_.free_vram(d_expected_done_,      sizeof(uint64_t));      d_expected_done_ = 0; }
        if (d_timeout_flag_)       { cuda_.free_vram(d_timeout_flag_,       sizeof(uint32_t));      d_timeout_flag_ = 0; }
        if (d_router_arrive_)      { cuda_.free_vram(d_router_arrive_,      sizeof(uint32_t));      d_router_arrive_ = 0; }
        if (d_hot_exp_gate_)       { cuda_.free_vram(d_hot_exp_gate_,       MAX_DECODE_M * 8 * 512 * sizeof(float));  d_hot_exp_gate_ = 0; }
        if (d_hot_exp_up_)         { cuda_.free_vram(d_hot_exp_up_,         MAX_DECODE_M * 8 * 512 * sizeof(float));  d_hot_exp_up_ = 0; }
        if (d_gpu_exp_outs_)       { cuda_.free_vram(d_gpu_exp_outs_,       MAX_DECODE_M * 8 * 2048 * sizeof(float)); d_gpu_exp_outs_ = 0; }
        if (d_out_blk_val_)        { cuda_.free_vram(d_out_blk_val_,        MAX_DECODE_M * 2048 * sizeof(float));     d_out_blk_val_ = 0; }
        if (d_out_blk_id_)         { cuda_.free_vram(d_out_blk_id_,         MAX_DECODE_M * 2048 * sizeof(int32_t));   d_out_blk_id_ = 0; }
        if (d_out_argmax_tok_)     { cuda_.free_vram(d_out_argmax_tok_,     MAX_DECODE_M * sizeof(int32_t));          d_out_argmax_tok_ = 0; }
        if (d_splitk_buf0_)        { cuda_.free_vram(d_splitk_buf0_,        MAX_DECODE_M * 8192 * sizeof(float));     d_splitk_buf0_ = 0; }
        if (d_splitk_buf1_)        { cuda_.free_vram(d_splitk_buf1_,        MAX_DECODE_M * 8192 * sizeof(float));     d_splitk_buf1_ = 0; }

        if (d_pf_res_hc_alloc_)    { cuda_.free_vram(d_pf_res_hc_alloc_,    static_cast<size_t>(pf_chunk_c_ + 1u) * 8192u * sizeof(float)); d_pf_res_hc_alloc_ = 0; d_pf_res_hc_ = 0; }
        if (d_pf_mixed_)           { cuda_.free_vram(d_pf_mixed_,           static_cast<size_t>(pf_chunk_c_) * 2048u * sizeof(float));      d_pf_mixed_ = 0; }
        if (d_pf_block_out_)       { cuda_.free_vram(d_pf_block_out_,       static_cast<size_t>(pf_chunk_c_) * 2048u * sizeof(float));      d_pf_block_out_ = 0; }
        if (d_pf_router_)          { cuda_.free_vram(d_pf_router_,          static_cast<size_t>(pf_chunk_c_) * 256u * sizeof(float));       d_pf_router_ = 0; }
        if (d_pf_inj_)             { cuda_.free_vram(d_pf_inj_,             static_cast<size_t>(pf_chunk_c_) * 4u * sizeof(float));         d_pf_inj_ = 0; }
        if (d_pf_shared_gate_)     { cuda_.free_vram(d_pf_shared_gate_,     static_cast<size_t>(pf_chunk_c_) * sizeof(float));              d_pf_shared_gate_ = 0; }
        if (d_pf_xn_)              { cuda_.free_vram(d_pf_xn_,              static_cast<size_t>(PF_SUB_B) * 8192u * sizeof(float));         d_pf_xn_ = 0; }
        if (d_pf_qkvz_)            { cuda_.free_vram(d_pf_qkvz_,            std::max<size_t>(static_cast<size_t>(PF_SUB_B) * 12288u, static_cast<size_t>(pf_chunk_c_) * 2048u) * sizeof(float)); d_pf_qkvz_ = 0; }
        if (d_pf_q_cur_)           { cuda_.free_vram(d_pf_q_cur_,           std::max<size_t>(static_cast<size_t>(PF_SUB_B) * 4096u,  static_cast<size_t>(pf_chunk_c_) * 512u)  * sizeof(float)); d_pf_q_cur_ = 0; }
        if (d_pf_q_gate_)          { cuda_.free_vram(d_pf_q_gate_,          std::max<size_t>(static_cast<size_t>(PF_SUB_B) * 4096u,  static_cast<size_t>(pf_chunk_c_) * 512u)  * sizeof(float)); d_pf_q_gate_ = 0; }
        if (d_pf_attn_out_)        { cuda_.free_vram(d_pf_attn_out_,        static_cast<size_t>(PF_SUB_B) * 4096u * sizeof(float));         d_pf_attn_out_ = 0; }
        if (d_pf_lo_inj_)          { cuda_.free_vram(d_pf_lo_inj_,          static_cast<size_t>(PF_SUB_B) * 264u * sizeof(float));          d_pf_lo_inj_ = 0; }
        if (d_pf_lo_)              { cuda_.free_vram(d_pf_lo_,              static_cast<size_t>(PF_SUB_B) * 256u * sizeof(float));          d_pf_lo_ = 0; }
        if (d_pf_ba_)              { cuda_.free_vram(d_pf_ba_,              static_cast<size_t>(PF_SUB_B) * 64u * sizeof(float));           d_pf_ba_ = 0; }
        if (d_pf_idx_k_)           { cuda_.free_vram(d_pf_idx_k_,           static_cast<size_t>(PF_SUB_B) * 128u * sizeof(float));          d_pf_idx_k_ = 0; }
        if (d_pf_idx_q_)           { cuda_.free_vram(d_pf_idx_q_,           static_cast<size_t>(PF_SUB_B) * 512u * sizeof(float));          d_pf_idx_q_ = 0; }
        if (d_pf_k_)               { cuda_.free_vram(d_pf_k_,               static_cast<size_t>(PF_SUB_B) * 512u * sizeof(float));          d_pf_k_ = 0; }
        if (d_pf_v_)               { cuda_.free_vram(d_pf_v_,               static_cast<size_t>(PF_SUB_B) * 512u * sizeof(float));          d_pf_v_ = 0; }
        if (d_pf_k_cur_)           { cuda_.free_vram(d_pf_k_cur_,           static_cast<size_t>(PF_SUB_B) * 512u * sizeof(float));          d_pf_k_cur_ = 0; }
        if (d_pf_qsa_scores_)      { cuda_.free_vram(d_pf_qsa_scores_,      d_pf_qsa_scores_bytes_); d_pf_qsa_scores_ = 0; d_pf_qsa_scores_bytes_ = 0; }
        if (d_pf_qsa_sel_blks_)    { cuda_.free_vram(d_pf_qsa_sel_blks_,    2u * 64u * 512u * sizeof(uint32_t)); d_pf_qsa_sel_blks_ = 0; }
        if (d_pf_qsa_n_sel_)       { cuda_.free_vram(d_pf_qsa_n_sel_,       2u * 64u * sizeof(int32_t));         d_pf_qsa_n_sel_ = 0; }
        if (d_pf_blk_to_t1_)       { cuda_.free_vram(d_pf_blk_to_t1_,       pf_max_blocks_ * sizeof(int32_t));   d_pf_blk_to_t1_ = 0; }
        for (auto& slot_vec : d_qsa_blk_to_t1_) {
            for (CUdeviceptr_t& p : slot_vec) {
                if (p) { cuda_.free_vram(p, static_cast<size_t>(qsa_t1_map_cap_) * sizeof(int32_t)); p = 0; }
            }
        }
        d_qsa_blk_to_t1_.clear();
        h_qsa_blk_to_t1_.clear();
        h_qsa_blk_to_t1_synced_.clear();
        qsa_layer_to_idx_.clear();
        qsa_t1_map_cap_ = 0;
        if (h_pf_router_pin_)      { cuda_.free_pinned(h_pf_router_pin_,    static_cast<size_t>(pf_chunk_c_) * 256u * sizeof(float));  h_pf_router_pin_ = nullptr; }
        if (h_pf_moe_x_pin_)       { cuda_.free_pinned(h_pf_moe_x_pin_,     static_cast<size_t>(pf_chunk_c_) * 2048u * sizeof(float)); h_pf_moe_x_pin_ = nullptr; }
        if (ev_pf_mixed_ready_)    { cuda_.destroy_event(ev_pf_mixed_ready_); ev_pf_mixed_ready_ = nullptr; }
        prefill_fast_active_ = false;

        for (CUdeviceptr_t p : d_gdn_S_all_) {
            if (p) cuda_.free_vram(p, static_cast<size_t>(n_gdn_layers_) * d_gdn_S_bytes_);
        }
        for (CUdeviceptr_t p : d_gdn_conv_all_) {
            if (p) cuda_.free_vram(p, static_cast<size_t>(n_gdn_layers_) * d_gdn_conv_bytes_);
        }
        d_gdn_S_all_.clear();
        d_gdn_conv_all_.clear();
        d_gdn_S_.clear();
        d_gdn_conv_.clear();
        gdn_layer_to_idx_.clear();
        n_gdn_layers_ = 0;
        mtp_shortlist_.release_gpu();
        prefill_exec_.shutdown();
        if (ev_router_ready_)      { cuda_.destroy_event(ev_router_ready_); ev_router_ready_ = nullptr; }
        if (h_pin_mixed_)          { cuda_.free_pinned(h_pin_mixed_,        2048 * sizeof(float));                  h_pin_mixed_ = nullptr; }
        if (h_pin_router_)         { cuda_.free_pinned(h_pin_router_,       256 * sizeof(float));                   h_pin_router_ = nullptr; }
        if (h_pin_block_out_)      { cuda_.free_pinned(h_pin_block_out_,    2048 * sizeof(float));                  h_pin_block_out_ = nullptr; }
        if (h_pin_shared_)         { cuda_.free_pinned(h_pin_shared_,       2048 * sizeof(float));                  h_pin_shared_ = nullptr; }
        if (h_pin_exp_outs_)       { cuda_.free_pinned(h_pin_exp_outs_,     8 * 2048 * sizeof(float));              h_pin_exp_outs_ = nullptr; }
        if (h_pin_idx_k_)          { cuda_.free_pinned(h_pin_idx_k_,        MAX_DECODE_M * 128 * sizeof(float));    h_pin_idx_k_ = nullptr; }
        if (h_pin_k_cur_)          { cuda_.free_pinned(h_pin_k_cur_,        MAX_DECODE_M * 512 * sizeof(float));    h_pin_k_cur_ = nullptr; }
        if (h_pin_v_cur_)          { cuda_.free_pinned(h_pin_v_cur_,        MAX_DECODE_M * 512 * sizeof(float));    h_pin_v_cur_ = nullptr; }
        if (h_pin_sel_blks_)       { cuda_.free_pinned(h_pin_sel_blks_,     MAX_DECODE_M * 512 * sizeof(uint32_t)); h_pin_sel_blks_ = nullptr; }
        if (h_pin_sel_t1_slots_)   { cuda_.free_pinned(h_pin_sel_t1_slots_, MAX_DECODE_M * 512 * sizeof(int32_t));  h_pin_sel_t1_slots_ = nullptr; }
        if (h_pin_n_sel_)          { cuda_.free_pinned(h_pin_n_sel_,        MAX_DECODE_M * sizeof(int32_t));        h_pin_n_sel_ = nullptr; }
        if (h_pin_argmax_tok_)      { cuda_.free_pinned(h_pin_argmax_tok_,      24 * sizeof(int32_t));                  h_pin_argmax_tok_ = nullptr; }
        if (h_pin_session_top_ids_) { cuda_.free_pinned(h_pin_session_top_ids_, static_cast<size_t>(cfg_.n_layer()) * MAX_DECODE_M * 8 * sizeof(int32_t)); h_pin_session_top_ids_ = nullptr; }
        if (d_dyn_stage_)           { cuda_.free_vram(d_dyn_stage_,             static_cast<size_t>(MAX_ASYNC_SWAPS) * dyn_slot_vram_bytes_); d_dyn_stage_ = 0; }
        if (h_dyn_in_pin_)          { cuda_.free_pinned(h_dyn_in_pin_,          static_cast<size_t>(MAX_ASYNC_SWAPS) * dyn_slot_vram_bytes_); h_dyn_in_pin_ = nullptr; }
        if (h_dyn_out_pin_)         { cuda_.free_pinned(h_dyn_out_pin_,         static_cast<size_t>(MAX_ASYNC_SWAPS) * dyn_slot_vram_bytes_); h_dyn_out_pin_ = nullptr; }
        if (ev_dyn_copy_)           { cuda_.destroy_event(ev_dyn_copy_);        ev_dyn_copy_ = nullptr; }
        if (ev_dyn_commit_)         { cuda_.destroy_event(ev_dyn_commit_);      ev_dyn_commit_ = nullptr; }
        dyn_wait_commit_ = false;
        dyn_slot_vram_bytes_ = 0;
        dyn_slot_ram_bytes_  = 0;
        h_dyn_out_ram_.clear();
        cold_layer_tables_.clear();
        h_dyn_promote_in_.clear();
        h_dyn_evict_out_.clear();
        dyn_swaps_committed_ = 0;
#ifdef _WIN32
        if (timer_1ms_active_) {
            set_win_timer_1ms(false);
            timer_1ms_active_ = false;
        }
#endif
        gpu_trunk_active_  = false;
        wave1_fast_active_ = false;

        free_weight_gpu(cuda_, tok_embd_);
        free_weight_gpu(cuda_, output_hc_norm_);
        free_weight_gpu(cuda_, output_hc_down_);
        free_weight_gpu(cuda_, output_hc_up_);
        free_weight_gpu(cuda_, output_weight_);

        for (auto& lw : layers_) {
            free_weight_gpu(cuda_, lw.hc_attn_norm);
            free_weight_gpu(cuda_, lw.hc_attn_down_inject);
            free_weight_gpu(cuda_, lw.hc_attn_up);
            free_weight_gpu(cuda_, lw.hc_ffn_norm);
            free_weight_gpu(cuda_, lw.hc_ffn_down_inject);
            free_weight_gpu(cuda_, lw.hc_ffn_up);

            free_weight_gpu(cuda_, lw.attn_qkv_gate);
            free_weight_gpu(cuda_, lw.ssm_beta_alpha);
            free_weight_gpu(cuda_, lw.ssm_conv1d);
            free_weight_gpu(cuda_, lw.ssm_dt_bias);
            free_weight_gpu(cuda_, lw.ssm_a);
            free_weight_gpu(cuda_, lw.ssm_norm);
            free_weight_gpu(cuda_, lw.ssm_out);

            free_weight_gpu(cuda_, lw.attn_q);
            free_weight_gpu(cuda_, lw.attn_k);
            free_weight_gpu(cuda_, lw.attn_v);
            free_weight_gpu(cuda_, lw.attn_q_norm);
            free_weight_gpu(cuda_, lw.attn_k_norm);
            free_weight_gpu(cuda_, lw.attn_output);
            free_weight_gpu(cuda_, lw.idx_q_proj);
            free_weight_gpu(cuda_, lw.idx_k_proj);
            free_weight_gpu(cuda_, lw.idx_q_norm);
            free_weight_gpu(cuda_, lw.idx_k_norm);

            free_weight_gpu(cuda_, lw.ple_key);
            free_weight_gpu(cuda_, lw.ple_value);
            free_weight_gpu(cuda_, lw.ple_norm_key);
            free_weight_gpu(cuda_, lw.ple_norm_query);
            free_weight_gpu(cuda_, lw.ple_norm_conv);
            free_weight_gpu(cuda_, lw.ple_conv1d);
            if (lw.d_ple_conv1d_f32) {
                cuda_.free_vram(lw.d_ple_conv1d_f32, lw.ple_conv1d_f32.size() * sizeof(float));
                lw.d_ple_conv1d_f32 = 0;
            }

            free_weight_gpu(cuda_, lw.ffn_gate_inp);
            free_weight_gpu(cuda_, lw.ffn_gate_inp_shexp);
            free_weight_gpu(cuda_, lw.ffn_gate_shexp);
            free_weight_gpu(cuda_, lw.ffn_up_shexp);
            free_weight_gpu(cuda_, lw.ffn_down_shexp);
            free_weight_gpu(cuda_, lw.ffn_gate_exps);
            free_weight_gpu(cuda_, lw.ffn_up_exps);
            free_weight_gpu(cuda_, lw.ffn_down_exps);

            // Free contiguous zero-duplication VRAM hot slabs OR legacy individual hot slices
            if (lw.d_hot_gate_slab) { cuda_.free_vram(lw.d_hot_gate_slab, lw.d_hot_gate_slab_bytes); lw.d_hot_gate_slab = 0; }
            if (lw.d_hot_up_slab)   { cuda_.free_vram(lw.d_hot_up_slab,   lw.d_hot_up_slab_bytes);   lw.d_hot_up_slab = 0; }
            if (lw.d_hot_down_slab) { cuda_.free_vram(lw.d_hot_down_slab, lw.d_hot_down_slab_bytes); lw.d_hot_down_slab = 0; }
            if (lw.d_hot_gate_ptrs) { cuda_.free_vram(lw.d_hot_gate_ptrs, cfg_.n_expert * sizeof(uint64_t)); lw.d_hot_gate_ptrs = 0; }
            if (lw.d_hot_up_ptrs)   { cuda_.free_vram(lw.d_hot_up_ptrs,   cfg_.n_expert * sizeof(uint64_t)); lw.d_hot_up_ptrs = 0; }
            if (lw.d_hot_down_ptrs) { cuda_.free_vram(lw.d_hot_down_ptrs, cfg_.n_expert * sizeof(uint64_t)); lw.d_hot_down_ptrs = 0; }
            if (!lw.ffn_gate_exps.on_gpu && lw.d_hot_gate_slab_bytes == 0) {
                for (CUdeviceptr_t p : lw.hot_exp_gate) {
                    if (p) cuda_.free_vram(p, lw.expert_gate_bytes);
                }
                for (CUdeviceptr_t p : lw.hot_exp_up) {
                    if (p) cuda_.free_vram(p, lw.expert_up_bytes);
                }
                for (CUdeviceptr_t p : lw.hot_exp_down) {
                    if (p) cuda_.free_vram(p, lw.expert_down_bytes);
                }
            }
            lw.d_hot_gate_slab_bytes = lw.d_hot_up_slab_bytes = lw.d_hot_down_slab_bytes = 0;
            lw.hot_exp_gate.clear();
            lw.hot_exp_up.clear();
            lw.hot_exp_down.clear();
            lw.h_cold_gate_slab.clear();
            lw.h_cold_up_slab.clear();
            lw.h_cold_down_slab.clear();
            lw.cold_exp_gate_ptrs.clear();
            lw.cold_exp_up_ptrs.clear();
            lw.cold_exp_down_ptrs.clear();

            free_weight_gpu(cuda_, lw.nextn_eh_proj);
            free_weight_gpu(cuda_, lw.nextn_enorm);
            free_weight_gpu(cuda_, lw.nextn_hnorm);
            free_weight_gpu(cuda_, lw.nextn_hc_head_norm);
            free_weight_gpu(cuda_, lw.nextn_hc_head_down);
            free_weight_gpu(cuda_, lw.nextn_hc_head_up);
        }
    }

    layers_.clear();
    cuda_.shutdown();
    last_prompt_valid_ = false;
    last_trunk_logits_.clear();
    last_trunk_h_nextn_.clear();
    gpu_layers_loaded_  = 0;
    hot_experts_loaded_ = 0;
    loaded_             = false;
}

bool Qwen4Engine::load_weight(const GGUFFile& gf, const std::string& name, bool to_gpu,
                              bool keep_host_copy, WeightTensor& out, std::string& err) {
    const TensorDesc* td = gf.find_tensor(name);
    if (!td) {
        err = "Missing required GGUF tensor: " + name;
        return false;
    }
    out.desc   = *td;
    out.on_gpu = false;
    out.is_soa = false;
    out.d_ptr  = 0;
    out.h_data.clear();

    std::vector<uint8_t> buf;
    const Q4PackTensorEntry* pe = (to_gpu && q4pack_.is_open() && cuda_.has_soa_kernels())
                                      ? q4pack_.find_tensor(name)
                                      : nullptr;
    if (pe != nullptr) {
        buf.resize(static_cast<size_t>(pe->packed_bytes));
        if (!q4pack_.read_tensor_payload(*pe, buf.data(), /*verify_sha256=*/false, err)) return false;
        out.desc.nbytes = pe->packed_bytes;
        out.is_soa      = true;
    } else {
        buf.resize(static_cast<size_t>(td->nbytes));
        if (!read_tensor_bytes(gf.path, *td, buf.data(), err)) return false;
    }

    if (to_gpu && cuda_.is_ready()) {
        CUdeviceptr_t d_ptr = cuda_.alloc_vram(buf.size());
        if (d_ptr == 0) {
            err = "CUDA VRAM budget exhausted while uploading tensor " + name +
                  " (" + std::to_string(buf.size() / (1024 * 1024)) + " MiB); "
                  "refusing silent CPU fallback (Gate 5.2/6)";
            return false;
        }
        if (!cuda_.h2d(d_ptr, buf.data(), buf.size())) {
            cuda_.free_vram(d_ptr, buf.size());
            err = "CUDA H2D upload failed for tensor: " + name;
            return false;
        }
        out.d_ptr  = d_ptr;
        out.on_gpu = true;
        if (keep_host_copy) {
            out.h_data = std::move(buf);
        }
    } else {
        out.h_data = std::move(buf);
    }
    return true;
}

bool Qwen4Engine::load(const EngineOptions& opts, const EmbeddedPtxBundle& ptx_bundle, std::string& err) {
    unload();
    opts_ = opts;
    if (opts_.n_threads <= 0) opts_.n_threads = 14;
    if (opts_.mtp_draft_max < 0) opts_.mtp_draft_max = 0;
    if (opts_.mtp_draft_max > 16) opts_.mtp_draft_max = 16; // protects QsaLayerCache::ROLLBACK_RING (32)

    const double t0 = now_ms();
    if (!parse_gguf_header(opts_.model_path, 0, main_gguf_, err, /*load_vocab_arrays=*/true)) {
        return false;
    }
    if (!populate_qwen4_config(main_gguf_, cfg_, err)) {
        return false;
    }
    if (!tokenizer_.load_from_gguf(main_gguf_, err)) {
        return false;
    }

    // Parse layer dump filter
    parse_dump_spec(opts_.dump_layer_spec, dump_all_layers_, dump_layers_);
    if (!opts_.dump_layer_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(opts_.dump_layer_dir, ec);
    }

    // Initialize CUDA Driver API runtime FIRST so WP-D IOCP PLE, WP-C Doorbell & TieredKvCache
    // can allocate all bounded pinned host rings upfront BEFORE /health (Red-Team #59)!
    const bool use_gpu = opts_.use_cuda && !opts_.cpu_only;
    if (use_gpu) {
        if (!cuda_.init(opts_.gpu_budget_mib, opts_.ptx_path, ptx_bundle.base, err)) {
            return false;
        }
        if (ptx_bundle.soa && ptx_bundle.soa[0] != '\0') {
            if (!cuda_.load_ptx_module("wp_b_soa", ptx_bundle.soa, err)) return false;
        }
        if (ptx_bundle.fused && ptx_bundle.fused[0] != '\0') {
            if (!cuda_.load_ptx_module("wp_b_fused", ptx_bundle.fused, err)) return false;
        }
        if (ptx_bundle.bf16tc && ptx_bundle.bf16tc[0] != '\0') {
            if (!cuda_.load_ptx_module("wp_e_bf16tc", ptx_bundle.bf16tc, err)) return false;
        }

        // Open verified .q4pack v2 SoA weight cache if specified or auto-discovered next to model!
        if (cuda_.has_soa_kernels() && opts_.pack_cache_path != "off" && opts_.pack_cache_path != "none") {
            std::error_code fsec;
            const uint64_t gguf_sz = std::filesystem::file_size(opts_.model_path, fsec);
            const uint64_t exp_sz  = fsec ? 0ULL : gguf_sz;
            if (!opts_.pack_cache_path.empty()) {
                if (!q4pack_.open(opts_.pack_cache_path, exp_sz, nullptr, err, /*use_direct_io=*/false)) {
                    return false;
                }
                std::fprintf(stderr, "[qwen4-native] .q4pack v2 mounted: %s (tensors=%u, 0-ULP SoA)\n",
                             opts_.pack_cache_path.c_str(), q4pack_.header().n_tensors);
            } else {
                const std::filesystem::path mp(opts_.model_path);
                const std::vector<std::filesystem::path> cands = {
                    mp.parent_path().parent_path() / "qwen4.q4pack",
                    mp.parent_path() / "qwen4.q4pack",
                    std::filesystem::path(opts_.model_path + ".q4pack"),
                };
                for (const auto& cand : cands) {
                    if (std::filesystem::exists(cand, fsec) && !fsec) {
                        std::string qerr;
                        if (q4pack_.open(cand.string(), exp_sz, nullptr, qerr, /*use_direct_io=*/false)) {
                            std::fprintf(stderr, "[qwen4-native] .q4pack v2 auto-mounted: %s (tensors=%u, 0-ULP SoA)\n",
                                         cand.string().c_str(), q4pack_.header().n_tensors);
                            break;
                        }
                    }
                }
            }
        }
    }

    // Mount 40.96 GB BF16 PLE N-gram shard via Win32 IOCP Direct-IO (NEVER mmap!).
    // Gate 4.8 & Gate 6: HARD FAIL if model requires PLE and --ple was omitted, unless explicit counterfactual opt-in!
    if (cfg_.has_ple) {
        if (opts_.ple_path.empty()) {
            if (!opts_.allow_no_ple_counterfactual) {
                err = "GATE_VETO_NO_PLE: model requires 40.96 GB PLE N-gram table (--ple <path>); "
                      "refusing silent PLE bypass (pass --allow-no-ple-counterfactual only for counterfactual ablations)";
                return false;
            }
            std::fprintf(stderr, "[qwen4-native] COUNTERFACTUAL MODE (--allow-no-ple-counterfactual): PLE N-gram table intentionally disabled\n");
        } else {
            PleIocpConfig iocp_cfg{};
            iocp_cfg.cache_budget_mib = opts_.ngram_cache_mib;
            iocp_cfg.decode_qd        = 16;
            iocp_cfg.batch_qd         = 64;
            iocp_cfg.use_cuda_pinned  = use_gpu && cuda_.is_ready();
            iocp_cfg.canary.enabled   = opts_.ngram_canary_enabled;
            iocp_cfg.canary.row       = opts_.ngram_canary_row;
            iocp_cfg.canary.bf16_val  = opts_.ngram_canary_bf16;
            if (!ple_.open(opts_.ple_path, cfg_, iocp_cfg, use_gpu ? &cuda_ : nullptr, err)) {
                return false;
            }
            // Gate 6 mandatory explicit PLE mount log line
            std::fprintf(stderr,
                         "[qwen4-native] per_layer_token_embd.weight: mounted via Direct-IO IOCP "
                         "(rows=%llu, data_offset=%llu, cache=%u MiB, canary=%s)\n",
                         static_cast<unsigned long long>(ple_.n_rows_file()),
                         static_cast<unsigned long long>(ple_.data_offset()),
                         opts_.ngram_cache_mib,
                         iocp_cfg.canary.enabled ? "ON" : "OFF");
        }
    }

    if (use_gpu) {
        // Allocate reusable GPU scratch buffers ONCE (zero per-token cuMemAlloc!)
        d_x_buf_    = cuda_.alloc_vram(12288 * sizeof(float));
        d_y_buf_    = cuda_.alloc_vram(std::max<size_t>(cfg_.n_vocab, 12288u) * sizeof(float));
        d_exp_tmp_  = cuda_.alloc_vram(cfg_.n_embd * sizeof(float));
        d_exp_gate_ = cuda_.alloc_vram(MAX_DECODE_M * cfg_.n_ff_exp * sizeof(float));
        d_exp_up_   = cuda_.alloc_vram(MAX_DECODE_M * cfg_.n_ff_exp * sizeof(float));
        if (!d_x_buf_ || !d_y_buf_ || !d_exp_tmp_ || !d_exp_gate_ || !d_exp_up_) {
            err = "Failed to allocate reusable GPU scratch buffers within VRAM budget";
            return false;
        }

        // Wave 0/1/2 GPU-resident HC + GDN + QSA + PLE + Static-Graph MoE + Option A Replay buffers
        const bool has_wave0_kernels =
            cuda_.get_kernel("q4_broadcast_hc_f32") != nullptr &&
            cuda_.get_kernel("q4_hc_down_scale_silu_f32") != nullptr &&
            cuda_.get_kernel("q4_gdn_conv_silu_l2_f32") != nullptr &&
            cuda_.get_kernel("q4_gdn_recurrence_f32") != nullptr;
        if (has_wave0_kernels) {
            d_emb_buf_       = cuda_.alloc_vram(MAX_DECODE_M * 2048 * sizeof(float));
            d_res_hc_        = cuda_.alloc_vram(MAX_DECODE_M * 8192 * sizeof(float));
            d_mtp_res_hc_    = cuda_.alloc_vram(2 * 8192 * sizeof(float));
            d_hc_xn_         = cuda_.alloc_vram(MAX_DECODE_M * 8192 * sizeof(float));
            d_hc_lo_inj_     = cuda_.alloc_vram(MAX_DECODE_M * 264 * sizeof(float));
            d_hc_lo_         = cuda_.alloc_vram(MAX_DECODE_M * 256 * sizeof(float));
            d_hc_inj_attn_   = cuda_.alloc_vram(MAX_DECODE_M * 4 * sizeof(float));
            d_hc_inj_ffn_    = cuda_.alloc_vram(MAX_DECODE_M * 4 * sizeof(float));
            d_hc_gate_       = cuda_.alloc_vram(MAX_DECODE_M * 8192 * sizeof(float));
            d_mixed_         = cuda_.alloc_vram(MAX_DECODE_M * 2048 * sizeof(float));
            d_block_out_     = cuda_.alloc_vram(MAX_DECODE_M * 2048 * sizeof(float));
            d_qkvz_          = cuda_.alloc_vram(MAX_DECODE_M * 12288 * sizeof(float));
            d_ba_            = cuda_.alloc_vram(MAX_DECODE_M * 64 * sizeof(float));
            d_gdn_q_         = cuda_.alloc_vram(2048 * sizeof(float));
            d_gdn_k_         = cuda_.alloc_vram(2048 * sizeof(float));
            d_gdn_v_         = cuda_.alloc_vram(4096 * sizeof(float));
            d_gdn_out_       = cuda_.alloc_vram(MAX_DECODE_M * 4096 * sizeof(float));
            d_qsa_idx_k_     = cuda_.alloc_vram(MAX_DECODE_M * 128 * sizeof(float));
            d_qsa_idx_q_     = cuda_.alloc_vram(MAX_DECODE_M * 512 * sizeof(float));
            d_qsa_q_full_    = cuda_.alloc_vram(MAX_DECODE_M * 8192 * sizeof(float));
            d_qsa_k_         = cuda_.alloc_vram(MAX_DECODE_M * 512 * sizeof(float));
            d_qsa_v_         = cuda_.alloc_vram(MAX_DECODE_M * 512 * sizeof(float));
            d_router_logits_ = cuda_.alloc_vram(MAX_DECODE_M * 256 * sizeof(float));

            d_gdn_S_bytes_    = static_cast<size_t>(cfg_.ssm_dt_rank) * cfg_.ssm_d_state * cfg_.ssm_d_state * sizeof(float);
            d_gdn_conv_bytes_ = static_cast<size_t>(cfg_.ssm_conv_kernel - 1) * cfg_.gdn_conv_channels() * sizeof(float);
            gdn_layer_to_idx_.assign(cfg_.n_layer(), -1);
            n_gdn_layers_ = 0;
            for (uint32_t il = 0; il < cfg_.n_layer(); ++il) {
                if (il < cfg_.is_recurrent.size() && cfg_.is_recurrent[il]) {
                    gdn_layer_to_idx_[il] = static_cast<int32_t>(n_gdn_layers_++);
                }
            }
            const uint32_t n_gdn_slots = opts_.server_mode
                                             ? std::max<uint32_t>(1u, std::min<uint32_t>(opts_.max_slots, 2u))
                                             : 1u;
            d_gdn_S_all_.assign(n_gdn_slots, 0);
            d_gdn_conv_all_.assign(n_gdn_slots, 0);
            d_gdn_S_.assign(cfg_.n_layer(), 0);
            d_gdn_conv_.assign(cfg_.n_layer(), 0);
            bool gdn_ok = (d_emb_buf_ && d_res_hc_ && d_mtp_res_hc_ && d_hc_xn_ && d_hc_lo_inj_ && d_hc_lo_ &&
                           d_hc_inj_attn_ && d_hc_inj_ffn_ && d_hc_gate_ && d_mixed_ && d_block_out_ &&
                           d_qkvz_ && d_ba_ && d_gdn_q_ && d_gdn_k_ && d_gdn_v_ && d_gdn_out_ &&
                           d_qsa_idx_k_ && d_qsa_idx_q_ && d_qsa_q_full_ && d_qsa_k_ && d_qsa_v_ &&
                           d_router_logits_);
            for (uint32_t s = 0; s < n_gdn_slots && gdn_ok; ++s) {
                const size_t total_S = static_cast<size_t>(n_gdn_layers_) * d_gdn_S_bytes_;
                const size_t total_C = static_cast<size_t>(n_gdn_layers_) * d_gdn_conv_bytes_;
                d_gdn_S_all_[s]    = cuda_.alloc_vram(total_S);
                d_gdn_conv_all_[s] = cuda_.alloc_vram(total_C);
                if (!d_gdn_S_all_[s] || !d_gdn_conv_all_[s]) {
                    gdn_ok = false;
                    break;
                }
                cuda_.memset_zero_async(d_gdn_S_all_[s], total_S);
                cuda_.memset_zero_async(d_gdn_conv_all_[s], total_C);
            }
            if (gdn_ok && n_gdn_slots > 0) {
                for (uint32_t il = 0; il < cfg_.n_layer(); ++il) {
                    if (gdn_layer_to_idx_[il] >= 0) {
                        const size_t gi = static_cast<size_t>(gdn_layer_to_idx_[il]);
                        d_gdn_S_[il]    = d_gdn_S_all_[0]    + gi * d_gdn_S_bytes_;
                        d_gdn_conv_[il] = d_gdn_conv_all_[0] + gi * d_gdn_conv_bytes_;
                    }
                }
            }
            ev_router_ready_ = cuda_.create_event(true);
            h_pin_mixed_     = static_cast<float*>(cuda_.alloc_pinned(2048 * sizeof(float)));
            h_pin_router_    = static_cast<float*>(cuda_.alloc_pinned(256 * sizeof(float)));
            h_pin_block_out_ = static_cast<float*>(cuda_.alloc_pinned(2048 * sizeof(float)));
            h_pin_shared_    = static_cast<float*>(cuda_.alloc_pinned(2048 * sizeof(float)));
            h_pin_exp_outs_  = static_cast<float*>(cuda_.alloc_pinned(8 * 2048 * sizeof(float)));
            if (!gdn_ok || !ev_router_ready_ || !h_pin_mixed_ || !h_pin_router_ ||
                !h_pin_block_out_ || !h_pin_shared_ || !h_pin_exp_outs_) {
                err = "Failed to allocate Wave 0 GPU-resident HC/GDN buffers within VRAM/pinned budget";
                return false;
            }
            gpu_trunk_active_ = true;

            // Wave 1/2 full SoA + Fused + Doorbell + GPU-QSA + Sliced-Output + Option A Replay scratch
            if (cuda_.has_soa_kernels() && cuda_.has_fused_kernels() && q4pack_.is_open()) {
                const size_t max_blks = std::max<size_t>((opts_.n_ctx + 3u) / 4u, 512u);
                d_qsa_scores_bytes_   = static_cast<size_t>(MAX_DECODE_M) * max_blks * sizeof(float);

                d_ple_hist_slots_.assign(n_gdn_slots, 0);
                bool ple_ok = true;
                for (uint32_t s = 0; s < n_gdn_slots; ++s) {
                    d_ple_hist_slots_[s] = cuda_.alloc_vram(9 * 8192 * sizeof(float));
                    if (!d_ple_hist_slots_[s]) { ple_ok = false; break; }
                    cuda_.memset_zero_async(d_ple_hist_slots_[s], 9 * 8192 * sizeof(float));
                }
                d_ple_hist_          = (n_gdn_slots > 0) ? d_ple_hist_slots_[0] : 0;
                d_ple_key_           = cuda_.alloc_vram(MAX_DECODE_M * 8192 * sizeof(float));
                d_ple_val_           = cuda_.alloc_vram(MAX_DECODE_M * 2048 * sizeof(float));
                d_ple_probe_         = cuda_.alloc_vram(8192 * sizeof(float));
                d_qsa_q_cur_         = cuda_.alloc_vram(MAX_DECODE_M * 4096 * sizeof(float));
                d_qsa_q_gate_        = cuda_.alloc_vram(MAX_DECODE_M * 4096 * sizeof(float));
                d_qsa_k_cur_         = cuda_.alloc_vram(MAX_DECODE_M * 512 * sizeof(float));
                d_qsa_attn_out_      = cuda_.alloc_vram(MAX_DECODE_M * 4096 * sizeof(float));
                d_qsa_scores_        = cuda_.alloc_vram(d_qsa_scores_bytes_);
                d_qsa_sel_blks_      = cuda_.alloc_vram(MAX_DECODE_M * 512 * sizeof(uint32_t));
                d_qsa_sel_t1_slots_  = cuda_.alloc_vram(MAX_DECODE_M * 512 * sizeof(int32_t));
                d_qsa_n_sel_         = cuda_.alloc_vram(MAX_DECODE_M * sizeof(int32_t));
                d_qsa_split_scratch_ = cuda_.alloc_vram(MAX_DECODE_M * 8 * 16 * 258 * sizeof(float));

                // Option A 0-ULP GPU speculative commit replay buffers (6.72 MiB total!)
                d_pend_k_bytes_      = static_cast<size_t>(n_gdn_layers_) * MAX_DECODE_M * 16u * 128u * sizeof(float);
                d_pend_v_bytes_      = static_cast<size_t>(n_gdn_layers_) * MAX_DECODE_M * 32u * 128u * sizeof(float);
                d_pend_g_bytes_      = static_cast<size_t>(n_gdn_layers_) * MAX_DECODE_M * 32u * sizeof(float);
                d_pend_beta_bytes_   = static_cast<size_t>(n_gdn_layers_) * MAX_DECODE_M * 32u * sizeof(float);
                d_pend_conv_bytes_   = static_cast<size_t>(n_gdn_layers_) * MAX_DECODE_M * 8192u * sizeof(float);
                d_pend_k_all_        = cuda_.alloc_vram(d_pend_k_bytes_);
                d_pend_v_all_        = cuda_.alloc_vram(d_pend_v_bytes_);
                d_pend_g_all_        = cuda_.alloc_vram(d_pend_g_bytes_);
                d_pend_beta_all_     = cuda_.alloc_vram(d_pend_beta_bytes_);
                d_pend_conv_all_     = cuda_.alloc_vram(d_pend_conv_bytes_);
                d_pend_ple_norm_g_   = cuda_.alloc_vram(MAX_DECODE_M * 8192 * sizeof(float));

                d_top_ids_           = cuda_.alloc_vram(MAX_DECODE_M * 8 * sizeof(int32_t));
                d_session_top_ids_   = cuda_.alloc_vram(static_cast<size_t>(cfg_.n_layer()) * MAX_DECODE_M * 8 * sizeof(int32_t));
                d_top_w_             = cuda_.alloc_vram(MAX_DECODE_M * 8 * sizeof(float));
                d_shared_gate_       = cuda_.alloc_vram(MAX_DECODE_M * sizeof(float));
                d_shared_out_        = cuda_.alloc_vram(MAX_DECODE_M * 2048 * sizeof(float));
                d_hot_gate_list_     = cuda_.alloc_vram(MAX_DECODE_M * 8 * sizeof(uint64_t));
                d_hot_up_list_       = cuda_.alloc_vram(MAX_DECODE_M * 8 * sizeof(uint64_t));
                d_hot_down_list_     = cuda_.alloc_vram(MAX_DECODE_M * 8 * sizeof(uint64_t));
                d_hot_tok_list_      = cuda_.alloc_vram(MAX_DECODE_M * 8 * sizeof(int32_t));
                d_hot_slot_list_     = cuda_.alloc_vram(MAX_DECODE_M * 8 * sizeof(int32_t));
                d_hot_out_rank_      = cuda_.alloc_vram(MAX_DECODE_M * 8 * sizeof(int32_t));
                d_n_hot_             = cuda_.alloc_vram(sizeof(int32_t));
                d_slot_cold_job_     = cuda_.alloc_vram(MAX_DECODE_M * 8 * sizeof(int32_t));
                d_seq_counter_       = cuda_.alloc_vram(sizeof(uint64_t));
                d_expected_done_     = cuda_.alloc_vram(sizeof(uint64_t));
                d_timeout_flag_      = cuda_.alloc_vram(sizeof(uint32_t));
                d_router_arrive_     = cuda_.alloc_vram(sizeof(uint32_t));
                d_hot_exp_gate_      = cuda_.alloc_vram(MAX_DECODE_M * 8 * 512 * sizeof(float));
                d_hot_exp_up_        = cuda_.alloc_vram(MAX_DECODE_M * 8 * 512 * sizeof(float));
                d_gpu_exp_outs_      = cuda_.alloc_vram(MAX_DECODE_M * 8 * 2048 * sizeof(float));
                d_out_blk_val_       = cuda_.alloc_vram(MAX_DECODE_M * 2048 * sizeof(float));
                d_out_blk_id_        = cuda_.alloc_vram(MAX_DECODE_M * 2048 * sizeof(int32_t));
                d_out_argmax_tok_    = cuda_.alloc_vram(MAX_DECODE_M * sizeof(int32_t));
                d_splitk_buf0_       = cuda_.alloc_vram(MAX_DECODE_M * 8192 * sizeof(float));
                d_splitk_buf1_       = cuda_.alloc_vram(MAX_DECODE_M * 8192 * sizeof(float));

                h_pin_idx_k_         = static_cast<float*>(cuda_.alloc_pinned(MAX_DECODE_M * 128 * sizeof(float)));
                h_pin_k_cur_         = static_cast<float*>(cuda_.alloc_pinned(MAX_DECODE_M * 512 * sizeof(float)));
                h_pin_v_cur_         = static_cast<float*>(cuda_.alloc_pinned(MAX_DECODE_M * 512 * sizeof(float)));
                h_pin_sel_blks_      = static_cast<uint32_t*>(cuda_.alloc_pinned(MAX_DECODE_M * 512 * sizeof(uint32_t)));
                h_pin_sel_t1_slots_  = static_cast<int32_t*>(cuda_.alloc_pinned(MAX_DECODE_M * 512 * sizeof(int32_t)));
                h_pin_n_sel_         = static_cast<int32_t*>(cuda_.alloc_pinned(MAX_DECODE_M * sizeof(int32_t)));
                h_pin_argmax_tok_      = static_cast<int32_t*>(cuda_.alloc_pinned(24 * sizeof(int32_t)));
                h_pin_session_top_ids_ = static_cast<int32_t*>(cuda_.alloc_pinned(static_cast<size_t>(cfg_.n_layer()) * MAX_DECODE_M * 8 * sizeof(int32_t)));

                if (!ple_ok || !d_ple_key_ || !d_ple_val_ || !d_ple_probe_ ||
                    !d_qsa_q_cur_ || !d_qsa_q_gate_ || !d_qsa_k_cur_ || !d_qsa_attn_out_ ||
                    !d_qsa_scores_ || !d_qsa_sel_blks_ || !d_qsa_sel_t1_slots_ || !d_qsa_n_sel_ || !d_qsa_split_scratch_ ||
                    !d_pend_k_all_ || !d_pend_v_all_ || !d_pend_g_all_ || !d_pend_beta_all_ ||
                    !d_pend_conv_all_ || !d_pend_ple_norm_g_ ||
                    !d_top_ids_ || !d_session_top_ids_ || !d_top_w_ || !d_shared_gate_ || !d_shared_out_ ||
                    !d_hot_gate_list_ || !d_hot_up_list_ || !d_hot_down_list_ ||
                    !d_hot_tok_list_ || !d_hot_slot_list_ || !d_hot_out_rank_ ||
                    !d_n_hot_ || !d_slot_cold_job_ || !d_seq_counter_ || !d_expected_done_ || !d_timeout_flag_ || !d_router_arrive_ ||
                    !d_hot_exp_gate_ || !d_hot_exp_up_ || !d_gpu_exp_outs_ ||
                    !d_out_blk_val_ || !d_out_blk_id_ || !d_out_argmax_tok_ ||
                    !d_splitk_buf0_ || !d_splitk_buf1_ ||
                    !h_pin_idx_k_ || !h_pin_k_cur_ || !h_pin_v_cur_ ||
                    !h_pin_sel_blks_ || !h_pin_sel_t1_slots_ || !h_pin_n_sel_ || !h_pin_argmax_tok_ || !h_pin_session_top_ids_) {
                    err = "Failed to allocate Wave 1/2 GPU/pinned buffers within budget";
                    return false;
                }
                cuda_.memset_zero_async(d_seq_counter_, sizeof(uint64_t));
                cuda_.memset_zero_async(d_expected_done_, sizeof(uint64_t));
                cuda_.memset_zero_async(d_timeout_flag_, sizeof(uint32_t));
                cuda_.memset_zero_async(d_router_arrive_, sizeof(uint32_t));
                if (!doorbell_chan_.init_with_cuda_runtime(cuda_, 1, err)) {
                    return false;
                }
                wave1_fast_active_ = true;
            }
            cuda_.sync();
        }
    }

    // Track host RAM usage so we never silently exceed Tony's safe budget
    uint64_t host_ram_bytes = 0;

    // 1. Global weights:
    //    token_embd (970 MiB BF16): at >= 256K ctx, use bounded 32 MiB Direct-IO cache (saves 938 MiB RAM @ 1M!);
    //    at < 256K ctx, keep in RAM (1 row = 4 KiB read per token).
    //    output_hc_* + output.weight (405.88 MiB Q6_K SoA) go directly to GPU VRAM!
    if (opts_.n_ctx >= 262144u) {
        const TensorDesc* td_tok = main_gguf_.find_tensor("token_embd.weight");
        if (!td_tok) { err = "Missing required GGUF tensor: token_embd.weight"; return false; }
        tok_embd_.desc = *td_tok;
        if (!tok_embd_cache_.open(main_gguf_.path, *td_tok, /*cache_budget_mib=*/32u, err)) return false;
        host_ram_bytes += tok_embd_cache_.stats().ram_bytes;
        std::fprintf(stderr, "[qwen4-native] Wave 3 Direct-IO tok_embd cache enabled (32 MiB RAM, saves 938 MiB for %u ctx)\n",
                     opts_.n_ctx);
    } else {
        if (!load_weight(main_gguf_, "token_embd.weight", /*to_gpu=*/false, true, tok_embd_, err)) return false;
        host_ram_bytes += tok_embd_.h_data.size();
    }

    if (!load_weight(main_gguf_, "output_hc_norm.weight", use_gpu, true, output_hc_norm_, err)) return false;
    if (!load_weight(main_gguf_, "output_hc_down.weight", use_gpu, !use_gpu, output_hc_down_, err)) return false;
    if (!load_weight(main_gguf_, "output_hc_up.weight",   use_gpu, !use_gpu, output_hc_up_,   err)) return false;
    if (!load_weight(main_gguf_, "output.weight",         use_gpu, !use_gpu, output_weight_,  err)) return false;
    host_ram_bytes += output_hc_norm_.h_data.size() + output_hc_down_.h_data.size() +
                      output_hc_up_.h_data.size() + output_weight_.h_data.size();

    // 2. Load 40 trunk layers + optional blk.40 MTP layer (dense weights first, then zero-dup routed experts!)
    const uint32_t n_trunk = cfg_.n_layer();
    const bool has_mtp_in_gguf = (cfg_.nextn_predict_layers > 0) &&
                                 (main_gguf_.find_tensor(blk_name(n_trunk, "nextn.eh_proj.weight")) != nullptr);
    const bool load_mtp = opts_.mtp_enabled && has_mtp_in_gguf;
    const uint32_t total_layers = n_trunk + (load_mtp ? 1u : 0u);
    layers_.resize(total_layers);

    gpu_layers_loaded_ = 0;
    for (uint32_t il = 0; il < total_layers; ++il) {
        LayerWeights& lw = layers_[il];
        lw.is_mtp       = (il >= n_trunk);
        lw.is_recurrent = (!lw.is_mtp) && (il < cfg_.is_recurrent.size()) && (cfg_.is_recurrent[il] != 0);
        lw.has_ple      = (!lw.is_mtp) && cfg_.has_ple && (static_cast<int32_t>(il) == cfg_.ple_layer);

        // Hyper-Connections (tiny F32 norms uploaded to GPU + kept on host for fallback)
        if (!load_weight(main_gguf_, blk_name(il, "hc_attn_norm.weight"),        use_gpu, true,     lw.hc_attn_norm,        err)) return false;
        if (!load_weight(main_gguf_, blk_name(il, "hc_attn_down_inject.weight"), use_gpu, !use_gpu, lw.hc_attn_down_inject, err)) return false;
        if (!load_weight(main_gguf_, blk_name(il, "hc_attn_up.weight"),          use_gpu, !use_gpu, lw.hc_attn_up,          err)) return false;
        if (!load_weight(main_gguf_, blk_name(il, "hc_ffn_norm.weight"),         use_gpu, true,     lw.hc_ffn_norm,         err)) return false;
        if (!load_weight(main_gguf_, blk_name(il, "hc_ffn_down_inject.weight"),  use_gpu, !use_gpu, lw.hc_ffn_down_inject,  err)) return false;
        if (!load_weight(main_gguf_, blk_name(il, "hc_ffn_up.weight"),           use_gpu, !use_gpu, lw.hc_ffn_up,           err)) return false;

        // Layer-1 PLE dense projections + F32 norms/conv uploaded to GPU for q4_ple_inject_fused
        if (lw.has_ple) {
            if (!load_weight(main_gguf_, blk_name(il, "ple_key.weight"),        use_gpu, !use_gpu, lw.ple_key,        err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "ple_value.weight"),      use_gpu, !use_gpu, lw.ple_value,      err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "ple_norm_key.weight"),   use_gpu, true,     lw.ple_norm_key,   err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "ple_norm_query.weight"), use_gpu, true,     lw.ple_norm_query, err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "ple_norm_conv.weight"),  use_gpu, true,     lw.ple_norm_conv,  err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "ple_conv1d.weight"),     false,   true,     lw.ple_conv1d,     err)) return false;

            // CRITICAL: blk.1.ple_conv1d.weight is BF16 in GGUF ([4, 8192]) -> pre-convert once to exact FP32!
            const int64_t n_conv = lw.ple_conv1d.desc.nelements();
            lw.ple_conv1d_f32.resize(static_cast<size_t>(n_conv));
            dequantize_row(lw.ple_conv1d.desc.type, lw.ple_conv1d.host_ptr(), lw.ple_conv1d_f32.data(), n_conv);
            if (use_gpu && cuda_.is_ready()) {
                const size_t cb = lw.ple_conv1d_f32.size() * sizeof(float);
                lw.d_ple_conv1d_f32 = cuda_.alloc_vram(cb);
                if (!lw.d_ple_conv1d_f32 || !cuda_.h2d(lw.d_ple_conv1d_f32, lw.ple_conv1d_f32.data(), cb)) {
                    err = "Failed to upload blk.1 ple_conv1d_f32 to GPU VRAM";
                    return false;
                }
            }
        }

        // Attention or GDN block
        if (lw.is_recurrent) {
            if (!load_weight(main_gguf_, blk_name(il, "attn_qkv_gate.weight"),  use_gpu, !use_gpu, lw.attn_qkv_gate,  err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "ssm_beta_alpha.weight"), use_gpu, !use_gpu, lw.ssm_beta_alpha, err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "ssm_conv1d.weight"),     use_gpu, true,     lw.ssm_conv1d,     err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "ssm_dt.bias"),           use_gpu, true,     lw.ssm_dt_bias,    err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "ssm_a"),                 use_gpu, true,     lw.ssm_a,          err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "ssm_norm.weight"),       use_gpu, true,     lw.ssm_norm,       err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "ssm_out.weight"),        use_gpu, !use_gpu, lw.ssm_out,        err)) return false;
        } else {
            if (!load_weight(main_gguf_, blk_name(il, "attn_q.weight"),          use_gpu, !use_gpu, lw.attn_q,      err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "attn_k.weight"),          use_gpu, !use_gpu, lw.attn_k,      err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "attn_v.weight"),          use_gpu, !use_gpu, lw.attn_v,      err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "attn_q_norm.weight"),     use_gpu, true,     lw.attn_q_norm, err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "attn_k_norm.weight"),     use_gpu, true,     lw.attn_k_norm, err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "attn_output.weight"),     use_gpu, !use_gpu, lw.attn_output, err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "indexer.q_proj.weight"),  use_gpu, !use_gpu, lw.idx_q_proj,  err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "indexer.k_proj.weight"),  use_gpu, !use_gpu, lw.idx_k_proj,  err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "indexer.q_norm.weight"),  use_gpu, true,     lw.idx_q_norm,  err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "indexer.k_norm.weight"),  use_gpu, true,     lw.idx_k_norm,  err)) return false;
        }

        // MTP adapter & head weights (blk.40)
        if (lw.is_mtp) {
            if (!load_weight(main_gguf_, blk_name(il, "nextn.eh_proj.weight"),      use_gpu, !use_gpu, lw.nextn_eh_proj,      err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "nextn.enorm.weight"),        use_gpu, true,     lw.nextn_enorm,        err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "nextn.hnorm.weight"),        use_gpu, true,     lw.nextn_hnorm,        err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "nextn.hc_head_norm.weight"), use_gpu, true,     lw.nextn_hc_head_norm, err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "nextn.hc_head_down.weight"), use_gpu, !use_gpu, lw.nextn_hc_head_down, err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "nextn.hc_head_up.weight"),   use_gpu, !use_gpu, lw.nextn_hc_head_up,   err)) return false;
        }

        // MoE router + shared expert (always on GPU VRAM when CUDA enabled)
        if (!load_weight(main_gguf_, blk_name(il, "ffn_gate_inp.weight"),       use_gpu, !use_gpu, lw.ffn_gate_inp,       err)) return false;
        if (!load_weight(main_gguf_, blk_name(il, "ffn_gate_inp_shexp.weight"), use_gpu, true,     lw.ffn_gate_inp_shexp, err)) return false;
        if (!load_weight(main_gguf_, blk_name(il, "ffn_gate_shexp.weight"),     use_gpu, !use_gpu, lw.ffn_gate_shexp,     err)) return false;
        if (!load_weight(main_gguf_, blk_name(il, "ffn_up_shexp.weight"),       use_gpu, !use_gpu, lw.ffn_up_shexp,       err)) return false;
        if (!load_weight(main_gguf_, blk_name(il, "ffn_down_shexp.weight"),     use_gpu, !use_gpu, lw.ffn_down_shexp,     err)) return false;

        // Record routed expert descriptors & byte strides (actual trunk load deferred to Step 4 zero-dup planner!)
        const TensorDesc* td_gate = main_gguf_.find_tensor(blk_name(il, "ffn_gate_exps.weight"));
        const TensorDesc* td_up   = main_gguf_.find_tensor(blk_name(il, "ffn_up_exps.weight"));
        const TensorDesc* td_down = main_gguf_.find_tensor(blk_name(il, "ffn_down_exps.weight"));
        if (!td_gate || !td_up || !td_down) {
            err = "Missing MoE routed expert tensors in blk." + std::to_string(il);
            return false;
        }
        lw.ffn_gate_exps.desc = *td_gate;
        lw.ffn_up_exps.desc   = *td_up;
        lw.ffn_down_exps.desc = *td_down;
        lw.expert_gate_bytes  = ggml_row_nbytes(td_gate->type, td_gate->ne[0]) * static_cast<size_t>(td_gate->ne[1]);
        lw.expert_up_bytes    = ggml_row_nbytes(td_up->type,   td_up->ne[0])   * static_cast<size_t>(td_up->ne[1]);
        lw.expert_down_bytes  = ggml_row_nbytes(td_down->type, td_down->ne[0]) * static_cast<size_t>(td_down->ne[1]);
        lw.hot_exp_gate.assign(cfg_.n_expert, 0);
        lw.hot_exp_up.assign(cfg_.n_expert, 0);
        lw.hot_exp_down.assign(cfg_.n_expert, 0);

        // Load blk.40 MTP routed experts:
        // In Wave 1/2 fast mode, keep blk.40's 432 MiB routed experts in host RAM (.q4pack v2 SoA -> CPU het_engine_)
        // so those 432 MiB of VRAM stay dedicated to +385 hot trunk experts AND --mtp off vs --mtp on share the
        // exact same trunk hot/cold placement (Gate 4.9 100.00% bit-exact parity across ALL budgets!).
        if (lw.is_mtp) {
            if (wave1_fast_active_) {
                auto load_mtp_soa_host = [&](const char* suffix, WeightTensor& dst, size_t& exp_stride) -> bool {
                    const std::string tname = blk_name(il, suffix);
                    const Q4PackTensorEntry* pe = q4pack_.is_open() ? q4pack_.find_tensor(tname) : nullptr;
                    if (pe != nullptr) {
                        dst.h_data.resize(static_cast<size_t>(pe->packed_bytes));
                        if (!q4pack_.read_tensor_payload(*pe, dst.h_data.data(), /*verify_sha256=*/false, err)) {
                            return false;
                        }
                        dst.desc.nbytes = pe->packed_bytes;
                        dst.on_gpu      = false;
                        dst.d_ptr       = 0;
                        dst.is_soa      = true;
                        exp_stride      = static_cast<size_t>(pe->expert_stride_bytes);
                        return true;
                    }
                    return load_weight(main_gguf_, tname, /*to_gpu=*/false, /*keep_host=*/true, dst, err);
                };
                if (!load_mtp_soa_host("ffn_gate_exps.weight", lw.ffn_gate_exps, lw.expert_gate_bytes) ||
                    !load_mtp_soa_host("ffn_up_exps.weight",   lw.ffn_up_exps,   lw.expert_up_bytes) ||
                    !load_mtp_soa_host("ffn_down_exps.weight", lw.ffn_down_exps, lw.expert_down_bytes)) {
                    return false;
                }
                lw.routed_is_soa = lw.ffn_gate_exps.is_soa;
                host_ram_bytes += lw.ffn_gate_exps.h_data.size() + lw.ffn_up_exps.h_data.size() + lw.ffn_down_exps.h_data.size();

                const size_t ptr_b = cfg_.n_expert * sizeof(uint64_t);
                lw.d_hot_gate_ptrs = cuda_.alloc_vram(ptr_b);
                lw.d_hot_up_ptrs   = cuda_.alloc_vram(ptr_b);
                lw.d_hot_down_ptrs = cuda_.alloc_vram(ptr_b);
                if (!lw.d_hot_gate_ptrs || !lw.d_hot_up_ptrs || !lw.d_hot_down_ptrs ||
                    !cuda_.h2d(lw.d_hot_gate_ptrs, lw.hot_exp_gate.data(), ptr_b) ||
                    !cuda_.h2d(lw.d_hot_up_ptrs,   lw.hot_exp_up.data(),   ptr_b) ||
                    !cuda_.h2d(lw.d_hot_down_ptrs, lw.hot_exp_down.data(), ptr_b)) {
                    err = "Failed to upload blk.40 hot expert pointer tables";
                    return false;
                }
            } else {
                const uint64_t exp_total = td_gate->nbytes + td_up->nbytes + td_down->nbytes;
                const bool mtp_exps_to_gpu = use_gpu && (cuda_.vram_remaining_budget() >= exp_total + (128ULL << 20));
                if (!load_weight(main_gguf_, blk_name(il, "ffn_gate_exps.weight"), mtp_exps_to_gpu, !mtp_exps_to_gpu, lw.ffn_gate_exps, err)) return false;
                if (!load_weight(main_gguf_, blk_name(il, "ffn_up_exps.weight"),   mtp_exps_to_gpu, !mtp_exps_to_gpu, lw.ffn_up_exps,   err)) return false;
                if (!load_weight(main_gguf_, blk_name(il, "ffn_down_exps.weight"), mtp_exps_to_gpu, !mtp_exps_to_gpu, lw.ffn_down_exps, err)) return false;
                lw.routed_is_soa = lw.ffn_gate_exps.is_soa;
                if (mtp_exps_to_gpu) {
                    for (uint32_t e = 0; e < cfg_.n_expert; ++e) {
                        lw.hot_exp_gate[e] = lw.ffn_gate_exps.d_ptr + static_cast<uint64_t>(e) * lw.expert_gate_bytes;
                        lw.hot_exp_up[e]   = lw.ffn_up_exps.d_ptr   + static_cast<uint64_t>(e) * lw.expert_up_bytes;
                        lw.hot_exp_down[e] = lw.ffn_down_exps.d_ptr + static_cast<uint64_t>(e) * lw.expert_down_bytes;
                    }
                } else {
                    host_ram_bytes += lw.ffn_gate_exps.h_data.size() + lw.ffn_up_exps.h_data.size() + lw.ffn_down_exps.h_data.size();
                }
            }
        }

        if (use_gpu) ++gpu_layers_loaded_;
    }

    // 3. Initialize WP-D 11-Layer TieredKvCache BEFORE hot-expert placement so KV VRAM is guaranteed!
    //    Compute exact blk.40 dense + 11th-layer KV VRAM parity reserve when has_mtp_in_gguf && !load_mtp
    //    so --mtp off and --mtp on receive the EXACT SAME trunk hot/cold expert partition (Gate 4.9 bit-exact!).
    uint64_t mtp_vram_parity_reserve = 0;
    uint64_t mtp_ram_parity_reserve  = 0;
    if (wave1_fast_active_) {
        TieredKvConfig tk_cfg{};
        tk_cfg.max_ctx                   = opts_.n_ctx;
        tk_cfg.enable_mtp                = load_mtp;
        tk_cfg.max_slots                 = std::max<uint32_t>(1u, std::min<uint32_t>(opts_.max_slots, QSA_TIERED_MAX_SLOTS));
        tk_cfg.indexer_on_gpu            = true;
        tk_cfg.t1_vram_budget_mib        = opts_.kv_t1_mib;
        tk_cfg.t2_ram_budget_mib         = opts_.kv_t2_mib;
        tk_cfg.dma_ring_mib              = opts_.kv_nvme_path.empty() ? 0u : 16u;
        tk_cfg.kv_nvme_path              = opts_.kv_nvme_path;
        tk_cfg.process_ram_ceiling_bytes = static_cast<uint64_t>(opts_.ram_budget_mib) * 1024ULL * 1024ULL;
        tk_cfg.non_kv_process_ram_bytes  = host_ram_bytes + (9500ULL << 20); // conservative cold-expert allowance
        if (!tiered_kv_.init(cfg_, tk_cfg, &cuda_, err)) {
            return false;
        }
        use_tiered_kv_ = true;

        // Wave 6 Zero-Sync GPU-Direct T1 logical->slot maps (allocated identically for mtp=off/on -> 0 B parity drift!)
        qsa_layer_to_idx_.assign(n_trunk + 1u, -1);
        uint32_t q_cnt = 0;
        for (uint32_t il = 0; il < n_trunk; ++il) {
            if (!layers_[il].is_recurrent) qsa_layer_to_idx_[il] = static_cast<int32_t>(q_cnt++);
        }
        qsa_layer_to_idx_[n_trunk] = static_cast<int32_t>(q_cnt++); // slot 10 for blk.40 MTP
        qsa_t1_map_cap_ = std::min<uint32_t>((opts_.n_ctx + 3u) / 4u + 16u, 32768u);
        d_qsa_blk_to_t1_.assign(tk_cfg.max_slots, std::vector<CUdeviceptr_t>(q_cnt, 0ULL));
        h_qsa_blk_to_t1_.assign(tk_cfg.max_slots, std::vector<std::vector<int32_t>>(q_cnt, std::vector<int32_t>(qsa_t1_map_cap_, -1)));
        h_qsa_blk_to_t1_synced_.assign(tk_cfg.max_slots, std::vector<uint32_t>(q_cnt, 0u));
        for (uint32_t s = 0; s < tk_cfg.max_slots; ++s) {
            for (uint32_t q = 0; q < q_cnt; ++q) {
                d_qsa_blk_to_t1_[s][q] = cuda_.alloc_vram(static_cast<size_t>(qsa_t1_map_cap_) * sizeof(int32_t));
                if (!d_qsa_blk_to_t1_[s][q]) {
                    err = "Failed to allocate Wave 6 d_qsa_blk_to_t1_ map";
                    return false;
                }
            }
        }

        if (has_mtp_in_gguf && !load_mtp) {
            static constexpr const char* kMtpDenseSuffixes[] = {
                "hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight",
                "hc_ffn_norm.weight",  "hc_ffn_down_inject.weight",  "hc_ffn_up.weight",
                "attn_q.weight", "attn_k.weight", "attn_v.weight",
                "attn_q_norm.weight", "attn_k_norm.weight", "attn_output.weight",
                "indexer.q_proj.weight", "indexer.k_proj.weight",
                "indexer.q_norm.weight", "indexer.k_norm.weight",
                "nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight",
                "nextn.hc_head_norm.weight", "nextn.hc_head_down.weight", "nextn.hc_head_up.weight",
                "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight",
                "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
            };
            for (const char* suf : kMtpDenseSuffixes) {
                const std::string tname = blk_name(n_trunk, suf);
                const Q4PackTensorEntry* pe = (q4pack_.is_open() && cuda_.has_soa_kernels())
                                                  ? q4pack_.find_tensor(tname)
                                                  : nullptr;
                if (pe) {
                    mtp_vram_parity_reserve += pe->packed_bytes;
                } else if (const TensorDesc* td = main_gguf_.find_tensor(tname)) {
                    mtp_vram_parity_reserve += td->nbytes;
                }
            }
            mtp_vram_parity_reserve += 3ULL * cfg_.n_expert * sizeof(uint64_t);

            TieredKvBudgetInput bi10{}, bi11{};
            bi10.max_ctx                   = opts_.n_ctx;
            bi10.n_qsa_layers              = tiered_kv_.n_qsa_layers();
            bi10.max_slots                 = tk_cfg.max_slots;
            bi10.indexer_on_gpu            = true;
            bi10.vram_t1_budget_mib        = tk_cfg.t1_vram_budget_mib;
            bi10.ram_t2_desired_mib        = tk_cfg.t2_ram_budget_mib;
            bi10.dma_ring_mib              = tk_cfg.dma_ring_mib;
            bi10.process_ram_ceiling_bytes = tk_cfg.process_ram_ceiling_bytes;
            bi10.non_kv_process_ram_bytes  = tk_cfg.non_kv_process_ram_bytes;
            bi11 = bi10;
            bi11.n_qsa_layers              = bi10.n_qsa_layers + 1u;
            const auto p10 = compute_tiered_kv_budget(bi10);
            const auto p11 = compute_tiered_kv_budget(bi11);
            const uint64_t kv10 = p10.t1_vram_bytes + p10.indexer_vram_bytes;
            const uint64_t kv11 = p11.t1_vram_bytes + p11.indexer_vram_bytes;
            if (kv11 > kv10) mtp_vram_parity_reserve += (kv11 - kv10);
            mtp_vram_parity_reserve += static_cast<uint64_t>(tk_cfg.max_slots) * (2048ULL + 16384ULL); // blk.40 d_tail_raw + d_recent_raw
            if (p11.t2_ram_bytes > p10.t2_ram_bytes) mtp_ram_parity_reserve += (p11.t2_ram_bytes - p10.t2_ram_bytes);

            static constexpr const char* kMtpRamSuffixes[] = {
                "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight", "indexer.k_norm.weight",
            };
            for (const char* suf : kMtpRamSuffixes) {
                const std::string tname = blk_name(n_trunk, suf);
                const Q4PackTensorEntry* pe = q4pack_.is_open() ? q4pack_.find_tensor(tname) : nullptr;
                if (pe) {
                    mtp_ram_parity_reserve += pe->packed_bytes;
                } else if (const TensorDesc* td = main_gguf_.find_tensor(tname)) {
                    mtp_ram_parity_reserve += td->nbytes;
                }
            }
        }

        // 3b. Initialize Wave 2A Chunked Prefill + Ping-Pong Executor BEFORE hot-expert placement & /health!
        //     CRITICAL RED-TEAM BUG-P2-7: preallocate_pingpong = true guarantees the 2 x 41.25 MiB (82.50 MiB)
        //     pinned slabs sit inside post-init baseline (wddm_shared_peak - post_init <= 64.0 MiB!).
        const uint64_t rem_parity = (cuda_.vram_remaining_budget() > mtp_vram_parity_reserve)
                                        ? (cuda_.vram_remaining_budget() - mtp_vram_parity_reserve)
                                        : 0ULL;
        if (cuda_.get_kernel("q4_moe_gather_tokens_f32") != nullptr &&
            cuda_.get_kernel("q4_broadcast_hc_batch_f32") != nullptr &&
            rem_parity >= (640ULL << 20)) {
            PrefillTcMode tc_mode = PrefillTcMode::FP32;
            parse_prefill_tc_mode(opts_.prefill_tc, tc_mode);
            const bool want_c4096 = (opts_.prefill_chunk_c >= 4096u) && (rem_parity >= (2048ULL << 20));
            PrefillHardwareProfile pf_hw = want_c4096 ? PrefillHardwareProfile::clean_desktop_c4096()
                                                      : PrefillHardwareProfile{};
            if (want_c4096) {
                pf_chunk_c_ = 4096u;
            } else {
                const uint32_t cap_c = (rem_parity >= (1280ULL << 20)) ? 2048u : 1024u;
                pf_chunk_c_ = std::clamp<uint32_t>(opts_.prefill_chunk_c, 512u, cap_c);
                pf_hw.max_chunk_tokens = pf_chunk_c_;
            }

            if (!prefill_exec_.init(&cuda_, cfg_, tc_mode, /*is_soa=*/true,
                                    pf_hw.vram_scratch_limit_bytes,
                                    /*preallocate_pingpong=*/true, err, pf_hw)) {
                return false;
            }
            pf_max_blocks_ = std::max<size_t>((opts_.n_ctx + 3u) / 4u, 512u);
            const size_t max_mb_by_mem = (16ULL << 20) / (pf_max_blocks_ * sizeof(float));
            pf_qsa_mb_ = static_cast<uint32_t>(std::clamp<size_t>(max_mb_by_mem, 4u, 64u));
            d_pf_qsa_scores_bytes_ = static_cast<size_t>(pf_qsa_mb_) * pf_max_blocks_ * sizeof(float);

            d_pf_res_hc_alloc_ = cuda_.alloc_vram(static_cast<size_t>(pf_chunk_c_ + 1u) * 8192u * sizeof(float));
            d_pf_res_hc_       = d_pf_res_hc_alloc_ ? (d_pf_res_hc_alloc_ + 8192ULL * sizeof(float)) : 0ULL;
            d_pf_mixed_        = cuda_.alloc_vram(static_cast<size_t>(pf_chunk_c_) * 2048u * sizeof(float));
            d_pf_block_out_    = cuda_.alloc_vram(static_cast<size_t>(pf_chunk_c_) * 2048u * sizeof(float));
            d_pf_router_       = cuda_.alloc_vram(static_cast<size_t>(pf_chunk_c_) * 256u * sizeof(float));
            d_pf_inj_          = cuda_.alloc_vram(static_cast<size_t>(pf_chunk_c_) * 4u * sizeof(float));
            d_pf_shared_gate_  = cuda_.alloc_vram(static_cast<size_t>(pf_chunk_c_) * sizeof(float));
            d_pf_xn_           = cuda_.alloc_vram(static_cast<size_t>(PF_SUB_B) * 8192u * sizeof(float));
            // d_pf_qkvz_ is aliased as d_sh_out [B, 2048] during shared-expert prefill -> ensure >= C*2048 floats!
            const size_t qkvz_elems = std::max<size_t>(static_cast<size_t>(PF_SUB_B) * 12288u,
                                                       static_cast<size_t>(pf_chunk_c_) * 2048u);
            d_pf_qkvz_         = cuda_.alloc_vram(qkvz_elems * sizeof(float));
            d_pf_q_cur_        = cuda_.alloc_vram(std::max<size_t>(static_cast<size_t>(PF_SUB_B) * 4096u,
                                                                   static_cast<size_t>(pf_chunk_c_) * 512u) * sizeof(float));
            d_pf_q_gate_       = cuda_.alloc_vram(std::max<size_t>(static_cast<size_t>(PF_SUB_B) * 4096u,
                                                                   static_cast<size_t>(pf_chunk_c_) * 512u) * sizeof(float));
            d_pf_attn_out_     = cuda_.alloc_vram(static_cast<size_t>(PF_SUB_B) * 4096u * sizeof(float));
            d_pf_lo_inj_       = cuda_.alloc_vram(static_cast<size_t>(PF_SUB_B) * 264u * sizeof(float));
            d_pf_lo_           = cuda_.alloc_vram(static_cast<size_t>(PF_SUB_B) * 256u * sizeof(float));
            d_pf_ba_           = cuda_.alloc_vram(static_cast<size_t>(PF_SUB_B) * 64u * sizeof(float));
            d_pf_idx_k_        = cuda_.alloc_vram(static_cast<size_t>(PF_SUB_B) * 128u * sizeof(float));
            d_pf_idx_q_        = cuda_.alloc_vram(static_cast<size_t>(PF_SUB_B) * 512u * sizeof(float));
            d_pf_k_            = cuda_.alloc_vram(static_cast<size_t>(PF_SUB_B) * 512u * sizeof(float));
            d_pf_v_            = cuda_.alloc_vram(static_cast<size_t>(PF_SUB_B) * 512u * sizeof(float));
            d_pf_k_cur_        = cuda_.alloc_vram(static_cast<size_t>(PF_SUB_B) * 512u * sizeof(float));
            d_pf_qsa_scores_   = cuda_.alloc_vram(d_pf_qsa_scores_bytes_);
            d_pf_qsa_sel_blks_ = cuda_.alloc_vram(2u * 64u * 512u * sizeof(uint32_t));
            d_pf_qsa_n_sel_    = cuda_.alloc_vram(2u * 64u * sizeof(int32_t));
            d_pf_blk_to_t1_    = cuda_.alloc_vram(pf_max_blocks_ * sizeof(int32_t));
            h_pf_router_pin_   = static_cast<float*>(cuda_.alloc_pinned(static_cast<size_t>(pf_chunk_c_) * 256u * sizeof(float), CudaRuntime::PINNED_PORTABLE));
            h_pf_moe_x_pin_    = static_cast<float*>(cuda_.alloc_pinned(static_cast<size_t>(pf_chunk_c_) * 2048u * sizeof(float), CudaRuntime::PINNED_PORTABLE));
            ev_pf_mixed_ready_ = cuda_.create_event(true);

            if (!d_pf_res_hc_alloc_ || !d_pf_mixed_ || !d_pf_block_out_ || !d_pf_router_ ||
                !d_pf_inj_ || !d_pf_shared_gate_ || !d_pf_xn_ || !d_pf_qkvz_ ||
                !d_pf_q_cur_ || !d_pf_q_gate_ || !d_pf_attn_out_ || !d_pf_lo_inj_ ||
                !d_pf_lo_ || !d_pf_ba_ || !d_pf_idx_k_ || !d_pf_idx_q_ ||
                !d_pf_k_ || !d_pf_v_ || !d_pf_k_cur_ || !d_pf_qsa_scores_ ||
                !d_pf_qsa_sel_blks_ || !d_pf_qsa_n_sel_ || !d_pf_blk_to_t1_ ||
                !h_pf_router_pin_ || !h_pf_moe_x_pin_ || !ev_pf_mixed_ready_) {
                err = "Failed to allocate Wave 2A prefill GPU/pinned scratch buffers within budget";
                return false;
            }
            prefill_fast_active_ = true;
            std::fprintf(stderr,
                         "[qwen4-native] Wave 2A Prefill ready: C=%u, tc=%s, pingpong_vram=%.1f MiB, pingpong_pinned=%.1f MiB, qsa_mB=%u\n",
                         pf_chunk_c_, prefill_tc_mode_name(tc_mode),
                         static_cast<double>(prefill_exec_.vram_scratch_bytes()) / (1024.0 * 1024.0),
                         static_cast<double>(prefill_exec_.pinned_host_bytes()) / (1024.0 * 1024.0),
                         pf_qsa_mb_);
        }
    }

    // 4. Zero-Duplication freq/bytes Routed Expert Placement (L0..L39):
    //    VRAM_HOT U RAM_COLD == all 10,240 trunk routed experts (duplicate_bytes == 0!)
    hot_experts_loaded_ = 0;
    calib_hit_counts_.clear();
    calib_total_tokens_ = 0;
    if (wave1_fast_active_) {
        // Reserve 192 MiB VRAM headroom + exact MTP parity reserve (when !load_mtp) inside our guarded VRAM cap
        constexpr uint64_t HEADROOM_BYTES = 192ULL << 20;
        const uint64_t effective_rem = (cuda_.vram_remaining_budget() > mtp_vram_parity_reserve)
                                           ? (cuda_.vram_remaining_budget() - mtp_vram_parity_reserve)
                                           : 0ULL;
        const uint64_t hot_vram_budget = (effective_rem > HEADROOM_BYTES)
                                             ? (effective_rem - HEADROOM_BYTES)
                                             : 0ULL;

        std::vector<het::LayerExpertGeometry> geom(n_trunk);
        for (uint32_t il = 0; il < n_trunk; ++il) {
            const LayerWeights& lw = layers_[il];
            geom[il].layer_idx  = il;
            geom[il].gate_type  = lw.ffn_gate_exps.desc.type;
            geom[il].up_type    = lw.ffn_up_exps.desc.type;
            geom[il].down_type  = lw.ffn_down_exps.desc.type;
            geom[il].gate_bytes = lw.expert_gate_bytes;
            geom[il].up_bytes   = lw.expert_up_bytes;
            geom[il].down_bytes = lw.expert_down_bytes;
        }
        planner_.init(geom, cfg_.n_expert);

        // Optional Zipf Q4EP expert frequency prior (--expert-prior explicit opt-in; default none),
        // or hit counter allocation for --calibrate-prior!
        bool loaded_q4ep_prior = false;
        std::string loaded_q4ep_path;
        if (!opts_.calibrate_prior_path.empty()) {
            calib_hit_counts_.assign(static_cast<size_t>(n_trunk) * cfg_.n_expert, 0ULL);
            calib_total_tokens_ = 0;
            std::fprintf(stderr, "[qwen4-native] Zipf Q4EP calibration active -> will write %s\n",
                         opts_.calibrate_prior_path.c_str());
        } else if (!opts_.expert_prior_path.empty() &&
                   opts_.expert_prior_path != "none" && opts_.expert_prior_path != "off") {
            // Wave 6 (#152 #3): explicit opt-in only (zero silent auto-load of test-calibrated qwen4.q4ep!)
            std::string perr;
            if (!planner_.load_freq_prior(opts_.expert_prior_path, perr)) {
                err = "Failed to load --expert-prior " + opts_.expert_prior_path + ": " + perr;
                return false;
            }
            loaded_q4ep_prior = true;
            loaded_q4ep_path  = opts_.expert_prior_path;
        }
        if (loaded_q4ep_prior) {
            std::fprintf(stderr, "[qwen4-native] Loaded Zipf Q4EP prior: %s (uniform=%s)\n",
                         loaded_q4ep_path.c_str(), planner_.is_uniform_frequency() ? "yes" : "no");
        }

        het::PlacementBudget pbudget{};
        pbudget.vram_budget_cap_bytes     = hot_vram_budget;
        pbudget.live_free_vram_bytes      = hot_vram_budget + (1024ULL << 20);
        pbudget.vram_safety_reserve_bytes = (1024ULL << 20);
        pbudget.fixed_vram_bytes          = 0;
        pbudget.ram_budget_cap_bytes      = static_cast<uint64_t>(opts_.ram_budget_mib) * 1024ULL * 1024ULL;
        const auto psum = planner_.plan_initial(pbudget);
        planner_.set_coupled_kv_eviction_callback(
            [this](uint64_t bytes) -> uint64_t {
                return use_tiered_kv_ ? static_cast<uint64_t>(tiered_kv_.shrink_tier2_ram_bytes(static_cast<size_t>(bytes))) : 0ULL;
            },
            true);

        // Wave 4 Budget-Capped 0-ULP NCL-4 Compact Cold-Expert Planner (<= 13.35 GiB hard RAM ceiling!)
        // Include exact mtp_ram_parity_reserve when !load_mtp so --mtp off and --mtp on receive the EXACT SAME
        // NCL-4 vs .q4pack v2 expert assignment (Gate 4.9 5/5 100.00% bit-exact equivalence across all --ctx!).
        const uint64_t prefix_ckpt_ram_reserve =
            static_cast<uint64_t>(opts_.prefix_ckpts) * (64ULL << 20);
        const uint64_t fixed_ram_bytes_est =
            host_ram_bytes +
            mtp_ram_parity_reserve +
            prefix_ckpt_ram_reserve +
            (use_tiered_kv_ ? tiered_kv_.tier2_ram_bytes() : 0ULL) +
            static_cast<uint64_t>(opts_.ngram_cache_mib) * 1024ULL * 1024ULL +
            cuda_.pinned_peak_bytes() +
            (320ULL << 20);
        if (opts_.prefix_ckpts > 0) {
            std::fprintf(stderr,
                         "[qwen4-native] Prod Multi-Turn Prefix Cache enabled: max_ckpts=%u (~%.1f MiB RAM, 4-tok QSA aligned)\n",
                         opts_.prefix_ckpts, static_cast<double>(prefix_ckpt_ram_reserve) / (1024.0 * 1024.0));
        }
        het::Ncl4BudgetSummary ncl4_sum{};
        if (opts_.enable_ncl4) {
            const uint64_t ram_cap_bytes = std::min<uint64_t>(pbudget.ram_budget_cap_bytes, het::HET_NCL4_RAM_CAP_BYTES);
            ncl4_sum = planner_.plan_ncl4_cold_storage(fixed_ram_bytes_est, pbudget.ram_budget_cap_bytes, ram_cap_bytes);
            std::fprintf(stderr,
                         "[qwen4-native] Wave 4 NCL-4 Compact Plan: %u/%u cold experts (IQ3=%u/%u, IQ2=%u/%u), "
                         "extra_ram=+%.1f MiB, proj_ram=%.2f GiB / %.2f GiB (within_cap=%s)\n",
                         ncl4_sum.n_ncl4_experts, ncl4_sum.total_ram_cold,
                         ncl4_sum.n_iq3_ncl4, ncl4_sum.n_iq3_cold_total,
                         ncl4_sum.n_iq2_ncl4, ncl4_sum.n_iq2_cold_total,
                         static_cast<double>(ncl4_sum.ncl4_extra_ram_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(ncl4_sum.projected_total_ram_bytes) / (1024.0 * 1024.0 * 1024.0),
                         static_cast<double>(ncl4_sum.effective_ncl4_ram_cap) / (1024.0 * 1024.0 * 1024.0),
                         ncl4_sum.within_ram_cap ? "YES" : "NO");
        }

        // Init persistent asymmetric AVX2/FMA pool (14T 6P+8E or 20T DECODE_20T via -t 20;
        // VNNI and i16-madd strictly follow --cpu-vnni / --cpu-i16-madd, BOTH DEFAULT OFF!).
        // Spin window 25 ms keeps pool & doorbell hot across lm_head (2.4 ms) + consecutive VRAM-hot layers,
        // avoiding Windows 15.625 ms default kernel sleep_for timer ticks while still idling at 0% CPU when quiet!
        het::HetThreadPool::Config pcfg{};
        pcfg.enable_20t_capacity  = true;
        pcfg.pin_threads          = true;
        pcfg.custom_n_threads     = static_cast<uint32_t>(opts_.n_threads);
        pcfg.spin_before_sleep_us = 25000;
        het_engine_.init(pcfg,
                         cpu_avx2::CpuKernelOptions{opts_.cpu_vnni, opts_.cpu_i16_madd},
                         het::HetSchedulePolicy::DYNAMIC_STRIDE_STEAL);
        const het::HetPoolMode decode_pool_mode =
            (opts_.n_threads >= 18) ? het::HetPoolMode::DECODE_20T
            : (opts_.n_threads == 16) ? het::HetPoolMode::DECODE_16T
            : (opts_.n_threads == 14) ? het::HetPoolMode::DECODE_14T
            : (opts_.n_threads == 6)  ? het::HetPoolMode::DECODE_6P
                                      : het::HetPoolMode::CUSTOM;
        het_engine_.set_pool_mode(decode_pool_mode);
        if (prefill_fast_active_) {
            prefill_exec_.set_het_pool(&het_engine_.pool());
            if (const char* env_hbtc = std::getenv("QWEN4_HC_BF16TC"); env_hbtc && env_hbtc[0] == '1') {
                prefill_exec_.set_hc_use_bf16tc(true);
            }
        }

        // Stream each layer's 256 experts ONCE from .q4pack v2 and split disjointly into VRAM_HOT (.q4pack v2)
        // vs RAM_COLD (budget-capped 0-ULP NCL-4 Compact + .q4pack v2 overflow)!
        cold_layer_tables_.clear();
        cold_layer_tables_.resize(n_trunk);
        std::vector<uint8_t> tmp_g, tmp_u, tmp_d;
        for (uint32_t il = 0; il < n_trunk; ++il) {
            LayerWeights& lw = layers_[il];
            const std::string ng = blk_name(il, "ffn_gate_exps.weight");
            const std::string nu = blk_name(il, "ffn_up_exps.weight");
            const std::string nd = blk_name(il, "ffn_down_exps.weight");
            const Q4PackTensorEntry* peg = q4pack_.find_tensor(ng);
            const Q4PackTensorEntry* peu = q4pack_.find_tensor(nu);
            const Q4PackTensorEntry* ped = q4pack_.find_tensor(nd);
            if (!peg || !peu || !ped) {
                err = "Missing routed expert SoA tensor in .q4pack for blk." + std::to_string(il);
                return false;
            }
            lw.routed_is_soa     = true;
            lw.q4pack_gate_entry = peg;
            lw.q4pack_up_entry   = peu;
            lw.q4pack_down_entry = ped;
            lw.expert_gate_bytes = static_cast<size_t>(peg->expert_stride_bytes);
            lw.expert_up_bytes   = static_cast<size_t>(peu->expert_stride_bytes);
            lw.expert_down_bytes = static_cast<size_t>(ped->expert_stride_bytes);
            const GGMLType tg = lw.ffn_gate_exps.desc.type;
            const GGMLType tu = lw.ffn_up_exps.desc.type;
            const GGMLType td = lw.ffn_down_exps.desc.type;
            const bool layer_ncl4_ok = cpu_avx2::ncl4_supported_type(tg) &&
                                       cpu_avx2::ncl4_supported_type(tu) &&
                                       cpu_avx2::ncl4_supported_type(td);
            lw.ncl4_gate_bytes = layer_ncl4_ok ? cpu_avx2::ncl4_matrix_bytes(tg, cfg_.n_embd, cfg_.n_ff_exp) : 0;
            lw.ncl4_up_bytes   = layer_ncl4_ok ? cpu_avx2::ncl4_matrix_bytes(tu, cfg_.n_embd, cfg_.n_ff_exp) : 0;
            lw.ncl4_down_bytes = layer_ncl4_ok ? cpu_avx2::ncl4_matrix_bytes(td, cfg_.n_ff_exp, cfg_.n_embd) : 0;

            tmp_g.resize(static_cast<size_t>(peg->packed_bytes));
            tmp_u.resize(static_cast<size_t>(peu->packed_bytes));
            tmp_d.resize(static_cast<size_t>(ped->packed_bytes));
            if (!q4pack_.read_tensor_payload(*peg, tmp_g.data(), false, err) ||
                !q4pack_.read_tensor_payload(*peu, tmp_u.data(), false, err) ||
                !q4pack_.read_tensor_payload(*ped, tmp_d.data(), false, err)) {
                return false;
            }

            uint32_t n_hot = 0;
            size_t cold_g_bytes = 0, cold_u_bytes = 0, cold_d_bytes = 0;
            struct ColdSlotPlan {
                uint32_t eid;
                bool     use_ncl4;
                size_t   og, ou, od;
            };
            std::vector<ColdSlotPlan> cold_plans;
            cold_plans.reserve(cfg_.n_expert);
            for (uint32_t e = 0; e < cfg_.n_expert; ++e) {
                if (planner_.location(il, e) == het::ExpertTier::VRAM_HOT) {
                    ++n_hot;
                } else {
                    const bool use_ncl4 = opts_.enable_ncl4 && layer_ncl4_ok &&
                                          (planner_.cold_storage_format(il, e) == het::ColdStorageFormat::NCL4_COMPACT);
                    cold_plans.push_back(ColdSlotPlan{e, use_ncl4, cold_g_bytes, cold_u_bytes, cold_d_bytes});
                    cold_g_bytes += use_ncl4 ? lw.ncl4_gate_bytes : lw.expert_gate_bytes;
                    cold_u_bytes += use_ncl4 ? lw.ncl4_up_bytes   : lw.expert_up_bytes;
                    cold_d_bytes += use_ncl4 ? lw.ncl4_down_bytes : lw.expert_down_bytes;
                }
            }

            std::vector<uint8_t> hot_g_stage, hot_u_stage, hot_d_stage;
            if (n_hot > 0) {
                lw.d_hot_gate_slab_bytes = static_cast<size_t>(n_hot) * lw.expert_gate_bytes;
                lw.d_hot_up_slab_bytes   = static_cast<size_t>(n_hot) * lw.expert_up_bytes;
                lw.d_hot_down_slab_bytes = static_cast<size_t>(n_hot) * lw.expert_down_bytes;
                lw.d_hot_gate_slab       = cuda_.alloc_vram(lw.d_hot_gate_slab_bytes);
                lw.d_hot_up_slab         = cuda_.alloc_vram(lw.d_hot_up_slab_bytes);
                lw.d_hot_down_slab       = cuda_.alloc_vram(lw.d_hot_down_slab_bytes);
                if (!lw.d_hot_gate_slab || !lw.d_hot_up_slab || !lw.d_hot_down_slab) {
                    err = "CUDA VRAM alloc failed for zero-dup hot slab at blk." + std::to_string(il);
                    return false;
                }
                hot_g_stage.resize(lw.d_hot_gate_slab_bytes);
                hot_u_stage.resize(lw.d_hot_up_slab_bytes);
                hot_d_stage.resize(lw.d_hot_down_slab_bytes);
            }
            if (!cold_plans.empty()) {
                lw.h_cold_gate_slab.resize(cold_g_bytes);
                lw.h_cold_up_slab.resize(cold_u_bytes);
                lw.h_cold_down_slab.resize(cold_d_bytes);
            }

            het::ColdLayerExpertTable cold_tbl{};
            cold_tbl.gate_type          = tg;
            cold_tbl.up_type            = tu;
            cold_tbl.down_type          = td;
            cold_tbl.n_embd             = cfg_.n_embd;
            cold_tbl.n_ff_exp           = cfg_.n_ff_exp;
            cold_tbl.n_expert           = cfg_.n_expert;
            cold_tbl.is_soa             = true;
            cold_tbl.is_ncl4            = false;
            cold_tbl.gate_expert_stride = lw.expert_gate_bytes;
            cold_tbl.up_expert_stride   = lw.expert_up_bytes;
            cold_tbl.down_expert_stride = lw.expert_down_bytes;
            cold_tbl.gate_ptrs.assign(cfg_.n_expert, nullptr);
            cold_tbl.up_ptrs.assign(cfg_.n_expert, nullptr);
            cold_tbl.down_ptrs.assign(cfg_.n_expert, nullptr);
            cold_tbl.expert_is_ncl4.assign(cfg_.n_expert, 0u);

            uint32_t hi = 0;
            for (uint32_t e = 0; e < cfg_.n_expert; ++e) {
                if (planner_.location(il, e) == het::ExpertTier::VRAM_HOT) {
                    const uint8_t* sg = tmp_g.data() + static_cast<size_t>(e) * lw.expert_gate_bytes;
                    const uint8_t* su = tmp_u.data() + static_cast<size_t>(e) * lw.expert_up_bytes;
                    const uint8_t* sd = tmp_d.data() + static_cast<size_t>(e) * lw.expert_down_bytes;
                    const size_t og = static_cast<size_t>(hi) * lw.expert_gate_bytes;
                    const size_t ou = static_cast<size_t>(hi) * lw.expert_up_bytes;
                    const size_t od = static_cast<size_t>(hi) * lw.expert_down_bytes;
                    std::memcpy(hot_g_stage.data() + og, sg, lw.expert_gate_bytes);
                    std::memcpy(hot_u_stage.data() + ou, su, lw.expert_up_bytes);
                    std::memcpy(hot_d_stage.data() + od, sd, lw.expert_down_bytes);
                    lw.hot_exp_gate[e] = lw.d_hot_gate_slab + og;
                    lw.hot_exp_up[e]   = lw.d_hot_up_slab   + ou;
                    lw.hot_exp_down[e] = lw.d_hot_down_slab + od;
                    ++hi;
                    ++hot_experts_loaded_;
                }
            }

            if (!cold_plans.empty()) {
                std::atomic<bool> pack_ok{true};
                het_engine_.pool().parallel_for_strips(
                    static_cast<int64_t>(cold_plans.size()),
                    het::HetPoolMode::COMPUTE_20T,
                    false,
                    het::HetSchedulePolicy::DYNAMIC_STRIDE_STEAL,
                    [&](int64_t b_idx, int64_t e_idx, int) {
                        for (int64_t idx = b_idx; idx < e_idx; ++idx) {
                            const ColdSlotPlan& cp = cold_plans[static_cast<size_t>(idx)];
                            const uint8_t* sg = tmp_g.data() + static_cast<size_t>(cp.eid) * lw.expert_gate_bytes;
                            const uint8_t* su = tmp_u.data() + static_cast<size_t>(cp.eid) * lw.expert_up_bytes;
                            const uint8_t* sd = tmp_d.data() + static_cast<size_t>(cp.eid) * lw.expert_down_bytes;
                            uint8_t* dg = lw.h_cold_gate_slab.data() + cp.og;
                            uint8_t* du = lw.h_cold_up_slab.data()   + cp.ou;
                            uint8_t* dd = lw.h_cold_down_slab.data() + cp.od;
                            if (cp.use_ncl4) {
                                if (!cpu_avx2::pack_soa_matrix_to_ncl4(tg, sg, dg, cfg_.n_embd, cfg_.n_ff_exp) ||
                                    !cpu_avx2::pack_soa_matrix_to_ncl4(tu, su, du, cfg_.n_embd, cfg_.n_ff_exp) ||
                                    !cpu_avx2::pack_soa_matrix_to_ncl4(td, sd, dd, cfg_.n_ff_exp, cfg_.n_embd)) {
                                    pack_ok.store(false, std::memory_order_relaxed);
                                }
                            } else {
                                std::memcpy(dg, sg, lw.expert_gate_bytes);
                                std::memcpy(du, su, lw.expert_up_bytes);
                                std::memcpy(dd, sd, lw.expert_down_bytes);
                            }
                        }
                    });
                if (!pack_ok.load(std::memory_order_relaxed)) {
                    err = "Wave 4 NCL-4 Compact transcode failed at blk." + std::to_string(il);
                    return false;
                }
                for (const ColdSlotPlan& cp : cold_plans) {
                    cold_tbl.gate_ptrs[cp.eid]      = lw.h_cold_gate_slab.data() + cp.og;
                    cold_tbl.up_ptrs[cp.eid]        = lw.h_cold_up_slab.data()   + cp.ou;
                    cold_tbl.down_ptrs[cp.eid]      = lw.h_cold_down_slab.data() + cp.od;
                    cold_tbl.expert_is_ncl4[cp.eid] = cp.use_ncl4 ? 1u : 0u;
                }
            }

            if (n_hot > 0) {
                if (!cuda_.h2d(lw.d_hot_gate_slab, hot_g_stage.data(), lw.d_hot_gate_slab_bytes) ||
                    !cuda_.h2d(lw.d_hot_up_slab,   hot_u_stage.data(), lw.d_hot_up_slab_bytes) ||
                    !cuda_.h2d(lw.d_hot_down_slab, hot_d_stage.data(), lw.d_hot_down_slab_bytes)) {
                    err = "CUDA H2D failed uploading hot expert slab at blk." + std::to_string(il);
                    return false;
                }
            }
            const size_t ptr_b = cfg_.n_expert * sizeof(uint64_t);
            lw.d_hot_gate_ptrs = cuda_.alloc_vram(ptr_b);
            lw.d_hot_up_ptrs   = cuda_.alloc_vram(ptr_b);
            lw.d_hot_down_ptrs = cuda_.alloc_vram(ptr_b);
            if (!lw.d_hot_gate_ptrs || !lw.d_hot_up_ptrs || !lw.d_hot_down_ptrs ||
                !cuda_.h2d(lw.d_hot_gate_ptrs, lw.hot_exp_gate.data(), ptr_b) ||
                !cuda_.h2d(lw.d_hot_up_ptrs,   lw.hot_exp_up.data(),   ptr_b) ||
                !cuda_.h2d(lw.d_hot_down_ptrs, lw.hot_exp_down.data(), ptr_b)) {
                err = "CUDA H2D failed uploading hot expert pointer table at blk." + std::to_string(il);
                return false;
            }
            host_ram_bytes += lw.h_cold_gate_slab.size() + lw.h_cold_up_slab.size() + lw.h_cold_down_slab.size();
            lw.cold_exp_gate_ptrs = cold_tbl.gate_ptrs;
            lw.cold_exp_up_ptrs   = cold_tbl.up_ptrs;
            lw.cold_exp_down_ptrs = cold_tbl.down_ptrs;
            lw.cold_exp_is_ncl4   = cold_tbl.expert_is_ncl4;
            cold_layer_tables_[il] = cold_tbl;
            het_engine_.register_layer_table(il, std::move(cold_tbl));
        }

        // Also register blk.40 MTP cold table if MTP experts fell back to RAM
        if (load_mtp && !layers_[n_trunk].ffn_gate_exps.on_gpu) {
            const LayerWeights& mlw = layers_[n_trunk];
            het::ColdLayerExpertTable mtp_tbl{};
            mtp_tbl.gate_type          = mlw.ffn_gate_exps.desc.type;
            mtp_tbl.up_type            = mlw.ffn_up_exps.desc.type;
            mtp_tbl.down_type          = mlw.ffn_down_exps.desc.type;
            mtp_tbl.n_embd             = cfg_.n_embd;
            mtp_tbl.n_ff_exp           = cfg_.n_ff_exp;
            mtp_tbl.n_expert           = cfg_.n_expert;
            mtp_tbl.is_soa             = mlw.routed_is_soa;
            mtp_tbl.gate_expert_stride = mlw.expert_gate_bytes;
            mtp_tbl.up_expert_stride   = mlw.expert_up_bytes;
            mtp_tbl.down_expert_stride = mlw.expert_down_bytes;
            mtp_tbl.gate_base          = mlw.ffn_gate_exps.h_data.data();
            mtp_tbl.up_base            = mlw.ffn_up_exps.h_data.data();
            mtp_tbl.down_base          = mlw.ffn_down_exps.h_data.data();
            het_engine_.register_layer_table(n_trunk, std::move(mtp_tbl));
        }

        if (!het_engine_.start_doorbell_listener(doorbell_chan_, 0, /*idle_sleep_after_us=*/25000)) {
            err = "Failed to start WP-C mapped-doorbell CPU cold-expert listener";
            return false;
        }
#ifdef _WIN32
        // Tighten Windows kernel timer granularity from 15.625 ms -> 1 ms so post-prefill doorbell wakeup <= 1 ms!
        timer_1ms_active_ = set_win_timer_1ms(true);
#endif
        if (!opts_.dynamic_promote_explicit && opts_.n_ctx >= 262144u) {
            opts_.dynamic_promote = false;
        }
        if (opts_.dynamic_promote) {
            size_t max_vram_e = 0, max_ram_e = 0;
            for (uint32_t il = 0; il < n_trunk; ++il) {
                const LayerWeights& lw = layers_[il];
                const size_t vb = lw.expert_gate_bytes + lw.expert_up_bytes + lw.expert_down_bytes;
                const size_t nb = lw.ncl4_gate_bytes + lw.ncl4_up_bytes + lw.ncl4_down_bytes;
                max_vram_e = std::max(max_vram_e, vb);
                max_ram_e  = std::max(max_ram_e, std::max(vb, nb));
            }
            if (max_vram_e > 0) {
                dyn_slot_vram_bytes_ = (max_vram_e + 127u) & ~static_cast<size_t>(127u);
                dyn_slot_ram_bytes_  = (max_ram_e  + 127u) & ~static_cast<size_t>(127u);
                const size_t total_v = static_cast<size_t>(MAX_ASYNC_SWAPS) * dyn_slot_vram_bytes_;
                const size_t total_r = static_cast<size_t>(MAX_ASYNC_SWAPS) * dyn_slot_ram_bytes_;
                d_dyn_stage_   = cuda_.alloc_vram(total_v);
                h_dyn_in_pin_  = static_cast<uint8_t*>(cuda_.alloc_pinned(total_v, CudaRuntime::PINNED_PORTABLE));
                h_dyn_out_pin_ = static_cast<uint8_t*>(cuda_.alloc_pinned(total_v, CudaRuntime::PINNED_PORTABLE));
                ev_dyn_copy_   = cuda_.create_event(true);
                ev_dyn_commit_ = cuda_.create_event(true);
                dyn_wait_commit_ = false;
                if (d_dyn_stage_ && h_dyn_in_pin_ && h_dyn_out_pin_ && ev_dyn_copy_ && ev_dyn_commit_) {
                    h_dyn_out_ram_.resize(total_r);
                    std::fprintf(stderr,
                                 "[qwen4-native] Wave 5 Async 40-Layer Dynamic Swap ready (slots=%u, stage_vram=%.2f MiB, stage_pin=%.2f MiB)\n",
                                 MAX_ASYNC_SWAPS,
                                 static_cast<double>(total_v) / (1024.0 * 1024.0),
                                 static_cast<double>(2u * total_v) / (1024.0 * 1024.0));
                } else {
                    if (d_dyn_stage_)   { cuda_.free_vram(d_dyn_stage_, total_v); d_dyn_stage_ = 0; }
                    if (h_dyn_in_pin_)  { cuda_.free_pinned(h_dyn_in_pin_, total_v); h_dyn_in_pin_ = nullptr; }
                    if (h_dyn_out_pin_) { cuda_.free_pinned(h_dyn_out_pin_, total_v); h_dyn_out_pin_ = nullptr; }
                    if (ev_dyn_copy_)   { cuda_.destroy_event(ev_dyn_copy_); ev_dyn_copy_ = nullptr; }
                    if (ev_dyn_commit_) { cuda_.destroy_event(ev_dyn_commit_); ev_dyn_commit_ = nullptr; }
                    dyn_slot_vram_bytes_ = 0;
                    dyn_slot_ram_bytes_  = 0;
                }
            }
        }
        graph_bank_.attach(&cuda_);
        graph_bank_.set_enabled(opts_.use_cuda_graph);

        std::fprintf(stderr,
                     "[qwen4-native] Wave 1 Zero-Dup Placement: hot=%u (%.1f MiB VRAM), cold=%u (%.1f MiB RAM), dup=%llu B, "
                     "doorbell=%llu B pinned, kv_t1=%.1f MiB VRAM, kv_t2=%.1f MiB RAM, cuda_graph=%s, cpu_vnni=%s, cpu_i16=%s, threads=%d\n",
                     psum.n_vram_hot, static_cast<double>(psum.vram_hot_bytes) / (1024.0 * 1024.0),
                     psum.n_ram_cold, static_cast<double>(psum.ram_cold_bytes) / (1024.0 * 1024.0),
                     static_cast<unsigned long long>(psum.duplicate_bytes),
                     static_cast<unsigned long long>(doorbell_chan_.total_mapped_bytes()),
                     static_cast<double>(tiered_kv_.tier1_vram_bytes()) / (1024.0 * 1024.0),
                     static_cast<double>(tiered_kv_.tier2_ram_bytes()) / (1024.0 * 1024.0),
                     graph_bank_.is_enabled() ? "ON" : "OFF",
                     opts_.cpu_vnni ? "ON" : "OFF",
                     opts_.cpu_i16_madd ? "ON" : "OFF",
                     opts_.n_threads);
    } else {
        // Legacy Wave 0 / CPU-only routed expert loader + HybridStateCache
        for (uint32_t il = 0; il < n_trunk; ++il) {
            LayerWeights& lw = layers_[il];
            if (!load_weight(main_gguf_, blk_name(il, "ffn_gate_exps.weight"), false, true, lw.ffn_gate_exps, err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "ffn_up_exps.weight"),   false, true, lw.ffn_up_exps,   err)) return false;
            if (!load_weight(main_gguf_, blk_name(il, "ffn_down_exps.weight"), false, true, lw.ffn_down_exps, err)) return false;
            host_ram_bytes += lw.ffn_gate_exps.h_data.size() + lw.ffn_up_exps.h_data.size() + lw.ffn_down_exps.h_data.size();
        }
        if (use_gpu && cuda_.is_ready()) {
            constexpr uint64_t HEADROOM_BYTES = 256ULL << 20;
            if (cuda_.vram_remaining_budget() > HEADROOM_BYTES) {
                uint64_t cache_budget = cuda_.vram_remaining_budget() - HEADROOM_BYTES;
                std::vector<uint32_t> layer_order(n_trunk);
                for (uint32_t i = 0; i < n_trunk; ++i) layer_order[i] = i;
                std::stable_sort(layer_order.begin(), layer_order.end(), [&](uint32_t a, uint32_t b) {
                    const size_t ba = layers_[a].expert_gate_bytes + layers_[a].expert_up_bytes + layers_[a].expert_down_bytes;
                    const size_t bb = layers_[b].expert_gate_bytes + layers_[b].expert_up_bytes + layers_[b].expert_down_bytes;
                    return ba < bb;
                });
                for (uint32_t e = 0; e < cfg_.n_expert && cache_budget > 0; ++e) {
                    bool placed_any = false;
                    for (uint32_t il : layer_order) {
                        LayerWeights& lw = layers_[il];
                        const uint64_t triple_bytes =
                            static_cast<uint64_t>(lw.expert_gate_bytes) +
                            static_cast<uint64_t>(lw.expert_up_bytes) +
                            static_cast<uint64_t>(lw.expert_down_bytes);
                        if (triple_bytes > cache_budget || triple_bytes > cuda_.vram_remaining_budget()) continue;
                        CUdeviceptr_t dg = cuda_.alloc_vram(lw.expert_gate_bytes);
                        CUdeviceptr_t du = dg ? cuda_.alloc_vram(lw.expert_up_bytes) : 0;
                        CUdeviceptr_t dd = du ? cuda_.alloc_vram(lw.expert_down_bytes) : 0;
                        if (!dg || !du || !dd) {
                            if (dg) cuda_.free_vram(dg, lw.expert_gate_bytes);
                            if (du) cuda_.free_vram(du, lw.expert_up_bytes);
                            if (dd) cuda_.free_vram(dd, lw.expert_down_bytes);
                            cache_budget = 0;
                            break;
                        }
                        const uint8_t* hg = lw.ffn_gate_exps.h_data.data() + static_cast<size_t>(e) * lw.expert_gate_bytes;
                        const uint8_t* hu = lw.ffn_up_exps.h_data.data()   + static_cast<size_t>(e) * lw.expert_up_bytes;
                        const uint8_t* hd = lw.ffn_down_exps.h_data.data() + static_cast<size_t>(e) * lw.expert_down_bytes;
                        if (!cuda_.h2d(dg, hg, lw.expert_gate_bytes) ||
                            !cuda_.h2d(du, hu, lw.expert_up_bytes) ||
                            !cuda_.h2d(dd, hd, lw.expert_down_bytes)) {
                            cuda_.free_vram(dg, lw.expert_gate_bytes);
                            cuda_.free_vram(du, lw.expert_up_bytes);
                            cuda_.free_vram(dd, lw.expert_down_bytes);
                            err = "CUDA H2D failed while pinning hot expert cache";
                            return false;
                        }
                        lw.hot_exp_gate[e] = dg;
                        lw.hot_exp_up[e]   = du;
                        lw.hot_exp_down[e] = dd;
                        cache_budget -= triple_bytes;
                        ++hot_experts_loaded_;
                        placed_any = true;
                    }
                    if (!placed_any) break;
                }
            }
        }
        const uint64_t host_ram_mib = host_ram_bytes / (1024ULL * 1024ULL);
        uint32_t kv_ram_budget_mib = (opts_.ram_budget_mib > host_ram_mib + 512)
                                         ? static_cast<uint32_t>(opts_.ram_budget_mib - host_ram_mib)
                                         : 1024u;
        if (!cache_.init(cfg_, opts_.n_ctx, load_mtp, kv_ram_budget_mib, opts_.kv_nvme_path, err)) {
            return false;
        }
    }

    // Initialize MTP Dynamic Shortlist (default K_static = 248,320 full vocab; zero extra VRAM copies!)
    vocab_perm_ = VocabPermutation::make_identity(cfg_.n_vocab);
    if (!mtp_shortlist_.init(vocab_perm_,
                             opts_.mtp_shortlist_k,
                             /*use_static_permuted_weights=*/true,
                             /*max_dynamic_tail=*/16384u,
                             err)) {
        return false;
    }

    tmp_logits_buf_.resize(cfg_.n_vocab);
    loaded_ = true;

    const double load_ms = now_ms() - t0;
    if (use_gpu && cuda_.is_ready()) {
        // Gate 6 explicit CUDA device + layer offload line matching harness regex
        std::fprintf(stderr,
                     "[qwen4-native] CUDA0: %s (sm_%d%d), offloaded %u/%u layers to GPU "
                     "(VRAM %.1f / %.1f MiB, pinned_bytes=%llu, hot_experts=%u, host_ram=%.1f MiB, mtp=%s, wave1=%s, load=%.1f ms)\n",
                     cuda_.device_info().name.c_str(),
                     cuda_.device_info().cc_major,
                     cuda_.device_info().cc_minor,
                     gpu_layers_loaded_,
                     total_layers,
                     static_cast<double>(cuda_.vram_allocated_bytes()) / (1024.0 * 1024.0),
                     static_cast<double>(cuda_.vram_budget_bytes()) / (1024.0 * 1024.0),
                     static_cast<unsigned long long>(cuda_.pinned_peak_bytes()),
                     hot_experts_loaded_,
                     static_cast<double>(host_ram_bytes) / (1024.0 * 1024.0),
                     load_mtp ? "ON" : "OFF",
                     wave1_fast_active_ ? "ON" : "OFF",
                     load_ms);
    } else {
        std::fprintf(stderr,
                     "[qwen4-native] CPU-only mode: %u layers loaded (host_ram=%.1f MiB, threads=%d, load=%.1f ms)\n",
                     total_layers,
                     static_cast<double>(host_ram_bytes) / (1024.0 * 1024.0),
                     opts_.n_threads,
                     load_ms);
    }
    return true;
}

void Qwen4Engine::reset_slot(uint32_t slot_id) {
    drain_async_dynamic_swap();
    if (gpu_trunk_active_ && cuda_.is_ready()) {
        cuda_.sync();
    }
    if (opts_.dynamic_promote) {
        planner_.reset_session_tracker();
    }
    if (use_tiered_kv_) {
        if (active_qsa_fetch_layer_ >= 0) {
            tiered_kv_.release_fetch_pins(slot_id, static_cast<uint32_t>(active_qsa_fetch_layer_));
            active_qsa_fetch_layer_ = -1;
        }
        tiered_kv_.reset_slot(slot_id);
        invalidate_all_qsa_t1_maps(slot_id, 0u);
    }
    if (gpu_trunk_active_ && cuda_.is_ready()) {
        if (slot_id < d_gdn_S_all_.size() && d_gdn_S_all_[slot_id]) {
            cuda_.memset_zero_async(d_gdn_S_all_[slot_id], static_cast<size_t>(n_gdn_layers_) * d_gdn_S_bytes_);
        }
        if (slot_id < d_gdn_conv_all_.size() && d_gdn_conv_all_[slot_id]) {
            cuda_.memset_zero_async(d_gdn_conv_all_[slot_id], static_cast<size_t>(n_gdn_layers_) * d_gdn_conv_bytes_);
        }
        if (slot_id < d_ple_hist_slots_.size() && d_ple_hist_slots_[slot_id]) {
            cuda_.memset_zero_async(d_ple_hist_slots_[slot_id], 9 * 8192 * sizeof(float));
        }
        cuda_.sync();
    }
    if (slot_id == 0) {
        last_prompt_valid_ = false;
    }
}

void Qwen4Engine::clear_prefix_checkpoints() noexcept {
    prefix_ckpts_.clear();
    prefix_ckpts_count_.store(0u, std::memory_order_relaxed);
    live_tail_valid_      = false;
    live_tail_mtp_synced_ = false;
    live_tail_pos_        = 0u;
    live_tail_pos_atomic_.store(0u, std::memory_order_relaxed);
}

bool Qwen4Engine::capture_prefix_checkpoint(uint32_t pos, const float* h_nextn_8192,
                                            bool is_anchor, bool mtp_synced, std::string& err,
                                            bool is_turn_start) {
    if (opts_.prefix_ckpts == 0 || pos == 0 || (pos % 4u) != 0u ||
        !use_tiered_kv_ || !gpu_trunk_active_ || !cuda_.is_ready() ||
        d_gdn_S_all_.empty() || d_gdn_conv_all_.empty() || d_ple_hist_slots_.empty()) {
        return true;
    }

    // Keep only the latest turn's prefill_end protected alongside the pinned system anchor
    if (is_turn_start) {
        for (auto& existing : prefix_ckpts_) {
            existing.is_turn_start = false;
        }
    }

    const size_t gdn_S_floats    = (static_cast<size_t>(n_gdn_layers_) * d_gdn_S_bytes_) / sizeof(float);
    const size_t gdn_conv_floats = (static_cast<size_t>(n_gdn_layers_) * d_gdn_conv_bytes_) / sizeof(float);
    constexpr size_t ple_floats  = 9u * 8192u;
    const size_t hc_dim          = cfg_.hc_dim();

    // Update existing checkpoint at exact same pos if already present
    size_t slot_idx = prefix_ckpts_.size();
    for (size_t i = 0; i < prefix_ckpts_.size(); ++i) {
        if (prefix_ckpts_[i].pos == pos) {
            slot_idx = i;
            break;
        }
    }

    // Evict one unprotected intermediate checkpoint if ring is at capacity
    // (preserves pinned system anchor + latest turn prefill_end across long decodes!)
    if (slot_idx == prefix_ckpts_.size() && prefix_ckpts_.size() >= opts_.prefix_ckpts) {
        size_t evict_idx = prefix_ckpts_.size();
        // Pass 1: oldest checkpoint that is neither pinned anchor nor latest turn prefill_end
        for (size_t i = 0; i < prefix_ckpts_.size(); ++i) {
            if (!prefix_ckpts_[i].is_anchor && !prefix_ckpts_[i].is_turn_start) {
                evict_idx = i;
                break;
            }
        }
        // Pass 2: oldest non-anchor checkpoint
        if (evict_idx == prefix_ckpts_.size()) {
            for (size_t i = 0; i < prefix_ckpts_.size(); ++i) {
                if (!prefix_ckpts_[i].is_anchor) {
                    evict_idx = i;
                    break;
                }
            }
        }
        // Pass 3: fallback to oldest
        if (evict_idx == prefix_ckpts_.size()) evict_idx = 0;
        slot_idx = evict_idx;
    }

    PrefixCheckpoint cp{};
    if (slot_idx < prefix_ckpts_.size()) {
        cp = std::move(prefix_ckpts_[slot_idx]);
    }
    cp.pos           = pos;
    cp.is_anchor     = cp.is_anchor || is_anchor;
    cp.is_turn_start = is_turn_start;
    cp.mtp_synced    = mtp_synced;
    cp.gdn_S.resize(gdn_S_floats);
    cp.gdn_conv.resize(gdn_conv_floats);
    cp.ple_hist.resize(ple_floats);
    cp.h_nextn.resize(hc_dim);

    if (!cuda_.d2h_async(cp.gdn_S.data(),    d_gdn_S_all_[0],      gdn_S_floats * sizeof(float)) ||
        !cuda_.d2h_async(cp.gdn_conv.data(), d_gdn_conv_all_[0],   gdn_conv_floats * sizeof(float)) ||
        !cuda_.d2h_async(cp.ple_hist.data(), d_ple_hist_slots_[0], ple_floats * sizeof(float)) ||
        !cuda_.sync()) {
        err = "Prefix checkpoint D2H snapshot failed at pos=" + std::to_string(pos);
        return false;
    }
    if (h_nextn_8192 != nullptr) {
        std::memcpy(cp.h_nextn.data(), h_nextn_8192, hc_dim * sizeof(float));
    } else {
        std::fill(cp.h_nextn.begin(), cp.h_nextn.end(), 0.0f);
    }

    if (slot_idx < prefix_ckpts_.size()) {
        prefix_ckpts_[slot_idx] = std::move(cp);
    } else {
        prefix_ckpts_.push_back(std::move(cp));
    }
    std::sort(prefix_ckpts_.begin(), prefix_ckpts_.end(),
              [](const PrefixCheckpoint& a, const PrefixCheckpoint& b) { return a.pos < b.pos; });
    prefix_ckpts_count_.store(prefix_ckpts_.size(), std::memory_order_relaxed);
    return true;
}

bool Qwen4Engine::restore_prefix_checkpoint(size_t ckpt_idx, std::vector<float>& h_trunk_out,
                                            bool want_mtp, std::string& err) {
    if (ckpt_idx >= prefix_ckpts_.size() || !use_tiered_kv_ || !gpu_trunk_active_ || !cuda_.is_ready()) {
        err = "Invalid prefix checkpoint restore state";
        return false;
    }
    drain_async_dynamic_swap();
    if (!cuda_.sync()) {
        err = "CUDA sync failed before prefix checkpoint restore";
        return false;
    }
    if (active_qsa_fetch_layer_ >= 0) {
        tiered_kv_.release_fetch_pins(0, static_cast<uint32_t>(active_qsa_fetch_layer_));
        active_qsa_fetch_layer_ = -1;
    }

    const PrefixCheckpoint& cp = prefix_ckpts_[ckpt_idx];
    const uint32_t target_pos  = cp.pos;

    // 1. Restore exact 30-layer GDN state + GDN conv1d + Layer-1 PLE dilated conv1d (~5 ms PCIe H2D!)
    if (!cuda_.h2d_async(d_gdn_S_all_[0],      cp.gdn_S.data(),    cp.gdn_S.size() * sizeof(float)) ||
        !cuda_.h2d_async(d_gdn_conv_all_[0],   cp.gdn_conv.data(), cp.gdn_conv.size() * sizeof(float)) ||
        !cuda_.h2d_async(d_ple_hist_slots_[0], cp.ple_hist.data(), cp.ple_hist.size() * sizeof(float))) {
        err = "Prefix checkpoint H2D restore failed at pos=" + std::to_string(target_pos);
        return false;
    }

    // 2. Truncate all 10 trunk QSA layers + optional blk.40 MTP QSA cleanly at 4-token block boundary!
    if (!tiered_kv_.truncate_all_trunk_qsa(0, target_pos, err)) {
        return false;
    }
    invalidate_all_qsa_t1_maps(0, target_pos >> 2);
    if (want_mtp && tiered_kv_.has_qsa(cfg_.n_layer())) {
        if (!tiered_kv_.truncate_qsa(0, cfg_.n_layer(), target_pos, err)) {
            return false;
        }
        invalidate_qsa_t1_map(0, cfg_.n_layer(), target_pos >> 2);
    }
    tiered_kv_.truncate_token_history(0, target_pos);

    if (!cuda_.sync()) {
        err = "CUDA sync failed after prefix checkpoint restore";
        return false;
    }

    h_trunk_out = cp.h_nextn;
    last_trunk_h_nextn_ = cp.h_nextn;
    last_prompt_valid_  = false;
    last_trunk_logits_.clear();

    // 3. Discard any checkpoints strictly beyond target_pos (KV timeline truncated here)
    prefix_ckpts_.erase(
        std::remove_if(prefix_ckpts_.begin(), prefix_ckpts_.end(),
                       [target_pos](const PrefixCheckpoint& c) { return c.pos > target_pos; }),
        prefix_ckpts_.end());
    prefix_ckpts_count_.store(prefix_ckpts_.size(), std::memory_order_relaxed);
    live_tail_valid_      = true;
    live_tail_pos_        = target_pos;
    live_tail_mtp_synced_ = want_mtp && cp.mtp_synced;
    live_tail_pos_atomic_.store(target_pos, std::memory_order_relaxed);
    return true;
}

void Qwen4Engine::reset_context() {
    drain_async_dynamic_swap();
    if (gpu_trunk_active_ && cuda_.is_ready()) {
        cuda_.sync();
    }
    if (opts_.dynamic_promote) {
        planner_.reset_session_tracker();
    }
    if (use_tiered_kv_) {
        if (active_qsa_fetch_layer_ >= 0) {
            tiered_kv_.release_fetch_pins(0, static_cast<uint32_t>(active_qsa_fetch_layer_));
            active_qsa_fetch_layer_ = -1;
        }
        tiered_kv_.reset_all();
        for (uint32_t s = 0; s < d_qsa_blk_to_t1_.size(); ++s) invalidate_all_qsa_t1_maps(s, 0u);
    } else {
        cache_.reset();
    }
    if (gpu_trunk_active_ && cuda_.is_ready()) {
        for (CUdeviceptr_t p : d_gdn_S_all_) {
            if (p) cuda_.memset_zero_async(p, static_cast<size_t>(n_gdn_layers_) * d_gdn_S_bytes_);
        }
        for (CUdeviceptr_t p : d_gdn_conv_all_) {
            if (p) cuda_.memset_zero_async(p, static_cast<size_t>(n_gdn_layers_) * d_gdn_conv_bytes_);
        }
        for (CUdeviceptr_t p : d_ple_hist_slots_) {
            if (p) cuda_.memset_zero_async(p, 9 * 8192 * sizeof(float));
        }
        if (d_timeout_flag_) {
            cuda_.memset_zero_async(d_timeout_flag_, sizeof(uint32_t));
        }
        cuda_.sync();
    }
    clear_prefix_checkpoints();
    last_prompt_valid_ = false;
    last_trunk_logits_.clear();
    last_trunk_h_nextn_.clear();
    dump_step_counter_ = 0;
}

bool Qwen4Engine::linear_forward(const WeightTensor& W, const float* x_host, float* y_host,
                                 int64_t K, int64_t N, std::string& err) {
    if (W.on_gpu && cuda_.is_ready()) {
        if (!cuda_.h2d_async(d_x_buf_, x_host, static_cast<size_t>(K) * sizeof(float))) {
            err = "CUDA H2D failed on input for " + W.desc.name;
            return false;
        }
        const bool ok_mm = W.is_soa
                               ? cuda_.launch_soa_gemm(W.desc.type, W.d_ptr, d_x_buf_, d_y_buf_,
                                                       static_cast<int32_t>(K), static_cast<int32_t>(N), 1)
                               : cuda_.launch_matmul(W.desc.type, W.d_ptr, d_x_buf_, d_y_buf_,
                                                     static_cast<int32_t>(K), static_cast<int32_t>(N), 1);
        if (!ok_mm) {
            err = "CUDA matmul launch failed for " + W.desc.name;
            return false;
        }
        if (!cuda_.d2h(y_host, d_y_buf_, static_cast<size_t>(N) * sizeof(float))) {
            err = "CUDA D2H failed on output for " + W.desc.name;
            return false;
        }
        return true;
    }
    matmul_cpu(W.desc.type, W.host_ptr(), x_host, y_host, K, N, 1, opts_.n_threads);
    return true;
}

void Qwen4Engine::run_hc_mix(const WeightTensor& w_norm,
                             const WeightTensor& w_down_inj,
                             const WeightTensor& w_up,
                             const float* res_hc_8192,
                             float* mixed_2048,
                             float* inject_4,
                             std::string& err) {
    const uint32_t n_embd = cfg_.n_embd;      // 2048
    const uint32_t hc     = cfg_.hc_count;    // 4
    const uint32_t hc_dim = cfg_.hc_dim();    // 8192
    const uint32_t n_lo   = cfg_.hc_low_rank; // 256
    const float    inv_hc = 1.0f / static_cast<float>(hc);

    // 1. Grouped RMSNorm per HC stream
    float xn[8192];
    ops::grouped_rms_norm(res_hc_8192, w_norm.host_f32(), xn, n_embd, hc, cfg_.rms_norm_eps);

    // 2. Down-projection (+ fused inject rows if present) scaled by 1/hc
    const int64_t n_down_out = w_down_inj.desc.ne[1]; // 260 (layer) or 256 (head)
    float lo_inj[264];
    if (!linear_forward(w_down_inj, xn, lo_inj, hc_dim, n_down_out, err)) return;

    float lo[256];
    for (uint32_t i = 0; i < n_lo; ++i) {
        lo[i] = ops::silu_f32(lo_inj[i] * inv_hc);
    }
    if (inject_4 && n_down_out >= static_cast<int64_t>(n_lo + hc)) {
        for (uint32_t c = 0; c < hc; ++c) {
            inject_4[c] = lo_inj[n_lo + c] * inv_hc;
        }
    }

    // 3. Up-projection -> gate [8192]
    float gate[8192];
    if (!linear_forward(w_up, lo, gate, n_lo, hc_dim, err)) return;

    // 4. Pre-gated stream mean -> mixed [2048]
    ops::hc_pre_gated_mean(xn, gate, mixed_2048, n_embd, hc);
}

bool Qwen4Engine::run_hc_mix_gpu(const WeightTensor& w_norm,
                                 const WeightTensor& w_down_inj,
                                 const WeightTensor& w_up,
                                 CUdeviceptr_t d_res_hc,
                                 CUdeviceptr_t d_mixed_out,
                                 CUdeviceptr_t d_inject_out,
                                 std::string& err) {
    const int32_t n_embd     = static_cast<int32_t>(cfg_.n_embd);      // 2048
    const int32_t hc         = static_cast<int32_t>(cfg_.hc_count);    // 4
    const int32_t hc_dim     = static_cast<int32_t>(cfg_.hc_dim());    // 8192
    const int32_t n_lo       = static_cast<int32_t>(cfg_.hc_low_rank); // 256
    const int32_t n_down_out = static_cast<int32_t>(w_down_inj.desc.ne[1]);
    const int32_t has_inject = (d_inject_out != 0 && n_down_out >= n_lo + hc) ? 1 : 0;
    const CUdeviceptr_t inj_dst = has_inject ? d_inject_out : d_hc_inj_attn_;

    if (!cuda_.launch_grouped_rms_norm(d_res_hc, w_norm.d_ptr, d_hc_xn_, n_embd, hc, hc, cfg_.rms_norm_eps) ||
        !cuda_.launch_matmul(w_down_inj.desc.type, w_down_inj.d_ptr, d_hc_xn_, d_hc_lo_inj_, hc_dim, n_down_out, 1) ||
        !cuda_.launch_hc_down_scale_silu(d_hc_lo_inj_, d_hc_lo_, inj_dst, n_lo, hc, has_inject) ||
        !cuda_.launch_matmul(w_up.desc.type, w_up.d_ptr, d_hc_lo_, d_hc_gate_, n_lo, hc_dim, 1) ||
        !cuda_.launch_hc_pre_gated_mean(d_hc_xn_, d_hc_gate_, d_mixed_out, n_embd, hc, 1)) {
        err = "CUDA GPU-resident HC mix launch failed on " + w_down_inj.desc.name;
        return false;
    }
    return true;
}

bool Qwen4Engine::run_hc_from_xn_fused_gpu(const WeightTensor& w_down_inj,
                                           const WeightTensor& w_up,
                                           CUdeviceptr_t d_xn,
                                           CUdeviceptr_t d_mixed_out,
                                           CUdeviceptr_t d_inject_out,
                                           int32_t M,
                                           std::string& err) {
    const int32_t n_embd     = static_cast<int32_t>(cfg_.n_embd);      // 2048
    const int32_t hc         = static_cast<int32_t>(cfg_.hc_count);    // 4
    const int32_t hc_dim     = static_cast<int32_t>(cfg_.hc_dim());    // 8192
    const int32_t n_lo       = static_cast<int32_t>(cfg_.hc_low_rank); // 256
    const int32_t n_down_out = static_cast<int32_t>(w_down_inj.desc.ne[1]);

    const bool use_splitk_dn = w_down_inj.is_soa && (M >= 1 && M <= 4) &&
                               (n_down_out <= 264) && d_splitk_buf0_ != 0 &&
                               cuda_.supports_soa_splitk(w_down_inj.desc.type);
    if (use_splitk_dn) {
        // Wall B fix: S=16 Split-K gives 144 CTAs (6.0 CTAs/SM) + fused Stage-1.5 reduce/silu/split (0 extra launches!)
        constexpr int32_t HC_DN_SPLIT_K = 16;
        if (!cuda_.launch_soa_gemm_splitk(w_down_inj.desc.type, w_down_inj.d_ptr, d_xn, d_splitk_buf0_,
                                          hc_dim, n_down_out, M, HC_DN_SPLIT_K, /*warps_per_blk=*/1u) ||
            !cuda_.launch_hc_splitk_scale_silu_split(d_splitk_buf0_, d_hc_lo_, d_inject_out,
                                                     n_lo, hc, n_down_out, HC_DN_SPLIT_K, M)) {
            err = "Wave1 HC Split-K down/silu launch failed on " + w_down_inj.desc.name;
            return false;
        }
    } else {
        const bool ok_down = w_down_inj.is_soa
                                 ? cuda_.launch_soa_gemm(w_down_inj.desc.type, w_down_inj.d_ptr, d_xn, d_hc_lo_inj_, hc_dim, n_down_out, M)
                                 : cuda_.launch_matmul(w_down_inj.desc.type, w_down_inj.d_ptr, d_xn, d_hc_lo_inj_, hc_dim, n_down_out, M);
        if (!ok_down ||
            !cuda_.launch_hc_scale_silu_split(d_hc_lo_inj_, d_hc_lo_, d_inject_out, n_lo, hc, n_down_out, M)) {
            err = "Wave1 HC down/silu launch failed on " + w_down_inj.desc.name;
            return false;
        }
    }

    const bool can_fused_up = w_up.is_soa && (n_lo == 256) &&
                              (w_up.desc.type == GGMLType::Q8_0 || w_up.desc.type == GGMLType::Q4_K);
    if (can_fused_up) {
        if (!cuda_.launch_hc_mix_fused_up(w_up.desc.type, w_up.d_ptr, d_hc_lo_, d_xn, d_mixed_out, n_lo, n_embd, hc, M)) {
            err = "Wave1 HC fused up launch failed on " + w_up.desc.name;
            return false;
        }
        return true;
    }

    const bool ok_up = w_up.is_soa
                           ? cuda_.launch_soa_gemm(w_up.desc.type, w_up.d_ptr, d_hc_lo_, d_hc_gate_, n_lo, hc_dim, M)
                           : cuda_.launch_matmul(w_up.desc.type, w_up.d_ptr, d_hc_lo_, d_hc_gate_, n_lo, hc_dim, M);
    if (!ok_up || !cuda_.launch_hc_pre_gated_mean(d_xn, d_hc_gate_, d_mixed_out, n_embd, hc, M)) {
        err = "Wave1 HC fallback up/mean launch failed on " + w_up.desc.name;
        return false;
    }
    return true;
}

bool Qwen4Engine::run_hc_mix_fused_gpu(const WeightTensor& w_norm,
                                       const WeightTensor& w_down_inj,
                                       const WeightTensor& w_up,
                                       CUdeviceptr_t d_res_hc,
                                       CUdeviceptr_t d_mixed_out,
                                       CUdeviceptr_t d_inject_out,
                                       int32_t M,
                                       std::string& err) {
    if (!cuda_.launch_hc_grouped_rmsnorm(d_res_hc, w_norm.d_ptr, d_hc_xn_,
                                         static_cast<int32_t>(cfg_.n_embd),
                                         static_cast<int32_t>(cfg_.hc_count),
                                         M, cfg_.rms_norm_eps)) {
        err = "Wave1 HC grouped RMSNorm launch failed on " + w_norm.desc.name;
        return false;
    }
    return run_hc_from_xn_fused_gpu(w_down_inj, w_up, d_hc_xn_, d_mixed_out, d_inject_out, M, err);
}

bool Qwen4Engine::record_moe_tail_wave1(uint32_t il, bool use_doorbell, bool fuse_next_rmsnorm,
                                        CUdeviceptr_t d_next_w_norm, std::string& err) {
    const LayerWeights& lw = layers_[il];
    const int32_t n_embd   = static_cast<int32_t>(cfg_.n_embd);
    const int32_t n_ff     = static_cast<int32_t>(cfg_.n_ff_exp);
    const int32_t n_exp    = static_cast<int32_t>(cfg_.n_expert);
    const int32_t k_used   = static_cast<int32_t>(cfg_.n_expert_used);
    const int32_t hc       = static_cast<int32_t>(cfg_.hc_count);
    const CUdeviceptr_t d_res_target = lw.is_mtp ? d_mtp_res_hc_ : d_res_hc_;
    const CUdeviceptr_t db_ptr       = use_doorbell ? doorbell_chan_.slot_device(0) : 0ULL;

    // 1. Router matmul [2048 -> 256] (F32) + fused Top-8 + Shared Gate + Hot/Cold partition + Mapped Doorbell Ring!
    const uint32_t cpu_prec_flag = opts_.cpu_i16_madd ? 2u : (opts_.cpu_vnni ? 1u : 0u);
    const CUdeviceptr_t d_tids_out = (il < cfg_.n_layer() && d_session_top_ids_)
                                         ? (d_session_top_ids_ + static_cast<uint64_t>(il) * MAX_DECODE_M * 8u * sizeof(int32_t))
                                         : d_top_ids_;
    const bool use_fused_router = (lw.ffn_gate_inp.desc.type == GGMLType::F32) &&
                                  (d_router_arrive_ != 0) &&
                                  (cuda_.get_kernel("q4_moe_router_gemv_topk8_f32") != nullptr);
    const bool ok_router = use_fused_router
                               ? cuda_.launch_moe_router_gemv_topk8_f32(
                                     lw.ffn_gate_inp.d_ptr, d_router_logits_, d_router_arrive_,
                                     n_embd, n_exp, k_used, 1,
                                     d_tids_out, d_top_w_,
                                     d_mixed_, lw.ffn_gate_inp_shexp.d_ptr, d_shared_gate_,
                                     lw.d_hot_gate_ptrs, lw.d_hot_up_ptrs, lw.d_hot_down_ptrs,
                                     d_hot_gate_list_, d_hot_up_list_, d_hot_down_list_,
                                     d_hot_tok_list_, d_hot_slot_list_, d_hot_out_rank_,
                                     d_n_hot_, d_slot_cold_job_,
                                     db_ptr, d_seq_counter_, d_expected_done_,
                                     il, lw.routed_is_soa ? 1u : 0u, cpu_prec_flag)
                               : (cuda_.launch_matmul(lw.ffn_gate_inp.desc.type, lw.ffn_gate_inp.d_ptr, d_mixed_, d_router_logits_, n_embd, n_exp, 1) &&
                                  cuda_.launch_moe_router_topk8(d_router_logits_, n_exp, k_used, 1,
                                                                d_tids_out, d_top_w_,
                                                                d_mixed_, lw.ffn_gate_inp_shexp.d_ptr, d_shared_gate_,
                                                                lw.d_hot_gate_ptrs, lw.d_hot_up_ptrs, lw.d_hot_down_ptrs,
                                                                d_hot_gate_list_, d_hot_up_list_, d_hot_down_list_,
                                                                d_hot_tok_list_, d_hot_slot_list_, d_hot_out_rank_,
                                                                d_n_hot_, d_slot_cold_job_,
                                                                db_ptr, d_seq_counter_, d_expected_done_,
                                                                il, lw.routed_is_soa ? 1u : 0u, cpu_prec_flag));
    if (!ok_router) {
        err = "Wave1 MoE router/doorbell launch failed at blk." + std::to_string(il);
        return false;
    }

    // 2. Shared Expert on GPU (overlaps with 14T CPU cold experts woken by doorbell!)
    //    Wall B fix: fused Gate+Up Split-K S=8 (128 CTAs) + fused SwiGLU reduce -> 2 launches instead of 3!
    const bool fused_sh_gu = lw.ffn_gate_shexp.is_soa && lw.ffn_up_shexp.is_soa &&
                             (lw.ffn_gate_shexp.desc.type == lw.ffn_up_shexp.desc.type) &&
                             (lw.ffn_gate_shexp.desc.type == GGMLType::Q8_0 || lw.ffn_gate_shexp.desc.type == GGMLType::Q4_K) &&
                             d_splitk_buf0_ != 0 && d_splitk_buf1_ != 0;
    const bool ok_sh_gu = fused_sh_gu
                              ? (cuda_.launch_soa_fused_gate_up_splitk(lw.ffn_gate_shexp.desc.type,
                                                                       lw.ffn_gate_shexp.d_ptr, lw.ffn_up_shexp.d_ptr,
                                                                       d_mixed_, d_splitk_buf0_, d_splitk_buf1_,
                                                                       n_embd, n_ff, 1, /*split_k=*/8, /*warps=*/1u) &&
                                 cuda_.launch_splitk_swiglu_reduce(d_splitk_buf0_, d_splitk_buf1_, d_exp_gate_, n_ff, /*split_k=*/8, 1))
                              : ((lw.ffn_gate_shexp.is_soa
                                      ? cuda_.launch_soa_gemm(lw.ffn_gate_shexp.desc.type, lw.ffn_gate_shexp.d_ptr, d_mixed_, d_exp_gate_, n_embd, n_ff, 1)
                                      : cuda_.launch_matmul(lw.ffn_gate_shexp.desc.type,   lw.ffn_gate_shexp.d_ptr, d_mixed_, d_exp_gate_, n_embd, n_ff, 1)) &&
                                 (lw.ffn_up_shexp.is_soa
                                      ? cuda_.launch_soa_gemm(lw.ffn_up_shexp.desc.type, lw.ffn_up_shexp.d_ptr, d_mixed_, d_exp_up_, n_embd, n_ff, 1)
                                      : cuda_.launch_matmul(lw.ffn_up_shexp.desc.type,   lw.ffn_up_shexp.d_ptr, d_mixed_, d_exp_up_, n_embd, n_ff, 1)) &&
                                 cuda_.launch_silu_mul(d_exp_gate_, d_exp_up_, d_exp_gate_, n_ff));
    const bool ok_sh = ok_sh_gu &&
                       (lw.ffn_down_shexp.is_soa
                            ? cuda_.launch_soa_gemm(lw.ffn_down_shexp.desc.type, lw.ffn_down_shexp.d_ptr, d_exp_gate_, d_shared_out_, n_ff, n_embd, 1)
                            : cuda_.launch_matmul(lw.ffn_down_shexp.desc.type,   lw.ffn_down_shexp.d_ptr, d_exp_gate_, d_shared_out_, n_ff, n_embd, 1));
    if (!ok_sh) {
        err = "Wave1 MoE shared expert launch failed at blk." + std::to_string(il);
        return false;
    }

    // 3. Static-Graph Indirect GPU Hot Routed Experts (Wall B fix: in-CTA 4-warp fused Gate+Up+SwiGLU!)
    const bool fused_hot_gu = (lw.ffn_gate_exps.desc.type == lw.ffn_up_exps.desc.type);
    const bool ok_hot_gu = fused_hot_gu
                               ? cuda_.launch_soa_moe_hot_gate_up_swiglu(lw.ffn_gate_exps.desc.type,
                                                                         d_hot_gate_list_, d_hot_up_list_,
                                                                         d_hot_tok_list_, d_hot_slot_list_,
                                                                         d_n_hot_, d_mixed_, d_hot_exp_gate_,
                                                                         n_embd, n_ff, k_used)
                               : (cuda_.launch_soa_moe_hot(lw.ffn_gate_exps.desc.type, d_hot_gate_list_, d_hot_tok_list_, d_hot_slot_list_,
                                                           d_n_hot_, d_mixed_, d_hot_exp_gate_, n_embd, n_ff, k_used) &&
                                  cuda_.launch_soa_moe_hot(lw.ffn_up_exps.desc.type,   d_hot_up_list_,   d_hot_tok_list_, d_hot_slot_list_,
                                                           d_n_hot_, d_mixed_, d_hot_exp_up_,   n_embd, n_ff, k_used) &&
                                  cuda_.launch_swiglu_indirect(d_hot_exp_gate_, d_hot_exp_up_, d_hot_exp_gate_, d_n_hot_, n_ff, k_used));
    if (!ok_hot_gu ||
        !cuda_.launch_soa_moe_hot(lw.ffn_down_exps.desc.type, d_hot_down_list_, d_hot_slot_list_, d_hot_out_rank_,
                                  d_n_hot_, d_hot_exp_gate_, d_gpu_exp_outs_, n_ff, n_embd, k_used)) {
        err = "Wave1 MoE indirect hot expert launch failed at blk." + std::to_string(il);
        return false;
    }

    // 4. TDR-immune Doorbell Wait (~250 ms guard, 8x below 2 s WDDM TDR) + Deterministic Fixed Top-8 Rank-Order Accum!
    if (use_doorbell) {
        if (!cuda_.launch_doorbell_wait(db_ptr, d_expected_done_, 625000000ULL, d_timeout_flag_)) {
            err = "Wave1 MoE doorbell wait launch failed at blk." + std::to_string(il);
            return false;
        }
    }
    if (!cuda_.launch_moe_accum_fixed_order(d_shared_out_, d_shared_gate_, d_gpu_exp_outs_,
                                            db_ptr, d_slot_cold_job_, d_top_w_, d_block_out_,
                                            n_embd, k_used, 1)) {
        err = "Wave1 MoE fixed-order accum launch failed at blk." + std::to_string(il);
        return false;
    }

    // 5. HC FFN Post-Combine (+ optional fused next-layer Grouped RMSNorm!)
    if (fuse_next_rmsnorm && d_next_w_norm != 0) {
        if (!cuda_.launch_hc_post_add_rmsnorm(d_res_target, d_block_out_, d_hc_inj_ffn_,
                                              d_next_w_norm, d_hc_xn_, n_embd, hc, 1, cfg_.rms_norm_eps)) {
            err = "Wave1 fused HC FFN post+rmsnorm failed at blk." + std::to_string(il);
            return false;
        }
    } else {
        if (!cuda_.launch_hc_post_combine(d_res_target, d_block_out_, d_hc_inj_ffn_, n_embd, hc, 1)) {
            err = "Wave1 HC FFN post-combine failed at blk." + std::to_string(il);
            return false;
        }
    }
    return true;
}

bool Qwen4Engine::record_gdn_moe_layer_wave1(uint32_t il, bool skip_initial_rmsnorm, bool fuse_next_rmsnorm,
                                             CUdeviceptr_t d_next_w_norm, std::string& err) {
    const LayerWeights& lw = layers_[il];
    const int32_t n_embd   = static_cast<int32_t>(cfg_.n_embd);
    const int32_t hc       = static_cast<int32_t>(cfg_.hc_count);

    // Sub-block A: HC Attn Mix (from pre-computed d_hc_xn_ if fused from previous layer!)
    if (skip_initial_rmsnorm) {
        if (!run_hc_from_xn_fused_gpu(lw.hc_attn_down_inject, lw.hc_attn_up, d_hc_xn_, d_mixed_, d_hc_inj_attn_, 1, err)) {
            return false;
        }
    } else {
        if (!run_hc_mix_fused_gpu(lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                                  d_res_hc_, d_mixed_, d_hc_inj_attn_, 1, err)) {
            return false;
        }
    }

    // Sub-block A: GDN projections (SoA) + 1-pass fused GDN step + ssm_out + fused Post-Add + FFN RMSNorm!
    const bool ok_gdn =
        (lw.attn_qkv_gate.is_soa
             ? cuda_.launch_soa_gemm(lw.attn_qkv_gate.desc.type, lw.attn_qkv_gate.d_ptr, d_mixed_, d_qkvz_, n_embd, 12288, 1)
             : cuda_.launch_matmul(lw.attn_qkv_gate.desc.type,   lw.attn_qkv_gate.d_ptr, d_mixed_, d_qkvz_, n_embd, 12288, 1)) &&
        (lw.ssm_beta_alpha.is_soa
             ? cuda_.launch_soa_gemm(lw.ssm_beta_alpha.desc.type, lw.ssm_beta_alpha.d_ptr, d_mixed_, d_ba_, n_embd, 64, 1)
             : cuda_.launch_matmul(lw.ssm_beta_alpha.desc.type,   lw.ssm_beta_alpha.d_ptr, d_mixed_, d_ba_, n_embd, 64, 1)) &&
        cuda_.launch_gdn_step_fused(d_qkvz_, d_ba_,
                                    lw.ssm_conv1d.d_ptr, lw.ssm_dt_bias.d_ptr, lw.ssm_a.d_ptr, lw.ssm_norm.d_ptr,
                                    d_gdn_S_[il], d_gdn_conv_[il], d_gdn_out_,
                                    0, 0, 0, 0, 0,
                                    /*B=*/1, /*qkvz_stride=*/12288, /*d_z_sep=*/0, /*write_state=*/1,
                                    cfg_.rms_norm_eps) &&
        (lw.ssm_out.is_soa && cuda_.supports_soa_splitk(lw.ssm_out.desc.type) && d_splitk_buf0_ != 0
             ? (cuda_.launch_soa_gemm_splitk(lw.ssm_out.desc.type, lw.ssm_out.d_ptr, d_gdn_out_, d_splitk_buf0_, 4096, n_embd, 1, /*split_k=*/4, /*warps=*/2u) &&
                cuda_.launch_splitk_reduce(d_splitk_buf0_, d_block_out_, n_embd, /*split_k=*/4, 1))
             : (lw.ssm_out.is_soa
                    ? cuda_.launch_soa_gemm(lw.ssm_out.desc.type, lw.ssm_out.d_ptr, d_gdn_out_, d_block_out_, 4096, n_embd, 1)
                    : cuda_.launch_matmul(lw.ssm_out.desc.type,   lw.ssm_out.d_ptr, d_gdn_out_, d_block_out_, 4096, n_embd, 1))) &&
        cuda_.launch_hc_post_add_rmsnorm(d_res_hc_, d_block_out_, d_hc_inj_attn_,
                                         lw.hc_ffn_norm.d_ptr, d_hc_xn_, n_embd, hc, 1, cfg_.rms_norm_eps);
    if (!ok_gdn) {
        err = "Wave1 GDN fused step failed at blk." + std::to_string(il);
        return false;
    }

    // Sub-block B: HC FFN from d_hc_xn_ + MoE Doorbell + HC Post-Combine
    if (!run_hc_from_xn_fused_gpu(lw.hc_ffn_down_inject, lw.hc_ffn_up, d_hc_xn_, d_mixed_, d_hc_inj_ffn_, 1, err)) {
        return false;
    }
    return record_moe_tail_wave1(il, /*use_doorbell=*/true, fuse_next_rmsnorm, d_next_w_norm, err);
}

void Qwen4Engine::invalidate_qsa_t1_map(uint32_t slot_id, uint32_t il, uint32_t from_blk) noexcept {
    if (slot_id >= h_qsa_blk_to_t1_.size() || il >= qsa_layer_to_idx_.size()) return;
    const int32_t q = qsa_layer_to_idx_[il];
    if (q < 0 || static_cast<size_t>(q) >= h_qsa_blk_to_t1_[slot_id].size()) return;
    auto& h_map = h_qsa_blk_to_t1_[slot_id][static_cast<size_t>(q)];
    const uint32_t old_synced = h_qsa_blk_to_t1_synced_[slot_id][static_cast<size_t>(q)];
    if (from_blk == 0u) {
        if (old_synced > 0u) {
            std::fill(h_map.begin(), h_map.begin() + std::min<uint32_t>(old_synced, qsa_t1_map_cap_), -1);
        }
        h_qsa_blk_to_t1_synced_[slot_id][static_cast<size_t>(q)] = 0u;
    } else if (from_blk < old_synced) {
        std::fill(h_map.begin() + std::min<uint32_t>(from_blk, qsa_t1_map_cap_),
                  h_map.begin() + std::min<uint32_t>(old_synced, qsa_t1_map_cap_), -1);
        h_qsa_blk_to_t1_synced_[slot_id][static_cast<size_t>(q)] = std::min<uint32_t>(from_blk, qsa_t1_map_cap_);
    }
}

void Qwen4Engine::invalidate_all_qsa_t1_maps(uint32_t slot_id, uint32_t from_blk) noexcept {
    if (slot_id >= h_qsa_blk_to_t1_.size()) return;
    for (uint32_t il = 0; il < qsa_layer_to_idx_.size(); ++il) {
        if (qsa_layer_to_idx_[il] >= 0) invalidate_qsa_t1_map(slot_id, il, from_blk);
    }
}

bool Qwen4Engine::sync_qsa_direct_t1_map(uint32_t slot_id, uint32_t il,
                                         uint32_t first_blk, int32_t slot0,
                                         uint32_t last_blk, int32_t slot1,
                                         bool catchup_pin_bank,
                                         CUdeviceptr_t& d_map_out, std::string& err) {
    d_map_out = 0ULL;
    if (slot_id >= d_qsa_blk_to_t1_.size() || il >= qsa_layer_to_idx_.size()) return false;
    const int32_t q = qsa_layer_to_idx_[il];
    if (q < 0 || last_blk >= qsa_t1_map_cap_) return false;
    const size_t qu = static_cast<size_t>(q);
    CUdeviceptr_t d_map = d_qsa_blk_to_t1_[slot_id][qu];
    if (!d_map) return false;
    auto& h_map = h_qsa_blk_to_t1_[slot_id][qu];
    uint32_t& synced = h_qsa_blk_to_t1_synced_[slot_id][qu];

    if (synced < first_blk) {
        // One-time post-prefill bulk export of existing logical->T1 slots into GPU d_map (0 syncs thereafter!)
        uint32_t n_exp = 0u;
        if (!tiered_kv_.export_layer_blk_to_t1(slot_id, il, h_map.data(), qsa_t1_map_cap_, n_exp)) {
            return false;
        }
        h_map[first_blk] = slot0;
        if (last_blk > first_blk && slot1 >= 0) h_map[last_blk] = slot1;
        const uint32_t count = std::max<uint32_t>(n_exp, last_blk + 1u);
        if (!cuda_.h2d(d_map, h_map.data(), static_cast<size_t>(count) * sizeof(int32_t))) {
            err = "Wave 6 bulk blk_to_t1 H2D failed at blk." + std::to_string(il);
            return false;
        }
        synced = count;
        d_map_out = d_map;
        return true;
    }

    // Steady-state decode: 0 B H2D on 75% of tokens; inline GPU 4-byte cuMemsetD32Async on new block allocation!
    // Value is embedded directly in the GPU command stream (0 host reads -> 100% race-free even on unsynced back-to-back tokens!).
    (void)catchup_pin_bank;
    if (h_map[first_blk] != slot0) {
        h_map[first_blk] = slot0;
        if (!cuda_.memset_u32_async(d_map + static_cast<uint64_t>(first_blk) * sizeof(int32_t),
                                    static_cast<uint32_t>(slot0), 1u)) {
            err = "Wave 6 4-byte blk_to_t1 memset_u32_async failed at blk." + std::to_string(il);
            return false;
        }
    }
    if (last_blk > first_blk && slot1 >= 0 && h_map[last_blk] != slot1) {
        h_map[last_blk] = slot1;
        if (!cuda_.memset_u32_async(d_map + static_cast<uint64_t>(last_blk) * sizeof(int32_t),
                                    static_cast<uint32_t>(slot1), 1u)) {
            err = "Wave 6 4-byte blk_to_t1 boundary memset_u32_async failed at blk." + std::to_string(il);
            return false;
        }
    }
    if (last_blk + 1u > synced) synced = last_blk + 1u;
    d_map_out = d_map;
    return true;
}

bool Qwen4Engine::run_qsa_pre_proj_graph(uint32_t il, int32_t M, bool need_idx_q,
                                         CUdeviceptr_t d_res_target, std::string& err) {
    const LayerWeights& lw = layers_[il];
    const int32_t n_embd   = static_cast<int32_t>(cfg_.n_embd);
    const int32_t idx_hd   = static_cast<int32_t>(cfg_.indexer_head_dim);
    const int32_t idx_nh   = static_cast<int32_t>(cfg_.indexer_n_head);
    auto record_pre = [&]() -> bool {
        if (!run_hc_mix_fused_gpu(lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                                  d_res_target, d_mixed_, d_hc_inj_attn_, M, err)) {
            return false;
        }
        const bool ok_p =
            (lw.idx_k_proj.is_soa
                 ? cuda_.launch_soa_gemm(lw.idx_k_proj.desc.type, lw.idx_k_proj.d_ptr, d_mixed_, d_qsa_idx_k_, n_embd, idx_hd, M)
                 : cuda_.launch_matmul(lw.idx_k_proj.desc.type,   lw.idx_k_proj.d_ptr, d_mixed_, d_qsa_idx_k_, n_embd, idx_hd, M)) &&
            (!need_idx_q ||
             (lw.idx_q_proj.is_soa
                  ? cuda_.launch_soa_gemm(lw.idx_q_proj.desc.type, lw.idx_q_proj.d_ptr, d_mixed_, d_qsa_idx_q_, n_embd, idx_nh * idx_hd, M)
                  : cuda_.launch_matmul(lw.idx_q_proj.desc.type,   lw.idx_q_proj.d_ptr, d_mixed_, d_qsa_idx_q_, n_embd, idx_nh * idx_hd, M))) &&
            (lw.attn_q.is_soa
                 ? cuda_.launch_soa_gemm(lw.attn_q.desc.type, lw.attn_q.d_ptr, d_mixed_, d_qsa_q_full_, n_embd, 8192, M)
                 : cuda_.launch_matmul(lw.attn_q.desc.type,   lw.attn_q.d_ptr, d_mixed_, d_qsa_q_full_, n_embd, 8192, M)) &&
            (lw.attn_k.is_soa
                 ? cuda_.launch_soa_gemm(lw.attn_k.desc.type, lw.attn_k.d_ptr, d_mixed_, d_qsa_k_, n_embd, 512, M)
                 : cuda_.launch_matmul(lw.attn_k.desc.type,   lw.attn_k.d_ptr, d_mixed_, d_qsa_k_, n_embd, 512, M)) &&
            (lw.attn_v.is_soa
                 ? cuda_.launch_soa_gemm(lw.attn_v.desc.type, lw.attn_v.d_ptr, d_mixed_, d_qsa_v_, n_embd, 512, M)
                 : cuda_.launch_matmul(lw.attn_v.desc.type,   lw.attn_v.d_ptr, d_mixed_, d_qsa_v_, n_embd, 512, M));
        if (!ok_p) {
            err = "Wave 6 QSA pre-proj graph launch failed at blk." + std::to_string(il);
            return false;
        }
        return true;
    };
    const bool has_dumps = dump_all_layers_ || !dump_layers_.empty();
    if (graph_bank_.is_enabled() && !has_dumps) {
        const GraphSegmentKey gkey{GraphSegmentKind::ATTN_QSA_PRE, static_cast<int32_t>(il), M, need_idx_q ? 1u : 0u};
        return graph_bank_.run_or_capture(gkey, "qsa_pre_m" + std::to_string(M) + "_L" + std::to_string(il), record_pre, nullptr, err);
    }
    return record_pre();
}

bool Qwen4Engine::run_qsa_layer_wave1(uint32_t il, uint32_t pos, StageTimings& st, std::string& err) {
    const LayerWeights& lw = layers_[il];
    const int32_t n_embd   = static_cast<int32_t>(cfg_.n_embd);
    const int32_t hc       = static_cast<int32_t>(cfg_.hc_count);
    const int32_t n_head   = static_cast<int32_t>(cfg_.n_head);
    const int32_t n_kv     = static_cast<int32_t>(cfg_.n_head_kv);
    const int32_t hd       = static_cast<int32_t>(cfg_.head_dim);
    const int32_t idx_hd   = static_cast<int32_t>(cfg_.indexer_head_dim);
    const int32_t idx_nh   = static_cast<int32_t>(cfg_.indexer_n_head);
    const int32_t k_top    = static_cast<int32_t>(cfg_.indexer_top_k / cfg_.indexer_kpool);
    const CUdeviceptr_t d_res_target = lw.is_mtp ? d_mtp_res_hc_ : d_res_hc_;

    const double ti0 = now_ms();
    const int32_t n_complete_blocks = static_cast<int32_t>((pos + 1u) >> 2);
    const int32_t n_tail            = static_cast<int32_t>((pos + 1u) & 3u);
    const bool    sparse_select     = (n_complete_blocks > k_top);
    const uint32_t cur_blk_id       = pos >> 2;
    GatheredTopBlocks gathered{};

    // Wave 6 (#150 Cut 2): T1-Resident Zero-Sync GPU-Direct Path (0 D2H, 0 H2D, 0 cuda_.sync() across all 10 QSA + blk.40!)
    bool used_gpu_direct = false;
    int32_t direct_t1_slot = -1;
    CUdeviceptr_t d_direct_map = 0ULL;
    const CUdeviceptr_t d_k_pool_dir    = tiered_kv_.indexer_keys_device_ptr(0, il);
    const CUdeviceptr_t d_tail_raw_dir  = tiered_kv_.indexer_tail_raw_device_ptr(0, il);
    const CUdeviceptr_t d_recent_dir    = tiered_kv_.indexer_recent_raw_device_ptr(0, il);
    const bool gpu_direct_eligible =
        tiered_kv_.is_layer_all_t1_resident(0, il) && (cur_blk_id < qsa_t1_map_cap_) &&
        (d_k_pool_dir != 0) && (d_tail_raw_dir != 0) && lw.idx_k_norm.on_gpu &&
        (cuda_.get_kernel("q4_indexer_append_k_f16") != nullptr);
    if (gpu_direct_eligible) {
        bool all_t1_res = false;
        if (!tiered_kv_.prepare_gpu_direct_kv_step(0, il, pos, direct_t1_slot, all_t1_res, err)) {
            return false;
        }
        if (direct_t1_slot >= 0 && all_t1_res &&
            sync_qsa_direct_t1_map(0, il, cur_blk_id, direct_t1_slot, cur_blk_id, -1,
                                   /*catchup_pin_bank=*/false, d_direct_map, err)) {
            if (!run_qsa_pre_proj_graph(il, 1, sparse_select, d_res_target, err)) return false;
            const bool ok_dir =
                cuda_.launch_indexer_append_k_f16(d_qsa_idx_k_, lw.idx_k_norm.d_ptr,
                                                  d_tail_raw_dir, d_recent_dir, d_k_pool_dir,
                                                  static_cast<int32_t>(pos), 1,
                                                  static_cast<int32_t>(cfg_.rope_n_rot),
                                                  cfg_.rope_freq_base, cfg_.rms_norm_eps) &&
                (!sparse_select ||
                 (cuda_.launch_imrope_rmsnorm_heads(d_qsa_idx_q_, lw.idx_q_norm.d_ptr, idx_nh, idx_hd,
                                                    static_cast<int32_t>(pos), static_cast<int32_t>(cfg_.rope_n_rot),
                                                    cfg_.rope_freq_base, cfg_.rms_norm_eps, 1) &&
                  cuda_.launch_qsa_indexer_score_f16(d_qsa_idx_q_, d_k_pool_dir, d_qsa_scores_,
                                                     static_cast<int32_t>(pos), n_complete_blocks, 1))) &&
                cuda_.launch_qsa_indexer_topk_fused(d_qsa_scores_, static_cast<int32_t>(pos),
                                                    n_complete_blocks, k_top, 1,
                                                    d_qsa_sel_blks_, d_qsa_n_sel_) &&
                cuda_.launch_imrope_qknorm_fused(d_qsa_q_full_, d_qsa_k_, d_qsa_v_,
                                                 lw.attn_q_norm.d_ptr, lw.attn_k_norm.d_ptr,
                                                 d_qsa_q_cur_, d_qsa_q_gate_, d_qsa_k_cur_,
                                                 tiered_kv_.t1_vram_pool_base(), d_direct_map, /*kv_layout_mode=*/0,
                                                 n_head, n_kv, hd, static_cast<int32_t>(pos),
                                                 static_cast<int32_t>(cfg_.rope_n_rot), cfg_.rope_freq_base,
                                                 cfg_.rms_norm_eps, 1);
            if (!ok_dir) {
                err = "Wave 6 QSA zero-sync GPU-direct step failed at blk." + std::to_string(il);
                return false;
            }
            if (!tiered_kv_.commit_gpu_direct_kv_step(0, il, pos, err)) return false;
            st.t_qsa_indexer_ms += (now_ms() - ti0);
            used_gpu_direct = true;
        }
    }

    if (!used_gpu_direct) {
    if (!run_hc_mix_fused_gpu(lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                              d_res_target, d_mixed_, d_hc_inj_attn_, 1, err)) {
        return false;
    }

    if (!sparse_select) {
        // Short-context single-sync fast path (<= 2051 tokens): all complete blocks 0..n_complete-1 are selected,
        // so launch idx_k + attn_q/k/v + IMRoPE/QKNorm + trivial topk ALL in ONE batch with 1 single sync!
        const bool ok_proj =
            (lw.idx_k_proj.is_soa
                 ? cuda_.launch_soa_gemm(lw.idx_k_proj.desc.type, lw.idx_k_proj.d_ptr, d_mixed_, d_qsa_idx_k_, n_embd, idx_hd, 1)
                 : cuda_.launch_matmul(lw.idx_k_proj.desc.type,   lw.idx_k_proj.d_ptr, d_mixed_, d_qsa_idx_k_, n_embd, idx_hd, 1)) &&
            (lw.attn_q.is_soa
                 ? cuda_.launch_soa_gemm(lw.attn_q.desc.type, lw.attn_q.d_ptr, d_mixed_, d_qsa_q_full_, n_embd, 8192, 1)
                 : cuda_.launch_matmul(lw.attn_q.desc.type,   lw.attn_q.d_ptr, d_mixed_, d_qsa_q_full_, n_embd, 8192, 1)) &&
            (lw.attn_k.is_soa
                 ? cuda_.launch_soa_gemm(lw.attn_k.desc.type, lw.attn_k.d_ptr, d_mixed_, d_qsa_k_, n_embd, 512, 1)
                 : cuda_.launch_matmul(lw.attn_k.desc.type,   lw.attn_k.d_ptr, d_mixed_, d_qsa_k_, n_embd, 512, 1)) &&
            (lw.attn_v.is_soa
                 ? cuda_.launch_soa_gemm(lw.attn_v.desc.type, lw.attn_v.d_ptr, d_mixed_, d_qsa_v_, n_embd, 512, 1)
                 : cuda_.launch_matmul(lw.attn_v.desc.type,   lw.attn_v.d_ptr, d_mixed_, d_qsa_v_, n_embd, 512, 1)) &&
            cuda_.launch_imrope_qknorm_fused(d_qsa_q_full_, d_qsa_k_, d_qsa_v_,
                                             lw.attn_q_norm.d_ptr, lw.attn_k_norm.d_ptr,
                                             d_qsa_q_cur_, d_qsa_q_gate_, d_qsa_k_cur_,
                                             /*kv_pool_t1=*/0, /*blk_to_t1=*/0, /*kv_layout_mode=*/0,
                                             n_head, n_kv, hd, static_cast<int32_t>(pos),
                                             static_cast<int32_t>(cfg_.rope_n_rot), cfg_.rope_freq_base,
                                             cfg_.rms_norm_eps, 1) &&
            cuda_.launch_qsa_indexer_topk_fused(d_qsa_scores_, static_cast<int32_t>(pos),
                                                n_complete_blocks, k_top, 1,
                                                d_qsa_sel_blks_, d_qsa_n_sel_) &&
            cuda_.d2h_async(h_pin_idx_k_, d_qsa_idx_k_, static_cast<size_t>(idx_hd) * sizeof(float)) &&
            cuda_.d2h_async(h_pin_k_cur_, d_qsa_k_cur_, 512 * sizeof(float)) &&
            cuda_.d2h_async(h_pin_v_cur_, d_qsa_v_,     512 * sizeof(float)) &&
            cuda_.sync();
        if (!ok_proj) {
            err = "Wave1 QSA short-ctx batched projection failed at blk." + std::to_string(il);
            return false;
        }
        // Safe to release previous QSA layer's fetch pins now that compute_stream has drained!
        if (active_qsa_fetch_layer_ >= 0) {
            tiered_kv_.release_fetch_pins(0, static_cast<uint32_t>(active_qsa_fetch_layer_));
            active_qsa_fetch_layer_ = -1;
        }

        if (!tiered_kv_.append_indexer_k(0, il, pos, h_pin_idx_k_, lw.idx_k_norm.host_f32(), err) ||
            !tiered_kv_.write_kv(0, il, pos, h_pin_k_cur_, h_pin_v_cur_, err)) {
            return false;
        }
        st.t_qsa_indexer_ms += (now_ms() - ti0);

        if (n_complete_blocks > 0) {
            uint32_t seq_blks[512];
            for (int32_t b = 0; b < n_complete_blocks; ++b) seq_blks[b] = static_cast<uint32_t>(b);
            if (!tiered_kv_.begin_fetch_top512_async(0, il, seq_blks, static_cast<size_t>(n_complete_blocks), err) ||
                !tiered_kv_.wait_and_gather_top512(0, il, gathered, err)) {
                return false;
            }
            active_qsa_fetch_layer_ = static_cast<int32_t>(il);
        }
    } else {
        // Long-context Indexer-First Async Overlap path (> 2051 tokens, up to 1M!):
        // Phase 1: idx_k + idx_q -> append_indexer_k -> GPU Indexer Score + Radix Top-512 -> begin_fetch_top512_async!
        const bool ok_idx =
            (lw.idx_k_proj.is_soa
                 ? cuda_.launch_soa_gemm(lw.idx_k_proj.desc.type, lw.idx_k_proj.d_ptr, d_mixed_, d_qsa_idx_k_, n_embd, idx_hd, 1)
                 : cuda_.launch_matmul(lw.idx_k_proj.desc.type,   lw.idx_k_proj.d_ptr, d_mixed_, d_qsa_idx_k_, n_embd, idx_hd, 1)) &&
            (lw.idx_q_proj.is_soa
                 ? cuda_.launch_soa_gemm(lw.idx_q_proj.desc.type, lw.idx_q_proj.d_ptr, d_mixed_, d_qsa_idx_q_, n_embd, idx_nh * idx_hd, 1)
                 : cuda_.launch_matmul(lw.idx_q_proj.desc.type,   lw.idx_q_proj.d_ptr, d_mixed_, d_qsa_idx_q_, n_embd, idx_nh * idx_hd, 1)) &&
            cuda_.launch_imrope_rmsnorm_heads(d_qsa_idx_q_, lw.idx_q_norm.d_ptr, idx_nh, idx_hd,
                                              static_cast<int32_t>(pos), static_cast<int32_t>(cfg_.rope_n_rot),
                                              cfg_.rope_freq_base, cfg_.rms_norm_eps, 1) &&
            cuda_.d2h_async(h_pin_idx_k_, d_qsa_idx_k_, static_cast<size_t>(idx_hd) * sizeof(float)) &&
            cuda_.sync();
        if (!ok_idx) {
            err = "Wave1 QSA indexer projection failed at blk." + std::to_string(il);
            return false;
        }
        if (active_qsa_fetch_layer_ >= 0) {
            tiered_kv_.release_fetch_pins(0, static_cast<uint32_t>(active_qsa_fetch_layer_));
            active_qsa_fetch_layer_ = -1;
        }
        if (!tiered_kv_.append_indexer_k(0, il, pos, h_pin_idx_k_, lw.idx_k_norm.host_f32(), err)) {
            return false;
        }

        const CUdeviceptr_t d_k_pool = tiered_kv_.indexer_keys_device_ptr(0, il);
        if (!d_k_pool ||
            !cuda_.launch_qsa_indexer_score_f16(d_qsa_idx_q_, d_k_pool, d_qsa_scores_,
                                                static_cast<int32_t>(pos), n_complete_blocks, 1) ||
            !cuda_.launch_qsa_indexer_topk_fused(d_qsa_scores_, static_cast<int32_t>(pos), n_complete_blocks,
                                                 k_top, 1, d_qsa_sel_blks_, d_qsa_n_sel_) ||
            !cuda_.d2h_async(h_pin_sel_blks_, d_qsa_sel_blks_, static_cast<size_t>(k_top) * sizeof(uint32_t)) ||
            !cuda_.d2h_async(h_pin_n_sel_,    d_qsa_n_sel_,    sizeof(int32_t)) ||
            !cuda_.sync()) {
            err = "Wave1 QSA GPU indexer score/topk failed at blk." + std::to_string(il);
            return false;
        }
        const size_t n_sel = static_cast<size_t>(std::max<int32_t>(0, *h_pin_n_sel_));
        if (!tiered_kv_.begin_fetch_top512_async(0, il, h_pin_sel_blks_, n_sel, err)) {
            return false;
        }
        active_qsa_fetch_layer_ = static_cast<int32_t>(il);
        st.t_qsa_indexer_ms += (now_ms() - ti0);

        // Phase 2: Overlap attn_q/k/v + IMRoPE/QKNorm on GPU WHILE Tier-3 NVMe IOCP & Tier-2 H2D fetch Top-512!
        const bool ok_qkv =
            (lw.attn_q.is_soa
                 ? cuda_.launch_soa_gemm(lw.attn_q.desc.type, lw.attn_q.d_ptr, d_mixed_, d_qsa_q_full_, n_embd, 8192, 1)
                 : cuda_.launch_matmul(lw.attn_q.desc.type,   lw.attn_q.d_ptr, d_mixed_, d_qsa_q_full_, n_embd, 8192, 1)) &&
            (lw.attn_k.is_soa
                 ? cuda_.launch_soa_gemm(lw.attn_k.desc.type, lw.attn_k.d_ptr, d_mixed_, d_qsa_k_, n_embd, 512, 1)
                 : cuda_.launch_matmul(lw.attn_k.desc.type,   lw.attn_k.d_ptr, d_mixed_, d_qsa_k_, n_embd, 512, 1)) &&
            (lw.attn_v.is_soa
                 ? cuda_.launch_soa_gemm(lw.attn_v.desc.type, lw.attn_v.d_ptr, d_mixed_, d_qsa_v_, n_embd, 512, 1)
                 : cuda_.launch_matmul(lw.attn_v.desc.type,   lw.attn_v.d_ptr, d_mixed_, d_qsa_v_, n_embd, 512, 1)) &&
            cuda_.launch_imrope_qknorm_fused(d_qsa_q_full_, d_qsa_k_, d_qsa_v_,
                                             lw.attn_q_norm.d_ptr, lw.attn_k_norm.d_ptr,
                                             d_qsa_q_cur_, d_qsa_q_gate_, d_qsa_k_cur_,
                                             /*kv_pool_t1=*/0, /*blk_to_t1=*/0, /*kv_layout_mode=*/0,
                                             n_head, n_kv, hd, static_cast<int32_t>(pos),
                                             static_cast<int32_t>(cfg_.rope_n_rot), cfg_.rope_freq_base,
                                             cfg_.rms_norm_eps, 1) &&
            cuda_.d2h_async(h_pin_k_cur_, d_qsa_k_cur_, 512 * sizeof(float)) &&
            cuda_.d2h_async(h_pin_v_cur_, d_qsa_v_,     512 * sizeof(float)) &&
            cuda_.sync();
        if (!ok_qkv) {
            err = "Wave1 QSA Q/K/V projection failed at blk." + std::to_string(il);
            return false;
        }
        if (!tiered_kv_.write_kv(0, il, pos, h_pin_k_cur_, h_pin_v_cur_, err) ||
            !tiered_kv_.wait_and_gather_top512(0, il, gathered, err)) {
            return false;
        }
    }
    } // end if (!used_gpu_direct)

    // Phase 3: GPU Sparse Flash-GQA + Split-KV Merge + attn_output + Fused Post-Add/FFN-RMSNorm + MoE!
    const double ta0 = now_ms();
    int32_t tail_blk_id  = -1;
    int32_t tail_t1_slot = -1;
    if (n_tail > 0) {
        tail_blk_id  = n_complete_blocks;
        tail_t1_slot = used_gpu_direct ? direct_t1_slot
                                       : tiered_kv_.block_meta(0, il, static_cast<uint32_t>(tail_blk_id)).t1_slot;
        if (tail_t1_slot < 0) {
            err = "Wave1 QSA active tail block missing from Tier-1 VRAM at blk." + std::to_string(il) +
                  " pos=" + std::to_string(pos);
            return false;
        }
    }

    const int32_t n_splits = (n_complete_blocks > 64) ? 8 : 1;
    bool ok_attn = cuda_.launch_qsa_sparse_gqa_f16(
        d_qsa_q_cur_, d_qsa_q_gate_, tiered_kv_.t1_vram_pool_base(),
        d_qsa_sel_blks_, used_gpu_direct ? 0ULL : gathered.d_t1_slot_table, d_qsa_n_sel_,
        used_gpu_direct ? d_direct_map : 0ULL, tail_blk_id, tail_t1_slot, /*tail_t1_slot_next=*/-1,
        static_cast<int32_t>(pos), k_top, n_splits, /*kv_layout_mode=*/0,
        d_qsa_attn_out_, d_qsa_split_scratch_, 1);
    if (ok_attn && n_splits > 1) {
        ok_attn = cuda_.launch_qsa_split_kv_merge(d_qsa_split_scratch_, d_qsa_q_gate_, d_qsa_attn_out_, n_splits, 1);
    }
    if (!ok_attn) {
        err = "Wave1 QSA GPU sparse GQA failed at blk." + std::to_string(il);
        return false;
    }
    // Wave 6 (#150 Cut 2): Graph-capture static QSA post-attention + HC FFN + MoE tail (13 kernels -> 1 Graph launch!)
    auto record_qsa_post = [&]() -> bool {
        const bool ok_out =
            (lw.attn_output.is_soa && cuda_.supports_soa_splitk(lw.attn_output.desc.type) && d_splitk_buf0_ != 0
                 ? (cuda_.launch_soa_gemm_splitk(lw.attn_output.desc.type, lw.attn_output.d_ptr, d_qsa_attn_out_, d_splitk_buf0_, 4096, n_embd, 1, /*split_k=*/4, /*warps=*/2u) &&
                    cuda_.launch_splitk_reduce(d_splitk_buf0_, d_block_out_, n_embd, /*split_k=*/4, 1))
                 : (lw.attn_output.is_soa
                        ? cuda_.launch_soa_gemm(lw.attn_output.desc.type, lw.attn_output.d_ptr, d_qsa_attn_out_, d_block_out_, 4096, n_embd, 1)
                        : cuda_.launch_matmul(lw.attn_output.desc.type,   lw.attn_output.d_ptr, d_qsa_attn_out_, d_block_out_, 4096, n_embd, 1))) &&
            cuda_.launch_hc_post_add_rmsnorm(d_res_target, d_block_out_, d_hc_inj_attn_,
                                             lw.hc_ffn_norm.d_ptr, d_hc_xn_, n_embd, hc, 1, cfg_.rms_norm_eps);
        if (!ok_out) {
            err = "Wave1 QSA GPU attn_output/hc_post failed at blk." + std::to_string(il);
            return false;
        }
        if (!run_hc_from_xn_fused_gpu(lw.hc_ffn_down_inject, lw.hc_ffn_up, d_hc_xn_, d_mixed_, d_hc_inj_ffn_, 1, err)) {
            return false;
        }
        return record_moe_tail_wave1(il, /*use_doorbell=*/true, /*fuse_next_rmsnorm=*/false, 0, err);
    };
    const bool has_dumps = dump_all_layers_ || !dump_layers_.empty();
    bool ok_post = false;
    if (graph_bank_.is_enabled() && !has_dumps) {
        const GraphSegmentKey gkey{GraphSegmentKind::ATTN_QSA_POST, static_cast<int32_t>(il), 1, 0u};
        ok_post = graph_bank_.run_or_capture(gkey, "qsa_post_m1_L" + std::to_string(il), record_qsa_post, nullptr, err);
    } else {
        ok_post = record_qsa_post();
    }
    st.t_qsa_attn_ms += (now_ms() - ta0);
    return ok_post;
}

bool Qwen4Engine::run_output_head_wave1(const WeightTensor& w_norm,
                                        const WeightTensor& w_down,
                                        const WeightTensor& w_up,
                                        CUdeviceptr_t d_res_hc,
                                        int32_t* greedy_tok_out,
                                        std::vector<float>& logits_out,
                                        std::string& err) {
    const int32_t n_embd  = static_cast<int32_t>(cfg_.n_embd);
    const int32_t n_vocab = static_cast<int32_t>(cfg_.n_vocab);
    const bool    is_trunk_head = (&w_norm == &output_hc_norm_);

    const int32_t total_strips = (n_vocab + 31) / 32; // 7760 strips for 248320
    const int32_t s0_strips    = total_strips / 2;    // 3880 strips (< 1.1 ms WDDM slice!)
    const int32_t s1_strips    = total_strips - s0_strips;
    const int32_t gx0_expected = (s0_strips + 3) / 4; // 970 CTAs
    const int32_t gx1_expected = (s1_strips + 3) / 4; // 970 CTAs
    const int32_t total_blks   = gx0_expected + gx1_expected;

    const bool has_dumps = dump_all_layers_ || !dump_layers_.empty();
    const CUdeviceptr_t expected_res_hc = is_trunk_head ? d_res_hc_ : d_mtp_res_hc_;

    if (greedy_tok_out != nullptr && output_weight_.is_soa) {
        // Wave 6: Capture HC Head Mix + 2-Slice Q6_K + Argmax Finalize into 1 static CUDA Graph launch!
        auto record_head = [&]() -> bool {
            if (!run_hc_mix_fused_gpu(w_norm, w_down, w_up, d_res_hc, d_mixed_, 0, 1, err)) return false;
            uint32_t gx0 = 0, gx1 = 0;
            if (!cuda_.launch_output_sliced_q6k(output_weight_.d_ptr, d_mixed_, 0, n_embd, n_vocab,
                                                0, s0_strips, 0, d_out_blk_val_, d_out_blk_id_,
                                                total_blks, 0, 1, &gx0) ||
                !cuda_.launch_output_sliced_q6k(output_weight_.d_ptr, d_mixed_, 0, n_embd, n_vocab,
                                                s0_strips, s1_strips, 0, d_out_blk_val_, d_out_blk_id_,
                                                total_blks, static_cast<int32_t>(gx0), 1, &gx1) ||
                !cuda_.launch_output_argmax_finalize(d_out_blk_val_, d_out_blk_id_,
                                                     static_cast<int32_t>(gx0 + gx1), 1,
                                                     d_out_argmax_tok_, d_y_buf_)) {
                err = "Wave1 sliced Q6_K greedy argmax execution failed";
                return false;
            }
            return true;
        };
        const bool ok_head = (graph_bank_.is_enabled() && !has_dumps && d_res_hc == expected_res_hc)
                                 ? graph_bank_.run_or_capture(
                                       GraphSegmentKey{GraphSegmentKind::HEAD_SLICE, is_trunk_head ? 0 : 1, 1, 0u},
                                       is_trunk_head ? "head_trunk_m1" : "head_mtp_m1",
                                       record_head, nullptr, err)
                                 : record_head();
        if (!ok_head ||
            !cuda_.d2h_async(&h_pin_argmax_tok_[0], d_out_argmax_tok_, sizeof(int32_t)) ||
            !cuda_.d2h_async(&h_pin_argmax_tok_[1], d_timeout_flag_,   sizeof(uint32_t)) ||
            !cuda_.d2h_async(&h_pin_argmax_tok_[2], d_y_buf_,          sizeof(float)) ||
            (is_trunk_head && opts_.dynamic_promote && d_session_top_ids_ && h_pin_session_top_ids_ &&
             !cuda_.d2h_async(h_pin_session_top_ids_, d_session_top_ids_,
                              static_cast<size_t>(cfg_.n_layer()) * MAX_DECODE_M * 8u * sizeof(int32_t))) ||
            !cuda_.sync()) {
            if (err.empty()) err = "Wave1 sliced Q6_K greedy argmax execution failed";
            return false;
        }
        if (active_qsa_fetch_layer_ >= 0) {
            tiered_kv_.release_fetch_pins(0, static_cast<uint32_t>(active_qsa_fetch_layer_));
            active_qsa_fetch_layer_ = -1;
        }
        if (h_pin_argmax_tok_[1] != 0) {
            cuda_.memset_zero(d_timeout_flag_, sizeof(uint32_t));
            err = "DOORBELL_TIMEOUT: GPU doorbell wait exceeded timeout_cycles while waiting for CPU cold experts";
            return false;
        }
        float best_val = 0.0f;
        std::memcpy(&best_val, &h_pin_argmax_tok_[2], sizeof(float));
        const int32_t best_id = h_pin_argmax_tok_[0];
        if (!std::isfinite(best_val) || best_id < 0 || best_id >= n_vocab) {
            err = "GATE_VETO_NONFINITE: non-finite or out-of-range GPU greedy argmax logit";
            return false;
        }
        *greedy_tok_out = best_id;
        return true;
    }

    // Full 248,320 logits path (for --dump-logits, --logprobs, temp > 0, or cache_prompt final prefill token)
    if (!run_hc_mix_fused_gpu(w_norm, w_down, w_up, d_res_hc, d_mixed_, 0, 1, err)) {
        return false;
    }
    if (is_trunk_head && needs_layer_dump("result_norm")) {
        float final_2048[2048];
        if (!cuda_.d2h(final_2048, d_mixed_, static_cast<size_t>(n_embd) * sizeof(float))) {
            err = "CUDA D2H failed for result_norm dump";
            return false;
        }
        maybe_dump_layer("result_norm", final_2048, static_cast<size_t>(n_embd));
    }
    logits_out.resize(cfg_.n_vocab);
    if (output_weight_.is_soa) {
        if (!cuda_.launch_output_sliced_q6k(output_weight_.d_ptr, d_mixed_, d_y_buf_, n_embd, n_vocab,
                                            0, s0_strips, 0, 0, 0, 0, 0, 1) ||
            !cuda_.launch_output_sliced_q6k(output_weight_.d_ptr, d_mixed_, d_y_buf_, n_embd, n_vocab,
                                            s0_strips, s1_strips, 0, 0, 0, 0, 0, 1)) {
            err = "Wave1 sliced Q6_K full-logits execution failed";
            return false;
        }
    } else {
        if (!cuda_.launch_matmul(output_weight_.desc.type, output_weight_.d_ptr, d_mixed_, d_y_buf_, n_embd, n_vocab, 1)) {
            err = "CUDA LM head execution failed";
            return false;
        }
    }
    if (!cuda_.d2h_async(logits_out.data(), d_y_buf_, static_cast<size_t>(cfg_.n_vocab) * sizeof(float)) ||
        !cuda_.d2h_async(&h_pin_argmax_tok_[1], d_timeout_flag_, sizeof(uint32_t)) ||
        !cuda_.sync()) {
        err = "CUDA LM head D2H failed";
        return false;
    }
    if (active_qsa_fetch_layer_ >= 0) {
        const uint32_t n_rel = std::max<uint32_t>(1u, tiered_kv_.max_slots());
        for (uint32_t rs = 0; rs < n_rel; ++rs) {
            tiered_kv_.release_fetch_pins(rs, static_cast<uint32_t>(active_qsa_fetch_layer_));
        }
        active_qsa_fetch_layer_ = -1;
    }
    if (h_pin_argmax_tok_[1] != 0) {
        cuda_.memset_zero(d_timeout_flag_, sizeof(uint32_t));
        err = "DOORBELL_TIMEOUT: GPU doorbell wait exceeded timeout_cycles while waiting for CPU cold experts";
        return false;
    }
    if (is_trunk_head) {
        maybe_dump_layer("result_output", logits_out.data(), cfg_.n_vocab);
    }
    if (!all_finite(logits_out.data(), logits_out.size())) {
        err = "GATE_VETO_NONFINITE: NaN/Inf detected in output logits";
        return false;
    }
    return true;
}

bool Qwen4Engine::forward_trunk_token_wave1(int32_t token_id, uint32_t pos, bool compute_logits,
                                            int32_t* greedy_tok_out,
                                            std::vector<float>& logits_out,
                                            std::vector<float>* h_nextn_out,
                                            StageTimings& st, std::string& err) {
    err.clear();
    if (!loaded_) { err = "Engine is not loaded"; return false; }
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= cfg_.n_vocab) {
        err = "Token ID out of range: " + std::to_string(token_id);
        return false;
    }

    const uint32_t n_embd  = cfg_.n_embd;   // 2048
    const uint32_t hc      = cfg_.hc_count; // 4
    const uint32_t hc_dim  = cfg_.hc_dim(); // 8192
    const uint32_t n_trunk = cfg_.n_layer();
    const bool has_dumps   = dump_all_layers_ || !dump_layers_.empty();
    static const bool env_prof = (std::getenv("QWEN4_PROFILE") != nullptr);
    const bool prof_this   = env_prof && (pos == 25);
    const bool use_graphs  = graph_bank_.is_enabled() && !has_dumps && !prof_this;

    // Microsecond breakdown accumulator when QWEN4_PROFILE=1 on pos==25
    double p_gdn_dense = 0, p_qsa_total = 0, p_ple = 0, p_lm = 0;
    double p_moe_router = 0, p_moe_shared = 0, p_moe_hot = 0, p_moe_db_wait = 0, p_moe_accum = 0;
    double p_cpu_reported = 0;
    int p_hot_layers = 0, p_cold_layers = 0;
    auto prof_layer_moe = [&](uint32_t il_p) -> bool {
        const LayerWeights& lw = layers_[il_p];
        const int32_t n_ff = static_cast<int32_t>(cfg_.n_ff_exp);
        const int32_t n_exp = static_cast<int32_t>(cfg_.n_expert);
        const int32_t k_used = static_cast<int32_t>(cfg_.n_expert_used);
        const CUdeviceptr_t db_ptr = doorbell_chan_.slot_device(0);
        auto* db_h = doorbell_chan_.slot_host(0);
        const uint64_t prev_cpu_ns = het_engine_.stats().total_cpu_ns;
        const uint64_t prev_reqs   = het_engine_.stats().requests_served;
        cuda_.sync();
        double t0 = now_ms();
        if (lw.ffn_gate_inp.desc.type == GGMLType::F32 && d_router_arrive_ != 0 &&
            cuda_.get_kernel("q4_moe_router_gemv_topk8_f32") != nullptr) {
            cuda_.launch_moe_router_gemv_topk8_f32(
                lw.ffn_gate_inp.d_ptr, d_router_logits_, d_router_arrive_,
                n_embd, n_exp, k_used, 1,
                d_top_ids_, d_top_w_,
                d_mixed_, lw.ffn_gate_inp_shexp.d_ptr, d_shared_gate_,
                lw.d_hot_gate_ptrs, lw.d_hot_up_ptrs, lw.d_hot_down_ptrs,
                d_hot_gate_list_, d_hot_up_list_, d_hot_down_list_,
                d_hot_tok_list_, d_hot_slot_list_, d_hot_out_rank_,
                d_n_hot_, d_slot_cold_job_,
                db_ptr, d_seq_counter_, d_expected_done_,
                il_p, lw.routed_is_soa ? 1u : 0u,
                opts_.cpu_i16_madd ? 2u : (opts_.cpu_vnni ? 1u : 0u));
        } else {
            cuda_.launch_matmul(lw.ffn_gate_inp.desc.type, lw.ffn_gate_inp.d_ptr, d_mixed_, d_router_logits_, n_embd, n_exp, 1);
            cuda_.launch_moe_router_topk8(d_router_logits_, n_exp, k_used, 1,
                                          d_top_ids_, d_top_w_,
                                          d_mixed_, lw.ffn_gate_inp_shexp.d_ptr, d_shared_gate_,
                                          lw.d_hot_gate_ptrs, lw.d_hot_up_ptrs, lw.d_hot_down_ptrs,
                                          d_hot_gate_list_, d_hot_up_list_, d_hot_down_list_,
                                          d_hot_tok_list_, d_hot_slot_list_, d_hot_out_rank_,
                                          d_n_hot_, d_slot_cold_job_,
                                          db_ptr, d_seq_counter_, d_expected_done_,
                                          il_p, lw.routed_is_soa ? 1u : 0u,
                                          opts_.cpu_i16_madd ? 2u : (opts_.cpu_vnni ? 1u : 0u));
        }
        cuda_.sync(); double t1 = now_ms(); p_moe_router += (t1 - t0);
        if (lw.ffn_gate_shexp.is_soa && lw.ffn_up_shexp.is_soa &&
            lw.ffn_gate_shexp.desc.type == lw.ffn_up_shexp.desc.type &&
            (lw.ffn_gate_shexp.desc.type == GGMLType::Q8_0 || lw.ffn_gate_shexp.desc.type == GGMLType::Q4_K)) {
            cuda_.launch_soa_fused_gate_up_splitk(lw.ffn_gate_shexp.desc.type, lw.ffn_gate_shexp.d_ptr, lw.ffn_up_shexp.d_ptr,
                                                  d_mixed_, d_splitk_buf0_, d_splitk_buf1_, n_embd, n_ff, 1, 8, 1u);
            cuda_.launch_splitk_swiglu_reduce(d_splitk_buf0_, d_splitk_buf1_, d_exp_gate_, n_ff, 8, 1);
        } else {
            cuda_.launch_soa_gemm(lw.ffn_gate_shexp.desc.type, lw.ffn_gate_shexp.d_ptr, d_mixed_, d_exp_gate_, n_embd, n_ff, 1);
            cuda_.launch_soa_gemm(lw.ffn_up_shexp.desc.type,   lw.ffn_up_shexp.d_ptr,   d_mixed_, d_exp_up_,   n_embd, n_ff, 1);
            cuda_.launch_silu_mul(d_exp_gate_, d_exp_up_, d_exp_gate_, n_ff);
        }
        cuda_.launch_soa_gemm(lw.ffn_down_shexp.desc.type, lw.ffn_down_shexp.d_ptr, d_exp_gate_, d_shared_out_, n_ff, n_embd, 1);
        cuda_.sync(); double t2 = now_ms(); p_moe_shared += (t2 - t1);
        if (lw.ffn_gate_exps.desc.type == lw.ffn_up_exps.desc.type) {
            cuda_.launch_soa_moe_hot_gate_up_swiglu(lw.ffn_gate_exps.desc.type, d_hot_gate_list_, d_hot_up_list_, d_hot_tok_list_, d_hot_slot_list_, d_n_hot_, d_mixed_, d_hot_exp_gate_, n_embd, n_ff, k_used);
        } else {
            cuda_.launch_soa_moe_hot(lw.ffn_gate_exps.desc.type, d_hot_gate_list_, d_hot_tok_list_, d_hot_slot_list_, d_n_hot_, d_mixed_, d_hot_exp_gate_, n_embd, n_ff, k_used);
            cuda_.launch_soa_moe_hot(lw.ffn_up_exps.desc.type,   d_hot_up_list_,   d_hot_tok_list_, d_hot_slot_list_, d_n_hot_, d_mixed_, d_hot_exp_up_,   n_embd, n_ff, k_used);
            cuda_.launch_swiglu_indirect(d_hot_exp_gate_, d_hot_exp_up_, d_hot_exp_gate_, d_n_hot_, n_ff, k_used);
        }
        cuda_.launch_soa_moe_hot(lw.ffn_down_exps.desc.type, d_hot_down_list_, d_hot_slot_list_, d_hot_out_rank_, d_n_hot_, d_hot_exp_gate_, d_gpu_exp_outs_, n_ff, n_embd, k_used);
        cuda_.sync(); double t3 = now_ms(); p_moe_hot += (t3 - t2);
        cuda_.launch_doorbell_wait(db_ptr, d_expected_done_, 625000000ULL, d_timeout_flag_);
        cuda_.sync(); double t4 = now_ms(); p_moe_db_wait += (t4 - t3);
        cuda_.launch_moe_accum_fixed_order(d_shared_out_, d_shared_gate_, d_gpu_exp_outs_, db_ptr, d_slot_cold_job_, d_top_w_, d_block_out_, n_embd, k_used, 1);
        cuda_.launch_hc_post_combine(d_res_hc_, d_block_out_, d_hc_inj_ffn_, n_embd, hc, 1);
        cuda_.sync(); double t5 = now_ms(); p_moe_accum += (t5 - t4);
        const uint64_t new_reqs = het_engine_.stats().requests_served;
        const double dcpu = static_cast<double>(het_engine_.stats().total_cpu_ns - prev_cpu_ns) * 1e-6;
        p_cpu_reported += dcpu;
        if (new_reqs > prev_reqs) ++p_cold_layers; else ++p_hot_layers;
        if (il_p == 0 || il_p == 1 || il_p == 3 || il_p == 7 || il_p == 15) {
            std::fprintf(stderr, "  [PROF L%02u] router=%.3fms shared=%.3fms hot=%.3fms db_wait=%.3fms accum=%.3fms | cpu_rep=%.3fms (cold=%u)\n",
                         il_p, t1-t0, t2-t1, t3-t2, t4-t3, t5-t4, dcpu, (new_reqs > prev_reqs && db_h) ? db_h->n_cold_jobs : 0u);
        }
        return true;
    };

    // 1. Predecessor lookup from TieredKvCache slot 0 BEFORE pushing current token!
    const int32_t prev1 = tiered_kv_.prev_token(0, 1);
    const int32_t prev2 = tiered_kv_.prev_token(0, 2);

    // 2. Fire async IOCP Direct-IO PLE N-gram prefetch BEFORE Layer 0 starts (hides NVMe latency!)
    int32_t ple_rows[Qwen4Config::MAX_PLE_HEADS] = {};
    const bool use_ple = cfg_.has_ple && ple_.is_open();
    const PleStats ple_before = use_ple ? ple_.stats() : PleStats{};
    if (use_ple) {
        compute_ple_row_indices(cfg_, token_id, prev1, prev2, ple_rows);
        if (!ple_.prefetch_async(ple_rows, cfg_.ple_n_heads, err)) return false;
    }
    tiered_kv_.push_token_history(0, token_id);

    // 3. Token embedding lookup (4 KiB BF16 -> FP32; RAM or 32 MiB Direct-IO cache) + GPU broadcast to 4 HC streams [8192]
    float emb_2048[2048];
    if (!lookup_tok_embd_f32(&token_id, 1, emb_2048, err)) return false;
    maybe_dump_layer("model.input_embed", emb_2048, n_embd);

    if (!cuda_.h2d_async(d_emb_buf_, emb_2048, static_cast<size_t>(n_embd) * sizeof(float)) ||
        !cuda_.launch_broadcast_hc(d_emb_buf_, d_res_hc_, static_cast<int32_t>(n_embd), static_cast<int32_t>(hc))) {
        err = "Wave1 CUDA H2D/broadcast failed on token embedding";
        return false;
    }

    auto maybe_dump_res_hc = [&](const std::string& tag) -> bool {
        if (!needs_layer_dump(tag)) return true;
        std::vector<float> tmp(hc_dim);
        if (!cuda_.d2h(tmp.data(), d_res_hc_, hc_dim * sizeof(float))) {
            err = "CUDA D2H failed for layer dump " + tag;
            return false;
        }
        maybe_dump_layer(tag, tmp.data(), hc_dim);
        return true;
    };

    // Helper to execute a contiguous GDN super-segment [l_start .. l_end] (1..3 layers) via static CUDA Graph!
    auto run_gdn_segment = [&](int32_t seg_id, uint32_t l_start, uint32_t l_end) -> bool {
        const double tg0 = now_ms();
        if (use_graphs) {
            GraphSegmentKey key{};
            key.kind           = GraphSegmentKind::SUPER_SEGMENT;
            key.layer_or_slice = seg_id;
            key.batch_m        = 1;
            key.variant        = 0;
            const bool ok = graph_bank_.run_or_capture(
                key, "gdn_seg_" + std::to_string(seg_id),
                [&]() -> bool {
                    for (uint32_t il = l_start; il <= l_end; ++il) {
                        const bool skip_norm = (il > l_start);
                        const bool fuse_next = (il < l_end);
                        const CUdeviceptr_t d_nw = fuse_next ? layers_[il + 1].hc_attn_norm.d_ptr : 0ULL;
                        if (!record_gdn_moe_layer_wave1(il, skip_norm, fuse_next, d_nw, err)) return false;
                    }
                    return true;
                },
                nullptr, err);
            st.t_gdn_ms += (now_ms() - tg0);
            return ok;
        }
        for (uint32_t il = l_start; il <= l_end; ++il) {
            if (prof_this) {
                const LayerWeights& lw = layers_[il];
                cuda_.sync();
                const double t0 = now_ms();
                if (il == 0 || il == 1 || il == 15) {
                    double ta = now_ms();
                    cuda_.launch_hc_grouped_rmsnorm(d_res_hc_, lw.hc_attn_norm.d_ptr, d_hc_xn_, n_embd, hc, 1, cfg_.rms_norm_eps);
                    cuda_.sync(); double tb = now_ms();
                    cuda_.launch_soa_gemm_splitk(lw.hc_attn_down_inject.desc.type, lw.hc_attn_down_inject.d_ptr, d_hc_xn_, d_splitk_buf0_, hc_dim, lw.hc_attn_down_inject.desc.ne[1], 1, 16, 1u);
                    cuda_.launch_hc_splitk_scale_silu_split(d_splitk_buf0_, d_hc_lo_, d_hc_inj_attn_, cfg_.hc_low_rank, hc, lw.hc_attn_down_inject.desc.ne[1], 16, 1);
                    cuda_.sync(); double tc = now_ms();
                    cuda_.launch_hc_mix_fused_up(lw.hc_attn_up.desc.type, lw.hc_attn_up.d_ptr, d_hc_lo_, d_hc_xn_, d_mixed_, cfg_.hc_low_rank, n_embd, hc, 1);
                    cuda_.sync(); double td = now_ms();
                    if (lw.attn_qkv_gate.is_soa) cuda_.launch_soa_gemm(lw.attn_qkv_gate.desc.type, lw.attn_qkv_gate.d_ptr, d_mixed_, d_qkvz_, n_embd, 12288, 1);
                    else cuda_.launch_matmul(lw.attn_qkv_gate.desc.type, lw.attn_qkv_gate.d_ptr, d_mixed_, d_qkvz_, n_embd, 12288, 1);
                    cuda_.sync(); double te = now_ms();
                    if (lw.ssm_beta_alpha.is_soa) cuda_.launch_soa_gemm(lw.ssm_beta_alpha.desc.type, lw.ssm_beta_alpha.d_ptr, d_mixed_, d_ba_, n_embd, 64, 1);
                    else cuda_.launch_matmul(lw.ssm_beta_alpha.desc.type, lw.ssm_beta_alpha.d_ptr, d_mixed_, d_ba_, n_embd, 64, 1);
                    cuda_.launch_gdn_step_fused(d_qkvz_, d_ba_, lw.ssm_conv1d.d_ptr, lw.ssm_dt_bias.d_ptr, lw.ssm_a.d_ptr, lw.ssm_norm.d_ptr,
                                                d_gdn_S_[il], d_gdn_conv_[il], d_gdn_out_, 0, 0, 0, 0, 0, 1, 12288, 0, 1, cfg_.rms_norm_eps);
                    cuda_.sync(); double tf = now_ms();
                    if (lw.ssm_out.is_soa && cuda_.supports_soa_splitk(lw.ssm_out.desc.type)) {
                        cuda_.launch_soa_gemm_splitk(lw.ssm_out.desc.type, lw.ssm_out.d_ptr, d_gdn_out_, d_splitk_buf0_, 4096, n_embd, 1, 4, 2u);
                        cuda_.launch_splitk_reduce(d_splitk_buf0_, d_block_out_, n_embd, 4, 1);
                    } else if (lw.ssm_out.is_soa) cuda_.launch_soa_gemm(lw.ssm_out.desc.type, lw.ssm_out.d_ptr, d_gdn_out_, d_block_out_, 4096, n_embd, 1);
                    else cuda_.launch_matmul(lw.ssm_out.desc.type, lw.ssm_out.d_ptr, d_gdn_out_, d_block_out_, 4096, n_embd, 1);
                    cuda_.sync(); double tg = now_ms();
                    cuda_.launch_hc_post_add_rmsnorm(d_res_hc_, d_block_out_, d_hc_inj_attn_, lw.hc_ffn_norm.d_ptr, d_hc_xn_, n_embd, hc, 1, cfg_.rms_norm_eps);
                    if (!run_hc_from_xn_fused_gpu(lw.hc_ffn_down_inject, lw.hc_ffn_up, d_hc_xn_, d_mixed_, d_hc_inj_ffn_, 1, err)) return false;
                    cuda_.sync(); double th = now_ms();
                    p_gdn_dense += (th - t0);
                    std::fprintf(stderr,
                                 "  [OP L%02u] hc_norm=%.3f hc_dn(%s)=%.3f hc_up(%s)=%.3f qkv(%s)=%.3f gdn=%.3f ssm_out(%s)=%.3f hc_ffn=%.3f (exp=%s/%s)\n",
                                 il, tb-ta, ggml_type_traits(lw.hc_attn_down_inject.desc.type).name, tc-tb,
                                 ggml_type_traits(lw.hc_attn_up.desc.type).name, td-tc,
                                 ggml_type_traits(lw.attn_qkv_gate.desc.type).name, te-td,
                                 tf-te, ggml_type_traits(lw.ssm_out.desc.type).name, tg-tf, th-tg,
                                 ggml_type_traits(lw.ffn_gate_exps.desc.type).name, ggml_type_traits(lw.ffn_down_exps.desc.type).name);
                    if (!prof_layer_moe(il)) return false;
                    continue;
                }
                if (!run_hc_mix_fused_gpu(lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up, d_res_hc_, d_mixed_, d_hc_inj_attn_, 1, err)) return false;
                const bool ok_g =
                    (lw.attn_qkv_gate.is_soa ? cuda_.launch_soa_gemm(lw.attn_qkv_gate.desc.type, lw.attn_qkv_gate.d_ptr, d_mixed_, d_qkvz_, n_embd, 12288, 1)
                                             : cuda_.launch_matmul(lw.attn_qkv_gate.desc.type, lw.attn_qkv_gate.d_ptr, d_mixed_, d_qkvz_, n_embd, 12288, 1)) &&
                    (lw.ssm_beta_alpha.is_soa ? cuda_.launch_soa_gemm(lw.ssm_beta_alpha.desc.type, lw.ssm_beta_alpha.d_ptr, d_mixed_, d_ba_, n_embd, 64, 1)
                                              : cuda_.launch_matmul(lw.ssm_beta_alpha.desc.type, lw.ssm_beta_alpha.d_ptr, d_mixed_, d_ba_, n_embd, 64, 1)) &&
                    cuda_.launch_gdn_step_fused(d_qkvz_, d_ba_, lw.ssm_conv1d.d_ptr, lw.ssm_dt_bias.d_ptr, lw.ssm_a.d_ptr, lw.ssm_norm.d_ptr,
                                                d_gdn_S_[il], d_gdn_conv_[il], d_gdn_out_, 0, 0, 0, 0, 0, 1, 12288, 0, 1, cfg_.rms_norm_eps) &&
                    (lw.ssm_out.is_soa && cuda_.supports_soa_splitk(lw.ssm_out.desc.type)
                         ? (cuda_.launch_soa_gemm_splitk(lw.ssm_out.desc.type, lw.ssm_out.d_ptr, d_gdn_out_, d_splitk_buf0_, 4096, n_embd, 1, 4, 2u) &&
                            cuda_.launch_splitk_reduce(d_splitk_buf0_, d_block_out_, n_embd, 4, 1))
                         : (lw.ssm_out.is_soa ? cuda_.launch_soa_gemm(lw.ssm_out.desc.type, lw.ssm_out.d_ptr, d_gdn_out_, d_block_out_, 4096, n_embd, 1)
                                              : cuda_.launch_matmul(lw.ssm_out.desc.type, lw.ssm_out.d_ptr, d_gdn_out_, d_block_out_, 4096, n_embd, 1))) &&
                    cuda_.launch_hc_post_add_rmsnorm(d_res_hc_, d_block_out_, d_hc_inj_attn_, lw.hc_ffn_norm.d_ptr, d_hc_xn_, n_embd, hc, 1, cfg_.rms_norm_eps);
                if (!ok_g || !run_hc_from_xn_fused_gpu(lw.hc_ffn_down_inject, lw.hc_ffn_up, d_hc_xn_, d_mixed_, d_hc_inj_ffn_, 1, err)) return false;
                cuda_.sync();
                p_gdn_dense += (now_ms() - t0);
                if (!prof_layer_moe(il)) return false;
                continue;
            }
            const bool skip_norm = (!has_dumps && il > l_start);
            const bool fuse_next = (!has_dumps && il < l_end);
            const CUdeviceptr_t d_nw = fuse_next ? layers_[il + 1].hc_attn_norm.d_ptr : 0ULL;
            if (!record_gdn_moe_layer_wave1(il, skip_norm, fuse_next, d_nw, err)) return false;
            if (!maybe_dump_res_hc("l_last-" + std::to_string(il))) return false;
        }
        st.t_gdn_ms += (now_ms() - tg0);
        return true;
    };

    // 4. Execute all 40 trunk layers:
    //    - Seg 0: {0} -> Layer-1 GPU PLE -> Seg 1: {1,2} -> QSA 3 ->
    //    - Seg 2..10: {4,5,6}..{36,37,38} interleaved with QSA {7,11,...,39}!
    int32_t seg_counter = 0;
    uint32_t il = 0;
    while (il < n_trunk) {
        // Layer-1 PLE N-gram injection runs on GPU right BEFORE blk.1 hc_attn_norm!
        if (layers_[il].has_ple && use_ple) {
            const LayerWeights& lw = layers_[il];
            float ple_emb[2048];
            const double wait_before = ple_.stats().io_wait_ms;
            if (!ple_.wait_and_gather_f32(ple_rows, cfg_.ple_n_heads, ple_emb, err)) return false;
            st.ngram_io_wait_ms += (ple_.stats().io_wait_ms - wait_before);
            maybe_dump_layer("ple_embd", ple_emb, n_embd);

            const double tp0 = now_ms();
            const bool want_probe = needs_layer_dump("ple_conv_out-1");
            const bool ok_ple =
                cuda_.h2d_async(d_emb_buf_, ple_emb, static_cast<size_t>(n_embd) * sizeof(float)) &&
                (lw.ple_key.is_soa
                     ? cuda_.launch_soa_gemm(lw.ple_key.desc.type, lw.ple_key.d_ptr, d_emb_buf_, d_ple_key_, n_embd, hc_dim, 1)
                     : cuda_.launch_matmul(lw.ple_key.desc.type,   lw.ple_key.d_ptr, d_emb_buf_, d_ple_key_, n_embd, hc_dim, 1)) &&
                (lw.ple_value.is_soa
                     ? cuda_.launch_soa_gemm(lw.ple_value.desc.type, lw.ple_value.d_ptr, d_emb_buf_, d_ple_val_, n_embd, n_embd, 1)
                     : cuda_.launch_matmul(lw.ple_value.desc.type,   lw.ple_value.d_ptr, d_emb_buf_, d_ple_val_, n_embd, n_embd, 1)) &&
                cuda_.launch_ple_inject_fused(d_res_hc_, d_ple_key_, d_ple_val_,
                                              lw.ple_norm_key.d_ptr, lw.ple_norm_query.d_ptr,
                                              lw.ple_norm_conv.d_ptr, lw.d_ple_conv1d_f32,
                                              d_ple_hist_, /*d_pend_norm_g=*/0,
                                              want_probe ? d_ple_probe_ : 0ULL,
                                              /*B=*/1, /*write_state=*/1, cfg_.rms_norm_eps);
            if (!ok_ple) {
                err = "Wave1 GPU PLE injection failed at blk." + std::to_string(il);
                return false;
            }
            if (want_probe) {
                std::vector<float> probe(hc_dim);
                if (!cuda_.d2h(probe.data(), d_ple_probe_, hc_dim * sizeof(float))) {
                    err = "CUDA D2H failed for ple_conv_out-1 dump";
                    return false;
                }
                maybe_dump_layer("ple_conv_out-1", probe.data(), hc_dim);
            }
            if (prof_this) { cuda_.sync(); p_ple += (now_ms() - tp0); }
            st.t_ple_compute_ms += (now_ms() - tp0);
        }

        if (layers_[il].is_recurrent) {
            uint32_t l_end = il;
            while (l_end + 1 < n_trunk && layers_[l_end + 1].is_recurrent && !(layers_[l_end + 1].has_ple && use_ple)) {
                ++l_end;
            }
            if (!run_gdn_segment(seg_counter++, il, l_end)) return false;
            il = l_end + 1;
        } else {
            double tq0 = 0.0;
            if (prof_this) { cuda_.sync(); tq0 = now_ms(); }
            if (!run_qsa_layer_wave1(il, pos, st, err)) return false;
            if (prof_this) { cuda_.sync(); p_qsa_total += (now_ms() - tq0); }
            if (!maybe_dump_res_hc("l_last-" + std::to_string(il))) return false;
            ++il;
        }
    }

    // 5. Optional h_nextn capture (rides on output head sync when compute_logits == true!)
    const bool want_h_dump = needs_layer_dump("h_nextn");
    if (h_nextn_out || want_h_dump) {
        if (h_nextn_out) {
            h_nextn_out->resize(hc_dim);
            if (!cuda_.d2h_async(h_nextn_out->data(), d_res_hc_, hc_dim * sizeof(float))) {
                err = "CUDA D2H failed for h_nextn";
                return false;
            }
        }
        if (!compute_logits || want_h_dump) {
            if (!cuda_.sync()) {
                err = "CUDA sync failed for h_nextn";
                return false;
            }
            if (active_qsa_fetch_layer_ >= 0) {
                tiered_kv_.release_fetch_pins(0, static_cast<uint32_t>(active_qsa_fetch_layer_));
                active_qsa_fetch_layer_ = -1;
            }
            if (want_h_dump) {
                if (h_nextn_out) {
                    maybe_dump_layer("h_nextn", h_nextn_out->data(), hc_dim);
                } else {
                    if (!maybe_dump_res_hc("h_nextn")) return false;
                }
            }
        }
    }

    // 6. Final HC Head + 2-Slice Q6_K LM Head (or 4-byte GPU Greedy Argmax!)
    if (compute_logits) {
        const double tl0 = now_ms();
        if (!run_output_head_wave1(output_hc_norm_, output_hc_down_, output_hc_up_,
                                   d_res_hc_, greedy_tok_out, logits_out, err)) {
            return false;
        }
        st.t_lm_head_ms += (now_ms() - tl0);
        if (prof_this) { p_lm = now_ms() - tl0; }
    }
    if (prof_this) {
        std::fprintf(stderr,
                     "\n=== [QWEN4_PROFILE pos=%u] 30 GDN+MoE + 10 QSA+MoE + PLE + LM_HEAD ===\n"
                     "  30x GDN dense+HC : %6.2f ms (%.3f ms/layer)\n"
                     "  30x MoE router   : %6.2f ms (%.3f ms/layer)\n"
                     "  30x MoE shared   : %6.2f ms (%.3f ms/layer)\n"
                     "  30x MoE hot_gpu  : %6.2f ms (%.3f ms/layer, hot_layers=%d, cold_layers=%d)\n"
                     "  30x MoE db_wait  : %6.2f ms (cpu_reported=%.2f ms)\n"
                     "  30x MoE accum+hc : %6.2f ms\n"
                     "  10x QSA+MoE tot  : %6.2f ms (%.3f ms/layer)\n"
                     "   1x PLE gpu      : %6.2f ms\n"
                     "   1x LM head      : %6.2f ms\n"
                     "  SUM              : %6.2f ms\n",
                     pos,
                     p_gdn_dense, p_gdn_dense / 30.0,
                     p_moe_router, p_moe_router / 30.0,
                     p_moe_shared, p_moe_shared / 30.0,
                     p_moe_hot, p_moe_hot / 30.0, p_hot_layers, p_cold_layers,
                     p_moe_db_wait, p_cpu_reported,
                     p_moe_accum,
                     p_qsa_total, p_qsa_total / 10.0,
                     p_ple, p_lm,
                     p_gdn_dense + p_moe_router + p_moe_shared + p_moe_hot + p_moe_db_wait + p_moe_accum + p_qsa_total + p_ple + p_lm);
    }

    if (use_ple) {
        const PleStats& ps = ple_.stats();
        st.ngram_lookups     += (ps.total_lookups - ple_before.total_lookups);
        st.ngram_cache_hits  += (ps.cache_hits    - ple_before.cache_hits);
        st.ngram_nvme_reads  += (ps.nvme_reads    - ple_before.nvme_reads);
        st.ngram_nvme_bytes  += (ps.nvme_bytes    - ple_before.nvme_bytes);
        st.ngram_total_io_ms += (ps.total_io_ms   - ple_before.total_io_ms);
    }

    if (opts_.dynamic_promote && compute_logits) {
        const bool d2h_done = (greedy_tok_out != nullptr && output_weight_.is_soa);
        if (!apply_session_dynamic_promotion(1, err, d2h_done, dyn_mid_decode_swap_ok_)) return false;
    }

    ++dump_step_counter_;
    return true;
}

void Qwen4Engine::dyn_swap_worker_loop() {
    bool ctx_bound = false;
    while (true) {
        std::vector<StagedDynamicSwap> batch;
        bool wait_commit = false;
        {
            std::unique_lock<std::mutex> lk(dyn_swap_mu_);
            dyn_swap_cv_.wait(lk, [&]() { return dyn_swap_stop_ || dyn_swap_busy_; });
            if (dyn_swap_stop_) return;
            batch = dyn_swap_batch_;
            wait_commit = dyn_wait_commit_;
            dyn_wait_commit_ = false;
        }

        if (!ctx_bound && cuda_.is_ready()) {
            ctx_bound = cuda_.ensure_context_current();
        }
        bool ok = ctx_bound;
        std::string lerr;
        if (!ok) {
            lerr = "Wave 5 async dynamic swap worker failed binding CUDA context";
        }
        CUstream_t copy_s = cuda_.copy_stream();
        // Strict cross-stream ordering: wait for comp_s d2d_async commit to finish reading d_dyn_stage_
        // before copy_s writes the next batch into d_dyn_stage_ or reads any VRAM slot!
        if (ok && wait_commit && ev_dyn_commit_) {
            if (!cuda_.wait_event(ev_dyn_commit_, copy_s)) {
                lerr = "Wave 5 async dynamic swap copy_stream wait_event(ev_dyn_commit_) failed";
                ok = false;
            }
        }

        for (size_t bi = 0; bi < batch.size() && ok; ++bi) {
            const auto& st = batch[bi];
            const LayerWeights& lw_in  = layers_[st.prop.promote_layer];
            const LayerWeights& lw_out = layers_[st.prop.evict_layer];
            const uint32_t e_in  = st.prop.promote_expert_id;
            const uint32_t e_out = st.prop.evict_expert_id;

            uint8_t* pin_in  = h_dyn_in_pin_  + st.vram_off;
            uint8_t* pin_out = h_dyn_out_pin_ + st.vram_off;
            const CUdeviceptr_t d_st = d_dyn_stage_ + st.vram_off;

            // 1. Read e_in (.q4pack v2 triple) from NVMe directly into pinned host staging
            if (!q4pack_.read_expert_payload(*lw_in.q4pack_gate_entry, e_in, pin_in,                   lerr) ||
                !q4pack_.read_expert_payload(*lw_in.q4pack_up_entry,   e_in, pin_in + st.eg,           lerr) ||
                !q4pack_.read_expert_payload(*lw_in.q4pack_down_entry, e_in, pin_in + st.eg + st.eu,   lerr)) {
                ok = false;
                break;
            }
            // 2. Enqueue async copy_stream D2H of immutable read-only e_out + H2D of e_in into private d_dyn_stage_
            const CUdeviceptr_t vg = lw_out.hot_exp_gate[e_out];
            const CUdeviceptr_t vu = lw_out.hot_exp_up[e_out];
            const CUdeviceptr_t vd = lw_out.hot_exp_down[e_out];
            if (!cuda_.d2h_async(pin_out,                 vg, st.eg, copy_s) ||
                !cuda_.d2h_async(pin_out + st.eg,         vu, st.eu, copy_s) ||
                !cuda_.d2h_async(pin_out + st.eg + st.eu, vd, st.ed, copy_s) ||
                !cuda_.h2d_async(d_st,                    pin_in,                 st.eg, copy_s) ||
                !cuda_.h2d_async(d_st + st.eg,            pin_in + st.eg,         st.eu, copy_s) ||
                !cuda_.h2d_async(d_st + st.eg + st.eu,    pin_in + st.eg + st.eu, st.ed, copy_s)) {
                lerr = "Wave 5 async dynamic swap copy_stream D2H/H2D failed";
                ok = false;
                break;
            }
        }

        if (ok && !batch.empty()) {
            if (!cuda_.record_event(ev_dyn_copy_, copy_s) || !cuda_.sync_event(ev_dyn_copy_)) {
                lerr = "Wave 5 async dynamic swap copy_stream sync_event failed";
                ok = false;
            }
        }

        // 3. Background transcode of evicted e_out -> exact recycled RAM slot format (NCL-4 or Q4PACK)
        for (size_t bi = 0; bi < batch.size() && ok; ++bi) {
            const auto& st = batch[bi];
            const LayerWeights& lw_out = layers_[st.prop.evict_layer];
            const uint8_t* pin_out = h_dyn_out_pin_ + st.vram_off;
            uint8_t* ram_dst = h_dyn_out_ram_.data() + st.ram_off;
            if (st.slot_is_ncl4) {
                if (!cpu_avx2::pack_soa_matrix_to_ncl4(lw_out.ffn_gate_exps.desc.type, pin_out,                 ram_dst,                   cfg_.n_embd,   cfg_.n_ff_exp) ||
                    !cpu_avx2::pack_soa_matrix_to_ncl4(lw_out.ffn_up_exps.desc.type,   pin_out + st.eg,         ram_dst + st.ng,           cfg_.n_embd,   cfg_.n_ff_exp) ||
                    !cpu_avx2::pack_soa_matrix_to_ncl4(lw_out.ffn_down_exps.desc.type, pin_out + st.eg + st.eu, ram_dst + st.ng + st.nu,   cfg_.n_ff_exp, cfg_.n_embd)) {
                    lerr = "Wave 5 async dynamic swap NCL-4 transcode failed";
                    ok = false;
                    break;
                }
            } else {
                std::memcpy(ram_dst, pin_out, st.eg + st.eu + st.ed);
            }
        }

        {
            std::lock_guard<std::mutex> lk(dyn_swap_mu_);
            dyn_swap_ok_  = ok;
            dyn_swap_err_ = std::move(lerr);
            dyn_swap_busy_ = false;
            dyn_swap_ready_.store(true, std::memory_order_release);
        }
        dyn_swap_done_cv_.notify_all();
    }
}

void Qwen4Engine::drain_async_dynamic_swap() {
    std::unique_lock<std::mutex> lk(dyn_swap_mu_);
    dyn_swap_done_cv_.wait(lk, [&]() { return !dyn_swap_busy_; });
    dyn_swap_ready_.store(false, std::memory_order_release);
    dyn_swap_batch_.clear();
    dyn_swap_ok_ = true;
    dyn_swap_err_.clear();
}

bool Qwen4Engine::commit_ready_dynamic_swaps(std::string& err) {
    if (!dyn_swap_ready_.load(std::memory_order_acquire)) return true;

    std::vector<StagedDynamicSwap> batch;
    bool ok_bg = true;
    std::string bg_err;
    {
        std::lock_guard<std::mutex> lk(dyn_swap_mu_);
        if (!dyn_swap_ready_.load(std::memory_order_relaxed) || dyn_swap_busy_) return true;
        batch = std::move(dyn_swap_batch_);
        dyn_swap_batch_.clear();
        ok_bg  = dyn_swap_ok_;
        bg_err = std::move(dyn_swap_err_);
        dyn_swap_ok_ = true;
        dyn_swap_ready_.store(false, std::memory_order_release);
    }
    if (!ok_bg) {
        err = bg_err.empty() ? "Wave 5 async dynamic swap background error" : bg_err;
        return false;
    }
    if (batch.empty()) return true;

    const size_t ptr_b = static_cast<size_t>(cfg_.n_expert) * sizeof(uint64_t);
    CUstream_t comp_s  = cuda_.compute_stream();
    std::vector<uint8_t> dirty_layer(cfg_.n_layer(), 0u);

    for (const auto& st : batch) {
        const auto& sw = st.prop;
        LayerWeights& lw_in  = layers_[sw.promote_layer];
        LayerWeights& lw_out = layers_[sw.evict_layer];
        const uint32_t e_in  = sw.promote_expert_id;
        const uint32_t e_out = sw.evict_expert_id;
        if (lw_in.hot_exp_gate[e_in] != 0 || lw_out.hot_exp_gate[e_out] == 0) continue;
        if (!lw_in.cold_exp_gate_ptrs[e_in] || !lw_in.cold_exp_up_ptrs[e_in] || !lw_in.cold_exp_down_ptrs[e_in]) continue;

        const CUdeviceptr_t vg = lw_out.hot_exp_gate[e_out];
        const CUdeviceptr_t vu = lw_out.hot_exp_up[e_out];
        const CUdeviceptr_t vd = lw_out.hot_exp_down[e_out];
        const CUdeviceptr_t d_st = d_dyn_stage_ + st.vram_off;

        // 1. Ultra-fast GDDR6-to-GDDR6 D2D (~4.7 us per expert at 272 GB/s!)
        if (!cuda_.d2d_async(vg, d_st,                   st.eg, comp_s) ||
            !cuda_.d2d_async(vu, d_st + st.eg,           st.eu, comp_s) ||
            !cuda_.d2d_async(vd, d_st + st.eg + st.eu,   st.ed, comp_s)) {
            err = "Wave 5 async dynamic swap GDDR6 D2D commit failed";
            return false;
        }

        // 2. Copy pre-transcoded e_out into e_in's freed equal-size RAM slot (~35 us, 0 B RAM drift!)
        uint8_t* rg = const_cast<uint8_t*>(lw_in.cold_exp_gate_ptrs[e_in]);
        uint8_t* ru = const_cast<uint8_t*>(lw_in.cold_exp_up_ptrs[e_in]);
        uint8_t* rd = const_cast<uint8_t*>(lw_in.cold_exp_down_ptrs[e_in]);
        const uint8_t* ram_src = h_dyn_out_ram_.data() + st.ram_off;
        if (st.slot_is_ncl4) {
            std::memcpy(rg, ram_src,                 st.ng);
            std::memcpy(ru, ram_src + st.ng,         st.nu);
            std::memcpy(rd, ram_src + st.ng + st.nu, st.nd);
        } else {
            std::memcpy(rg, ram_src,                 st.eg);
            std::memcpy(ru, ram_src + st.eg,         st.eu);
            std::memcpy(rd, ram_src + st.eg + st.eu, st.ed);
        }

        // 3. Flip disjoint VRAM_HOT U RAM_COLD pointer tables (O(1) zero-alloc HetEngine update!)
        lw_out.hot_exp_gate[e_out] = 0;
        lw_out.hot_exp_up[e_out]   = 0;
        lw_out.hot_exp_down[e_out] = 0;
        lw_in.hot_exp_gate[e_in]   = vg;
        lw_in.hot_exp_up[e_in]     = vu;
        lw_in.hot_exp_down[e_in]   = vd;

        lw_in.cold_exp_gate_ptrs[e_in]   = nullptr;
        lw_in.cold_exp_up_ptrs[e_in]     = nullptr;
        lw_in.cold_exp_down_ptrs[e_in]   = nullptr;
        lw_in.cold_exp_is_ncl4[e_in]     = 0u;
        lw_out.cold_exp_gate_ptrs[e_out] = rg;
        lw_out.cold_exp_up_ptrs[e_out]   = ru;
        lw_out.cold_exp_down_ptrs[e_out] = rd;
        lw_out.cold_exp_is_ncl4[e_out]   = st.slot_is_ncl4 ? 1u : 0u;

        cold_layer_tables_[sw.promote_layer].set_cold_expert_slot(e_in,  nullptr, nullptr, nullptr, false);
        cold_layer_tables_[sw.evict_layer].set_cold_expert_slot(  e_out, rg,      ru,      rd,      st.slot_is_ncl4);
        het_engine_.update_cold_expert_slot(sw.promote_layer, e_in,  nullptr, nullptr, nullptr, false);
        het_engine_.update_cold_expert_slot(sw.evict_layer,   e_out, rg,      ru,      rd,      st.slot_is_ncl4);

        dirty_layer[sw.promote_layer] = 1u;
        dirty_layer[sw.evict_layer]   = 1u;
        planner_.commit_dynamic_swap(sw);
        ++dyn_swaps_committed_;
    }

    // 4. Upload dirty GPU pointer tables asynchronously on compute_stream (2 KiB/table, 0 CUDA Graph invalidation!)
    for (uint32_t il = 0; il < cfg_.n_layer(); ++il) {
        if (!dirty_layer[il]) continue;
        const LayerWeights& lw = layers_[il];
        if (!cuda_.h2d_async(lw.d_hot_gate_ptrs, lw.hot_exp_gate.data(), ptr_b, comp_s) ||
            !cuda_.h2d_async(lw.d_hot_up_ptrs,   lw.hot_exp_up.data(),   ptr_b, comp_s) ||
            !cuda_.h2d_async(lw.d_hot_down_ptrs, lw.hot_exp_down.data(), ptr_b, comp_s)) {
            err = "Wave 5 async dynamic swap pointer table async H2D failed";
            return false;
        }
    }
    if (ev_dyn_commit_) {
        if (!cuda_.record_event(ev_dyn_commit_, comp_s)) {
            err = "Wave 5 async dynamic swap record_event(ev_dyn_commit_) failed";
            return false;
        }
        std::lock_guard<std::mutex> lk(dyn_swap_mu_);
        dyn_wait_commit_ = true;
    }
    return true;
}

bool Qwen4Engine::launch_async_dynamic_swaps(const std::vector<het::DynamicSwapProposal>& swaps, std::string& err) {
    if (swaps.empty() || !q4pack_.is_open() || !d_dyn_stage_ || !h_dyn_in_pin_ || !h_dyn_out_pin_ ||
        !ev_dyn_copy_ || !ev_dyn_commit_) {
        return true;
    }
    std::vector<StagedDynamicSwap> batch;
    batch.reserve(std::min<size_t>(swaps.size(), MAX_ASYNC_SWAPS));
    std::unordered_set<uint64_t> used_keys;

    for (const auto& sw : swaps) {
        if (batch.size() >= MAX_ASYNC_SWAPS) break;
        if (sw.promote_layer >= cfg_.n_layer() || sw.evict_layer >= cfg_.n_layer()) continue;
        const uint32_t e_in  = sw.promote_expert_id;
        const uint32_t e_out = sw.evict_expert_id;
        if (e_in >= cfg_.n_expert || e_out >= cfg_.n_expert) continue;

        const uint64_t k_in  = (static_cast<uint64_t>(sw.promote_layer) << 16) | e_in;
        const uint64_t k_out = (static_cast<uint64_t>(sw.evict_layer)   << 16) | e_out;
        if (used_keys.count(k_in) || used_keys.count(k_out)) continue;

        const LayerWeights& lw_in  = layers_[sw.promote_layer];
        const LayerWeights& lw_out = layers_[sw.evict_layer];
        if (lw_in.expert_gate_bytes != lw_out.expert_gate_bytes ||
            lw_in.expert_up_bytes   != lw_out.expert_up_bytes   ||
            lw_in.expert_down_bytes != lw_out.expert_down_bytes) {
            continue;
        }
        if (lw_in.hot_exp_gate[e_in] != 0 || lw_out.hot_exp_gate[e_out] == 0) continue;
        if (lw_in.cold_exp_is_ncl4.empty()) continue;
        if (!lw_in.cold_exp_gate_ptrs[e_in] || !lw_in.cold_exp_up_ptrs[e_in] || !lw_in.cold_exp_down_ptrs[e_in]) continue;
        if (!lw_in.q4pack_gate_entry || !lw_in.q4pack_up_entry || !lw_in.q4pack_down_entry) continue;

        const bool slot_is_ncl4 = (lw_in.cold_exp_is_ncl4[e_in] != 0u);
        if (slot_is_ncl4) {
            if (lw_in.ncl4_gate_bytes == 0 ||
                lw_in.ncl4_gate_bytes != lw_out.ncl4_gate_bytes ||
                lw_in.ncl4_up_bytes   != lw_out.ncl4_up_bytes   ||
                lw_in.ncl4_down_bytes != lw_out.ncl4_down_bytes) {
                continue;
            }
        }
        const size_t eg = lw_in.expert_gate_bytes;
        const size_t eu = lw_in.expert_up_bytes;
        const size_t ed = lw_in.expert_down_bytes;
        const size_t ng = slot_is_ncl4 ? lw_in.ncl4_gate_bytes : eg;
        const size_t nu = slot_is_ncl4 ? lw_in.ncl4_up_bytes   : eu;
        const size_t nd = slot_is_ncl4 ? lw_in.ncl4_down_bytes : ed;
        if (eg + eu + ed > dyn_slot_vram_bytes_ || ng + nu + nd > dyn_slot_ram_bytes_) continue;

        StagedDynamicSwap st{};
        st.prop         = sw;
        st.eg           = eg;
        st.eu           = eu;
        st.ed           = ed;
        st.ng           = ng;
        st.nu           = nu;
        st.nd           = nd;
        st.slot_is_ncl4 = slot_is_ncl4;
        st.vram_off     = batch.size() * dyn_slot_vram_bytes_;
        st.ram_off      = batch.size() * dyn_slot_ram_bytes_;
        batch.push_back(st);
        used_keys.insert(k_in);
        used_keys.insert(k_out);
    }
    if (batch.empty()) return true;

    {
        std::lock_guard<std::mutex> lk(dyn_swap_mu_);
        if (dyn_swap_busy_ || dyn_swap_ready_.load(std::memory_order_relaxed)) return true;
        if (!dyn_swap_worker_started_) {
            dyn_swap_stop_   = false;
            dyn_swap_worker_ = std::thread([this]() { dyn_swap_worker_loop(); });
            dyn_swap_worker_started_ = true;
        }
        dyn_swap_batch_ = std::move(batch);
        dyn_swap_busy_  = true;
    }
    dyn_swap_cv_.notify_one();
    (void)err;
    return true;
}

bool Qwen4Engine::execute_dynamic_swaps_locked(const std::vector<het::DynamicSwapProposal>& swaps, std::string& err) {
    if (swaps.empty() || !q4pack_.is_open() || cold_layer_tables_.size() < cfg_.n_layer()) return true;
    const size_t ptr_b = static_cast<size_t>(cfg_.n_expert) * sizeof(uint64_t);
    std::vector<uint8_t> dirty_layer(cfg_.n_layer(), 0u);

    for (const auto& sw : swaps) {
        if (sw.promote_layer >= cfg_.n_layer() || sw.evict_layer >= cfg_.n_layer()) continue;
        LayerWeights& lw_in  = layers_[sw.promote_layer];
        LayerWeights& lw_out = layers_[sw.evict_layer];
        const uint32_t e_in  = sw.promote_expert_id;
        const uint32_t e_out = sw.evict_expert_id;
        if (e_in >= cfg_.n_expert || e_out >= cfg_.n_expert) continue;

        // Enforce strict all-40-layer equal-size zero-fragmentation swap invariants
        if (lw_in.expert_gate_bytes != lw_out.expert_gate_bytes ||
            lw_in.expert_up_bytes   != lw_out.expert_up_bytes   ||
            lw_in.expert_down_bytes != lw_out.expert_down_bytes) {
            continue;
        }
        if (lw_in.hot_exp_gate[e_in] != 0 || lw_out.hot_exp_gate[e_out] == 0) continue;
        if (lw_in.cold_exp_is_ncl4.empty()) continue;
        if (!lw_in.cold_exp_gate_ptrs[e_in] || !lw_in.cold_exp_up_ptrs[e_in] || !lw_in.cold_exp_down_ptrs[e_in]) continue;
        if (!lw_in.q4pack_gate_entry || !lw_in.q4pack_up_entry || !lw_in.q4pack_down_entry) continue;

        const bool slot_is_ncl4 = (lw_in.cold_exp_is_ncl4[e_in] != 0u);
        if (slot_is_ncl4 && (lw_in.ncl4_gate_bytes == 0 ||
                             lw_in.ncl4_gate_bytes != lw_out.ncl4_gate_bytes ||
                             lw_in.ncl4_up_bytes   != lw_out.ncl4_up_bytes   ||
                             lw_in.ncl4_down_bytes != lw_out.ncl4_down_bytes)) {
            continue;
        }

        const size_t eg = lw_in.expert_gate_bytes;
        const size_t eu = lw_in.expert_up_bytes;
        const size_t ed = lw_in.expert_down_bytes;
        const size_t tot = eg + eu + ed;

        uint8_t* in_buf  = nullptr;
        uint8_t* out_buf = nullptr;
        if (h_dyn_in_pin_ && h_dyn_out_pin_ && tot <= dyn_slot_vram_bytes_) {
            in_buf  = h_dyn_in_pin_;
            out_buf = h_dyn_out_pin_;
        } else {
            if (h_dyn_promote_in_.size() < tot) h_dyn_promote_in_.resize(tot);
            if (h_dyn_evict_out_.size()  < tot) h_dyn_evict_out_.resize(tot);
            in_buf  = h_dyn_promote_in_.data();
            out_buf = h_dyn_evict_out_.data();
        }

        if (!q4pack_.read_expert_payload(*lw_in.q4pack_gate_entry, e_in, in_buf,           err) ||
            !q4pack_.read_expert_payload(*lw_in.q4pack_up_entry,   e_in, in_buf + eg,      err) ||
            !q4pack_.read_expert_payload(*lw_in.q4pack_down_entry, e_in, in_buf + eg + eu, err)) {
            return false;
        }

        const CUdeviceptr_t vg = lw_out.hot_exp_gate[e_out];
        const CUdeviceptr_t vu = lw_out.hot_exp_up[e_out];
        const CUdeviceptr_t vd = lw_out.hot_exp_down[e_out];
        if (!cuda_.d2h_async(out_buf,           vg, eg) ||
            !cuda_.d2h_async(out_buf + eg,      vu, eu) ||
            !cuda_.d2h_async(out_buf + eg + eu, vd, ed) ||
            !cuda_.h2d_async(vg, in_buf,           eg) ||
            !cuda_.h2d_async(vu, in_buf + eg,      eu) ||
            !cuda_.h2d_async(vd, in_buf + eg + eu, ed) ||
            !cuda_.sync()) {
            err = "Wave 5 dynamic swap VRAM D2H/H2D failed";
            return false;
        }

        uint8_t* rg = const_cast<uint8_t*>(lw_in.cold_exp_gate_ptrs[e_in]);
        uint8_t* ru = const_cast<uint8_t*>(lw_in.cold_exp_up_ptrs[e_in]);
        uint8_t* rd = const_cast<uint8_t*>(lw_in.cold_exp_down_ptrs[e_in]);
        if (slot_is_ncl4) {
            if (!cpu_avx2::pack_soa_matrix_to_ncl4(lw_out.ffn_gate_exps.desc.type, out_buf,           rg, cfg_.n_embd,   cfg_.n_ff_exp) ||
                !cpu_avx2::pack_soa_matrix_to_ncl4(lw_out.ffn_up_exps.desc.type,   out_buf + eg,      ru, cfg_.n_embd,   cfg_.n_ff_exp) ||
                !cpu_avx2::pack_soa_matrix_to_ncl4(lw_out.ffn_down_exps.desc.type, out_buf + eg + eu, rd, cfg_.n_ff_exp, cfg_.n_embd)) {
                err = "Wave 5 dynamic swap NCL-4 transcode failed";
                return false;
            }
        } else {
            std::memcpy(rg, out_buf,           eg);
            std::memcpy(ru, out_buf + eg,      eu);
            std::memcpy(rd, out_buf + eg + eu, ed);
        }

        lw_out.hot_exp_gate[e_out] = 0;
        lw_out.hot_exp_up[e_out]   = 0;
        lw_out.hot_exp_down[e_out] = 0;
        lw_in.hot_exp_gate[e_in]   = vg;
        lw_in.hot_exp_up[e_in]     = vu;
        lw_in.hot_exp_down[e_in]   = vd;

        lw_in.cold_exp_gate_ptrs[e_in]   = nullptr;
        lw_in.cold_exp_up_ptrs[e_in]     = nullptr;
        lw_in.cold_exp_down_ptrs[e_in]   = nullptr;
        lw_in.cold_exp_is_ncl4[e_in]     = 0u;
        lw_out.cold_exp_gate_ptrs[e_out] = rg;
        lw_out.cold_exp_up_ptrs[e_out]   = ru;
        lw_out.cold_exp_down_ptrs[e_out] = rd;
        lw_out.cold_exp_is_ncl4[e_out]   = slot_is_ncl4 ? 1u : 0u;

        cold_layer_tables_[sw.promote_layer].set_cold_expert_slot(e_in,  nullptr, nullptr, nullptr, false);
        cold_layer_tables_[sw.evict_layer].set_cold_expert_slot(  e_out, rg,      ru,      rd,      slot_is_ncl4);
        het_engine_.update_cold_expert_slot(sw.promote_layer, e_in,  nullptr, nullptr, nullptr, false);
        het_engine_.update_cold_expert_slot(sw.evict_layer,   e_out, rg,      ru,      rd,      slot_is_ncl4);

        dirty_layer[sw.promote_layer] = 1u;
        dirty_layer[sw.evict_layer]   = 1u;
        planner_.commit_dynamic_swap(sw);
        ++dyn_swaps_committed_;
    }

    // Batched pointer table upload: at most ONE H2D per dirty layer!
    bool any_dirty = false;
    for (uint32_t il = 0; il < cfg_.n_layer(); ++il) {
        if (!dirty_layer[il]) continue;
        any_dirty = true;
        LayerWeights& lw = layers_[il];
        if (!cuda_.h2d_async(lw.d_hot_gate_ptrs, lw.hot_exp_gate.data(), ptr_b) ||
            !cuda_.h2d_async(lw.d_hot_up_ptrs,   lw.hot_exp_up.data(),   ptr_b) ||
            !cuda_.h2d_async(lw.d_hot_down_ptrs, lw.hot_exp_down.data(), ptr_b)) {
            err = "Wave 6 batched dynamic swap pointer table H2D failed";
            return false;
        }
    }
    if (any_dirty && !cuda_.sync()) {
        err = "Wave 6 batched dynamic swap sync failed";
        return false;
    }
    return true;
}

bool Qwen4Engine::wait_and_commit_dynamic_swaps(std::string& err) {
    {
        std::unique_lock<std::mutex> lk(dyn_swap_mu_);
        dyn_swap_done_cv_.wait(lk, [&]() { return !dyn_swap_busy_; });
    }
    return commit_ready_dynamic_swaps(err);
}

bool Qwen4Engine::launch_deterministic_dyn_epoch(std::string& err) {
    if (!opts_.dynamic_promote || !d_dyn_stage_ || !h_dyn_in_pin_ || !h_dyn_out_pin_ ||
        !ev_dyn_copy_ || !ev_dyn_commit_) {
        return true;
    }
    const auto swaps = planner_.propose_dynamic_swaps(MAX_ASYNC_SWAPS);
    if (swaps.empty()) return true;
    return launch_async_dynamic_swaps(swaps, err);
}

bool Qwen4Engine::promote_session_experts_deterministic(uint32_t max_total_swaps, std::string& err) {
    if (!opts_.dynamic_promote || !q4pack_.is_open() || max_total_swaps == 0u) return true;
    // Drain any previous async sampling swap so hot/cold state is 100% deterministic before decode token 0!
    drain_async_dynamic_swap();
    uint32_t remaining = max_total_swaps;
    for (int round = 0; round < 3 && remaining > 0u; ++round) {
        const auto swaps = planner_.propose_dynamic_swaps(std::min<uint32_t>(remaining, 40u));
        if (swaps.empty()) break;
        if (!execute_dynamic_swaps_locked(swaps, err)) return false;
        remaining = (swaps.size() < remaining) ? (remaining - static_cast<uint32_t>(swaps.size())) : 0u;
    }
    return true;
}

bool Qwen4Engine::apply_session_dynamic_promotion(int32_t M, std::string& err, bool already_d2h,
                                                  bool allow_mid_decode_swap) {
    if (!opts_.dynamic_promote || !d_session_top_ids_ || !h_pin_session_top_ids_ || M <= 0 || M > MAX_DECODE_M) {
        return true;
    }
    const bool use_async = (d_dyn_stage_ != 0 && h_dyn_in_pin_ != nullptr && h_dyn_out_pin_ != nullptr &&
                            ev_dyn_copy_ != nullptr && ev_dyn_commit_ != nullptr);
    // 1. Commit any background-prepared swaps from previous token in < 45 us/swap (skipped during deterministic greedy!)
    if (allow_mid_decode_swap && use_async && !commit_ready_dynamic_swaps(err)) {
        return false;
    }

    // 2. D2H 10 KiB session top_ids (skipped when piggybacked on output-head async D2H -> 0.00 ms sync!)
    const uint32_t n_trunk = cfg_.n_layer();
    if (!already_d2h) {
        const size_t bytes = static_cast<size_t>(n_trunk) * MAX_DECODE_M * 8u * sizeof(int32_t);
        if (!cuda_.d2h(h_pin_session_top_ids_, d_session_top_ids_, bytes)) {
            err = "Wave 5 dynamic promotion session top_ids D2H failed";
            return false;
        }
    }
    for (int32_t m = 0; m < M; ++m) {
        planner_.begin_session_token();
        for (uint32_t il = 0; il < n_trunk; ++il) {
            const int32_t* row = h_pin_session_top_ids_ + (static_cast<size_t>(il) * MAX_DECODE_M + static_cast<size_t>(m)) * 8u;
            planner_.record_session_layer_hits(il, row, 8u);
        }
    }

    // During deterministic greedy decode (temperature <= 0), record exact token hits without mutating
    // GPU/CPU placement mid-request so MTP-OFF and MTP-ON share 100.000% identical expert placement per token!
    if (!allow_mid_decode_swap) {
        return true;
    }

    // 3. Propose next batch of up to MAX_ASYNC_SWAPS equal-size swaps & kick off async background prep!
    if (use_async) {
        bool can_launch = false;
        {
            std::lock_guard<std::mutex> lk(dyn_swap_mu_);
            can_launch = (!dyn_swap_busy_ && !dyn_swap_ready_.load(std::memory_order_relaxed));
        }
        if (can_launch) {
            const auto swaps = planner_.propose_dynamic_swaps(MAX_ASYNC_SWAPS);
            if (!swaps.empty() && !launch_async_dynamic_swaps(swaps, err)) return false;
        }
    } else {
        const auto swaps = planner_.propose_dynamic_swaps(2u);
        if (!swaps.empty() && !execute_dynamic_swaps_locked(swaps, err)) return false;
    }
    return true;
}

bool Qwen4Engine::forward_mtp_step_wave1(int32_t token_id, uint32_t pos, const float* h_in_8192,
                                         bool compute_logits, int32_t* greedy_tok_out,
                                         std::vector<float>& logits_out,
                                         std::vector<float>* h_next_out,
                                         StageTimings& st, std::string& err,
                                         bool reuse_gpu_h_prev,
                                         CUdeviceptr_t d_h_in_override,
                                         std::vector<float>* shortlist_logits_out) {
    err.clear();
    const uint32_t il = cfg_.n_layer(); // 40
    if (il >= layers_.size() || !layers_[il].is_mtp || !tiered_kv_.has_qsa(il)) {
        err = "MTP blk.40 is not loaded in TieredKvCache";
        return false;
    }
    const LayerWeights& lw = layers_[il];
    const uint32_t n_embd = cfg_.n_embd;   // 2048
    const uint32_t hc     = cfg_.hc_count; // 4
    const uint32_t hc_dim = cfg_.hc_dim(); // 8192

    // 1. Token embedding lookup + GPU-resident eh_pack (0 CPU RMSNorm & 0 h_next D2H/H2D between draft steps!)
    float emb_2048[2048];
    if (!lookup_tok_embd_f32(&token_id, 1, emb_2048, err)) return false;

    const bool has_gpu_pack = (cuda_.get_kernel("q4_mtp_eh_pack_batch_f32") != nullptr) &&
                              lw.nextn_enorm.on_gpu && lw.nextn_hnorm.on_gpu;
    if (has_gpu_pack) {
        if (!cuda_.h2d_async(d_emb_buf_, emb_2048, n_embd * sizeof(float))) {
            err = "Wave5 MTP emb H2D failed";
            return false;
        }
        CUdeviceptr_t d_h_src = d_mtp_res_hc_;
        if (d_h_in_override != 0) {
            d_h_src = d_h_in_override;
        } else if (!reuse_gpu_h_prev) {
            if (!h_in_8192 || !cuda_.h2d_async(d_hc_gate_, h_in_8192, hc_dim * sizeof(float))) {
                err = "Wave5 MTP h_in H2D failed";
                return false;
            }
            d_h_src = d_hc_gate_;
        }
        if (!cuda_.launch_mtp_eh_pack_batch(d_emb_buf_, d_h_src, lw.nextn_enorm.d_ptr, lw.nextn_hnorm.d_ptr,
                                            d_y_buf_, static_cast<int32_t>(n_embd), static_cast<int32_t>(hc),
                                            1, cfg_.rms_norm_eps)) {
            err = "Wave5 MTP GPU eh_pack failed";
            return false;
        }
    } else {
        float h_norm[8192];
        ops::rms_norm(h_in_8192, lw.nextn_hnorm.host_f32(), h_norm, hc_dim, cfg_.rms_norm_eps);
        float e_norm[2048];
        ops::rms_norm(emb_2048, lw.nextn_enorm.host_f32(), e_norm, n_embd, cfg_.rms_norm_eps);
        float eh_in[4 * 4096];
        for (uint32_t c = 0; c < hc; ++c) {
            float* dst = eh_in + static_cast<size_t>(c) * (2u * n_embd);
            std::memcpy(dst,          e_norm,                                   n_embd * sizeof(float));
            std::memcpy(dst + n_embd, h_norm + static_cast<size_t>(c) * n_embd, n_embd * sizeof(float));
        }
        if (!cuda_.h2d_async(d_y_buf_, eh_in, sizeof(eh_in))) {
            err = "Wave1 MTP eh_proj H2D failed";
            return false;
        }
    }
    const bool ok_eh = lw.nextn_eh_proj.is_soa
                           ? cuda_.launch_soa_gemm(lw.nextn_eh_proj.desc.type, lw.nextn_eh_proj.d_ptr,
                                                   d_y_buf_, d_mtp_res_hc_, static_cast<int32_t>(2 * n_embd),
                                                   static_cast<int32_t>(n_embd), static_cast<int32_t>(hc))
                           : cuda_.launch_matmul(lw.nextn_eh_proj.desc.type, lw.nextn_eh_proj.d_ptr,
                                                 d_y_buf_, d_mtp_res_hc_, static_cast<int32_t>(2 * n_embd),
                                                 static_cast<int32_t>(n_embd), static_cast<int32_t>(hc));
    if (!ok_eh) {
        err = "Wave1 MTP batched eh_proj launch failed";
        return false;
    }

    // 3. Execute blk.40 QSA + GPU MoE directly on d_mtp_res_hc_
    StageTimings mtp_sub_st{};
    if (!run_qsa_layer_wave1(il, pos, mtp_sub_st, err)) {
        return false;
    }

    // 4. Optional capture of h_next_out [8192] (skipped during on-GPU multi-step drafting -> saves 32 KiB D2H!)
    if (h_next_out != nullptr) {
        h_next_out->resize(hc_dim);
        if (!cuda_.d2h_async(h_next_out->data(), d_mtp_res_hc_, hc_dim * sizeof(float))) {
            err = "Wave1 MTP h_next_out D2H failed";
            return false;
        }
    }

    if (compute_logits) {
        if (!mtp_shortlist_.is_full_vocab() && (greedy_tok_out != nullptr || shortlist_logits_out != nullptr)) {
            if (!run_hc_mix_fused_gpu(lw.nextn_hc_head_norm, lw.nextn_hc_head_down, lw.nextn_hc_head_up,
                                      d_mtp_res_hc_, d_mixed_, 0, 1, err) ||
                !mtp_shortlist_.launch_draft_logits_gpu(cuda_, output_weight_.d_ptr, output_weight_.is_soa,
                                                        d_mixed_, d_y_buf_, static_cast<int32_t>(n_embd), 1,
                                                        cuda_.compute_stream(), err)) {
                return false;
            }
            const uint32_t v_eff = mtp_shortlist_.effective_vocab();
            if (greedy_tok_out == nullptr && shortlist_logits_out != nullptr) {
                // Fast stochastic shortlist path: D2H only v_eff floats (~128 KiB = 0.01 ms!)
                shortlist_logits_out->resize(v_eff);
                if (!cuda_.d2h_async(shortlist_logits_out->data(), d_y_buf_, static_cast<size_t>(v_eff) * sizeof(float)) ||
                    !cuda_.d2h_async(&h_pin_argmax_tok_[8], d_timeout_flag_, sizeof(uint32_t)) ||
                    !cuda_.sync()) {
                    err = "Prod stochastic MTP shortlist D2H failed";
                    return false;
                }
                if (active_qsa_fetch_layer_ >= 0) {
                    tiered_kv_.release_fetch_pins(0, static_cast<uint32_t>(active_qsa_fetch_layer_));
                    active_qsa_fetch_layer_ = -1;
                }
                if (h_pin_argmax_tok_[8] != 0) {
                    cuda_.memset_zero(d_timeout_flag_, sizeof(uint32_t));
                    err = "DOORBELL_TIMEOUT: GPU doorbell wait exceeded timeout_cycles in stochastic MTP draft";
                    return false;
                }
                if (!all_finite(shortlist_logits_out->data(), shortlist_logits_out->size())) {
                    err = "GATE_VETO_NONFINITE: NaN/Inf in stochastic MTP shortlist logits";
                    return false;
                }
            } else {
                const bool use_gpu_argmax = (cuda_.get_kernel("q4_argmax_f32") != nullptr);
                int32_t best_id = -1;
                float   best_val = 0.0f;
                if (use_gpu_argmax) {
                    if (!cuda_.launch_argmax_f32(d_y_buf_, static_cast<int32_t>(v_eff),
                                                 d_out_argmax_tok_, d_x_buf_, cuda_.compute_stream()) ||
                        !cuda_.d2h_async(&h_pin_argmax_tok_[0],  d_out_argmax_tok_, sizeof(int32_t)) ||
                        !cuda_.d2h_async(&h_pin_argmax_tok_[8],  d_timeout_flag_,   sizeof(uint32_t)) ||
                        !cuda_.d2h_async(&h_pin_argmax_tok_[12], d_x_buf_,          sizeof(float)) ||
                        !cuda_.sync()) {
                        err = "Wave5 MTP shortlist GPU argmax D2H failed";
                        return false;
                    }
                } else {
                    if (tmp_logits_buf_.size() < v_eff) tmp_logits_buf_.resize(v_eff);
                    if (!cuda_.d2h_async(tmp_logits_buf_.data(), d_y_buf_, static_cast<size_t>(v_eff) * sizeof(float)) ||
                        !cuda_.d2h_async(&h_pin_argmax_tok_[8], d_timeout_flag_, sizeof(uint32_t)) ||
                        !cuda_.sync()) {
                        err = "Wave2 MTP shortlist draft D2H failed";
                        return false;
                    }
                }
                if (active_qsa_fetch_layer_ >= 0) {
                    tiered_kv_.release_fetch_pins(0, static_cast<uint32_t>(active_qsa_fetch_layer_));
                    active_qsa_fetch_layer_ = -1;
                }
                if (h_pin_argmax_tok_[8] != 0) {
                    cuda_.memset_zero(d_timeout_flag_, sizeof(uint32_t));
                    err = "DOORBELL_TIMEOUT: GPU doorbell wait exceeded timeout_cycles in MTP shortlist draft";
                    return false;
                }
                if (use_gpu_argmax) {
                    const int32_t s_idx = h_pin_argmax_tok_[0];
                    std::memcpy(&best_val, &h_pin_argmax_tok_[12], sizeof(float));
                    best_id = (s_idx >= 0) ? mtp_shortlist_.shortlist_index_to_orig_id(static_cast<uint32_t>(s_idx)) : -1;
                } else {
                    best_id = mtp_shortlist_.argmax_to_orig_id(tmp_logits_buf_.data(), &best_val);
                }
                if (!std::isfinite(best_val) || best_id < 0 || static_cast<uint32_t>(best_id) >= cfg_.n_vocab) {
                    err = "GATE_VETO_NONFINITE: non-finite or out-of-range MTP shortlist argmax";
                    return false;
                }
                *greedy_tok_out = best_id;
            }
        } else {
            if (!run_output_head_wave1(lw.nextn_hc_head_norm, lw.nextn_hc_head_down, lw.nextn_hc_head_up,
                                       d_mtp_res_hc_, greedy_tok_out, logits_out, err)) {
                return false;
            }
        }
    } else {
        if (!cuda_.sync()) {
            err = "Wave1 MTP catch-up sync failed";
            return false;
        }
        if (active_qsa_fetch_layer_ >= 0) {
            tiered_kv_.release_fetch_pins(0, static_cast<uint32_t>(active_qsa_fetch_layer_));
            active_qsa_fetch_layer_ = -1;
        }
    }
    return true;
}

bool Qwen4Engine::sync_mtp_kv_catchup_wave2(const int32_t* tokens, uint32_t base_pos, const float* h_prev_batch,
                                            uint32_t count, uint32_t slot_id, std::string& err,
                                            CUdeviceptr_t d_h_in_override) {
    err.clear();
    if (count == 0) return true;
    const uint32_t il = cfg_.n_layer(); // 40
    if (count > static_cast<uint32_t>(MAX_DECODE_M) || il >= layers_.size() || !layers_[il].is_mtp || !tiered_kv_.has_qsa(il)) {
        err = "Invalid arguments/state in sync_mtp_kv_catchup_wave2";
        return false;
    }
    const LayerWeights& lw = layers_[il];
    const int32_t n_embd   = static_cast<int32_t>(cfg_.n_embd);
    const int32_t hc       = static_cast<int32_t>(cfg_.hc_count);
    const int32_t hc_dim   = static_cast<int32_t>(cfg_.hc_dim());
    const int32_t idx_hd   = static_cast<int32_t>(cfg_.indexer_head_dim);
    const int32_t M        = static_cast<int32_t>(count);

    float emb_buf[MAX_DECODE_M * 2048];
    if (!lookup_tok_embd_f32(tokens, count, emb_buf, err)) return false;

    // Batched KV-only blk.40 catch-up: skips attn_q, sparse_gqa, attn_output, hc_ffn_mix, and full blk.40 MoE!
    // Uses d_qsa_q_full_ [M, 8192] (never touched by run_hc_mix_fused_gpu or k/v/idx_k!) for res_hc.
    const CUdeviceptr_t d_h_src = (d_h_in_override != 0) ? d_h_in_override : d_hc_gate_;
    if (!cuda_.h2d_async(d_emb_buf_, emb_buf, static_cast<size_t>(M) * n_embd * sizeof(float)) ||
        (d_h_in_override == 0 && (!h_prev_batch || !cuda_.h2d_async(d_hc_gate_, h_prev_batch, static_cast<size_t>(M) * hc_dim * sizeof(float)))) ||
        !cuda_.launch_mtp_eh_pack_batch(d_emb_buf_, d_h_src, lw.nextn_enorm.d_ptr, lw.nextn_hnorm.d_ptr,
                                        d_y_buf_, n_embd, hc, M, cfg_.rms_norm_eps)) {
        err = "Wave5 MTP KV-only catch-up eh_pack failed";
        return false;
    }
    // Wave 6 (#150 Cut 2): Graph-capture static eh_proj + hc_mix + idx_k + attn_k + attn_v!
    auto record_catchup_proj = [&]() -> bool {
        const bool ok_eh = lw.nextn_eh_proj.is_soa
                               ? cuda_.launch_soa_gemm(lw.nextn_eh_proj.desc.type, lw.nextn_eh_proj.d_ptr,
                                                       d_y_buf_, d_qsa_q_full_, 2 * n_embd, n_embd, M * hc)
                               : cuda_.launch_matmul(lw.nextn_eh_proj.desc.type, lw.nextn_eh_proj.d_ptr,
                                                     d_y_buf_, d_qsa_q_full_, 2 * n_embd, n_embd, M * hc);
        if (!ok_eh ||
            !run_hc_mix_fused_gpu(lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                                  d_qsa_q_full_, d_mixed_, 0, M, err)) {
            if (err.empty()) err = "Wave5 MTP KV-only catch-up eh_proj/HC failed";
            return false;
        }
        const bool ok_p =
            (lw.idx_k_proj.is_soa
                 ? cuda_.launch_soa_gemm(lw.idx_k_proj.desc.type, lw.idx_k_proj.d_ptr, d_mixed_, d_qsa_idx_k_, n_embd, idx_hd, M)
                 : cuda_.launch_matmul(lw.idx_k_proj.desc.type,   lw.idx_k_proj.d_ptr, d_mixed_, d_qsa_idx_k_, n_embd, idx_hd, M)) &&
            (lw.attn_k.is_soa
                 ? cuda_.launch_soa_gemm(lw.attn_k.desc.type, lw.attn_k.d_ptr, d_mixed_, d_qsa_k_, n_embd, 512, M)
                 : cuda_.launch_matmul(lw.attn_k.desc.type,   lw.attn_k.d_ptr, d_mixed_, d_qsa_k_, n_embd, 512, M)) &&
            (lw.attn_v.is_soa
                 ? cuda_.launch_soa_gemm(lw.attn_v.desc.type, lw.attn_v.d_ptr, d_mixed_, d_qsa_v_, n_embd, 512, M)
                 : cuda_.launch_matmul(lw.attn_v.desc.type,   lw.attn_v.d_ptr, d_mixed_, d_qsa_v_, n_embd, 512, M));
        if (!ok_p) {
            err = "Wave5 MTP KV-only catch-up K/V/idx_k projection failed";
            return false;
        }
        return true;
    };
    const bool ok_proj_graph = graph_bank_.is_enabled()
                                   ? graph_bank_.run_or_capture(
                                         GraphSegmentKey{GraphSegmentKind::CUSTOM, static_cast<int32_t>(il), M, 10u},
                                         "mtp_catchup_proj_m" + std::to_string(M),
                                         record_catchup_proj, nullptr, err)
                                   : record_catchup_proj();
    if (!ok_proj_graph) return false;

    // Zero-sync GPU-direct T1 KV + Indexer K write for blk.40 catch-up (0 D2H, 0 H2D, 0 cuda_.sync()!)
    const uint32_t first_blk = base_pos >> 2;
    const uint32_t last_blk  = (base_pos + count - 1u) >> 2;
    const CUdeviceptr_t d_k_pool_dir   = tiered_kv_.indexer_keys_device_ptr(slot_id, il);
    const CUdeviceptr_t d_tail_raw_dir = tiered_kv_.indexer_tail_raw_device_ptr(slot_id, il);
    const CUdeviceptr_t d_recent_dir   = tiered_kv_.indexer_recent_raw_device_ptr(slot_id, il);
    if (tiered_kv_.is_layer_all_t1_resident(slot_id, il) && (last_blk < qsa_t1_map_cap_) &&
        (d_k_pool_dir != 0) && (d_tail_raw_dir != 0) && lw.idx_k_norm.on_gpu &&
        (cuda_.get_kernel("q4_indexer_append_k_f16") != nullptr)) {
        int32_t s0 = -1, s1 = -1;
        bool all_t1_res = false;
        CUdeviceptr_t d_direct_map = 0ULL;
        if (!tiered_kv_.prepare_gpu_direct_kv_batch(slot_id, il, base_pos, count, s0, s1, all_t1_res, err)) {
            return false;
        }
        if (s0 >= 0 && all_t1_res &&
            sync_qsa_direct_t1_map(slot_id, il, first_blk, s0, last_blk, s1,
                                   /*catchup_pin_bank=*/true, d_direct_map, err)) {
            const bool ok_dir =
                cuda_.launch_imrope_qknorm_fused(/*d_q_full=*/0ULL, d_qsa_k_, d_qsa_v_,
                                                 /*d_w_q_norm=*/0ULL, lw.attn_k_norm.d_ptr,
                                                 /*d_q_out=*/0ULL, /*d_gate_out=*/0ULL, d_qsa_k_cur_,
                                                 tiered_kv_.t1_vram_pool_base(), d_direct_map, /*kv_layout_mode=*/0,
                                                 /*n_head=*/0, static_cast<int32_t>(cfg_.n_head_kv),
                                                 static_cast<int32_t>(cfg_.head_dim), static_cast<int32_t>(base_pos),
                                                 static_cast<int32_t>(cfg_.rope_n_rot), cfg_.rope_freq_base,
                                                 cfg_.rms_norm_eps, M) &&
                cuda_.launch_indexer_append_k_f16(d_qsa_idx_k_, lw.idx_k_norm.d_ptr,
                                                  d_tail_raw_dir, d_recent_dir, d_k_pool_dir,
                                                  static_cast<int32_t>(base_pos), M,
                                                  static_cast<int32_t>(cfg_.rope_n_rot),
                                                  cfg_.rope_freq_base, cfg_.rms_norm_eps);
            if (!ok_dir) {
                err = "Wave 6 zero-sync MTP KV catch-up GPU write failed";
                return false;
            }
            return tiered_kv_.commit_gpu_direct_kv_batch(slot_id, il, base_pos, count, err);
        }
    }

    const bool ok_kv =
        cuda_.launch_imrope_rmsnorm_heads(d_qsa_k_, lw.attn_k_norm.d_ptr, static_cast<int32_t>(cfg_.n_head_kv),
                                          static_cast<int32_t>(cfg_.head_dim), static_cast<int32_t>(base_pos),
                                          static_cast<int32_t>(cfg_.rope_n_rot), cfg_.rope_freq_base,
                                          cfg_.rms_norm_eps, M) &&
        cuda_.d2h_async(h_pin_idx_k_, d_qsa_idx_k_, static_cast<size_t>(M) * idx_hd * sizeof(float)) &&
        cuda_.d2h_async(h_pin_k_cur_, d_qsa_k_,     static_cast<size_t>(M) * 512u   * sizeof(float)) &&
        cuda_.d2h_async(h_pin_v_cur_, d_qsa_v_,     static_cast<size_t>(M) * 512u   * sizeof(float)) &&
        cuda_.sync();
    if (!ok_kv) {
        err = "Wave5 MTP KV-only catch-up K/V/idx_k failed";
        return false;
    }
    return tiered_kv_.write_kv_and_indexer_batch(slot_id, il, base_pos, count,
                                                 h_pin_k_cur_, h_pin_v_cur_,
                                                 h_pin_idx_k_, lw.idx_k_norm.host_f32(), err);
}

// ============================================================================
// Wave 2B: Batched M = K + 1 Option A Lossless GPU Verify & 0-ULP Commit Replay
// ============================================================================

bool Qwen4Engine::record_moe_tail_batch_wave2(uint32_t il, int32_t M, bool use_doorbell, bool fuse_next_rmsnorm,
                                              CUdeviceptr_t d_next_w_norm, std::string& err) {
    const LayerWeights& lw = layers_[il];
    const int32_t n_embd   = static_cast<int32_t>(cfg_.n_embd);
    const int32_t n_ff     = static_cast<int32_t>(cfg_.n_ff_exp);
    const int32_t n_exp    = static_cast<int32_t>(cfg_.n_expert);
    const int32_t k_used   = static_cast<int32_t>(cfg_.n_expert_used);
    const int32_t hc       = static_cast<int32_t>(cfg_.hc_count);
    const int32_t max_slots = M * k_used; // <= 32 for M <= 4
    const CUdeviceptr_t d_res_target = lw.is_mtp ? d_mtp_res_hc_ : d_res_hc_;
    const CUdeviceptr_t db_ptr       = use_doorbell ? doorbell_chan_.slot_device(0) : 0ULL;

    const uint32_t cpu_prec_flag = opts_.cpu_i16_madd ? 2u : (opts_.cpu_vnni ? 1u : 0u);
    const CUdeviceptr_t d_tids_out = (il < cfg_.n_layer() && d_session_top_ids_)
                                         ? (d_session_top_ids_ + static_cast<uint64_t>(il) * MAX_DECODE_M * 8u * sizeof(int32_t))
                                         : d_top_ids_;
    const bool use_fused_router = (lw.ffn_gate_inp.desc.type == GGMLType::F32) &&
                                  (d_router_arrive_ != 0) &&
                                  (cuda_.get_kernel("q4_moe_router_gemv_topk8_f32") != nullptr);
    const bool ok_router = use_fused_router
                               ? cuda_.launch_moe_router_gemv_topk8_f32(
                                     lw.ffn_gate_inp.d_ptr, d_router_logits_, d_router_arrive_,
                                     n_embd, n_exp, k_used, M,
                                     d_tids_out, d_top_w_,
                                     d_mixed_, lw.ffn_gate_inp_shexp.d_ptr, d_shared_gate_,
                                     lw.d_hot_gate_ptrs, lw.d_hot_up_ptrs, lw.d_hot_down_ptrs,
                                     d_hot_gate_list_, d_hot_up_list_, d_hot_down_list_,
                                     d_hot_tok_list_, d_hot_slot_list_, d_hot_out_rank_,
                                     d_n_hot_, d_slot_cold_job_,
                                     db_ptr, d_seq_counter_, d_expected_done_,
                                     il, lw.routed_is_soa ? 1u : 0u, cpu_prec_flag)
                               : (cuda_.launch_matmul(lw.ffn_gate_inp.desc.type, lw.ffn_gate_inp.d_ptr, d_mixed_, d_router_logits_, n_embd, n_exp, M) &&
                                  cuda_.launch_moe_router_topk8(d_router_logits_, n_exp, k_used, M,
                                                                d_tids_out, d_top_w_,
                                                                d_mixed_, lw.ffn_gate_inp_shexp.d_ptr, d_shared_gate_,
                                                                lw.d_hot_gate_ptrs, lw.d_hot_up_ptrs, lw.d_hot_down_ptrs,
                                                                d_hot_gate_list_, d_hot_up_list_, d_hot_down_list_,
                                                                d_hot_tok_list_, d_hot_slot_list_, d_hot_out_rank_,
                                                                d_n_hot_, d_slot_cold_job_,
                                                                db_ptr, d_seq_counter_, d_expected_done_,
                                                                il, lw.routed_is_soa ? 1u : 0u, cpu_prec_flag));
    if (!ok_router) {
        err = "Wave2B batched MoE router/doorbell launch failed at blk." + std::to_string(il);
        return false;
    }

    const bool fused_sh_gu = (M <= 4) && lw.ffn_gate_shexp.is_soa && lw.ffn_up_shexp.is_soa &&
                             (lw.ffn_gate_shexp.desc.type == lw.ffn_up_shexp.desc.type) &&
                             (lw.ffn_gate_shexp.desc.type == GGMLType::Q8_0 || lw.ffn_gate_shexp.desc.type == GGMLType::Q4_K) &&
                             d_splitk_buf0_ != 0 && d_splitk_buf1_ != 0;
    const bool ok_sh_gu = fused_sh_gu
                              ? (cuda_.launch_soa_fused_gate_up_splitk(lw.ffn_gate_shexp.desc.type,
                                                                       lw.ffn_gate_shexp.d_ptr, lw.ffn_up_shexp.d_ptr,
                                                                       d_mixed_, d_splitk_buf0_, d_splitk_buf1_,
                                                                       n_embd, n_ff, M, /*split_k=*/8, /*warps=*/1u) &&
                                 cuda_.launch_splitk_swiglu_reduce(d_splitk_buf0_, d_splitk_buf1_, d_exp_gate_, n_ff, /*split_k=*/8, M))
                              : ((lw.ffn_gate_shexp.is_soa
                                      ? cuda_.launch_soa_gemm(lw.ffn_gate_shexp.desc.type, lw.ffn_gate_shexp.d_ptr, d_mixed_, d_exp_gate_, n_embd, n_ff, M)
                                      : cuda_.launch_matmul(lw.ffn_gate_shexp.desc.type,   lw.ffn_gate_shexp.d_ptr, d_mixed_, d_exp_gate_, n_embd, n_ff, M)) &&
                                 (lw.ffn_up_shexp.is_soa
                                      ? cuda_.launch_soa_gemm(lw.ffn_up_shexp.desc.type, lw.ffn_up_shexp.d_ptr, d_mixed_, d_exp_up_, n_embd, n_ff, M)
                                      : cuda_.launch_matmul(lw.ffn_up_shexp.desc.type,   lw.ffn_up_shexp.d_ptr, d_mixed_, d_exp_up_, n_embd, n_ff, M)) &&
                                 cuda_.launch_silu_mul(d_exp_gate_, d_exp_up_, d_exp_gate_, M * n_ff));
    const bool ok_sh = ok_sh_gu &&
                       (lw.ffn_down_shexp.is_soa
                            ? cuda_.launch_soa_gemm(lw.ffn_down_shexp.desc.type, lw.ffn_down_shexp.d_ptr, d_exp_gate_, d_shared_out_, n_ff, n_embd, M)
                            : cuda_.launch_matmul(lw.ffn_down_shexp.desc.type,   lw.ffn_down_shexp.d_ptr, d_exp_gate_, d_shared_out_, n_ff, n_embd, M));
    if (!ok_sh) {
        err = "Wave2B batched MoE shared expert launch failed at blk." + std::to_string(il);
        return false;
    }

    const bool fused_hot_gu = (lw.ffn_gate_exps.desc.type == lw.ffn_up_exps.desc.type);
    const bool ok_hot_gu = fused_hot_gu
                               ? cuda_.launch_soa_moe_hot_gate_up_swiglu(lw.ffn_gate_exps.desc.type,
                                                                         d_hot_gate_list_, d_hot_up_list_,
                                                                         d_hot_tok_list_, d_hot_slot_list_,
                                                                         d_n_hot_, d_mixed_, d_hot_exp_gate_,
                                                                         n_embd, n_ff, max_slots)
                               : (cuda_.launch_soa_moe_hot(lw.ffn_gate_exps.desc.type, d_hot_gate_list_, d_hot_tok_list_, d_hot_slot_list_,
                                                           d_n_hot_, d_mixed_, d_hot_exp_gate_, n_embd, n_ff, max_slots) &&
                                  cuda_.launch_soa_moe_hot(lw.ffn_up_exps.desc.type,   d_hot_up_list_,   d_hot_tok_list_, d_hot_slot_list_,
                                                           d_n_hot_, d_mixed_, d_hot_exp_up_,   n_embd, n_ff, max_slots) &&
                                  cuda_.launch_swiglu_indirect(d_hot_exp_gate_, d_hot_exp_up_, d_hot_exp_gate_, d_n_hot_, n_ff, max_slots));
    if (!ok_hot_gu ||
        !cuda_.launch_soa_moe_hot(lw.ffn_down_exps.desc.type, d_hot_down_list_, d_hot_slot_list_, d_hot_out_rank_,
                                  d_n_hot_, d_hot_exp_gate_, d_gpu_exp_outs_, n_ff, n_embd, max_slots)) {
        err = "Wave2B batched MoE indirect hot expert launch failed at blk." + std::to_string(il);
        return false;
    }

    if (use_doorbell) {
        if (!cuda_.launch_doorbell_wait(db_ptr, d_expected_done_, 625000000ULL, d_timeout_flag_)) {
            err = "Wave2B batched MoE doorbell wait launch failed at blk." + std::to_string(il);
            return false;
        }
    }
    if (!cuda_.launch_moe_accum_fixed_order(d_shared_out_, d_shared_gate_, d_gpu_exp_outs_,
                                            db_ptr, d_slot_cold_job_, d_top_w_, d_block_out_,
                                            n_embd, k_used, M)) {
        err = "Wave2B batched MoE fixed-order accum launch failed at blk." + std::to_string(il);
        return false;
    }

    if (fuse_next_rmsnorm && d_next_w_norm != 0) {
        if (!cuda_.launch_hc_post_add_rmsnorm(d_res_target, d_block_out_, d_hc_inj_ffn_,
                                              d_next_w_norm, d_hc_xn_, n_embd, hc, M, cfg_.rms_norm_eps)) {
            err = "Wave2B fused HC FFN post+rmsnorm failed at blk." + std::to_string(il);
            return false;
        }
    } else {
        if (!cuda_.launch_hc_post_combine(d_res_target, d_block_out_, d_hc_inj_ffn_, n_embd, hc, M)) {
            err = "Wave2B HC FFN post-combine failed at blk." + std::to_string(il);
            return false;
        }
    }
    return true;
}

bool Qwen4Engine::record_gdn_moe_layer_batch_wave2(uint32_t il, uint32_t slot_id, int32_t M, bool write_state,
                                                   bool skip_initial_rmsnorm, bool fuse_next_rmsnorm,
                                                   CUdeviceptr_t d_next_w_norm, std::string& err) {
    const LayerWeights& lw = layers_[il];
    const int32_t n_embd   = static_cast<int32_t>(cfg_.n_embd);
    const int32_t hc       = static_cast<int32_t>(cfg_.hc_count);
    const int32_t gidx     = (il < gdn_layer_to_idx_.size()) ? gdn_layer_to_idx_[il] : -1;
    if (gidx < 0 || slot_id >= d_gdn_S_all_.size()) {
        err = "Invalid GDN layer/slot in record_gdn_moe_layer_batch_wave2";
        return false;
    }

    if (skip_initial_rmsnorm) {
        if (!run_hc_from_xn_fused_gpu(lw.hc_attn_down_inject, lw.hc_attn_up, d_hc_xn_, d_mixed_, d_hc_inj_attn_, M, err)) {
            return false;
        }
    } else {
        if (!run_hc_mix_fused_gpu(lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                                  d_res_hc_, d_mixed_, d_hc_inj_attn_, M, err)) {
            return false;
        }
    }

    const size_t gi = static_cast<size_t>(gidx);
    const CUdeviceptr_t d_S    = d_gdn_S_all_[slot_id]    + gi * d_gdn_S_bytes_;
    const CUdeviceptr_t d_conv = d_gdn_conv_all_[slot_id] + gi * d_gdn_conv_bytes_;
    const CUdeviceptr_t d_pk   = write_state ? 0ULL : (d_pend_k_all_    + gi * MAX_DECODE_M * 16u * 128u * sizeof(float));
    const CUdeviceptr_t d_pv   = write_state ? 0ULL : (d_pend_v_all_    + gi * MAX_DECODE_M * 32u * 128u * sizeof(float));
    const CUdeviceptr_t d_pg   = write_state ? 0ULL : (d_pend_g_all_    + gi * MAX_DECODE_M * 32u * sizeof(float));
    const CUdeviceptr_t d_pb   = write_state ? 0ULL : (d_pend_beta_all_ + gi * MAX_DECODE_M * 32u * sizeof(float));
    const CUdeviceptr_t d_pc   = write_state ? 0ULL : (d_pend_conv_all_ + gi * MAX_DECODE_M * 8192u * sizeof(float));

    const bool ok_gdn =
        (lw.attn_qkv_gate.is_soa
             ? cuda_.launch_soa_gemm(lw.attn_qkv_gate.desc.type, lw.attn_qkv_gate.d_ptr, d_mixed_, d_qkvz_, n_embd, 12288, M)
             : cuda_.launch_matmul(lw.attn_qkv_gate.desc.type,   lw.attn_qkv_gate.d_ptr, d_mixed_, d_qkvz_, n_embd, 12288, M)) &&
        (lw.ssm_beta_alpha.is_soa
             ? cuda_.launch_soa_gemm(lw.ssm_beta_alpha.desc.type, lw.ssm_beta_alpha.d_ptr, d_mixed_, d_ba_, n_embd, 64, M)
             : cuda_.launch_matmul(lw.ssm_beta_alpha.desc.type,   lw.ssm_beta_alpha.d_ptr, d_mixed_, d_ba_, n_embd, 64, M)) &&
        cuda_.launch_gdn_step_fused(d_qkvz_, d_ba_,
                                    lw.ssm_conv1d.d_ptr, lw.ssm_dt_bias.d_ptr, lw.ssm_a.d_ptr, lw.ssm_norm.d_ptr,
                                    d_S, d_conv, d_gdn_out_,
                                    d_pk, d_pv, d_pg, d_pb, d_pc,
                                    /*B=*/M, /*qkvz_stride=*/12288, /*d_z_sep=*/0,
                                    write_state ? 1 : 0, cfg_.rms_norm_eps) &&
        (lw.ssm_out.is_soa && cuda_.supports_soa_splitk(lw.ssm_out.desc.type) && d_splitk_buf0_ != 0
             ? (cuda_.launch_soa_gemm_splitk(lw.ssm_out.desc.type, lw.ssm_out.d_ptr, d_gdn_out_, d_splitk_buf0_, 4096, n_embd, M, /*split_k=*/4, /*warps=*/2u) &&
                cuda_.launch_splitk_reduce(d_splitk_buf0_, d_block_out_, n_embd, /*split_k=*/4, M))
             : (lw.ssm_out.is_soa
                    ? cuda_.launch_soa_gemm(lw.ssm_out.desc.type, lw.ssm_out.d_ptr, d_gdn_out_, d_block_out_, 4096, n_embd, M)
                    : cuda_.launch_matmul(lw.ssm_out.desc.type,   lw.ssm_out.d_ptr, d_gdn_out_, d_block_out_, 4096, n_embd, M))) &&
        cuda_.launch_hc_post_add_rmsnorm(d_res_hc_, d_block_out_, d_hc_inj_attn_,
                                         lw.hc_ffn_norm.d_ptr, d_hc_xn_, n_embd, hc, M, cfg_.rms_norm_eps);
    if (!ok_gdn) {
        err = "Wave2B batched GDN fused step failed at blk." + std::to_string(il);
        return false;
    }

    if (!run_hc_from_xn_fused_gpu(lw.hc_ffn_down_inject, lw.hc_ffn_up, d_hc_xn_, d_mixed_, d_hc_inj_ffn_, M, err)) {
        return false;
    }
    return record_moe_tail_batch_wave2(il, M, /*use_doorbell=*/true, fuse_next_rmsnorm, d_next_w_norm, err);
}

bool Qwen4Engine::run_qsa_layer_batch_wave2(uint32_t il, uint32_t slot_id, uint32_t base_pos, int32_t M,
                                            StageTimings& st, std::string& err) {
    const LayerWeights& lw = layers_[il];
    const int32_t n_embd   = static_cast<int32_t>(cfg_.n_embd);
    const int32_t hc       = static_cast<int32_t>(cfg_.hc_count);
    const int32_t n_head   = static_cast<int32_t>(cfg_.n_head);
    const int32_t n_kv     = static_cast<int32_t>(cfg_.n_head_kv);
    const int32_t hd       = static_cast<int32_t>(cfg_.head_dim);
    const int32_t idx_hd   = static_cast<int32_t>(cfg_.indexer_head_dim);
    const int32_t idx_nh   = static_cast<int32_t>(cfg_.indexer_n_head);
    const int32_t k_top    = static_cast<int32_t>(cfg_.indexer_top_k / cfg_.indexer_kpool);
    const CUdeviceptr_t d_res_target = lw.is_mtp ? d_mtp_res_hc_ : d_res_hc_;

    const double ti0 = now_ms();
    const int32_t max_complete_blocks = static_cast<int32_t>((base_pos + static_cast<uint32_t>(M)) >> 2);
    const bool    sparse_select       = (max_complete_blocks > k_top);
    const uint32_t first_blk          = base_pos >> 2;
    const uint32_t last_blk           = (base_pos + static_cast<uint32_t>(M) - 1u) >> 2;
    GatheredTopBlocks gathered{};

    // Wave 6 (#150 Cut 2): Batched M=2..4 T1-Resident Zero-Sync GPU-Direct Path (0 D2H, 0 H2D, 0 cuda_.sync()!)
    bool used_gpu_direct = false;
    int32_t dir_s0 = -1, dir_s1 = -1;
    CUdeviceptr_t d_direct_map = 0ULL;
    const CUdeviceptr_t d_k_pool_dir    = tiered_kv_.indexer_keys_device_ptr(slot_id, il);
    const CUdeviceptr_t d_tail_raw_dir  = tiered_kv_.indexer_tail_raw_device_ptr(slot_id, il);
    const CUdeviceptr_t d_recent_dir    = tiered_kv_.indexer_recent_raw_device_ptr(slot_id, il);
    const bool gpu_direct_eligible =
        tiered_kv_.is_layer_all_t1_resident(slot_id, il) && (last_blk < qsa_t1_map_cap_) &&
        (d_k_pool_dir != 0) && (d_tail_raw_dir != 0) && lw.idx_k_norm.on_gpu &&
        (cuda_.get_kernel("q4_indexer_append_k_f16") != nullptr);
    if (gpu_direct_eligible) {
        bool all_t1_res = false;
        if (!tiered_kv_.prepare_gpu_direct_kv_batch(slot_id, il, base_pos, static_cast<uint32_t>(M),
                                                    dir_s0, dir_s1, all_t1_res, err)) {
            return false;
        }
        if (dir_s0 >= 0 && all_t1_res &&
            sync_qsa_direct_t1_map(slot_id, il, first_blk, dir_s0, last_blk, dir_s1,
                                   /*catchup_pin_bank=*/false, d_direct_map, err)) {
            if (!run_qsa_pre_proj_graph(il, M, sparse_select, d_res_target, err)) return false;
            const bool ok_dir =
                cuda_.launch_indexer_append_k_f16(d_qsa_idx_k_, lw.idx_k_norm.d_ptr,
                                                  d_tail_raw_dir, d_recent_dir, d_k_pool_dir,
                                                  static_cast<int32_t>(base_pos), M,
                                                  static_cast<int32_t>(cfg_.rope_n_rot),
                                                  cfg_.rope_freq_base, cfg_.rms_norm_eps) &&
                (!sparse_select ||
                 (cuda_.launch_imrope_rmsnorm_heads(d_qsa_idx_q_, lw.idx_q_norm.d_ptr, idx_nh, idx_hd,
                                                    static_cast<int32_t>(base_pos), static_cast<int32_t>(cfg_.rope_n_rot),
                                                    cfg_.rope_freq_base, cfg_.rms_norm_eps, M) &&
                  cuda_.launch_qsa_indexer_score_f16(d_qsa_idx_q_, d_k_pool_dir, d_qsa_scores_,
                                                     static_cast<int32_t>(base_pos), max_complete_blocks, M))) &&
                cuda_.launch_qsa_indexer_topk_fused(d_qsa_scores_, static_cast<int32_t>(base_pos),
                                                    max_complete_blocks, k_top, M,
                                                    d_qsa_sel_blks_, d_qsa_n_sel_) &&
                cuda_.launch_imrope_qknorm_fused(d_qsa_q_full_, d_qsa_k_, d_qsa_v_,
                                                 lw.attn_q_norm.d_ptr, lw.attn_k_norm.d_ptr,
                                                 d_qsa_q_cur_, d_qsa_q_gate_, d_qsa_k_cur_,
                                                 tiered_kv_.t1_vram_pool_base(), d_direct_map, /*kv_layout_mode=*/0,
                                                 n_head, n_kv, hd, static_cast<int32_t>(base_pos),
                                                 static_cast<int32_t>(cfg_.rope_n_rot), cfg_.rope_freq_base,
                                                 cfg_.rms_norm_eps, M);
            if (!ok_dir) {
                err = "Wave 6 batched QSA zero-sync GPU-direct step failed at blk." + std::to_string(il);
                return false;
            }
            if (!tiered_kv_.commit_gpu_direct_kv_batch(slot_id, il, base_pos, static_cast<uint32_t>(M), err)) {
                return false;
            }
            st.t_qsa_indexer_ms += (now_ms() - ti0);
            used_gpu_direct = true;
        }
    }

    if (!used_gpu_direct) {
    if (!run_hc_mix_fused_gpu(lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                              d_res_target, d_mixed_, d_hc_inj_attn_, M, err)) {
        return false;
    }

    if (!sparse_select) {
        const bool ok_proj =
            (lw.idx_k_proj.is_soa
                 ? cuda_.launch_soa_gemm(lw.idx_k_proj.desc.type, lw.idx_k_proj.d_ptr, d_mixed_, d_qsa_idx_k_, n_embd, idx_hd, M)
                 : cuda_.launch_matmul(lw.idx_k_proj.desc.type,   lw.idx_k_proj.d_ptr, d_mixed_, d_qsa_idx_k_, n_embd, idx_hd, M)) &&
            (lw.attn_q.is_soa
                 ? cuda_.launch_soa_gemm(lw.attn_q.desc.type, lw.attn_q.d_ptr, d_mixed_, d_qsa_q_full_, n_embd, 8192, M)
                 : cuda_.launch_matmul(lw.attn_q.desc.type,   lw.attn_q.d_ptr, d_mixed_, d_qsa_q_full_, n_embd, 8192, M)) &&
            (lw.attn_k.is_soa
                 ? cuda_.launch_soa_gemm(lw.attn_k.desc.type, lw.attn_k.d_ptr, d_mixed_, d_qsa_k_, n_embd, 512, M)
                 : cuda_.launch_matmul(lw.attn_k.desc.type,   lw.attn_k.d_ptr, d_mixed_, d_qsa_k_, n_embd, 512, M)) &&
            (lw.attn_v.is_soa
                 ? cuda_.launch_soa_gemm(lw.attn_v.desc.type, lw.attn_v.d_ptr, d_mixed_, d_qsa_v_, n_embd, 512, M)
                 : cuda_.launch_matmul(lw.attn_v.desc.type,   lw.attn_v.d_ptr, d_mixed_, d_qsa_v_, n_embd, 512, M)) &&
            cuda_.launch_imrope_qknorm_fused(d_qsa_q_full_, d_qsa_k_, d_qsa_v_,
                                             lw.attn_q_norm.d_ptr, lw.attn_k_norm.d_ptr,
                                             d_qsa_q_cur_, d_qsa_q_gate_, d_qsa_k_cur_,
                                             /*kv_pool_t1=*/0, /*blk_to_t1=*/0, /*kv_layout_mode=*/0,
                                             n_head, n_kv, hd, static_cast<int32_t>(base_pos),
                                             static_cast<int32_t>(cfg_.rope_n_rot), cfg_.rope_freq_base,
                                             cfg_.rms_norm_eps, M) &&
            cuda_.launch_qsa_indexer_topk_fused(d_qsa_scores_, static_cast<int32_t>(base_pos),
                                                max_complete_blocks, k_top, M,
                                                d_qsa_sel_blks_, d_qsa_n_sel_) &&
            cuda_.d2h_async(h_pin_idx_k_, d_qsa_idx_k_, static_cast<size_t>(M) * static_cast<size_t>(idx_hd) * sizeof(float)) &&
            cuda_.d2h_async(h_pin_k_cur_, d_qsa_k_cur_, static_cast<size_t>(M) * 512u * sizeof(float)) &&
            cuda_.d2h_async(h_pin_v_cur_, d_qsa_v_,     static_cast<size_t>(M) * 512u * sizeof(float)) &&
            cuda_.sync();
        if (!ok_proj) {
            err = "Wave2B QSA short-ctx batched projection failed at blk." + std::to_string(il);
            return false;
        }
        if (active_qsa_fetch_layer_ >= 0) {
            tiered_kv_.release_fetch_pins(slot_id, static_cast<uint32_t>(active_qsa_fetch_layer_));
            active_qsa_fetch_layer_ = -1;
        }

        if (!tiered_kv_.write_kv_and_indexer_batch(slot_id, il, base_pos, static_cast<uint32_t>(M),
                                                   h_pin_k_cur_, h_pin_v_cur_,
                                                   h_pin_idx_k_, lw.idx_k_norm.host_f32(), err)) {
            return false;
        }
        st.t_qsa_indexer_ms += (now_ms() - ti0);

        if (max_complete_blocks > 0) {
            uint32_t seq_blks[512];
            for (int32_t b = 0; b < max_complete_blocks; ++b) seq_blks[b] = static_cast<uint32_t>(b);
            if (!tiered_kv_.begin_fetch_top512_async(slot_id, il, seq_blks, static_cast<size_t>(max_complete_blocks), err) ||
                !tiered_kv_.wait_and_gather_top512(slot_id, il, gathered, err)) {
                return false;
            }
            active_qsa_fetch_layer_ = static_cast<int32_t>(il);
            for (int32_t m = 0; m < M; ++m) {
                const int32_t n_sel_m = static_cast<int32_t>((base_pos + static_cast<uint32_t>(m) + 1u) >> 2);
                int32_t* dst_m = h_pin_sel_t1_slots_ + static_cast<size_t>(m) * static_cast<size_t>(k_top);
                for (int32_t bi = 0; bi < n_sel_m; ++bi) {
                    dst_m[bi] = gathered.t1_slots[static_cast<size_t>(bi)];
                }
            }
            if (!cuda_.h2d_async(d_qsa_sel_t1_slots_, h_pin_sel_t1_slots_,
                                 static_cast<size_t>(M) * static_cast<size_t>(k_top) * sizeof(int32_t))) {
                err = "Wave2B QSA short-ctx T1 slot H2D failed at blk." + std::to_string(il);
                return false;
            }
        }
    } else {
        const bool ok_idx =
            (lw.idx_k_proj.is_soa
                 ? cuda_.launch_soa_gemm(lw.idx_k_proj.desc.type, lw.idx_k_proj.d_ptr, d_mixed_, d_qsa_idx_k_, n_embd, idx_hd, M)
                 : cuda_.launch_matmul(lw.idx_k_proj.desc.type,   lw.idx_k_proj.d_ptr, d_mixed_, d_qsa_idx_k_, n_embd, idx_hd, M)) &&
            (lw.idx_q_proj.is_soa
                 ? cuda_.launch_soa_gemm(lw.idx_q_proj.desc.type, lw.idx_q_proj.d_ptr, d_mixed_, d_qsa_idx_q_, n_embd, idx_nh * idx_hd, M)
                 : cuda_.launch_matmul(lw.idx_q_proj.desc.type,   lw.idx_q_proj.d_ptr, d_mixed_, d_qsa_idx_q_, n_embd, idx_nh * idx_hd, M)) &&
            cuda_.launch_imrope_rmsnorm_heads(d_qsa_idx_q_, lw.idx_q_norm.d_ptr, idx_nh, idx_hd,
                                              static_cast<int32_t>(base_pos), static_cast<int32_t>(cfg_.rope_n_rot),
                                              cfg_.rope_freq_base, cfg_.rms_norm_eps, M) &&
            cuda_.d2h_async(h_pin_idx_k_, d_qsa_idx_k_, static_cast<size_t>(M) * static_cast<size_t>(idx_hd) * sizeof(float)) &&
            cuda_.sync();
        if (!ok_idx) {
            err = "Wave2B QSA indexer projection failed at blk." + std::to_string(il);
            return false;
        }
        if (active_qsa_fetch_layer_ >= 0) {
            tiered_kv_.release_fetch_pins(slot_id, static_cast<uint32_t>(active_qsa_fetch_layer_));
            active_qsa_fetch_layer_ = -1;
        }
        if (!tiered_kv_.write_kv_and_indexer_batch(slot_id, il, base_pos, static_cast<uint32_t>(M),
                                                   nullptr, nullptr,
                                                   h_pin_idx_k_, lw.idx_k_norm.host_f32(), err)) {
            return false;
        }

        const CUdeviceptr_t d_k_pool = tiered_kv_.indexer_keys_device_ptr(slot_id, il);
        if (!d_k_pool ||
            !cuda_.launch_qsa_indexer_score_f16(d_qsa_idx_q_, d_k_pool, d_qsa_scores_,
                                                static_cast<int32_t>(base_pos), max_complete_blocks, M) ||
            !cuda_.launch_qsa_indexer_topk_fused(d_qsa_scores_, static_cast<int32_t>(base_pos), max_complete_blocks,
                                                 k_top, M, d_qsa_sel_blks_, d_qsa_n_sel_) ||
            !cuda_.d2h_async(h_pin_sel_blks_, d_qsa_sel_blks_, static_cast<size_t>(M) * static_cast<size_t>(k_top) * sizeof(uint32_t)) ||
            !cuda_.d2h_async(h_pin_n_sel_,    d_qsa_n_sel_,    static_cast<size_t>(M) * sizeof(int32_t)) ||
            !cuda_.sync()) {
            err = "Wave2B QSA GPU indexer score/topk failed at blk." + std::to_string(il);
            return false;
        }

        // Deduplicated union of already-allocated Top-512 blocks across all M tokens (skip newly-batch-sealed block until write_kv!)
        std::vector<uint32_t> fetch_blks;
        fetch_blks.reserve(static_cast<size_t>(M) * static_cast<size_t>(k_top));
        for (int32_t m = 0; m < M; ++m) {
            const int32_t n_sel_m = std::max<int32_t>(0, std::min<int32_t>(k_top, h_pin_n_sel_[m]));
            const uint32_t* src_m = h_pin_sel_blks_ + static_cast<size_t>(m) * static_cast<size_t>(k_top);
            for (int32_t bi = 0; bi < n_sel_m; ++bi) {
                const uint32_t bid = src_m[bi];
                if (tiered_kv_.block_tier(slot_id, il, bid) != BlockTier::NONE) {
                    fetch_blks.push_back(bid);
                }
            }
        }
        std::sort(fetch_blks.begin(), fetch_blks.end());
        fetch_blks.erase(std::unique(fetch_blks.begin(), fetch_blks.end()), fetch_blks.end());

        if (!fetch_blks.empty()) {
            if (!tiered_kv_.begin_fetch_top512_async(slot_id, il, fetch_blks.data(), fetch_blks.size(), err)) {
                return false;
            }
            active_qsa_fetch_layer_ = static_cast<int32_t>(il);
        }
        st.t_qsa_indexer_ms += (now_ms() - ti0);

        const bool ok_qkv =
            (lw.attn_q.is_soa
                 ? cuda_.launch_soa_gemm(lw.attn_q.desc.type, lw.attn_q.d_ptr, d_mixed_, d_qsa_q_full_, n_embd, 8192, M)
                 : cuda_.launch_matmul(lw.attn_q.desc.type,   lw.attn_q.d_ptr, d_mixed_, d_qsa_q_full_, n_embd, 8192, M)) &&
            (lw.attn_k.is_soa
                 ? cuda_.launch_soa_gemm(lw.attn_k.desc.type, lw.attn_k.d_ptr, d_mixed_, d_qsa_k_, n_embd, 512, M)
                 : cuda_.launch_matmul(lw.attn_k.desc.type,   lw.attn_k.d_ptr, d_mixed_, d_qsa_k_, n_embd, 512, M)) &&
            (lw.attn_v.is_soa
                 ? cuda_.launch_soa_gemm(lw.attn_v.desc.type, lw.attn_v.d_ptr, d_mixed_, d_qsa_v_, n_embd, 512, M)
                 : cuda_.launch_matmul(lw.attn_v.desc.type,   lw.attn_v.d_ptr, d_mixed_, d_qsa_v_, n_embd, 512, M)) &&
            cuda_.launch_imrope_qknorm_fused(d_qsa_q_full_, d_qsa_k_, d_qsa_v_,
                                             lw.attn_q_norm.d_ptr, lw.attn_k_norm.d_ptr,
                                             d_qsa_q_cur_, d_qsa_q_gate_, d_qsa_k_cur_,
                                             /*kv_pool_t1=*/0, /*blk_to_t1=*/0, /*kv_layout_mode=*/0,
                                             n_head, n_kv, hd, static_cast<int32_t>(base_pos),
                                             static_cast<int32_t>(cfg_.rope_n_rot), cfg_.rope_freq_base,
                                             cfg_.rms_norm_eps, M) &&
            cuda_.d2h_async(h_pin_k_cur_, d_qsa_k_cur_, static_cast<size_t>(M) * 512u * sizeof(float)) &&
            cuda_.d2h_async(h_pin_v_cur_, d_qsa_v_,     static_cast<size_t>(M) * 512u * sizeof(float)) &&
            cuda_.sync();
        if (!ok_qkv) {
            err = "Wave2B QSA Q/K/V projection failed at blk." + std::to_string(il);
            return false;
        }
        if (!tiered_kv_.write_kv_and_indexer_batch(slot_id, il, base_pos, static_cast<uint32_t>(M),
                                                   h_pin_k_cur_, h_pin_v_cur_,
                                                   nullptr, nullptr, err)) {
            return false;
        }
        if (!fetch_blks.empty()) {
            if (!tiered_kv_.wait_and_gather_top512(slot_id, il, gathered, err)) {
                return false;
            }
        }
        for (int32_t m = 0; m < M; ++m) {
            const int32_t n_sel_m = std::max<int32_t>(0, std::min<int32_t>(k_top, h_pin_n_sel_[m]));
            const uint32_t* src_m = h_pin_sel_blks_ + static_cast<size_t>(m) * static_cast<size_t>(k_top);
            int32_t*        dst_m = h_pin_sel_t1_slots_ + static_cast<size_t>(m) * static_cast<size_t>(k_top);
            for (int32_t bi = 0; bi < n_sel_m; ++bi) {
                const uint32_t bid = src_m[bi];
                auto it = std::lower_bound(gathered.block_ids.begin(), gathered.block_ids.end(), bid);
                int32_t slot = -1;
                if (it != gathered.block_ids.end() && *it == bid) {
                    slot = gathered.t1_slots[static_cast<size_t>(it - gathered.block_ids.begin())];
                } else {
                    slot = tiered_kv_.block_meta(slot_id, il, bid).t1_slot;
                }
                if (slot < 0) {
                    err = "Wave2B QSA selected block missing from Tier-1 VRAM at blk." + std::to_string(il) +
                          " block=" + std::to_string(bid);
                    return false;
                }
                dst_m[bi] = slot;
            }
        }
        if (!cuda_.h2d_async(d_qsa_sel_t1_slots_, h_pin_sel_t1_slots_,
                             static_cast<size_t>(M) * static_cast<size_t>(k_top) * sizeof(int32_t))) {
            err = "Wave2B QSA sparse T1 slot H2D failed at blk." + std::to_string(il);
            return false;
        }
    }
    } // end if (!used_gpu_direct)

    const double ta0 = now_ms();
    const int32_t tail_blk_id  = static_cast<int32_t>(base_pos >> 2);
    const int32_t last_blk_id  = static_cast<int32_t>((base_pos + static_cast<uint32_t>(M) - 1u) >> 2);
    const int32_t tail_t1_slot = used_gpu_direct ? dir_s0
                                                 : tiered_kv_.block_meta(slot_id, il, static_cast<uint32_t>(tail_blk_id)).t1_slot;
    const int32_t tail_t1_slot_next =
        (last_blk_id > tail_blk_id)
            ? (used_gpu_direct ? dir_s1 : tiered_kv_.block_meta(slot_id, il, static_cast<uint32_t>(last_blk_id)).t1_slot)
            : -1;
    if (tail_t1_slot < 0 || (last_blk_id > tail_blk_id && tail_t1_slot_next < 0)) {
        err = "Wave2B QSA active tail block missing from Tier-1 VRAM at blk." + std::to_string(il) +
              " base_pos=" + std::to_string(base_pos);
        return false;
    }

    const int32_t n_splits = (max_complete_blocks > 64) ? 8 : 1;
    bool ok_attn = cuda_.launch_qsa_sparse_gqa_f16(
        d_qsa_q_cur_, d_qsa_q_gate_, tiered_kv_.t1_vram_pool_base(),
        d_qsa_sel_blks_, (!used_gpu_direct && max_complete_blocks > 0) ? d_qsa_sel_t1_slots_ : 0ULL, d_qsa_n_sel_,
        used_gpu_direct ? d_direct_map : 0ULL, tail_blk_id, tail_t1_slot, tail_t1_slot_next,
        static_cast<int32_t>(base_pos), k_top, n_splits, /*kv_layout_mode=*/0,
        d_qsa_attn_out_, d_qsa_split_scratch_, M);
    if (ok_attn && n_splits > 1) {
        ok_attn = cuda_.launch_qsa_split_kv_merge(d_qsa_split_scratch_, d_qsa_q_gate_, d_qsa_attn_out_, n_splits, M);
    }
    if (!ok_attn) {
        err = "Wave2B QSA GPU sparse GQA failed at blk." + std::to_string(il);
        return false;
    }
    auto record_qsa_post = [&]() -> bool {
        const bool ok_out =
            (lw.attn_output.is_soa && cuda_.supports_soa_splitk(lw.attn_output.desc.type) && d_splitk_buf0_ != 0
                 ? (cuda_.launch_soa_gemm_splitk(lw.attn_output.desc.type, lw.attn_output.d_ptr, d_qsa_attn_out_, d_splitk_buf0_, 4096, n_embd, M, /*split_k=*/4, /*warps=*/2u) &&
                    cuda_.launch_splitk_reduce(d_splitk_buf0_, d_block_out_, n_embd, /*split_k=*/4, M))
                 : (lw.attn_output.is_soa
                        ? cuda_.launch_soa_gemm(lw.attn_output.desc.type, lw.attn_output.d_ptr, d_qsa_attn_out_, d_block_out_, 4096, n_embd, M)
                        : cuda_.launch_matmul(lw.attn_output.desc.type,   lw.attn_output.d_ptr, d_qsa_attn_out_, d_block_out_, 4096, n_embd, M))) &&
            cuda_.launch_hc_post_add_rmsnorm(d_res_target, d_block_out_, d_hc_inj_attn_,
                                             lw.hc_ffn_norm.d_ptr, d_hc_xn_, n_embd, hc, M, cfg_.rms_norm_eps);
        if (!ok_out) {
            err = "Wave2B QSA GPU attn_output/hc_post failed at blk." + std::to_string(il);
            return false;
        }
        if (!run_hc_from_xn_fused_gpu(lw.hc_ffn_down_inject, lw.hc_ffn_up, d_hc_xn_, d_mixed_, d_hc_inj_ffn_, M, err)) {
            return false;
        }
        return record_moe_tail_batch_wave2(il, M, /*use_doorbell=*/true, /*fuse_next_rmsnorm=*/false, 0, err);
    };
    bool ok_post = false;
    if (graph_bank_.is_enabled()) {
        const GraphSegmentKey gkey{GraphSegmentKind::ATTN_QSA_POST, static_cast<int32_t>(il), M, 1u};
        ok_post = graph_bank_.run_or_capture(gkey, "qsa_post_m" + std::to_string(M) + "_L" + std::to_string(il), record_qsa_post, nullptr, err);
    } else {
        ok_post = record_qsa_post();
    }
    st.t_qsa_attn_ms += (now_ms() - ta0);
    return ok_post;
}

bool Qwen4Engine::run_output_head_batch_wave2(const WeightTensor& w_norm,
                                              const WeightTensor& w_down,
                                              const WeightTensor& w_up,
                                              CUdeviceptr_t d_res_hc,
                                              int32_t M,
                                              int32_t* greedy_toks_out,
                                              std::string& err) {
    if (M <= 0 || M > MAX_DECODE_M || !greedy_toks_out || !output_weight_.is_soa) {
        err = "Invalid arguments to run_output_head_batch_wave2";
        return false;
    }
    const int32_t n_embd  = static_cast<int32_t>(cfg_.n_embd);
    const int32_t n_vocab = static_cast<int32_t>(cfg_.n_vocab);
    const bool is_trunk_head = (&w_norm == &output_hc_norm_);
    const CUdeviceptr_t expected_res_hc = is_trunk_head ? d_res_hc_ : d_mtp_res_hc_;

    // Wave 6: Capture batched HC Head Mix + sliced Q6_K + argmax finalize into 1 static CUDA Graph launch!
    auto record_head_batch = [&]() -> bool {
        if (!run_hc_mix_fused_gpu(w_norm, w_down, w_up, d_res_hc, d_mixed_, 0, M, err)) {
            return false;
        }
        // Spec §1.5 WDDM anti-preemption slicing: chunk M into tiles of <= 4 (4 slices for step >= 2, 2 slices for step == 1)
        const int32_t total_strips = (n_vocab + 31) / 32;
        for (int32_t m0 = 0; m0 < M; m0 += 4) {
            const int32_t step     = std::min<int32_t>(4, M - m0);
            const int32_t n_slices = (step >= 2) ? 4 : 2;
            int32_t slice_start[4] = {}, slice_cnt[4] = {};
            int32_t total_blks = 0;
            for (int32_t s = 0; s < n_slices; ++s) {
                const int32_t beg = (total_strips * s) / n_slices;
                const int32_t end = (total_strips * (s + 1)) / n_slices;
                slice_start[s] = beg;
                slice_cnt[s]   = end - beg;
                total_blks    += (slice_cnt[s] + 3) / 4;
            }

            int32_t blk_off = 0;
            const CUdeviceptr_t d_mix_m0 = d_mixed_ + static_cast<uint64_t>(m0) * static_cast<uint64_t>(n_embd) * sizeof(float);
            for (int32_t s = 0; s < n_slices; ++s) {
                uint32_t gx = 0;
                if (!cuda_.launch_output_sliced_q6k(output_weight_.d_ptr, d_mix_m0, 0, n_embd, n_vocab,
                                                    slice_start[s], slice_cnt[s], 0, d_out_blk_val_, d_out_blk_id_,
                                                    total_blks, blk_off, step, &gx)) {
                    err = "Wave2B sliced Q6_K batched greedy launch failed on slice " + std::to_string(s);
                    return false;
                }
                blk_off += static_cast<int32_t>(gx);
            }

            if (!cuda_.launch_output_argmax_finalize(d_out_blk_val_, d_out_blk_id_, total_blks, step,
                                                     d_out_argmax_tok_ + static_cast<uint64_t>(m0) * sizeof(int32_t),
                                                     d_y_buf_          + static_cast<uint64_t>(m0) * sizeof(float))) {
                err = "Wave2B batched output argmax finalize launch failed";
                return false;
            }
        }
        return true;
    };
    const bool ok_head = (graph_bank_.is_enabled() && d_res_hc == expected_res_hc)
                             ? graph_bank_.run_or_capture(
                                   GraphSegmentKey{GraphSegmentKind::HEAD_SLICE, is_trunk_head ? 0 : 1, M, 1u},
                                   (is_trunk_head ? "head_trunk_batch_m" : "head_mtp_batch_m") + std::to_string(M),
                                   record_head_batch, nullptr, err)
                             : record_head_batch();
    if (!ok_head) return false;

    if (!cuda_.d2h_async(&h_pin_argmax_tok_[0],  d_out_argmax_tok_, static_cast<size_t>(M) * sizeof(int32_t)) ||
        !cuda_.d2h_async(&h_pin_argmax_tok_[8],  d_timeout_flag_,   sizeof(uint32_t)) ||
        !cuda_.d2h_async(&h_pin_argmax_tok_[16], d_y_buf_,          static_cast<size_t>(M) * sizeof(float)) ||
        (is_trunk_head && opts_.dynamic_promote && d_session_top_ids_ && h_pin_session_top_ids_ &&
         !cuda_.d2h_async(h_pin_session_top_ids_, d_session_top_ids_,
                          static_cast<size_t>(cfg_.n_layer()) * MAX_DECODE_M * 8u * sizeof(int32_t))) ||
        !cuda_.sync()) {
        err = "Wave2B batched output argmax finalize/D2H failed";
        return false;
    }
    if (active_qsa_fetch_layer_ >= 0) {
        const uint32_t n_rel = std::max<uint32_t>(1u, tiered_kv_.max_slots());
        for (uint32_t rs = 0; rs < n_rel; ++rs) {
            tiered_kv_.release_fetch_pins(rs, static_cast<uint32_t>(active_qsa_fetch_layer_));
        }
        active_qsa_fetch_layer_ = -1;
    }
    if (h_pin_argmax_tok_[8] != 0) {
        cuda_.memset_zero(d_timeout_flag_, sizeof(uint32_t));
        err = "DOORBELL_TIMEOUT: GPU doorbell wait exceeded timeout_cycles in Wave2B batched verify";
        return false;
    }
    for (int32_t m = 0; m < M; ++m) {
        float best_val = 0.0f;
        std::memcpy(&best_val, &h_pin_argmax_tok_[16 + m], sizeof(float));
        const int32_t best_id = h_pin_argmax_tok_[m];
        if (!std::isfinite(best_val) || best_id < 0 || best_id >= n_vocab) {
            err = "GATE_VETO_NONFINITE: non-finite or out-of-range Wave2B batched greedy argmax logit";
            return false;
        }
        greedy_toks_out[m] = best_id;
    }
    return true;
}

bool Qwen4Engine::run_output_head_batch_logits_wave2(const WeightTensor& w_norm,
                                                     const WeightTensor& w_down,
                                                     const WeightTensor& w_up,
                                                     CUdeviceptr_t d_res_hc,
                                                     int32_t M,
                                                     std::vector<float>& logits_batch_out,
                                                     std::string& err) {
    if (M <= 0 || M > MAX_DECODE_M || !output_weight_.is_soa || d_pf_mixed_ == 0) {
        err = "Invalid arguments/state to run_output_head_batch_logits_wave2";
        return false;
    }
    const int32_t n_embd  = static_cast<int32_t>(cfg_.n_embd);
    const int32_t n_vocab = static_cast<int32_t>(cfg_.n_vocab);
    if (static_cast<size_t>(pf_chunk_c_) * static_cast<size_t>(n_embd) < static_cast<size_t>(M) * static_cast<size_t>(n_vocab)) {
        err = "Prefill scratch buffer too small for batched full-vocab logits";
        return false;
    }
    const bool is_trunk_head = (&w_norm == &output_hc_norm_);
    const CUdeviceptr_t expected_res_hc = is_trunk_head ? d_res_hc_ : d_mtp_res_hc_;

    // Reuse idle d_pf_mixed_ (0 extra VRAM!) + sealed WDDM-safe 4-slice q4_output_sliced_q6k_m{1..4}!
    auto record_head_logits_batch = [&]() -> bool {
        if (!run_hc_mix_fused_gpu(w_norm, w_down, w_up, d_res_hc, d_mixed_, 0, M, err)) {
            return false;
        }
        const int32_t total_strips = (n_vocab + 31) / 32;
        for (int32_t m0 = 0; m0 < M; m0 += 4) {
            const int32_t step     = std::min<int32_t>(4, M - m0);
            const int32_t n_slices = (step >= 2) ? 4 : 2;
            const CUdeviceptr_t d_mix_m0 = d_mixed_    + static_cast<uint64_t>(m0) * static_cast<uint64_t>(n_embd)  * sizeof(float);
            const CUdeviceptr_t d_y_m0   = d_pf_mixed_ + static_cast<uint64_t>(m0) * static_cast<uint64_t>(n_vocab) * sizeof(float);
            for (int32_t s = 0; s < n_slices; ++s) {
                const int32_t beg = (total_strips * s) / n_slices;
                const int32_t end = (total_strips * (s + 1)) / n_slices;
                if (!cuda_.launch_output_sliced_q6k(output_weight_.d_ptr, d_mix_m0, d_y_m0, n_embd, n_vocab,
                                                    beg, end - beg, 0, 0, 0, 0, 0, step)) {
                    err = "Prod batched full-logits sliced Q6_K launch failed on slice " + std::to_string(s);
                    return false;
                }
            }
        }
        return true;
    };
    const bool ok_head = (graph_bank_.is_enabled() && d_res_hc == expected_res_hc)
                             ? graph_bank_.run_or_capture(
                                   GraphSegmentKey{GraphSegmentKind::HEAD_SLICE, is_trunk_head ? 2 : 3, M, 1u},
                                   (is_trunk_head ? "head_trunk_logits_m" : "head_mtp_logits_m") + std::to_string(M),
                                   record_head_logits_batch, nullptr, err)
                             : record_head_logits_batch();
    if (!ok_head) return false;

    logits_batch_out.resize(static_cast<size_t>(M) * static_cast<size_t>(n_vocab));
    if (!cuda_.d2h_async(logits_batch_out.data(), d_pf_mixed_, logits_batch_out.size() * sizeof(float)) ||
        !cuda_.d2h_async(&h_pin_argmax_tok_[8], d_timeout_flag_, sizeof(uint32_t)) ||
        (is_trunk_head && opts_.dynamic_promote && d_session_top_ids_ && h_pin_session_top_ids_ &&
         !cuda_.d2h_async(h_pin_session_top_ids_, d_session_top_ids_,
                          static_cast<size_t>(cfg_.n_layer()) * MAX_DECODE_M * 8u * sizeof(int32_t))) ||
        !cuda_.sync()) {
        err = "Prod batched full-logits output head D2H failed";
        return false;
    }
    if (active_qsa_fetch_layer_ >= 0) {
        const uint32_t n_rel = std::max<uint32_t>(1u, tiered_kv_.max_slots());
        for (uint32_t rs = 0; rs < n_rel; ++rs) {
            tiered_kv_.release_fetch_pins(rs, static_cast<uint32_t>(active_qsa_fetch_layer_));
        }
        active_qsa_fetch_layer_ = -1;
    }
    if (h_pin_argmax_tok_[8] != 0) {
        cuda_.memset_zero(d_timeout_flag_, sizeof(uint32_t));
        err = "DOORBELL_TIMEOUT: GPU doorbell wait exceeded timeout_cycles in batched stochastic verify";
        return false;
    }
    if (!all_finite(logits_batch_out.data(), logits_batch_out.size())) {
        err = "GATE_VETO_NONFINITE: NaN/Inf detected in batched stochastic verify logits";
        return false;
    }
    return true;
}

bool Qwen4Engine::forward_trunk_verify_batch_wave2(const int32_t* tokens, int32_t M, uint32_t base_pos, uint32_t slot_id,
                                                   int32_t* greedy_toks_out, std::vector<float>* h_all_out,
                                                   StageTimings& st, std::string& err,
                                                   std::vector<float>* logits_batch_out) {
    err.clear();
    if (!loaded_ || !wave1_fast_active_ || M <= 0 || M > MAX_DECODE_M || !tokens ||
        (!greedy_toks_out && !logits_batch_out)) {
        err = "Invalid state/arguments for forward_trunk_verify_batch_wave2";
        return false;
    }
    for (int32_t m = 0; m < M; ++m) {
        if (tokens[m] < 0 || static_cast<uint32_t>(tokens[m]) >= cfg_.n_vocab) {
            err = "Batch verify token ID out of range: " + std::to_string(tokens[m]);
            return false;
        }
    }

    const uint32_t n_embd  = cfg_.n_embd;   // 2048
    const uint32_t hc      = cfg_.hc_count; // 4
    const uint32_t hc_dim  = cfg_.hc_dim(); // 8192
    const uint32_t n_trunk = cfg_.n_layer();
    const bool use_graphs  = graph_bank_.is_enabled();

    // 1. Fire async QD=64 IOCP PLE N-gram prefetch for all M sequential tokens BEFORE Layer 0!
    //    NOTE: Does NOT push to token_history here — caller pushes only the accepted prefix [0..n_accepted-1]!
    const int32_t prev1 = tiered_kv_.prev_token(slot_id, 1);
    const int32_t prev2 = tiered_kv_.prev_token(slot_id, 2);
    int32_t ple_rows[MAX_DECODE_M * Qwen4Config::MAX_PLE_HEADS] = {};
    const bool use_ple = cfg_.has_ple && ple_.is_open();
    const PleStats ple_before = use_ple ? ple_.stats() : PleStats{};
    const size_t total_ple_rows = static_cast<size_t>(M) * cfg_.ple_n_heads;
    if (use_ple) {
        compute_ple_row_indices_sequential(cfg_, tokens, static_cast<size_t>(M), prev1, prev2, ple_rows);
        if (!ple_.prefetch_async(ple_rows, total_ple_rows, err)) return false;
    }

    // 2. Dequantize M embeddings -> H2D -> broadcast each token to 4 HC streams [M, 8192]
    float emb_batch[MAX_DECODE_M * 2048];
    if (!lookup_tok_embd_f32(tokens, static_cast<size_t>(M), emb_batch, err)) return false;
    if (!cuda_.h2d_async(d_emb_buf_, emb_batch, static_cast<size_t>(M) * n_embd * sizeof(float))) {
        err = "Wave2B batched embedding H2D failed";
        return false;
    }
    for (int32_t m = 0; m < M; ++m) {
        if (!cuda_.launch_broadcast_hc(d_emb_buf_ + static_cast<size_t>(m) * n_embd * sizeof(float),
                                       d_res_hc_  + static_cast<size_t>(m) * hc_dim * sizeof(float),
                                       static_cast<int32_t>(n_embd), static_cast<int32_t>(hc))) {
            err = "Wave2B batched broadcast_hc failed";
            return false;
        }
    }

    // 3. Batched GDN super-segment executor with Option A read-only state (write_state=0) + Static CUDA Graphs!
    auto run_gdn_segment_batch = [&](int32_t seg_id, uint32_t l_start, uint32_t l_end) -> bool {
        const double tg0 = now_ms();
        if (use_graphs && slot_id == 0) {
            GraphSegmentKey key{};
            key.kind           = GraphSegmentKind::SUPER_SEGMENT;
            key.layer_or_slice = seg_id;
            key.batch_m        = M;
            key.variant        = 1; // Option A read-only verify variant
            const bool ok = graph_bank_.run_or_capture(
                key, "gdn_optA_m" + std::to_string(M) + "_seg_" + std::to_string(seg_id),
                [&]() -> bool {
                    for (uint32_t il = l_start; il <= l_end; ++il) {
                        const bool skip_norm = (il > l_start);
                        const bool fuse_next = (il < l_end);
                        const CUdeviceptr_t d_nw = fuse_next ? layers_[il + 1].hc_attn_norm.d_ptr : 0ULL;
                        if (!record_gdn_moe_layer_batch_wave2(il, slot_id, M, /*write_state=*/false,
                                                              skip_norm, fuse_next, d_nw, err)) {
                            return false;
                        }
                    }
                    return true;
                },
                nullptr, err);
            st.t_gdn_ms += (now_ms() - tg0);
            return ok;
        }
        for (uint32_t il = l_start; il <= l_end; ++il) {
            const bool skip_norm = (il > l_start);
            const bool fuse_next = (il < l_end);
            const CUdeviceptr_t d_nw = fuse_next ? layers_[il + 1].hc_attn_norm.d_ptr : 0ULL;
            if (!record_gdn_moe_layer_batch_wave2(il, slot_id, M, /*write_state=*/false,
                                                  skip_norm, fuse_next, d_nw, err)) {
                return false;
            }
        }
        st.t_gdn_ms += (now_ms() - tg0);
        return true;
    };

    // 4. Execute all 40 trunk layers in batched Option A verify mode
    int32_t seg_counter = 0;
    uint32_t il = 0;
    while (il < n_trunk) {
        if (layers_[il].has_ple && use_ple) {
            const LayerWeights& lw = layers_[il];
            float ple_emb_batch[MAX_DECODE_M * 2048];
            const double wait_before = ple_.stats().io_wait_ms;
            if (!ple_.wait_and_gather_f32(ple_rows, total_ple_rows, ple_emb_batch, err)) return false;
            st.ngram_io_wait_ms += (ple_.stats().io_wait_ms - wait_before);

            const double tp0 = now_ms();
            const bool ok_ple =
                cuda_.h2d_async(d_emb_buf_, ple_emb_batch, static_cast<size_t>(M) * n_embd * sizeof(float)) &&
                (lw.ple_key.is_soa
                     ? cuda_.launch_soa_gemm(lw.ple_key.desc.type, lw.ple_key.d_ptr, d_emb_buf_, d_ple_key_, n_embd, hc_dim, M)
                     : cuda_.launch_matmul(lw.ple_key.desc.type,   lw.ple_key.d_ptr, d_emb_buf_, d_ple_key_, n_embd, hc_dim, M)) &&
                (lw.ple_value.is_soa
                     ? cuda_.launch_soa_gemm(lw.ple_value.desc.type, lw.ple_value.d_ptr, d_emb_buf_, d_ple_val_, n_embd, n_embd, M)
                     : cuda_.launch_matmul(lw.ple_value.desc.type,   lw.ple_value.d_ptr, d_emb_buf_, d_ple_val_, n_embd, n_embd, M)) &&
                cuda_.launch_ple_inject_fused(d_res_hc_, d_ple_key_, d_ple_val_,
                                              lw.ple_norm_key.d_ptr, lw.ple_norm_query.d_ptr,
                                              lw.ple_norm_conv.d_ptr, lw.d_ple_conv1d_f32,
                                              d_ple_hist_slots_[slot_id], d_pend_ple_norm_g_,
                                              /*d_conv_probe=*/0ULL,
                                              /*B=*/M, /*write_state=*/0, cfg_.rms_norm_eps);
            if (!ok_ple) {
                err = "Wave2B batched GPU PLE injection failed at blk." + std::to_string(il);
                return false;
            }
            st.t_ple_compute_ms += (now_ms() - tp0);
        }

        if (layers_[il].is_recurrent) {
            uint32_t l_end = il;
            while (l_end + 1 < n_trunk && layers_[l_end + 1].is_recurrent && !(layers_[l_end + 1].has_ple && use_ple)) {
                ++l_end;
            }
            if (!run_gdn_segment_batch(seg_counter++, il, l_end)) return false;
            il = l_end + 1;
        } else {
            if (!run_qsa_layer_batch_wave2(il, slot_id, base_pos, M, st, err)) return false;
            ++il;
        }
    }

    // 5. Async D2H all M hidden states [M, 8192] (rides for FREE on output head sync!)
    if (h_all_out) {
        h_all_out->resize(static_cast<size_t>(M) * hc_dim);
        if (!cuda_.d2h_async(h_all_out->data(), d_res_hc_, static_cast<size_t>(M) * hc_dim * sizeof(float))) {
            err = "Wave2B batched h_nextn D2H failed";
            return false;
        }
    }

    // 6. FULL 248,320-vocab 4-slice Q6_K GPU greedy argmax OR full-vocab batched logits (lossless stochastic MTP!)
    {
        const double tl0 = now_ms();
        if (logits_batch_out != nullptr) {
            if (!run_output_head_batch_logits_wave2(output_hc_norm_, output_hc_down_, output_hc_up_,
                                                    d_res_hc_, M, *logits_batch_out, err)) {
                return false;
            }
        } else {
            if (!run_output_head_batch_wave2(output_hc_norm_, output_hc_down_, output_hc_up_,
                                             d_res_hc_, M, greedy_toks_out, err)) {
                return false;
            }
        }
        st.t_lm_head_ms += (now_ms() - tl0);
    }

    if (use_ple) {
        const PleStats& ps = ple_.stats();
        st.ngram_lookups     += (ps.total_lookups - ple_before.total_lookups);
        st.ngram_cache_hits  += (ps.cache_hits    - ple_before.cache_hits);
        st.ngram_nvme_reads  += (ps.nvme_reads    - ple_before.nvme_reads);
        st.ngram_nvme_bytes  += (ps.nvme_bytes    - ple_before.nvme_bytes);
        st.ngram_total_io_ms += (ps.total_io_ms   - ple_before.total_io_ms);
    }

    dump_step_counter_ += static_cast<uint32_t>(M);
    return true;
}

bool Qwen4Engine::commit_option_a_replay_wave2(uint32_t slot_id, uint32_t n_accepted, std::string& err) {
    return commit_option_a_replay_offset_wave2(slot_id, 0, n_accepted, err);
}

bool Qwen4Engine::commit_option_a_replay_offset_wave2(uint32_t slot_id, int32_t m_offset, uint32_t n_accepted, std::string& err) {
    if (n_accepted == 0) return true;
    if (slot_id >= d_gdn_S_all_.size() || slot_id >= d_ple_hist_slots_.size() ||
        m_offset < 0 || static_cast<uint32_t>(m_offset) + n_accepted > static_cast<uint32_t>(MAX_DECODE_M)) {
        err = "Invalid slot_id or m_offset in commit_option_a_replay_offset_wave2";
        return false;
    }
    const size_t mo = static_cast<size_t>(m_offset);
    if (!cuda_.launch_gdn_commit_replay(d_gdn_S_all_[slot_id], d_gdn_conv_all_[slot_id],
                                        d_pend_k_all_    + mo * 16u * 128u * sizeof(float),
                                        d_pend_v_all_    + mo * 32u * 128u * sizeof(float),
                                        d_pend_g_all_    + mo * 32u * sizeof(float),
                                        d_pend_beta_all_ + mo * 32u * sizeof(float),
                                        d_pend_conv_all_ + mo * 8192u * sizeof(float),
                                        static_cast<int32_t>(n_gdn_layers_), MAX_DECODE_M,
                                        static_cast<int32_t>(n_accepted), 0ULL)) {
        err = "Wave2B/2C Option A GDN commit replay launch failed";
        return false;
    }
    if (cfg_.has_ple && ple_.is_open()) {
        if (!cuda_.launch_ple_commit_replay(d_ple_hist_slots_[slot_id],
                                            d_pend_ple_norm_g_ + mo * 8192u * sizeof(float),
                                            static_cast<int32_t>(n_accepted), 0ULL)) {
            err = "Wave2B/2C Option A PLE commit replay launch failed";
            return false;
        }
    }
    return true;
}

// ============================================================================
// Wave 2C: 2-Way Continuous-Batching Multi-Slot Batched Decode & Batched MTP
// ============================================================================

bool Qwen4Engine::record_gdn_moe_layer_multislot_wave2(uint32_t il, const uint32_t* slot_ids, const int32_t* slot_offs,
                                                       const int32_t* slot_lens, int32_t S, int32_t M_total,
                                                       bool write_state, bool skip_initial_rmsnorm, bool fuse_next_rmsnorm,
                                                       CUdeviceptr_t d_next_w_norm, std::string& err) {
    const LayerWeights& lw = layers_[il];
    const int32_t n_embd   = static_cast<int32_t>(cfg_.n_embd);
    const int32_t hc       = static_cast<int32_t>(cfg_.hc_count);
    const int32_t gidx     = (il < gdn_layer_to_idx_.size()) ? gdn_layer_to_idx_[il] : -1;
    if (gidx < 0 || S <= 0 || M_total <= 0 || M_total > MAX_DECODE_M) {
        err = "Invalid GDN layer/slots in record_gdn_moe_layer_multislot_wave2";
        return false;
    }

    if (skip_initial_rmsnorm) {
        if (!run_hc_from_xn_fused_gpu(lw.hc_attn_down_inject, lw.hc_attn_up, d_hc_xn_, d_mixed_, d_hc_inj_attn_, M_total, err)) {
            return false;
        }
    } else {
        if (!run_hc_mix_fused_gpu(lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                                  d_res_hc_, d_mixed_, d_hc_inj_attn_, M_total, err)) {
            return false;
        }
    }

    // Batched QKVZ & Beta/Alpha projections read layer weights ONCE for all S slots (M_total tokens)!
    bool ok_gdn =
        (lw.attn_qkv_gate.is_soa
             ? cuda_.launch_soa_gemm(lw.attn_qkv_gate.desc.type, lw.attn_qkv_gate.d_ptr, d_mixed_, d_qkvz_, n_embd, 12288, M_total)
             : cuda_.launch_matmul(lw.attn_qkv_gate.desc.type,   lw.attn_qkv_gate.d_ptr, d_mixed_, d_qkvz_, n_embd, 12288, M_total)) &&
        (lw.ssm_beta_alpha.is_soa
             ? cuda_.launch_soa_gemm(lw.ssm_beta_alpha.desc.type, lw.ssm_beta_alpha.d_ptr, d_mixed_, d_ba_, n_embd, 64, M_total)
             : cuda_.launch_matmul(lw.ssm_beta_alpha.desc.type,   lw.ssm_beta_alpha.d_ptr, d_mixed_, d_ba_, n_embd, 64, M_total));

    // Per-slot isolated GDN recurrence against each slot's own d_gdn_S_all_[sid] & d_gdn_conv_all_[sid]!
    const size_t gi = static_cast<size_t>(gidx);
    for (int32_t s = 0; s < S && ok_gdn; ++s) {
        const uint32_t sid = slot_ids[s];
        const size_t   off = static_cast<size_t>(slot_offs[s]);
        const int32_t  len = slot_lens[s];
        if (sid >= d_gdn_S_all_.size() || len <= 0) { ok_gdn = false; break; }
        const CUdeviceptr_t d_S    = d_gdn_S_all_[sid]    + gi * d_gdn_S_bytes_;
        const CUdeviceptr_t d_conv = d_gdn_conv_all_[sid] + gi * d_gdn_conv_bytes_;
        const CUdeviceptr_t d_pk   = write_state ? 0ULL : (d_pend_k_all_    + (gi * MAX_DECODE_M + off) * 16u * 128u * sizeof(float));
        const CUdeviceptr_t d_pv   = write_state ? 0ULL : (d_pend_v_all_    + (gi * MAX_DECODE_M + off) * 32u * 128u * sizeof(float));
        const CUdeviceptr_t d_pg   = write_state ? 0ULL : (d_pend_g_all_    + (gi * MAX_DECODE_M + off) * 32u * sizeof(float));
        const CUdeviceptr_t d_pb   = write_state ? 0ULL : (d_pend_beta_all_ + (gi * MAX_DECODE_M + off) * 32u * sizeof(float));
        const CUdeviceptr_t d_pc   = write_state ? 0ULL : (d_pend_conv_all_ + (gi * MAX_DECODE_M + off) * 8192u * sizeof(float));
        ok_gdn = cuda_.launch_gdn_step_fused(
            d_qkvz_    + off * 12288u * sizeof(float),
            d_ba_      + off * 64u * sizeof(float),
            lw.ssm_conv1d.d_ptr, lw.ssm_dt_bias.d_ptr, lw.ssm_a.d_ptr, lw.ssm_norm.d_ptr,
            d_S, d_conv,
            d_gdn_out_ + off * 4096u * sizeof(float),
            d_pk, d_pv, d_pg, d_pb, d_pc,
            /*B=*/len, /*qkvz_stride=*/12288, /*d_z_sep=*/0,
            write_state ? 1 : 0, cfg_.rms_norm_eps);
    }

    if (ok_gdn) {
        ok_gdn =
            ((M_total <= 4) && lw.ssm_out.is_soa && cuda_.supports_soa_splitk(lw.ssm_out.desc.type) && d_splitk_buf0_ != 0
                 ? (cuda_.launch_soa_gemm_splitk(lw.ssm_out.desc.type, lw.ssm_out.d_ptr, d_gdn_out_, d_splitk_buf0_, 4096, n_embd, M_total, /*split_k=*/4, /*warps=*/2u) &&
                    cuda_.launch_splitk_reduce(d_splitk_buf0_, d_block_out_, n_embd, /*split_k=*/4, M_total))
                 : (lw.ssm_out.is_soa
                        ? cuda_.launch_soa_gemm(lw.ssm_out.desc.type, lw.ssm_out.d_ptr, d_gdn_out_, d_block_out_, 4096, n_embd, M_total)
                        : cuda_.launch_matmul(lw.ssm_out.desc.type,   lw.ssm_out.d_ptr, d_gdn_out_, d_block_out_, 4096, n_embd, M_total))) &&
            cuda_.launch_hc_post_add_rmsnorm(d_res_hc_, d_block_out_, d_hc_inj_attn_,
                                             lw.hc_ffn_norm.d_ptr, d_hc_xn_, n_embd, hc, M_total, cfg_.rms_norm_eps);
    }
    if (!ok_gdn) {
        err = "Wave2C multi-slot GDN step failed at blk." + std::to_string(il);
        return false;
    }

    if (!run_hc_from_xn_fused_gpu(lw.hc_ffn_down_inject, lw.hc_ffn_up, d_hc_xn_, d_mixed_, d_hc_inj_ffn_, M_total, err)) {
        return false;
    }
    return record_moe_tail_batch_wave2(il, M_total, /*use_doorbell=*/true, fuse_next_rmsnorm, d_next_w_norm, err);
}

bool Qwen4Engine::run_qsa_layer_multislot_wave2(uint32_t il, const uint32_t* slot_ids, const int32_t* slot_offs,
                                                const int32_t* slot_lens, const uint32_t* base_pos, int32_t S, int32_t M_total,
                                                StageTimings** st_ptrs, std::string& err) {
    const LayerWeights& lw = layers_[il];
    const int32_t n_embd   = static_cast<int32_t>(cfg_.n_embd);
    const int32_t hc       = static_cast<int32_t>(cfg_.hc_count);
    const int32_t n_head   = static_cast<int32_t>(cfg_.n_head);
    const int32_t n_kv     = static_cast<int32_t>(cfg_.n_head_kv);
    const int32_t hd       = static_cast<int32_t>(cfg_.head_dim);
    const int32_t idx_hd   = static_cast<int32_t>(cfg_.indexer_head_dim);
    const int32_t idx_nh   = static_cast<int32_t>(cfg_.indexer_n_head);
    const int32_t k_top    = static_cast<int32_t>(cfg_.indexer_top_k / cfg_.indexer_kpool);
    const CUdeviceptr_t d_res_target = lw.is_mtp ? d_mtp_res_hc_ : d_res_hc_;

    const double ti0 = now_ms();

    // Batched Q/K/V/idx_k/idx_q projections read QSA weights ONCE across all S slots!
    bool need_any_sparse = false;
    bool all_slots_direct_eligible = lw.idx_k_norm.on_gpu && (cuda_.get_kernel("q4_indexer_append_k_f16") != nullptr);
    for (int32_t s = 0; s < S; ++s) {
        if (static_cast<int32_t>((base_pos[s] + static_cast<uint32_t>(slot_lens[s])) >> 2) > k_top) {
            need_any_sparse = true;
        }
        const uint32_t last_b = (base_pos[s] + static_cast<uint32_t>(slot_lens[s]) - 1u) >> 2;
        if (!tiered_kv_.is_layer_all_t1_resident(slot_ids[s], il) || (last_b >= qsa_t1_map_cap_) ||
            tiered_kv_.indexer_keys_device_ptr(slot_ids[s], il) == 0 ||
            tiered_kv_.indexer_tail_raw_device_ptr(slot_ids[s], il) == 0) {
            all_slots_direct_eligible = false;
        }
    }

    // Wave 6 (#150 Cut 2): Multi-slot T1-Resident Zero-Sync GPU-Direct Path (0 D2H, 0 H2D, 0 cuda_.sync()!)
    bool used_ms_direct = false;
    if (all_slots_direct_eligible) {
        int32_t dir_s0[2] = {-1, -1};
        int32_t dir_s1[2] = {-1, -1};
        CUdeviceptr_t dir_map[2] = {0ULL, 0ULL};
        bool ok_prep = true;
        for (int32_t s = 0; s < S; ++s) {
            bool all_res = false;
            const uint32_t fb = base_pos[s] >> 2;
            const uint32_t lb = (base_pos[s] + static_cast<uint32_t>(slot_lens[s]) - 1u) >> 2;
            if (!tiered_kv_.prepare_gpu_direct_kv_batch(slot_ids[s], il, base_pos[s], static_cast<uint32_t>(slot_lens[s]),
                                                        dir_s0[s], dir_s1[s], all_res, err)) {
                return false;
            }
            if (dir_s0[s] < 0 || !all_res ||
                !sync_qsa_direct_t1_map(slot_ids[s], il, fb, dir_s0[s], lb, dir_s1[s],
                                        /*catchup_pin_bank=*/false, dir_map[s], err)) {
                ok_prep = false;
                break;
            }
        }
        if (ok_prep) {
            if (!run_qsa_pre_proj_graph(il, M_total, need_any_sparse, d_res_target, err)) return false;
            for (int32_t s = 0; s < S; ++s) {
                const uint32_t sid    = slot_ids[s];
                const size_t   off    = static_cast<size_t>(slot_offs[s]);
                const int32_t  len    = slot_lens[s];
                const uint32_t bp     = base_pos[s];
                const int32_t  max_cb = static_cast<int32_t>((bp + static_cast<uint32_t>(len)) >> 2);
                const bool     is_sp  = (max_cb > k_top);
                const CUdeviceptr_t d_k_pool = tiered_kv_.indexer_keys_device_ptr(sid, il);
                const CUdeviceptr_t d_tail_r = tiered_kv_.indexer_tail_raw_device_ptr(sid, il);
                const CUdeviceptr_t d_rec_r  = tiered_kv_.indexer_recent_raw_device_ptr(sid, il);
                const int32_t tail_blk_id    = static_cast<int32_t>(bp >> 2);
                const int32_t last_blk_id    = static_cast<int32_t>((bp + static_cast<uint32_t>(len) - 1u) >> 2);
                const int32_t tail_t1_next   = (last_blk_id > tail_blk_id) ? dir_s1[s] : -1;
                const int32_t n_splits       = (max_cb > 64) ? 8 : 1;

                bool ok_s =
                    cuda_.launch_indexer_append_k_f16(d_qsa_idx_k_ + off * static_cast<size_t>(idx_hd) * sizeof(float),
                                                      lw.idx_k_norm.d_ptr, d_tail_r, d_rec_r, d_k_pool,
                                                      static_cast<int32_t>(bp), len,
                                                      static_cast<int32_t>(cfg_.rope_n_rot),
                                                      cfg_.rope_freq_base, cfg_.rms_norm_eps) &&
                    (!is_sp ||
                     (cuda_.launch_imrope_rmsnorm_heads(d_qsa_idx_q_ + off * 512u * sizeof(float),
                                                        lw.idx_q_norm.d_ptr, idx_nh, idx_hd,
                                                        static_cast<int32_t>(bp), static_cast<int32_t>(cfg_.rope_n_rot),
                                                        cfg_.rope_freq_base, cfg_.rms_norm_eps, len) &&
                      cuda_.launch_qsa_indexer_score_f16(d_qsa_idx_q_ + off * 512u * sizeof(float),
                                                         d_k_pool, d_qsa_scores_, static_cast<int32_t>(bp), max_cb, len))) &&
                    cuda_.launch_qsa_indexer_topk_fused(d_qsa_scores_, static_cast<int32_t>(bp), max_cb, k_top, len,
                                                        d_qsa_sel_blks_ + off * static_cast<size_t>(k_top) * sizeof(uint32_t),
                                                        d_qsa_n_sel_    + off * sizeof(int32_t)) &&
                    cuda_.launch_imrope_qknorm_fused(
                        d_qsa_q_full_ + off * 8192u * sizeof(float),
                        d_qsa_k_      + off * 512u * sizeof(float),
                        d_qsa_v_      + off * 512u * sizeof(float),
                        lw.attn_q_norm.d_ptr, lw.attn_k_norm.d_ptr,
                        d_qsa_q_cur_  + off * 4096u * sizeof(float),
                        d_qsa_q_gate_ + off * 4096u * sizeof(float),
                        d_qsa_k_cur_  + off * 512u * sizeof(float),
                        tiered_kv_.t1_vram_pool_base(), dir_map[s], 0, n_head, n_kv, hd, static_cast<int32_t>(bp),
                        static_cast<int32_t>(cfg_.rope_n_rot), cfg_.rope_freq_base, cfg_.rms_norm_eps, len) &&
                    cuda_.launch_qsa_sparse_gqa_f16(
                        d_qsa_q_cur_  + off * 4096u * sizeof(float),
                        d_qsa_q_gate_ + off * 4096u * sizeof(float),
                        tiered_kv_.t1_vram_pool_base(),
                        d_qsa_sel_blks_ + off * static_cast<size_t>(k_top) * sizeof(uint32_t),
                        0ULL, d_qsa_n_sel_ + off * sizeof(int32_t),
                        dir_map[s], tail_blk_id, dir_s0[s], tail_t1_next,
                        static_cast<int32_t>(bp), k_top, n_splits, 0,
                        d_qsa_attn_out_ + off * 4096u * sizeof(float),
                        d_qsa_split_scratch_, len);
                if (ok_s && n_splits > 1) {
                    ok_s = cuda_.launch_qsa_split_kv_merge(d_qsa_split_scratch_,
                                                           d_qsa_q_gate_   + off * 4096u * sizeof(float),
                                                           d_qsa_attn_out_ + off * 4096u * sizeof(float),
                                                           n_splits, len);
                }
                if (!ok_s) {
                    err = "Wave 6 multi-slot QSA zero-sync GPU-direct failed at blk." + std::to_string(il);
                    return false;
                }
                if (!tiered_kv_.commit_gpu_direct_kv_batch(sid, il, bp, static_cast<uint32_t>(len), err)) {
                    return false;
                }
            }
            used_ms_direct = true;
        }
    }

    if (!used_ms_direct) {
    if (!run_hc_mix_fused_gpu(lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                              d_res_target, d_mixed_, d_hc_inj_attn_, M_total, err)) {
        return false;
    }
    bool ok_proj =
        (lw.idx_k_proj.is_soa
             ? cuda_.launch_soa_gemm(lw.idx_k_proj.desc.type, lw.idx_k_proj.d_ptr, d_mixed_, d_qsa_idx_k_, n_embd, idx_hd, M_total)
             : cuda_.launch_matmul(lw.idx_k_proj.desc.type,   lw.idx_k_proj.d_ptr, d_mixed_, d_qsa_idx_k_, n_embd, idx_hd, M_total)) &&
        (!need_any_sparse ||
         (lw.idx_q_proj.is_soa
              ? cuda_.launch_soa_gemm(lw.idx_q_proj.desc.type, lw.idx_q_proj.d_ptr, d_mixed_, d_qsa_idx_q_, n_embd, idx_nh * idx_hd, M_total)
              : cuda_.launch_matmul(lw.idx_q_proj.desc.type,   lw.idx_q_proj.d_ptr, d_mixed_, d_qsa_idx_q_, n_embd, idx_nh * idx_hd, M_total))) &&
        (lw.attn_q.is_soa
             ? cuda_.launch_soa_gemm(lw.attn_q.desc.type, lw.attn_q.d_ptr, d_mixed_, d_qsa_q_full_, n_embd, 8192, M_total)
             : cuda_.launch_matmul(lw.attn_q.desc.type,   lw.attn_q.d_ptr, d_mixed_, d_qsa_q_full_, n_embd, 8192, M_total)) &&
        (lw.attn_k.is_soa
             ? cuda_.launch_soa_gemm(lw.attn_k.desc.type, lw.attn_k.d_ptr, d_mixed_, d_qsa_k_, n_embd, 512, M_total)
             : cuda_.launch_matmul(lw.attn_k.desc.type,   lw.attn_k.d_ptr, d_mixed_, d_qsa_k_, n_embd, 512, M_total)) &&
        (lw.attn_v.is_soa
             ? cuda_.launch_soa_gemm(lw.attn_v.desc.type, lw.attn_v.d_ptr, d_mixed_, d_qsa_v_, n_embd, 512, M_total)
             : cuda_.launch_matmul(lw.attn_v.desc.type,   lw.attn_v.d_ptr, d_mixed_, d_qsa_v_, n_embd, 512, M_total));

    for (int32_t s = 0; s < S && ok_proj; ++s) {
        const size_t  off = static_cast<size_t>(slot_offs[s]);
        const int32_t len = slot_lens[s];
        const int32_t bp  = static_cast<int32_t>(base_pos[s]);
        if (need_any_sparse) {
            ok_proj = cuda_.launch_imrope_rmsnorm_heads(
                d_qsa_idx_q_ + off * 512u * sizeof(float), lw.idx_q_norm.d_ptr, idx_nh, idx_hd,
                bp, static_cast<int32_t>(cfg_.rope_n_rot), cfg_.rope_freq_base, cfg_.rms_norm_eps, len);
        }
        if (ok_proj) {
            ok_proj = cuda_.launch_imrope_qknorm_fused(
                d_qsa_q_full_ + off * 8192u * sizeof(float),
                d_qsa_k_      + off * 512u * sizeof(float),
                d_qsa_v_      + off * 512u * sizeof(float),
                lw.attn_q_norm.d_ptr, lw.attn_k_norm.d_ptr,
                d_qsa_q_cur_  + off * 4096u * sizeof(float),
                d_qsa_q_gate_ + off * 4096u * sizeof(float),
                d_qsa_k_cur_  + off * 512u * sizeof(float),
                0, 0, 0, n_head, n_kv, hd, bp,
                static_cast<int32_t>(cfg_.rope_n_rot), cfg_.rope_freq_base, cfg_.rms_norm_eps, len);
        }
    }
    if (!ok_proj ||
        !cuda_.d2h_async(h_pin_idx_k_, d_qsa_idx_k_, static_cast<size_t>(M_total) * static_cast<size_t>(idx_hd) * sizeof(float)) ||
        !cuda_.d2h_async(h_pin_k_cur_, d_qsa_k_cur_, static_cast<size_t>(M_total) * 512u * sizeof(float)) ||
        !cuda_.d2h_async(h_pin_v_cur_, d_qsa_v_,     static_cast<size_t>(M_total) * 512u * sizeof(float)) ||
        !cuda_.sync()) {
        err = "Wave2C multi-slot QSA projections failed at blk." + std::to_string(il);
        return false;
    }

    // Per-slot isolated TieredKvCache bulk write, Top-512 gather, and Sparse Flash-GQA!
    for (int32_t s = 0; s < S; ++s) {
        const uint32_t sid = slot_ids[s];
        const size_t   off = static_cast<size_t>(slot_offs[s]);
        const int32_t  len = slot_lens[s];
        const uint32_t bp  = base_pos[s];
        const int32_t  max_cb = static_cast<int32_t>((bp + static_cast<uint32_t>(len)) >> 2);
        const bool     is_sp  = (max_cb > k_top);

        if (!tiered_kv_.write_kv_and_indexer_batch(
                sid, il, bp, static_cast<uint32_t>(len),
                h_pin_k_cur_ + off * 512u, h_pin_v_cur_ + off * 512u,
                h_pin_idx_k_ + off * static_cast<size_t>(idx_hd), lw.idx_k_norm.host_f32(), err)) {
            return false;
        }

        GatheredTopBlocks gathered{};
        if (!is_sp) {
            if (!cuda_.launch_qsa_indexer_topk_fused(
                    d_qsa_scores_, static_cast<int32_t>(bp), max_cb, k_top, len,
                    d_qsa_sel_blks_ + off * static_cast<size_t>(k_top) * sizeof(uint32_t),
                    d_qsa_n_sel_    + off * sizeof(int32_t))) {
                err = "Wave2C multi-slot QSA short topk failed";
                return false;
            }
            if (max_cb > 0) {
                uint32_t seq_blks[512];
                for (int32_t b = 0; b < max_cb; ++b) seq_blks[b] = static_cast<uint32_t>(b);
                if (!tiered_kv_.begin_fetch_top512_async(sid, il, seq_blks, static_cast<size_t>(max_cb), err) ||
                    !tiered_kv_.wait_and_gather_top512(sid, il, gathered, err)) {
                    return false;
                }
                for (int32_t m = 0; m < len; ++m) {
                    const int32_t n_sel_m = static_cast<int32_t>((bp + static_cast<uint32_t>(m) + 1u) >> 2);
                    int32_t* dst_m = h_pin_sel_t1_slots_ + (off + static_cast<size_t>(m)) * static_cast<size_t>(k_top);
                    for (int32_t bi = 0; bi < n_sel_m; ++bi) dst_m[bi] = gathered.t1_slots[static_cast<size_t>(bi)];
                }
                if (!cuda_.h2d_async(d_qsa_sel_t1_slots_ + off * static_cast<size_t>(k_top) * sizeof(int32_t),
                                     h_pin_sel_t1_slots_ + off * static_cast<size_t>(k_top),
                                     static_cast<size_t>(len) * static_cast<size_t>(k_top) * sizeof(int32_t))) {
                    tiered_kv_.release_fetch_pins(sid, il);
                    err = "Wave2C multi-slot QSA short T1 slot H2D failed";
                    return false;
                }
            }
        } else {
            const CUdeviceptr_t d_k_pool = tiered_kv_.indexer_keys_device_ptr(sid, il);
            if (!d_k_pool ||
                !cuda_.launch_qsa_indexer_score_f16(d_qsa_idx_q_ + off * 512u * sizeof(float),
                                                    d_k_pool, d_qsa_scores_, static_cast<int32_t>(bp), max_cb, len) ||
                !cuda_.launch_qsa_indexer_topk_fused(d_qsa_scores_, static_cast<int32_t>(bp), max_cb, k_top, len,
                                                     d_qsa_sel_blks_ + off * static_cast<size_t>(k_top) * sizeof(uint32_t),
                                                     d_qsa_n_sel_    + off * sizeof(int32_t)) ||
                !cuda_.d2h_async(h_pin_sel_blks_ + off * static_cast<size_t>(k_top),
                                 d_qsa_sel_blks_ + off * static_cast<size_t>(k_top) * sizeof(uint32_t),
                                 static_cast<size_t>(len) * static_cast<size_t>(k_top) * sizeof(uint32_t)) ||
                !cuda_.d2h_async(h_pin_n_sel_ + off, d_qsa_n_sel_ + off * sizeof(int32_t),
                                 static_cast<size_t>(len) * sizeof(int32_t)) ||
                !cuda_.sync()) {
                err = "Wave2C multi-slot QSA sparse indexer score/topk failed";
                return false;
            }
            std::vector<uint32_t> fetch_blks;
            fetch_blks.reserve(static_cast<size_t>(len) * static_cast<size_t>(k_top));
            for (int32_t m = 0; m < len; ++m) {
                const int32_t ns = std::max<int32_t>(0, std::min<int32_t>(k_top, h_pin_n_sel_[off + static_cast<size_t>(m)]));
                const uint32_t* src_m = h_pin_sel_blks_ + (off + static_cast<size_t>(m)) * static_cast<size_t>(k_top);
                for (int32_t bi = 0; bi < ns; ++bi) {
                    if (tiered_kv_.block_tier(sid, il, src_m[bi]) != BlockTier::NONE) fetch_blks.push_back(src_m[bi]);
                }
            }
            std::sort(fetch_blks.begin(), fetch_blks.end());
            fetch_blks.erase(std::unique(fetch_blks.begin(), fetch_blks.end()), fetch_blks.end());
            if (!fetch_blks.empty()) {
                if (!tiered_kv_.begin_fetch_top512_async(sid, il, fetch_blks.data(), fetch_blks.size(), err) ||
                    !tiered_kv_.wait_and_gather_top512(sid, il, gathered, err)) {
                    return false;
                }
            }
            for (int32_t m = 0; m < len; ++m) {
                const int32_t ns = std::max<int32_t>(0, std::min<int32_t>(k_top, h_pin_n_sel_[off + static_cast<size_t>(m)]));
                const uint32_t* src_m = h_pin_sel_blks_ + (off + static_cast<size_t>(m)) * static_cast<size_t>(k_top);
                int32_t*        dst_m = h_pin_sel_t1_slots_ + (off + static_cast<size_t>(m)) * static_cast<size_t>(k_top);
                for (int32_t bi = 0; bi < ns; ++bi) {
                    const uint32_t bid = src_m[bi];
                    auto it = std::lower_bound(gathered.block_ids.begin(), gathered.block_ids.end(), bid);
                    int32_t sl = (it != gathered.block_ids.end() && *it == bid)
                                     ? gathered.t1_slots[static_cast<size_t>(it - gathered.block_ids.begin())]
                                     : tiered_kv_.block_meta(sid, il, bid).t1_slot;
                    if (sl < 0) {
                        tiered_kv_.release_fetch_pins(sid, il);
                        err = "Wave2C multi-slot QSA selected block missing from Tier-1";
                        return false;
                    }
                    dst_m[bi] = sl;
                }
            }
            if (!cuda_.h2d_async(d_qsa_sel_t1_slots_ + off * static_cast<size_t>(k_top) * sizeof(int32_t),
                                 h_pin_sel_t1_slots_ + off * static_cast<size_t>(k_top),
                                 static_cast<size_t>(len) * static_cast<size_t>(k_top) * sizeof(int32_t))) {
                tiered_kv_.release_fetch_pins(sid, il);
                err = "Wave2C multi-slot QSA sparse T1 slot H2D failed";
                return false;
            }
        }

        const int32_t tail_blk_id  = static_cast<int32_t>(bp >> 2);
        const int32_t last_blk_id  = static_cast<int32_t>((bp + static_cast<uint32_t>(len) - 1u) >> 2);
        const int32_t tail_t1_slot = tiered_kv_.block_meta(sid, il, static_cast<uint32_t>(tail_blk_id)).t1_slot;
        const int32_t tail_t1_next = (last_blk_id > tail_blk_id)
                                         ? tiered_kv_.block_meta(sid, il, static_cast<uint32_t>(last_blk_id)).t1_slot
                                         : -1;
        const int32_t n_splits = (max_cb > 64) ? 8 : 1;
        bool ok_a = cuda_.launch_qsa_sparse_gqa_f16(
            d_qsa_q_cur_  + off * 4096u * sizeof(float),
            d_qsa_q_gate_ + off * 4096u * sizeof(float),
            tiered_kv_.t1_vram_pool_base(),
            d_qsa_sel_blks_ + off * static_cast<size_t>(k_top) * sizeof(uint32_t),
            (max_cb > 0 ? (d_qsa_sel_t1_slots_ + off * static_cast<size_t>(k_top) * sizeof(int32_t)) : 0ULL),
            d_qsa_n_sel_ + off * sizeof(int32_t),
            0ULL, tail_blk_id, tail_t1_slot, tail_t1_next,
            static_cast<int32_t>(bp), k_top, n_splits, 0,
            d_qsa_attn_out_ + off * 4096u * sizeof(float),
            d_qsa_split_scratch_, len);
        if (ok_a && n_splits > 1) {
            ok_a = cuda_.launch_qsa_split_kv_merge(d_qsa_split_scratch_,
                                                   d_qsa_q_gate_   + off * 4096u * sizeof(float),
                                                   d_qsa_attn_out_ + off * 4096u * sizeof(float),
                                                   n_splits, len);
        }
        if (!ok_a) {
            tiered_kv_.release_fetch_pins(sid, il);
            err = "Wave2C multi-slot QSA sparse GQA failed at blk." + std::to_string(il);
            return false;
        }
        // Release pins cleanly on next sync; when S > 1 we only sync/release early if T1 pool is tight
        if (S > 1 && max_cb > 0) {
            if (tiered_kv_.t1_capacity_blocks() < 4096u) {
                cuda_.sync();
                tiered_kv_.release_fetch_pins(sid, il);
            } else {
                active_qsa_fetch_layer_ = static_cast<int32_t>(il);
            }
        } else if (max_cb > 0) {
            active_qsa_fetch_layer_ = static_cast<int32_t>(il);
        }
    }
    } // end if (!used_ms_direct)
    if (st_ptrs && st_ptrs[0]) st_ptrs[0]->t_qsa_indexer_ms += (now_ms() - ti0);

    // Batched attn_output + HC post-add/FFN-norm + HC FFN Mix + Batched MoE read weights ONCE for all S slots!
    const double ta0 = now_ms();
    auto record_ms_post = [&]() -> bool {
        const bool ok_out =
            ((M_total <= 4) && lw.attn_output.is_soa && cuda_.supports_soa_splitk(lw.attn_output.desc.type) && d_splitk_buf0_ != 0
                 ? (cuda_.launch_soa_gemm_splitk(lw.attn_output.desc.type, lw.attn_output.d_ptr, d_qsa_attn_out_, d_splitk_buf0_, 4096, n_embd, M_total, /*split_k=*/4, /*warps=*/2u) &&
                    cuda_.launch_splitk_reduce(d_splitk_buf0_, d_block_out_, n_embd, /*split_k=*/4, M_total))
                 : (lw.attn_output.is_soa
                        ? cuda_.launch_soa_gemm(lw.attn_output.desc.type, lw.attn_output.d_ptr, d_qsa_attn_out_, d_block_out_, 4096, n_embd, M_total)
                        : cuda_.launch_matmul(lw.attn_output.desc.type,   lw.attn_output.d_ptr, d_qsa_attn_out_, d_block_out_, 4096, n_embd, M_total))) &&
            cuda_.launch_hc_post_add_rmsnorm(d_res_target, d_block_out_, d_hc_inj_attn_,
                                             lw.hc_ffn_norm.d_ptr, d_hc_xn_, n_embd, hc, M_total, cfg_.rms_norm_eps);
        if (!ok_out) {
            err = "Wave2C multi-slot QSA attn_output failed at blk." + std::to_string(il);
            return false;
        }
        if (!run_hc_from_xn_fused_gpu(lw.hc_ffn_down_inject, lw.hc_ffn_up, d_hc_xn_, d_mixed_, d_hc_inj_ffn_, M_total, err)) {
            return false;
        }
        return record_moe_tail_batch_wave2(il, M_total, /*use_doorbell=*/true, /*fuse_next_rmsnorm=*/false, 0, err);
    };
    bool ok_post = false;
    if (graph_bank_.is_enabled()) {
        const GraphSegmentKey gkey{GraphSegmentKind::ATTN_QSA_POST, static_cast<int32_t>(il), M_total, 2u};
        ok_post = graph_bank_.run_or_capture(gkey, "qsa_post_ms_m" + std::to_string(M_total) + "_L" + std::to_string(il), record_ms_post, nullptr, err);
    } else {
        ok_post = record_ms_post();
    }
    if (st_ptrs && st_ptrs[0]) st_ptrs[0]->t_qsa_attn_ms += (now_ms() - ta0);
    return ok_post;
}

bool Qwen4Engine::forward_multislot_trunk_wave2(const uint32_t* slot_ids, const int32_t* const* seq_toks,
                                                const int32_t* seq_lens, const uint32_t* base_pos, int32_t S,
                                                bool write_state, int32_t* greedy_toks_out, std::vector<float>* h_all_out,
                                                StageTimings** st_ptrs, std::string& err) {
    err.clear();
    if (!loaded_ || !wave1_fast_active_ || S <= 0 || S > 2) {
        err = "Invalid state/S in forward_multislot_trunk_wave2";
        return false;
    }
    int32_t slot_offs[2] = {};
    int32_t M_total = 0;
    int32_t flat_toks[MAX_DECODE_M] = {};
    for (int32_t s = 0; s < S; ++s) {
        slot_offs[s] = M_total;
        for (int32_t k = 0; k < seq_lens[s]; ++k) {
            if (M_total >= MAX_DECODE_M) { err = "M_total exceeds MAX_DECODE_M"; return false; }
            flat_toks[M_total++] = seq_toks[s][k];
        }
    }

    const uint32_t n_embd  = cfg_.n_embd;
    const uint32_t hc      = cfg_.hc_count;
    const uint32_t hc_dim  = cfg_.hc_dim();
    const uint32_t n_trunk = cfg_.n_layer();

    // 1. Batched IOCP PLE prefetch across all S slots simultaneously!
    int32_t ple_rows[MAX_DECODE_M * Qwen4Config::MAX_PLE_HEADS] = {};
    const bool use_ple = cfg_.has_ple && ple_.is_open();
    const PleStats ple_before = use_ple ? ple_.stats() : PleStats{};
    const size_t total_ple_rows = static_cast<size_t>(M_total) * cfg_.ple_n_heads;
    if (use_ple) {
        for (int32_t s = 0; s < S; ++s) {
            const int32_t p1 = tiered_kv_.prev_token(slot_ids[s], 1);
            const int32_t p2 = tiered_kv_.prev_token(slot_ids[s], 2);
            compute_ple_row_indices_sequential(cfg_, seq_toks[s], static_cast<size_t>(seq_lens[s]), p1, p2,
                                               ple_rows + static_cast<size_t>(slot_offs[s]) * cfg_.ple_n_heads);
        }
        if (!ple_.prefetch_async(ple_rows, total_ple_rows, err)) return false;
    }

    // 2. Embeddings -> H2D -> broadcast to d_res_hc_ [M_total, 8192]
    float emb_batch[MAX_DECODE_M * 2048];
    if (!lookup_tok_embd_f32(flat_toks, static_cast<size_t>(M_total), emb_batch, err)) return false;
    if (!cuda_.h2d_async(d_emb_buf_, emb_batch, static_cast<size_t>(M_total) * n_embd * sizeof(float))) {
        err = "Wave2C multi-slot embedding H2D failed";
        return false;
    }
    for (int32_t m = 0; m < M_total; ++m) {
        if (!cuda_.launch_broadcast_hc(d_emb_buf_ + static_cast<size_t>(m) * n_embd * sizeof(float),
                                       d_res_hc_  + static_cast<size_t>(m) * hc_dim * sizeof(float),
                                       static_cast<int32_t>(n_embd), static_cast<int32_t>(hc))) {
            err = "Wave2C multi-slot broadcast_hc failed";
            return false;
        }
    }

    // 3. All 40 trunk layers with static CUDA Graph capture for 2-slot GDN super-segments!
    const bool can_graph = graph_bank_.is_enabled() && (S == 2) && (slot_ids[0] == 0) && (slot_ids[1] == 1);
    const int32_t graph_var = write_state ? 20 : (30 + seq_lens[0] * 4 + seq_lens[1]);
    int32_t seg_counter = 0;
    uint32_t il = 0;
    while (il < n_trunk) {
        if (layers_[il].has_ple && use_ple) {
            const LayerWeights& lw = layers_[il];
            float ple_emb_batch[MAX_DECODE_M * 2048];
            const double wb = ple_.stats().io_wait_ms;
            if (!ple_.wait_and_gather_f32(ple_rows, total_ple_rows, ple_emb_batch, err)) return false;
            const double wdelta = ple_.stats().io_wait_ms - wb;
            if (st_ptrs) { for (int32_t s = 0; s < S; ++s) if (st_ptrs[s]) st_ptrs[s]->ngram_io_wait_ms += wdelta / S; }

            const double tp0 = now_ms();
            bool ok_ple =
                cuda_.h2d_async(d_emb_buf_, ple_emb_batch, static_cast<size_t>(M_total) * n_embd * sizeof(float)) &&
                (lw.ple_key.is_soa
                     ? cuda_.launch_soa_gemm(lw.ple_key.desc.type, lw.ple_key.d_ptr, d_emb_buf_, d_ple_key_, n_embd, hc_dim, M_total)
                     : cuda_.launch_matmul(lw.ple_key.desc.type,   lw.ple_key.d_ptr, d_emb_buf_, d_ple_key_, n_embd, hc_dim, M_total)) &&
                (lw.ple_value.is_soa
                     ? cuda_.launch_soa_gemm(lw.ple_value.desc.type, lw.ple_value.d_ptr, d_emb_buf_, d_ple_val_, n_embd, n_embd, M_total)
                     : cuda_.launch_matmul(lw.ple_value.desc.type,   lw.ple_value.d_ptr, d_emb_buf_, d_ple_val_, n_embd, n_embd, M_total));
            for (int32_t s = 0; s < S && ok_ple; ++s) {
                const size_t off = static_cast<size_t>(slot_offs[s]);
                ok_ple = cuda_.launch_ple_inject_fused(
                    d_res_hc_  + off * hc_dim * sizeof(float),
                    d_ple_key_ + off * hc_dim * sizeof(float),
                    d_ple_val_ + off * n_embd * sizeof(float),
                    lw.ple_norm_key.d_ptr, lw.ple_norm_query.d_ptr,
                    lw.ple_norm_conv.d_ptr, lw.d_ple_conv1d_f32,
                    d_ple_hist_slots_[slot_ids[s]],
                    write_state ? 0ULL : (d_pend_ple_norm_g_ + off * hc_dim * sizeof(float)),
                    0ULL, seq_lens[s], write_state ? 1 : 0, cfg_.rms_norm_eps);
            }
            if (!ok_ple) {
                err = "Wave2C multi-slot PLE injection failed";
                return false;
            }
            if (st_ptrs && st_ptrs[0]) st_ptrs[0]->t_ple_compute_ms += (now_ms() - tp0);
        }

        if (layers_[il].is_recurrent) {
            uint32_t l_end = il;
            while (l_end + 1 < n_trunk && layers_[l_end + 1].is_recurrent && !(layers_[l_end + 1].has_ple && use_ple)) {
                ++l_end;
            }
            const int32_t seg_id = seg_counter++;
            const double tg0 = now_ms();
            bool ok_seg = true;
            if (can_graph) {
                GraphSegmentKey key{};
                key.kind           = GraphSegmentKind::SUPER_SEGMENT;
                key.layer_or_slice = seg_id;
                key.batch_m        = M_total;
                key.variant        = graph_var;
                ok_seg = graph_bank_.run_or_capture(
                    key, "gdn_2slot_v" + std::to_string(graph_var) + "_s" + std::to_string(seg_id),
                    [&]() -> bool {
                        for (uint32_t l = il; l <= l_end; ++l) {
                            const bool skip_n = (l > il);
                            const bool fuse_n = (l < l_end);
                            const CUdeviceptr_t d_nw = fuse_n ? layers_[l + 1].hc_attn_norm.d_ptr : 0ULL;
                            if (!record_gdn_moe_layer_multislot_wave2(l, slot_ids, slot_offs, seq_lens, S, M_total,
                                                                      write_state, skip_n, fuse_n, d_nw, err)) {
                                return false;
                            }
                        }
                        return true;
                    },
                    nullptr, err);
            } else {
                for (uint32_t l = il; l <= l_end && ok_seg; ++l) {
                    const bool skip_n = (l > il);
                    const bool fuse_n = (l < l_end);
                    const CUdeviceptr_t d_nw = fuse_n ? layers_[l + 1].hc_attn_norm.d_ptr : 0ULL;
                    ok_seg = record_gdn_moe_layer_multislot_wave2(l, slot_ids, slot_offs, seq_lens, S, M_total,
                                                                  write_state, skip_n, fuse_n, d_nw, err);
                }
            }
            if (!ok_seg) return false;
            if (st_ptrs && st_ptrs[0]) st_ptrs[0]->t_gdn_ms += (now_ms() - tg0);
            il = l_end + 1;
        } else {
            if (!run_qsa_layer_multislot_wave2(il, slot_ids, slot_offs, seq_lens, base_pos, S, M_total, st_ptrs, err)) {
                return false;
            }
            ++il;
        }
    }

    if (h_all_out) {
        h_all_out->resize(static_cast<size_t>(M_total) * hc_dim);
        if (!cuda_.d2h_async(h_all_out->data(), d_res_hc_, static_cast<size_t>(M_total) * hc_dim * sizeof(float))) {
            err = "Wave2C multi-slot h_nextn D2H failed";
            return false;
        }
    }

    const double tl0 = now_ms();
    if (!run_output_head_batch_wave2(output_hc_norm_, output_hc_down_, output_hc_up_,
                                     d_res_hc_, M_total, greedy_toks_out, err)) {
        return false;
    }
    if (st_ptrs && st_ptrs[0]) st_ptrs[0]->t_lm_head_ms += (now_ms() - tl0);

    if (use_ple && st_ptrs) {
        const PleStats& ps = ple_.stats();
        const uint64_t dl = (ps.total_lookups - ple_before.total_lookups);
        const uint64_t dh = (ps.cache_hits    - ple_before.cache_hits);
        const uint64_t dr = (ps.nvme_reads    - ple_before.nvme_reads);
        const uint64_t db = (ps.nvme_bytes    - ple_before.nvme_bytes);
        const double   dt = (ps.total_io_ms   - ple_before.total_io_ms);
        for (int32_t s = 0; s < S; ++s) {
            if (!st_ptrs[s]) continue;
            st_ptrs[s]->ngram_lookups     += dl / static_cast<uint64_t>(S);
            st_ptrs[s]->ngram_cache_hits  += dh / static_cast<uint64_t>(S);
            st_ptrs[s]->ngram_nvme_reads  += dr / static_cast<uint64_t>(S);
            st_ptrs[s]->ngram_nvme_bytes  += db / static_cast<uint64_t>(S);
            st_ptrs[s]->ngram_total_io_ms += dt / static_cast<double>(S);
        }
    }
    return true;
}

bool Qwen4Engine::forward_mtp_multislot_wave2(const uint32_t* slot_ids, const int32_t* tokens, const uint32_t* positions,
                                              const float* const* h_in_ptrs, int32_t S, int32_t* greedy_toks_out,
                                              std::vector<float>& h_next_all_out, std::string& err) {
    err.clear();
    const uint32_t il = cfg_.n_layer(); // 40
    if (S <= 0 || S > 2 || il >= layers_.size() || !layers_[il].is_mtp || !tiered_kv_.has_qsa(il)) {
        err = "Invalid state/S in forward_mtp_multislot_wave2";
        return false;
    }
    const LayerWeights& lw = layers_[il];
    const uint32_t n_embd = cfg_.n_embd;
    const uint32_t hc     = cfg_.hc_count;
    const uint32_t hc_dim = cfg_.hc_dim();

    float emb_s[2 * 2048];
    if (!lookup_tok_embd_f32(tokens, static_cast<size_t>(S), emb_s, err)) return false;

    std::vector<float> eh_in(static_cast<size_t>(S) * hc * (2u * n_embd));
    for (int32_t s = 0; s < S; ++s) {
        float h_norm[8192], e_norm[2048];
        ops::rms_norm(h_in_ptrs[s],             lw.nextn_hnorm.host_f32(), h_norm, hc_dim, cfg_.rms_norm_eps);
        ops::rms_norm(emb_s + static_cast<size_t>(s) * n_embd, lw.nextn_enorm.host_f32(), e_norm, n_embd, cfg_.rms_norm_eps);
        for (uint32_t c = 0; c < hc; ++c) {
            float* dst = eh_in.data() + (static_cast<size_t>(s) * hc + c) * (2u * n_embd);
            std::memcpy(dst,          e_norm,                                   n_embd * sizeof(float));
            std::memcpy(dst + n_embd, h_norm + static_cast<size_t>(c) * n_embd, n_embd * sizeof(float));
        }
    }
    if (!cuda_.h2d_async(d_y_buf_, eh_in.data(), eh_in.size() * sizeof(float))) {
        err = "Wave2C multi-slot MTP eh_proj H2D failed";
        return false;
    }
    const bool ok_eh = lw.nextn_eh_proj.is_soa
                           ? cuda_.launch_soa_gemm(lw.nextn_eh_proj.desc.type, lw.nextn_eh_proj.d_ptr,
                                                   d_y_buf_, d_mtp_res_hc_, static_cast<int32_t>(2 * n_embd),
                                                   static_cast<int32_t>(n_embd), static_cast<int32_t>(S * hc))
                           : cuda_.launch_matmul(lw.nextn_eh_proj.desc.type, lw.nextn_eh_proj.d_ptr,
                                                 d_y_buf_, d_mtp_res_hc_, static_cast<int32_t>(2 * n_embd),
                                                 static_cast<int32_t>(n_embd), static_cast<int32_t>(S * hc));
    if (!ok_eh) {
        err = "Wave2C multi-slot MTP eh_proj failed";
        return false;
    }

    const int32_t slot_offs[2] = {0, 1};
    const int32_t slot_lens[2] = {1, 1};
    if (!run_qsa_layer_multislot_wave2(il, slot_ids, slot_offs, slot_lens, positions, S, S, nullptr, err)) {
        return false;
    }

    h_next_all_out.resize(static_cast<size_t>(S) * hc_dim);
    if (!cuda_.d2h_async(h_next_all_out.data(), d_mtp_res_hc_, h_next_all_out.size() * sizeof(float))) {
        err = "Wave2C multi-slot MTP h_next D2H failed";
        return false;
    }

    if (!mtp_shortlist_.is_full_vocab()) {
        if (!run_hc_mix_fused_gpu(lw.nextn_hc_head_norm, lw.nextn_hc_head_down, lw.nextn_hc_head_up,
                                  d_mtp_res_hc_, d_mixed_, 0, S, err) ||
            !mtp_shortlist_.launch_draft_logits_gpu(cuda_, output_weight_.d_ptr, output_weight_.is_soa,
                                                    d_mixed_, d_y_buf_, static_cast<int32_t>(n_embd), S,
                                                    cuda_.compute_stream(), err)) {
            return false;
        }
        const uint32_t v_eff = mtp_shortlist_.effective_vocab();
        const bool use_gpu_argmax = (cuda_.get_kernel("q4_argmax_f32") != nullptr);
        if (use_gpu_argmax) {
            for (int32_t s = 0; s < S; ++s) {
                if (!cuda_.launch_argmax_f32(
                        d_y_buf_ + static_cast<uint64_t>(s) * v_eff * sizeof(float),
                        static_cast<int32_t>(v_eff),
                        d_out_argmax_tok_ + static_cast<uint64_t>(s) * sizeof(int32_t),
                        d_x_buf_          + static_cast<uint64_t>(s) * sizeof(float),
                        cuda_.compute_stream())) {
                    err = "Wave5 multi-slot MTP shortlist GPU argmax launch failed";
                    return false;
                }
            }
            if (!cuda_.d2h_async(&h_pin_argmax_tok_[0],  d_out_argmax_tok_, static_cast<size_t>(S) * sizeof(int32_t)) ||
                !cuda_.d2h_async(&h_pin_argmax_tok_[8],  d_timeout_flag_,   sizeof(uint32_t)) ||
                !cuda_.d2h_async(&h_pin_argmax_tok_[12], d_x_buf_,          static_cast<size_t>(S) * sizeof(float)) ||
                !cuda_.sync()) {
                err = "Wave5 multi-slot MTP shortlist GPU argmax D2H failed";
                return false;
            }
        } else {
            if (tmp_logits_buf_.size() < static_cast<size_t>(S) * v_eff) tmp_logits_buf_.resize(static_cast<size_t>(S) * v_eff);
            if (!cuda_.d2h_async(tmp_logits_buf_.data(), d_y_buf_, static_cast<size_t>(S) * v_eff * sizeof(float)) ||
                !cuda_.d2h_async(&h_pin_argmax_tok_[8], d_timeout_flag_, sizeof(uint32_t)) ||
                !cuda_.sync()) {
                err = "Wave2C multi-slot MTP shortlist D2H failed";
                return false;
            }
        }
        if (h_pin_argmax_tok_[8] != 0) {
            cuda_.memset_zero(d_timeout_flag_, sizeof(uint32_t));
            err = "DOORBELL_TIMEOUT in Wave2C multi-slot MTP shortlist draft";
            return false;
        }
        for (int32_t s = 0; s < S; ++s) {
            float bv = 0.0f;
            if (use_gpu_argmax) {
                const int32_t s_idx = h_pin_argmax_tok_[s];
                std::memcpy(&bv, &h_pin_argmax_tok_[12 + s], sizeof(float));
                greedy_toks_out[s] = (s_idx >= 0) ? mtp_shortlist_.shortlist_index_to_orig_id(static_cast<uint32_t>(s_idx)) : -1;
            } else {
                greedy_toks_out[s] = mtp_shortlist_.argmax_to_orig_id(tmp_logits_buf_.data() + static_cast<size_t>(s) * v_eff, &bv);
            }
            if (!std::isfinite(bv) || greedy_toks_out[s] < 0) {
                err = "GATE_VETO_NONFINITE in Wave2C multi-slot MTP shortlist draft";
                return false;
            }
        }
        return true;
    }

    return run_output_head_batch_wave2(lw.nextn_hc_head_norm, lw.nextn_hc_head_down, lw.nextn_hc_head_up,
                                       d_mtp_res_hc_, S, greedy_toks_out, err);
}

bool Qwen4Engine::generate_concurrent_slots(std::vector<ConcurrentSlotRequest>& reqs, std::string& err) {
    err.clear();
    if (reqs.empty()) return true;
    if (reqs.size() == 1 || !wave1_fast_active_ || !prefill_fast_active_ ||
        d_gdn_S_all_.size() < 2 || d_ple_hist_slots_.size() < 2 || tiered_kv_.max_slots() < 2) {
        // Clean fallback to exact single-stream generate() for S==1 or single-slot builds
        for (auto& rq : reqs) {
            if (!rq.out) continue;
            if (!generate(rq.prompt_tokens, rq.max_tokens, rq.temperature, rq.top_k, rq.top_p,
                          rq.seed, rq.n_probs, false, false, *rq.out, rq.token_cb, err)) {
                return false;
            }
        }
        return true;
    }

    // Batch greedy (temp<=0, n_probs==0) concurrent 2-way execution; non-greedy falls back sequentially.
    const int32_t S_all = static_cast<int32_t>(std::min<size_t>(reqs.size(), 2u));
    for (int32_t s = 0; s < S_all; ++s) {
        if (!reqs[s].out || reqs[s].temperature > 0.0f || reqs[s].n_probs > 0 || reqs[s].prompt_tokens.empty()) {
            for (auto& rq : reqs) {
                if (!rq.out) continue;
                if (!generate(rq.prompt_tokens, rq.max_tokens, rq.temperature, rq.top_k, rq.top_p,
                              rq.seed, rq.n_probs, false, false, *rq.out, rq.token_cb, err)) {
                    return false;
                }
            }
            return true;
        }
    }

    const bool use_mtp = opts_.mtp_enabled && (opts_.mtp_draft_max > 0) &&
                         (layers_.size() > cfg_.n_layer()) && layers_[cfg_.n_layer()].is_mtp;
    const uint32_t hc_dim = cfg_.hc_dim();
    const double t_batch_start = now_ms();

    struct ActiveSlot {
        uint32_t             slot_id = 0;
        ConcurrentSlotRequest* rq    = nullptr;
        uint32_t             cur_pos = 0;
        int32_t              last_tok = 0;
        bool                 done    = false;
        bool                 notified = false;
        std::vector<float>   h_trunk;
    };
    std::vector<ActiveSlot> slots(static_cast<size_t>(S_all));
    auto notify_slot_done = [&](ActiveSlot& sl) {
        if (!sl.notified) {
            sl.notified = true;
            if (sl.rq->on_done_cb) sl.rq->on_done_cb();
        }
    };

    // Concurrent 2-way batching overwrites slot 0/1 states -> invalidate single-slot prefix checkpoints cleanly.
    clear_prefix_checkpoints();
    last_prompt_valid_ = false;
    last_trunk_logits_.clear();
    last_trunk_h_nextn_.clear();

    // Phase 1: Prefill each slot cleanly into its isolated slot_id (0, 1) and emit token 0!
    std::vector<float> logits(cfg_.n_vocab);
    for (int32_t s = 0; s < S_all; ++s) {
        auto& sl = slots[static_cast<size_t>(s)];
        sl.slot_id = static_cast<uint32_t>(s);
        sl.rq      = &reqs[static_cast<size_t>(s)];
        GenerationResult& out = *sl.rq->out;
        out = GenerationResult{};
        out.prompt_tokens = sl.rq->prompt_tokens;
        StageTimings& st  = out.timings;
        st.prompt_tokens  = static_cast<int64_t>(sl.rq->prompt_tokens.size());
        st.cached_tokens  = 0;

        if (sl.rq->prompt_tokens.size() + static_cast<size_t>(std::max(0, sl.rq->max_tokens)) > opts_.n_ctx) {
            err = "Concurrent slot prompt + max_tokens exceeds --ctx";
            return false;
        }

        reset_slot(sl.slot_id);
        const double tp0 = now_ms();
        const double ng0 = st.ngram_io_wait_ms;

        if (sl.rq->prompt_tokens.size() >= 8u) {
            for (size_t pos_off = 0; pos_off < sl.rq->prompt_tokens.size(); ) {
                const uint32_t B = static_cast<uint32_t>(std::min<size_t>(pf_chunk_c_, sl.rq->prompt_tokens.size() - pos_off));
                const bool is_last = (pos_off + B == sl.rq->prompt_tokens.size());
                const float* hp = (pos_off == 0) ? nullptr : sl.h_trunk.data();
                if (!forward_trunk_prefill_chunk_wave2(sl.rq->prompt_tokens.data() + pos_off, B,
                                                       static_cast<uint32_t>(pos_off), sl.slot_id,
                                                       is_last, use_mtp, hp, logits,
                                                       (use_mtp || !is_last) ? &sl.h_trunk : nullptr,
                                                       st, err)) {
                    return false;
                }
                pos_off += B;
            }
        } else {
            // Short <16-token prompt: run slot-isolated single-token steps via multi-slot path
            std::vector<float> h_tmp(hc_dim, 0.0f);
            for (size_t i = 0; i < sl.rq->prompt_tokens.size(); ++i) {
                const uint32_t sid_arr[1] = {sl.slot_id};
                const int32_t  tok_v[1]   = {sl.rq->prompt_tokens[i]};
                const int32_t* sp_arr[1]  = {tok_v};
                const int32_t  ln_arr[1]  = {1};
                const uint32_t bp_arr[1]  = {static_cast<uint32_t>(i)};
                int32_t gtok = -1;
                StageTimings* stp[1] = {&st};
                if (use_mtp) {
                    const float* hin[1] = {h_tmp.data()};
                    std::vector<float> h_mtp_out;
                    int32_t dummy_tok = -1;
                    if (!forward_mtp_multislot_wave2(sid_arr, tok_v, bp_arr, hin, 1, &dummy_tok, h_mtp_out, err)) return false;
                }
                if (!forward_multislot_trunk_wave2(sid_arr, sp_arr, ln_arr, bp_arr, 1, /*write_state=*/true,
                                                   &gtok, &h_tmp, stp, err)) {
                    return false;
                }
                tiered_kv_.push_token_history(sl.slot_id, tok_v[0]);
                sl.last_tok = gtok;
            }
            sl.h_trunk = std::move(h_tmp);
        }

        const double ng_d = st.ngram_io_wait_ms - ng0;
        st.prefill_ms = std::max(0.0, (now_ms() - tp0) - ng_d);
        sl.cur_pos = static_cast<uint32_t>(sl.rq->prompt_tokens.size());

        if (sl.rq->prompt_tokens.size() >= 8u) {
            uint64_t dummy_rng = sl.rq->seed;
            sl.last_tok = ops::sample_logits(logits.data(), cfg_.n_vocab, 0.0f, 1, 1.0f, dummy_rng, 0, nullptr);
        }
        if (sl.rq->max_tokens > 0) {
            const double ts0 = now_ms();
            const std::string piece = tokenizer_.token_to_piece(sl.last_tok, false);
            out.generated_tokens.push_back(sl.last_tok);
            out.generated_text += piece;
            ++st.emitted_tokens;
            st.ttft_ms = now_ms() - t_batch_start;
            if (sl.rq->token_cb) sl.rq->token_cb(sl.last_tok, piece);
            st.sampling_and_detok_ms += (now_ms() - ts0);
            if (!mtp_shortlist_.is_full_vocab()) mtp_shortlist_.add_dynamic_token(sl.last_tok);
        }
        if (st.emitted_tokens >= sl.rq->max_tokens ||
            sl.last_tok == cfg_.eos_token_id || sl.last_tok == cfg_.ple_eos_token_id) {
            sl.done = true;
            st.e2e_wall_ms = now_ms() - t_batch_start;
            notify_slot_done(sl);
        }
    }
    const double t_phase1_end = now_ms();
    for (int32_t s = 0; s < S_all; ++s) {
        auto& sl = slots[static_cast<size_t>(s)];
        if (!sl.done) {
            StageTimings& st = sl.rq->out->timings;
            st.prefill_ms = std::max(0.0, (t_phase1_end - t_batch_start) - st.ngram_io_wait_ms - st.sampling_and_detok_ms);
        }
    }

    const bool use_c2_dyn_epoch = opts_.dynamic_promote && (d_dyn_stage_ != 0);
    uint32_t c2_dyn_committed = 0u;
    if (use_c2_dyn_epoch) {
        if (!launch_deterministic_dyn_epoch(err)) return false;
    }

    // Phase 2: Continuous-Batching Decode Loop (reads all 40 layers + output.weight ONCE for BOTH active slots!)
    auto emit_slot_tok = [&](ActiveSlot& sl, int32_t tok) {
        const double ts0 = now_ms();
        const std::string piece = tokenizer_.token_to_piece(tok, false);
        GenerationResult& out = *sl.rq->out;
        out.generated_tokens.push_back(tok);
        out.generated_text += piece;
        ++out.timings.emitted_tokens;
        if (sl.rq->token_cb) sl.rq->token_cb(tok, piece);
        out.timings.sampling_and_detok_ms += (now_ms() - ts0);
        if (!mtp_shortlist_.is_full_vocab()) mtp_shortlist_.add_dynamic_token(tok);
        sl.last_tok = tok;
        if (out.timings.emitted_tokens >= sl.rq->max_tokens ||
            sl.cur_pos >= opts_.n_ctx ||
            tok == cfg_.eos_token_id || tok == cfg_.ple_eos_token_id) {
            sl.done = true;
            out.timings.e2e_wall_ms = now_ms() - t_batch_start;
            notify_slot_done(sl);
        }
    };

    while (true) {
        std::vector<int32_t> act_idx;
        for (int32_t s = 0; s < S_all; ++s) {
            if (!slots[static_cast<size_t>(s)].done) act_idx.push_back(s);
        }
        if (act_idx.empty()) break;

        const int32_t S_act = static_cast<int32_t>(act_idx.size());
        uint32_t sid_arr[2] = {};
        uint32_t bp_arr[2]  = {};
        StageTimings* st_arr[2] = {};
        int32_t min_k_cap = opts_.mtp_draft_max;
        // Keep M_total = S_act * (1 + K) <= 4 so Split-K, fused_sh_gu, and 1-pass Q6_K LM head stay active!
        const int32_t max_k_per_slot = (4 / S_act) - 1; // 1 for S=2 (M=4!), 3 for S=1 (M=4!)
        min_k_cap = std::min(min_k_cap, std::min(3, max_k_per_slot));

        for (int32_t i = 0; i < S_act; ++i) {
            auto& sl = slots[static_cast<size_t>(act_idx[static_cast<size_t>(i)])];
            sid_arr[i] = sl.slot_id;
            bp_arr[i]  = sl.cur_pos;
            st_arr[i]  = &sl.rq->out->timings;
            const int rem_emit = sl.rq->max_tokens - static_cast<int>(sl.rq->out->timings.emitted_tokens);
            const int rem_pos  = static_cast<int>(opts_.n_ctx - sl.cur_pos);
            min_k_cap = std::min(min_k_cap, std::min(std::max(0, rem_emit - 1), std::max(0, rem_pos - 1)));
        }

        if (use_mtp && min_k_cap > 0) {
            // === Wave 2C Batched 2-Way MTP (M = S_act * (1 + K) <= 8 in ONE weight read!) ===
            const int32_t K = min_k_cap;
            const double td0 = now_ms();
            std::vector<int32_t> seqs[2];
            std::vector<float> h_cur[2];
            int32_t d_in[2] = {};
            uint32_t d_pos[2] = {};
            for (int32_t i = 0; i < S_act; ++i) {
                auto& sl = slots[static_cast<size_t>(act_idx[static_cast<size_t>(i)])];
                seqs[i].push_back(sl.last_tok);
                h_cur[i] = sl.h_trunk;
                d_in[i]  = sl.last_tok;
                d_pos[i] = sl.cur_pos;
            }
            for (int32_t k = 0; k < K; ++k) {
                const float* hin[2] = {h_cur[0].data(), (S_act > 1 ? h_cur[1].data() : nullptr)};
                int32_t d_out[2] = {-1, -1};
                std::vector<float> h_next_all;
                if (!forward_mtp_multislot_wave2(sid_arr, d_in, d_pos, hin, S_act, d_out, h_next_all, err)) {
                    return false;
                }
                for (int32_t i = 0; i < S_act; ++i) {
                    seqs[i].push_back(d_out[i]);
                    ++st_arr[i]->drafted_tokens;
                    if (!mtp_shortlist_.is_full_vocab()) mtp_shortlist_.add_dynamic_token(d_out[i]);
                    std::memcpy(h_cur[i].data(), h_next_all.data() + static_cast<size_t>(i) * hc_dim, hc_dim * sizeof(float));
                    d_in[i] = d_out[i];
                    ++d_pos[i];
                }
            }
            const double td_ms = now_ms() - td0;
            for (int32_t i = 0; i < S_act; ++i) st_arr[i]->mtp_draft_ms += td_ms;

            // Batched Option A Verify across BOTH slots simultaneously (1 single read of 40 layers + LM head!)
            const int32_t* sp_arr[2] = {seqs[0].data(), (S_act > 1 ? seqs[1].data() : nullptr)};
            const int32_t  ln_arr[2] = {static_cast<int32_t>(seqs[0].size()), (S_act > 1 ? static_cast<int32_t>(seqs[1].size()) : 0)};
            int32_t gtoks[MAX_DECODE_M] = {};
            std::vector<float> h_all;
            const double tv0 = now_ms();
            double ng_before[2] = {};
            for (int32_t i = 0; i < S_act; ++i) ng_before[i] = st_arr[i]->ngram_io_wait_ms;

            if (!forward_multislot_trunk_wave2(sid_arr, sp_arr, ln_arr, bp_arr, S_act, /*write_state=*/false,
                                               gtoks, &h_all, st_arr, err)) {
                return false;
            }
            const double tv_ms = now_ms() - tv0;
            for (int32_t i = 0; i < S_act; ++i) {
                const double ng_d = st_arr[i]->ngram_io_wait_ms - ng_before[i];
                st_arr[i]->decode_core_ms += std::max(0.0, tv_ms - ng_d);
            }

            // Per-slot exact lossless acceptance check + 0-ULP Option A replay commit + QSA/MTP truncate!
            // Wave 6 (#152 #4): finish rollback/catchup timing BEFORE emit_slot_tok so sampling_and_detok_ms is
            // never double-counted and finishing slots wake immediately with <0.1% closure error!
            const double tc0 = now_ms();
            int32_t m_off = 0;
            std::vector<int32_t> newly_emitted[2];
            int32_t total_commit_m = 0;
            for (int32_t i = 0; i < S_act; ++i) {
                auto& sl = slots[static_cast<size_t>(act_idx[static_cast<size_t>(i)])];
                const int32_t M_s = ln_arr[i];
                uint32_t n_commit = 0;
                for (int32_t j = 0; j < M_s; ++j) {
                    const int32_t t_tok = gtoks[m_off + j];
                    n_commit = static_cast<uint32_t>(j + 1);
                    newly_emitted[i].push_back(t_tok);
                    if (t_tok == cfg_.eos_token_id || t_tok == cfg_.ple_eos_token_id) break;
                    if (j + 1 < M_s && t_tok == seqs[i][static_cast<size_t>(j + 1)]) {
                        ++st_arr[i]->accepted_draft_tokens;
                    } else {
                        break;
                    }
                }
                if (!commit_option_a_replay_offset_wave2(sl.slot_id, m_off, n_commit, err)) return false;
                if (!tiered_kv_.truncate_all_trunk_qsa(sl.slot_id, sl.cur_pos + n_commit, err)) return false;
                invalidate_all_qsa_t1_maps(sl.slot_id, (sl.cur_pos + n_commit) >> 2);
                if (!tiered_kv_.truncate_qsa(sl.slot_id, cfg_.n_layer(), sl.cur_pos + 1u, err)) return false;
                invalidate_qsa_t1_map(sl.slot_id, cfg_.n_layer(), (sl.cur_pos + 1u) >> 2);
                if (n_commit > 1u) {
                    if (!sync_mtp_kv_catchup_wave2(seqs[i].data() + 1u, sl.cur_pos + 1u,
                                                   h_all.data() + static_cast<size_t>(m_off) * hc_dim,
                                                   n_commit - 1u, sl.slot_id, err)) {
                        return false;
                    }
                }
                for (uint32_t j = 0; j < n_commit; ++j) {
                    tiered_kv_.push_token_history(sl.slot_id, seqs[i][j]);
                }
                sl.cur_pos += n_commit;
                sl.h_trunk.resize(hc_dim);
                std::memcpy(sl.h_trunk.data(), h_all.data() + static_cast<size_t>(m_off + static_cast<int32_t>(n_commit) - 1) * hc_dim,
                            hc_dim * sizeof(float));
                m_off += M_s;
                total_commit_m += static_cast<int32_t>(n_commit);
            }
            if (opts_.dynamic_promote && total_commit_m > 0) {
                if (!apply_session_dynamic_promotion(std::min<int32_t>(total_commit_m, MAX_DECODE_M), err,
                                                     /*already_d2h=*/true, /*allow_mid_decode_swap=*/false)) {
                    return false;
                }
                if (use_c2_dyn_epoch) {
                    const uint32_t prev_ep = c2_dyn_committed / DYN_EPOCH_TOKS;
                    c2_dyn_committed += static_cast<uint32_t>(total_commit_m);
                    if ((c2_dyn_committed / DYN_EPOCH_TOKS) > prev_ep) {
                        if (!wait_and_commit_dynamic_swaps(err) || !launch_deterministic_dyn_epoch(err)) return false;
                    }
                }
            }
            const double tc_ms = now_ms() - tc0;
            for (int32_t i = 0; i < S_act; ++i) st_arr[i]->mtp_verify_rollback_ms += tc_ms;
            for (int32_t i = 0; i < S_act; ++i) {
                auto& sl = slots[static_cast<size_t>(act_idx[static_cast<size_t>(i)])];
                for (int32_t et : newly_emitted[i]) {
                    if (!sl.done) emit_slot_tok(sl, et);
                }
            }
        } else {
            // === Wave 2C Batched 2-Way Standard Decode (M = S_act in ONE weight read!) ===
            int32_t tok_v[2] = {};
            const int32_t* sp_arr[2] = {};
            const int32_t  ln_arr[2] = {1, 1};
            for (int32_t i = 0; i < S_act; ++i) {
                tok_v[i]  = slots[static_cast<size_t>(act_idx[static_cast<size_t>(i)])].last_tok;
                sp_arr[i] = &tok_v[i];
            }
            int32_t gtoks[MAX_DECODE_M] = {};
            std::vector<float> h_all;
            const double tw0 = now_ms();
            double ng_before[2] = {};
            for (int32_t i = 0; i < S_act; ++i) ng_before[i] = st_arr[i]->ngram_io_wait_ms;

            if (!forward_multislot_trunk_wave2(sid_arr, sp_arr, ln_arr, bp_arr, S_act, /*write_state=*/true,
                                               gtoks, use_mtp ? &h_all : nullptr, st_arr, err)) {
                return false;
            }
            if (opts_.dynamic_promote) {
                if (!apply_session_dynamic_promotion(S_act, err, /*already_d2h=*/true, /*allow_mid_decode_swap=*/false)) return false;
                if (use_c2_dyn_epoch) {
                    const uint32_t prev_ep = c2_dyn_committed / DYN_EPOCH_TOKS;
                    c2_dyn_committed += static_cast<uint32_t>(S_act);
                    if ((c2_dyn_committed / DYN_EPOCH_TOKS) > prev_ep) {
                        if (!wait_and_commit_dynamic_swaps(err) || !launch_deterministic_dyn_epoch(err)) return false;
                    }
                }
            }
            const double tw_ms = now_ms() - tw0;
            for (int32_t i = 0; i < S_act; ++i) {
                auto& sl = slots[static_cast<size_t>(act_idx[static_cast<size_t>(i)])];
                const double ng_d = st_arr[i]->ngram_io_wait_ms - ng_before[i];
                st_arr[i]->decode_core_ms += std::max(0.0, tw_ms - ng_d);
                tiered_kv_.push_token_history(sl.slot_id, tok_v[i]);
                ++sl.cur_pos;
                if (use_mtp && h_all.size() >= static_cast<size_t>(i + 1) * hc_dim) {
                    sl.h_trunk.resize(hc_dim);
                    std::memcpy(sl.h_trunk.data(), h_all.data() + static_cast<size_t>(i) * hc_dim, hc_dim * sizeof(float));
                }
                emit_slot_tok(sl, gtoks[i]);
            }
        }
    }

    if (use_c2_dyn_epoch) {
        if (!wait_and_commit_dynamic_swaps(err)) return false;
    }
    for (int32_t s = 0; s < S_all; ++s) {
        auto& sl = slots[static_cast<size_t>(s)];
        if (!sl.done) {
            sl.rq->out->timings.e2e_wall_ms = now_ms() - t_batch_start;
            notify_slot_done(sl);
        }
    }
    return true;
}

// ============================================================================
// Wave 3 Direct-IO tok_embd Lookup + Wave 2A Chunked C=2048 Prefill Executor
// ============================================================================

bool Qwen4Engine::lookup_tok_embd_f32(const int32_t* tokens, size_t count, float* out_f32, std::string& err) {
    if (count == 0) return true;
    if (tok_embd_cache_.is_open()) {
        return tok_embd_cache_.lookup_batch_f32(tokens, count, out_f32, err);
    }
    const uint32_t n_embd = cfg_.n_embd;
    const size_t row_bytes = ggml_row_nbytes(tok_embd_.desc.type, n_embd);
    for (size_t i = 0; i < count; ++i) {
        const int32_t tid = tokens[i];
        if (tid < 0 || static_cast<uint32_t>(tid) >= cfg_.n_vocab) {
            err = "lookup_tok_embd_f32: token ID out of range: " + std::to_string(tid);
            return false;
        }
        dequantize_row(tok_embd_.desc.type,
                       tok_embd_.h_data.data() + static_cast<size_t>(tid) * row_bytes,
                       out_f32 + i * n_embd, n_embd);
    }
    return true;
}

bool Qwen4Engine::run_hc_mix_prefill_wave2(const WeightTensor& w_norm,
                                           const WeightTensor& w_down_inj,
                                           const WeightTensor& w_up,
                                           CUdeviceptr_t d_res_hc,
                                           CUdeviceptr_t d_mixed_out,
                                           CUdeviceptr_t d_inject_out,
                                           uint32_t B,
                                           std::string& err,
                                           CUdeviceptr_t d_prev_block_out,
                                           CUdeviceptr_t d_prev_inject) {
    const int32_t n_embd     = static_cast<int32_t>(cfg_.n_embd);      // 2048
    const int32_t hc         = static_cast<int32_t>(cfg_.hc_count);    // 4
    const int32_t hc_dim     = static_cast<int32_t>(cfg_.hc_dim());    // 8192
    const int32_t n_lo       = static_cast<int32_t>(cfg_.hc_low_rank); // 256
    const int32_t n_down_out = static_cast<int32_t>(w_down_inj.desc.ne[1]);
    CUstream_t comp_s = cuda_.compute_stream();
    const bool fuse_post = (d_prev_block_out != 0ULL && d_prev_inject != 0ULL);

    for (uint32_t b0 = 0; b0 < B; b0 += PF_SUB_B) {
        const int32_t sB = static_cast<int32_t>(std::min<uint32_t>(PF_SUB_B, B - b0));
        const CUdeviceptr_t d_res_s = d_res_hc    + static_cast<uint64_t>(b0) * hc_dim * sizeof(float);
        const CUdeviceptr_t d_mix_s = d_mixed_out + static_cast<uint64_t>(b0) * n_embd * sizeof(float);
        const CUdeviceptr_t d_inj_s = d_inject_out ? (d_inject_out + static_cast<uint64_t>(b0) * hc * sizeof(float)) : 0ULL;

        const bool ok_norm =
            fuse_post
                ? cuda_.launch_hc_post_add_rmsnorm(
                      d_res_s,
                      d_prev_block_out + static_cast<uint64_t>(b0) * n_embd * sizeof(float),
                      d_prev_inject    + static_cast<uint64_t>(b0) * hc     * sizeof(float),
                      w_norm.d_ptr, d_pf_xn_, n_embd, hc, sB, cfg_.rms_norm_eps, comp_s)
                : cuda_.launch_hc_grouped_rmsnorm(d_res_s, w_norm.d_ptr, d_pf_xn_, n_embd, hc, sB, cfg_.rms_norm_eps, comp_s);

        // Wave 5: Fused HC w_up + hc_pre_gated_mean (0 intermediate d_pf_qkvz_ DRAM traffic & 640 fewer launches!)
        const PrefillTcMode hc_eff_mode =
            (prefill_exec_.hc_use_bf16tc() && prefill_exec_.tc_mode() == PrefillTcMode::SELECTIVE_BF16)
                ? PrefillTcMode::BF16_TC
                : resolve_effective_tc_mode(prefill_exec_.tc_mode(), PrefillProjKind::SENSITIVE_HC);
        const bool use_fused_hc_up =
            w_up.is_soa && (w_up.desc.type == GGMLType::Q8_0) &&
            (cuda_.get_kernel(prefill_hc_up_gated_mean_kernel_name(hc_eff_mode)) != nullptr);
        if (!ok_norm ||
            !prefill_exec_.launch_dense_gemm(w_down_inj.desc.type, w_down_inj.d_ptr, d_pf_xn_, d_pf_lo_inj_,
                                             hc_dim, n_down_out, sB, comp_s, err, PrefillProjKind::SENSITIVE_HC) ||
            !cuda_.launch_hc_scale_silu_split(d_pf_lo_inj_, d_pf_lo_, d_inj_s, n_lo, hc, n_down_out, sB, comp_s) ||
            !(use_fused_hc_up
                  ? prefill_exec_.launch_hc_up_gated_mean(w_up.desc.type, w_up.d_ptr, d_pf_lo_, d_pf_xn_,
                                                          d_mix_s, n_lo, n_embd, hc, sB, comp_s, err)
                  : (prefill_exec_.launch_dense_gemm(w_up.desc.type, w_up.d_ptr, d_pf_lo_, d_pf_qkvz_,
                                                     n_lo, hc_dim, sB, comp_s, err, PrefillProjKind::SENSITIVE_HC) &&
                     cuda_.launch_hc_pre_gated_mean(d_pf_xn_, d_pf_qkvz_, d_mix_s, n_embd, hc, sB, comp_s)))) {
            if (err.empty()) err = "Wave2A prefill HC mix failed on " + w_down_inj.desc.name;
            return false;
        }
    }
    return true;
}

bool Qwen4Engine::run_qsa_layer_prefill_wave2(uint32_t il, uint32_t slot_id, uint32_t base_pos, uint32_t B,
                                              StageTimings& st, std::string& err) {
    const LayerWeights& lw = layers_[il];
    const int32_t n_embd   = static_cast<int32_t>(cfg_.n_embd);
    const int32_t n_head   = static_cast<int32_t>(cfg_.n_head);
    const int32_t n_kv     = static_cast<int32_t>(cfg_.n_head_kv);
    const int32_t hd       = static_cast<int32_t>(cfg_.head_dim);
    const int32_t idx_hd   = static_cast<int32_t>(cfg_.indexer_head_dim);
    const int32_t idx_nh   = static_cast<int32_t>(cfg_.indexer_n_head);
    const int32_t k_top    = static_cast<int32_t>(cfg_.indexer_top_k / cfg_.indexer_kpool);
    CUstream_t comp_s      = cuda_.compute_stream();

    std::vector<float>    h_idx_k(static_cast<size_t>(PF_SUB_B) * idx_hd);
    std::vector<float>    h_k_cur(static_cast<size_t>(PF_SUB_B) * 512u);
    std::vector<float>    h_v_cur(static_cast<size_t>(PF_SUB_B) * 512u);
    std::vector<uint32_t> h_sel_blks(64u * static_cast<size_t>(k_top));
    std::vector<int32_t>  h_n_sel(64u);
    std::vector<int32_t>  h_blk_to_t1(pf_max_blocks_, -1);
    std::vector<uint32_t> fetch_blks;
    std::vector<uint32_t> seen_gen(pf_max_blocks_, 0u);
    uint32_t              cur_gen = 0u;

    const uint32_t t1_cap = tiered_kv_.t1_capacity_blocks();
    const uint32_t safe_sparse_mb = std::max<uint32_t>(
        4u, std::min<uint32_t>(pf_qsa_mb_, std::max<uint32_t>(4u, t1_cap / 1024u)));

    static const bool pf_prof    = (std::getenv("QWEN4_PF_PROFILE")     != nullptr && std::getenv("QWEN4_PF_PROFILE")[0]     == '1');
    static const bool force_2q   = (std::getenv("QWEN4_FORCE_QSA_2Q")   != nullptr && std::getenv("QWEN4_FORCE_QSA_2Q")[0]   == '1');
    static const bool force_tc2q = (std::getenv("QWEN4_FORCE_QSA_TC2Q") != nullptr && std::getenv("QWEN4_FORCE_QSA_TC2Q")[0] == '1');
    static const bool force_tc8q = (std::getenv("QWEN4_FORCE_QSA_TC8Q") != nullptr && std::getenv("QWEN4_FORCE_QSA_TC8Q")[0] == '1');
    const bool has_tc2q_kern     = (cuda_.get_kernel("q4_qsa_sparse_gqa_prefill_tc2q_f16") != nullptr);
    const bool has_tc8q_kern     = (cuda_.get_kernel("q4_qsa_sparse_gqa_prefill_tc_f16")   != nullptr);
    const bool has_2q_kern       = (cuda_.get_kernel("q4_qsa_sparse_gqa_prefill_f16")      != nullptr);
    double p_qkv = 0, p_wkv = 0, p_isc = 0, p_itk = 0, p_gqa = 0, p_out = 0;
    int32_t t1_hits = 0, t1_misses = 0;

    for (uint32_t b0 = 0; b0 < B; b0 += PF_SUB_B) {
        const uint32_t sB      = std::min<uint32_t>(PF_SUB_B, B - b0);
        const uint32_t sub_pos = base_pos + b0;
        const CUdeviceptr_t d_mix_s = d_pf_mixed_     + static_cast<uint64_t>(b0) * n_embd * sizeof(float);
        const CUdeviceptr_t d_out_s = d_pf_block_out_ + static_cast<uint64_t>(b0) * n_embd * sizeof(float);

        // 1. Batched FP32/BF16-TC dense projections for all sB tokens (reuse d_pf_xn_ [512, 8192] for attn_q!)
        if (pf_prof) cuda_.sync_stream(comp_s);
        const double ti0 = now_ms();
        const bool ok_qkv_p =
            prefill_exec_.launch_dense_gemm(lw.idx_k_proj.desc.type, lw.idx_k_proj.d_ptr, d_mix_s, d_pf_idx_k_, n_embd, idx_hd, static_cast<int32_t>(sB), comp_s, err, PrefillProjKind::SENSITIVE_INDEXER) &&
            prefill_exec_.launch_dense_gemm(lw.idx_q_proj.desc.type, lw.idx_q_proj.d_ptr, d_mix_s, d_pf_idx_q_, n_embd, idx_nh * idx_hd, static_cast<int32_t>(sB), comp_s, err, PrefillProjKind::SENSITIVE_INDEXER) &&
            prefill_exec_.launch_dense_gemm(lw.attn_q.desc.type,     lw.attn_q.d_ptr,     d_mix_s, d_pf_xn_,    n_embd, 8192, static_cast<int32_t>(sB), comp_s, err, PrefillProjKind::HEAVY_ATTN_QKV_OUT) &&
            prefill_exec_.launch_dense_gemm(lw.attn_k.desc.type,     lw.attn_k.d_ptr,     d_mix_s, d_pf_k_,     n_embd, 512,  static_cast<int32_t>(sB), comp_s, err, PrefillProjKind::HEAVY_ATTN_QKV_OUT) &&
            prefill_exec_.launch_dense_gemm(lw.attn_v.desc.type,     lw.attn_v.d_ptr,     d_mix_s, d_pf_v_,     n_embd, 512,  static_cast<int32_t>(sB), comp_s, err, PrefillProjKind::HEAVY_ATTN_QKV_OUT);
        if (!ok_qkv_p ||
            !cuda_.launch_imrope_rmsnorm_heads(d_pf_idx_q_, lw.idx_q_norm.d_ptr, idx_nh, idx_hd,
                                               static_cast<int32_t>(sub_pos), static_cast<int32_t>(cfg_.rope_n_rot),
                                               cfg_.rope_freq_base, cfg_.rms_norm_eps, static_cast<int32_t>(sB), comp_s) ||
            !cuda_.launch_imrope_qknorm_fused(d_pf_xn_, d_pf_k_, d_pf_v_,
                                              lw.attn_q_norm.d_ptr, lw.attn_k_norm.d_ptr,
                                              d_pf_q_cur_, d_pf_q_gate_, d_pf_k_cur_,
                                              0, 0, 0, n_head, n_kv, hd, static_cast<int32_t>(sub_pos),
                                              static_cast<int32_t>(cfg_.rope_n_rot), cfg_.rope_freq_base,
                                              cfg_.rms_norm_eps, static_cast<int32_t>(sB), comp_s) ||
            !cuda_.d2h_async(h_idx_k.data(), d_pf_idx_k_, static_cast<size_t>(sB) * idx_hd * sizeof(float), comp_s) ||
            !cuda_.d2h_async(h_k_cur.data(), d_pf_k_cur_, static_cast<size_t>(sB) * 512u   * sizeof(float), comp_s) ||
            !cuda_.d2h_async(h_v_cur.data(), d_pf_v_,     static_cast<size_t>(sB) * 512u   * sizeof(float), comp_s) ||
            !cuda_.sync_stream(comp_s)) {
            if (err.empty()) err = "Wave2A QSA prefill projections failed at blk." + std::to_string(il);
            return false;
        }
        const double ti1 = now_ms();
        p_qkv += (ti1 - ti0);
        if (active_qsa_fetch_layer_ >= 0) {
            tiered_kv_.release_fetch_pins(slot_id, static_cast<uint32_t>(active_qsa_fetch_layer_));
            active_qsa_fetch_layer_ = -1;
        }

        // 2. Bulk zero-sync exact FP16 KV + pooled Indexer keys for all sB tokens (WP-D #82!)
        if (!tiered_kv_.write_kv_and_indexer_batch(slot_id, il, sub_pos, sB,
                                                   h_k_cur.data(), h_v_cur.data(),
                                                   h_idx_k.data(), lw.idx_k_norm.host_f32(), err)) {
            return false;
        }
        const double ti2 = now_ms();
        p_wkv += (ti2 - ti1);
        st.t_qsa_indexer_ms += (ti2 - ti0);

        // 3. Batched GPU Causal Sparse Flash-GQA across mini-batches mB (using d_pf_blk_to_t1_!)
        const double ta0 = now_ms();
        const CUdeviceptr_t d_k_pool = tiered_kv_.indexer_keys_device_ptr(slot_id, il);
        const CUdeviceptr_t t1_base  = tiered_kv_.t1_vram_pool_base();
        const int32_t sub_max_cb     = static_cast<int32_t>((sub_pos + sB) >> 2);
        const uint32_t sub_last_tb   = (sub_pos + sB - 1u) >> 2;

        // Wave 6 (#161): O(1)-cached residency check + single-lock export (replaces 8,192-lock loop!)
        bool all_resident_t1 = (sub_last_tb < h_blk_to_t1.size()) &&
                               tiered_kv_.is_layer_all_t1_resident(slot_id, il);
        if (all_resident_t1) {
            uint32_t n_exp = 0u;
            if (!tiered_kv_.export_layer_blk_to_t1(slot_id, il, h_blk_to_t1.data(),
                                                   static_cast<uint32_t>(h_blk_to_t1.size()), n_exp) ||
                n_exp <= sub_last_tb) {
                all_resident_t1 = false;
            }
        }

        if (all_resident_t1) {
            ++t1_hits;
            if (!cuda_.h2d_async(d_pf_blk_to_t1_, h_blk_to_t1.data(),
                                 static_cast<size_t>(sub_last_tb + 1u) * sizeof(int32_t), comp_s)) {
                err = "Wave4 QSA T1-resident blk_to_t1 H2D failed at blk." + std::to_string(il);
                return false;
            }
            const uint32_t fast_mb = std::min<uint32_t>(pf_qsa_mb_, sB);
            for (uint32_t t0 = 0; t0 < sB; t0 += fast_mb) {
                const uint32_t mB     = std::min<uint32_t>(fast_mb, sB - t0);
                const uint32_t m_pos  = sub_pos + t0;
                const int32_t  max_cb = static_cast<int32_t>((m_pos + mB) >> 2);
                const bool is_sparse  = (max_cb > k_top);
                double ts_a = pf_prof ? (cuda_.sync_stream(comp_s), now_ms()) : 0.0;
                if (is_sparse) {
                    if (!d_k_pool ||
                        !cuda_.launch_qsa_indexer_score_f16(d_pf_idx_q_ + static_cast<uint64_t>(t0) * 512u * sizeof(float),
                                                            d_k_pool, d_pf_qsa_scores_,
                                                            static_cast<int32_t>(m_pos), max_cb,
                                                            static_cast<int32_t>(mB), comp_s)) {
                        err = "Wave4 QSA T1-resident indexer score failed at blk." + std::to_string(il);
                        return false;
                    }
                }
                double ts_b = pf_prof ? (cuda_.sync_stream(comp_s), now_ms()) : 0.0;
                if (pf_prof) p_isc += (ts_b - ts_a);
                if (!cuda_.launch_qsa_indexer_topk_fused(d_pf_qsa_scores_, static_cast<int32_t>(m_pos),
                                                         max_cb, k_top, static_cast<int32_t>(mB),
                                                         d_pf_qsa_sel_blks_, d_pf_qsa_n_sel_, comp_s)) {
                    err = "Wave4 QSA T1-resident topk failed at blk." + std::to_string(il);
                    return false;
                }
                double ts_c = pf_prof ? (cuda_.sync_stream(comp_s), now_ms()) : 0.0;
                if (pf_prof) p_itk += (ts_c - ts_b);
                // Wave 5 #121: 2Qx8H 4-warp KV-split FP16-TC (tc2q) for sparse / small-mB (eliminates 8Q union inflation!),
                // keeping 8Qx8H FP16-TC (tc8q) for dense short-context mB >= 8!
                const bool tc_ok    = !force_2q && (prefill_exec_.tc_mode() != PrefillTcMode::FP32);
                const bool use_tc2q = tc_ok && has_tc2q_kern && !force_tc8q &&
                                      (is_sparse || force_tc2q || mB < 8u || !has_tc8q_kern);
                const bool use_tc8q = tc_ok && !use_tc2q && has_tc8q_kern && (mB >= 4u);
                const bool use_2q   = !use_tc2q && !use_tc8q && has_2q_kern && (mB >= 2u);
                const bool ok_gqa =
                    use_tc2q
                        ? cuda_.launch_qsa_sparse_gqa_prefill_tc2q_f16(
                              d_pf_q_cur_    + static_cast<uint64_t>(t0) * 4096u * sizeof(float),
                              d_pf_q_gate_   + static_cast<uint64_t>(t0) * 4096u * sizeof(float),
                              t1_base, d_pf_qsa_sel_blks_, /*selected_t1_slots=*/0ULL, d_pf_qsa_n_sel_,
                              d_pf_blk_to_t1_, /*tail_blk_id=*/-1, -1, -1,
                              static_cast<int32_t>(m_pos), k_top, /*n_splits=*/1, /*kv_layout_mode=*/0,
                              d_pf_attn_out_ + static_cast<uint64_t>(t0) * 4096u * sizeof(float),
                              0ULL, static_cast<int32_t>(mB), comp_s)
                    : use_tc8q
                        ? cuda_.launch_qsa_sparse_gqa_prefill_tc_f16(
                              d_pf_q_cur_    + static_cast<uint64_t>(t0) * 4096u * sizeof(float),
                              d_pf_q_gate_   + static_cast<uint64_t>(t0) * 4096u * sizeof(float),
                              t1_base, d_pf_qsa_sel_blks_, /*selected_t1_slots=*/0ULL, d_pf_qsa_n_sel_,
                              d_pf_blk_to_t1_, /*tail_blk_id=*/-1, -1, -1,
                              static_cast<int32_t>(m_pos), k_top, /*n_splits=*/1, /*kv_layout_mode=*/0,
                              d_pf_attn_out_ + static_cast<uint64_t>(t0) * 4096u * sizeof(float),
                              0ULL, static_cast<int32_t>(mB), comp_s)
                    : use_2q
                        ? cuda_.launch_qsa_sparse_gqa_prefill_f16(
                              d_pf_q_cur_    + static_cast<uint64_t>(t0) * 4096u * sizeof(float),
                              d_pf_q_gate_   + static_cast<uint64_t>(t0) * 4096u * sizeof(float),
                              t1_base, d_pf_qsa_sel_blks_, /*selected_t1_slots=*/0ULL, d_pf_qsa_n_sel_,
                              d_pf_blk_to_t1_, /*tail_blk_id=*/-1, -1, -1,
                              static_cast<int32_t>(m_pos), k_top, /*n_splits=*/1, /*kv_layout_mode=*/0,
                              d_pf_attn_out_ + static_cast<uint64_t>(t0) * 4096u * sizeof(float),
                              0ULL, static_cast<int32_t>(mB), comp_s)
                        : cuda_.launch_qsa_sparse_gqa_f16(
                              d_pf_q_cur_    + static_cast<uint64_t>(t0) * 4096u * sizeof(float),
                              d_pf_q_gate_   + static_cast<uint64_t>(t0) * 4096u * sizeof(float),
                              t1_base, d_pf_qsa_sel_blks_, /*selected_t1_slots=*/0ULL, d_pf_qsa_n_sel_,
                              d_pf_blk_to_t1_, /*tail_blk_id=*/-1, -1, -1,
                              static_cast<int32_t>(m_pos), k_top, /*n_splits=*/1, /*kv_layout_mode=*/0,
                              d_pf_attn_out_ + static_cast<uint64_t>(t0) * 4096u * sizeof(float),
                              0ULL, static_cast<int32_t>(mB), comp_s);
                if (!ok_gqa) {
                    err = "Wave4 QSA T1-resident sparse GQA failed at blk." + std::to_string(il);
                    return false;
                }
                if (pf_prof) { cuda_.sync_stream(comp_s); p_gqa += (now_ms() - ts_c); }
            }
        } else {
        ++t1_misses;
        // Wave 6 (#161): Dual Mini-Batch Async NVMe Lookahead Prefetch (ch=0/1 ping-pong, +0 B extra pinned RAM!)
        // Overlaps mB[i+1] background QD=64 IOCP NVMe gather 100% with mB[i] GPU Flash-GQA!
        const uint32_t safe_dual_mb = std::max<uint32_t>(
            4u, std::min<uint32_t>(safe_sparse_mb, std::max<uint32_t>(4u, t1_cap / 2048u)));
        const uint32_t step_mb = (sub_max_cb <= k_top) ? std::min<uint32_t>(64u, sB) : safe_dual_mb;

        struct MbSlice { uint32_t t0; uint32_t mB; uint32_t m_pos; int32_t max_cb; uint32_t first_tb; uint32_t last_tb; bool is_sparse; };
        std::vector<MbSlice> slices;
        slices.reserve((sB + step_mb - 1u) / step_mb);
        for (uint32_t t0 = 0; t0 < sB; t0 += step_mb) {
            const uint32_t mB       = std::min<uint32_t>(step_mb, sB - t0);
            const uint32_t m_pos    = sub_pos + t0;
            const int32_t  max_cb   = static_cast<int32_t>((m_pos + mB) >> 2);
            const uint32_t first_tb = m_pos >> 2;
            const uint32_t last_tb  = (m_pos + mB - 1u) >> 2;
            slices.push_back(MbSlice{t0, mB, m_pos, max_cb, first_tb, last_tb, (max_cb > k_top)});
        }

        const uint64_t sel_stride_bytes  = 64ULL * 512ULL * sizeof(uint32_t);
        const uint64_t nsel_stride_bytes = 64ULL * sizeof(int32_t);
        bool ch_has_fetch[2] = {false, false};

        auto launch_prepare_fetch = [&](size_t idx, uint32_t ch) -> bool {
            const MbSlice& sl = slices[idx];
            const CUdeviceptr_t d_sel_ch  = d_pf_qsa_sel_blks_ + static_cast<uint64_t>(ch) * sel_stride_bytes;
            const CUdeviceptr_t d_nsel_ch = d_pf_qsa_n_sel_    + static_cast<uint64_t>(ch) * nsel_stride_bytes;
            fetch_blks.clear();
            if (!sl.is_sparse) {
                if (!cuda_.launch_qsa_indexer_topk_fused(d_pf_qsa_scores_, static_cast<int32_t>(sl.m_pos),
                                                         sl.max_cb, k_top, static_cast<int32_t>(sl.mB),
                                                         d_sel_ch, d_nsel_ch, comp_s)) {
                    err = "Wave6 QSA short-ctx topk failed at blk." + std::to_string(il);
                    return false;
                }
                for (uint32_t b = 0; b <= sl.last_tb; ++b) fetch_blks.push_back(b);
            } else {
                if (!d_k_pool ||
                    !cuda_.launch_qsa_indexer_score_f16(d_pf_idx_q_ + static_cast<uint64_t>(sl.t0) * 512u * sizeof(float),
                                                        d_k_pool, d_pf_qsa_scores_,
                                                        static_cast<int32_t>(sl.m_pos), sl.max_cb,
                                                        static_cast<int32_t>(sl.mB), comp_s) ||
                    !cuda_.launch_qsa_indexer_topk_fused(d_pf_qsa_scores_, static_cast<int32_t>(sl.m_pos),
                                                         sl.max_cb, k_top, static_cast<int32_t>(sl.mB),
                                                         d_sel_ch, d_nsel_ch, comp_s) ||
                    !cuda_.d2h_async(h_sel_blks.data(), d_sel_ch,
                                     static_cast<size_t>(sl.mB) * static_cast<size_t>(k_top) * sizeof(uint32_t), comp_s) ||
                    !cuda_.d2h_async(h_n_sel.data(), d_nsel_ch, static_cast<size_t>(sl.mB) * sizeof(int32_t), comp_s) ||
                    !cuda_.sync_stream(comp_s)) {
                    err = "Wave6 QSA sparse indexer score/topk failed at blk." + std::to_string(il);
                    return false;
                }
                if (++cur_gen == 0u) {
                    std::fill(seen_gen.begin(), seen_gen.end(), 0u);
                    cur_gen = 1u;
                }
                for (uint32_t m = 0; m < sl.mB; ++m) {
                    const int32_t ns = std::max<int32_t>(0, std::min<int32_t>(k_top, h_n_sel[m]));
                    const uint32_t* row = h_sel_blks.data() + static_cast<size_t>(m) * static_cast<size_t>(k_top);
                    for (int32_t bi = 0; bi < ns; ++bi) {
                        const uint32_t bid = row[bi];
                        if (bid < seen_gen.size() && seen_gen[bid] != cur_gen) {
                            seen_gen[bid] = cur_gen;
                            fetch_blks.push_back(bid);
                        }
                    }
                }
                for (uint32_t tb = sl.first_tb; tb <= sl.last_tb; ++tb) {
                    if (tb < seen_gen.size() && seen_gen[tb] != cur_gen) {
                        seen_gen[tb] = cur_gen;
                        fetch_blks.push_back(tb);
                    }
                }
            }
            ch_has_fetch[ch] = !fetch_blks.empty();
            if (ch_has_fetch[ch]) {
                if (!tiered_kv_.begin_fetch_top512_async(slot_id, il, fetch_blks.data(), fetch_blks.size(),
                                                         err, /*prefill_mode=*/true, /*prefetch_slot=*/ch)) {
                    return false;
                }
            }
            return true;
        };

        if (!slices.empty() && !launch_prepare_fetch(0u, 0u)) return false;

        for (size_t mi = 0; mi < slices.size(); ++mi) {
            const uint32_t cur_ch  = static_cast<uint32_t>(mi & 1u);
            const uint32_t next_ch = cur_ch ^ 1u;
            const MbSlice& sl      = slices[mi];
            const CUdeviceptr_t d_sel_cur  = d_pf_qsa_sel_blks_ + static_cast<uint64_t>(cur_ch) * sel_stride_bytes;
            const CUdeviceptr_t d_nsel_cur = d_pf_qsa_n_sel_    + static_cast<uint64_t>(cur_ch) * nsel_stride_bytes;

            // Kick off lookahead score+topk+NVMe background pump for mB[mi+1] WHILE mB[mi] NVMe IO is in flight!
            if (mi + 1u < slices.size()) {
                if (!launch_prepare_fetch(mi + 1u, next_ch)) {
                    if (ch_has_fetch[cur_ch]) tiered_kv_.release_fetch_pins(slot_id, il, cur_ch);
                    return false;
                }
            }

            GatheredTopBlocks gathered{};
            if (ch_has_fetch[cur_ch]) {
                if (!tiered_kv_.wait_and_gather_top512(slot_id, il, gathered, err, cur_ch)) {
                    if (mi + 1u < slices.size() && ch_has_fetch[next_ch]) tiered_kv_.release_fetch_pins(slot_id, il, next_ch);
                    return false;
                }
                for (size_t i = 0; i < gathered.block_ids.size(); ++i) {
                    const uint32_t bid = gathered.block_ids[i];
                    if (bid < h_blk_to_t1.size()) h_blk_to_t1[bid] = gathered.t1_slots[i];
                }
                if (!cuda_.h2d_async(d_pf_blk_to_t1_, h_blk_to_t1.data(),
                                     static_cast<size_t>(sl.last_tb + 1u) * sizeof(int32_t), comp_s)) {
                    tiered_kv_.release_fetch_pins(slot_id, il, cur_ch);
                    if (mi + 1u < slices.size() && ch_has_fetch[next_ch]) tiered_kv_.release_fetch_pins(slot_id, il, next_ch);
                    err = "Wave6 QSA prefill blk_to_t1 H2D failed at blk." + std::to_string(il);
                    return false;
                }
            }

            // Launch mB[mi] Flash-GQA on GPU (overlaps 100% with mB[mi+1] background QD=64 IOCP NVMe reads!)
            const bool tc_ok    = !force_2q && (prefill_exec_.tc_mode() != PrefillTcMode::FP32);
            const bool use_tc2q = tc_ok && has_tc2q_kern && !force_tc8q &&
                                  (sl.is_sparse || force_tc2q || sl.mB < 8u || !has_tc8q_kern);
            const bool use_tc8q = tc_ok && !use_tc2q && has_tc8q_kern && (sl.mB >= 4u);
            const bool use_2q   = !use_tc2q && !use_tc8q && has_2q_kern && (sl.mB >= 2u);
            const bool ok_gqa =
                use_tc2q
                    ? cuda_.launch_qsa_sparse_gqa_prefill_tc2q_f16(
                          d_pf_q_cur_    + static_cast<uint64_t>(sl.t0) * 4096u * sizeof(float),
                          d_pf_q_gate_   + static_cast<uint64_t>(sl.t0) * 4096u * sizeof(float),
                          t1_base, d_sel_cur, /*selected_t1_slots=*/0ULL, d_nsel_cur,
                          d_pf_blk_to_t1_, /*tail_blk_id=*/-1, -1, -1,
                          static_cast<int32_t>(sl.m_pos), k_top, /*n_splits=*/1, /*kv_layout_mode=*/0,
                          d_pf_attn_out_ + static_cast<uint64_t>(sl.t0) * 4096u * sizeof(float),
                          0ULL, static_cast<int32_t>(sl.mB), comp_s)
                : use_tc8q
                    ? cuda_.launch_qsa_sparse_gqa_prefill_tc_f16(
                          d_pf_q_cur_    + static_cast<uint64_t>(sl.t0) * 4096u * sizeof(float),
                          d_pf_q_gate_   + static_cast<uint64_t>(sl.t0) * 4096u * sizeof(float),
                          t1_base, d_sel_cur, /*selected_t1_slots=*/0ULL, d_nsel_cur,
                          d_pf_blk_to_t1_, /*tail_blk_id=*/-1, -1, -1,
                          static_cast<int32_t>(sl.m_pos), k_top, /*n_splits=*/1, /*kv_layout_mode=*/0,
                          d_pf_attn_out_ + static_cast<uint64_t>(sl.t0) * 4096u * sizeof(float),
                          0ULL, static_cast<int32_t>(sl.mB), comp_s)
                : use_2q
                    ? cuda_.launch_qsa_sparse_gqa_prefill_f16(
                          d_pf_q_cur_    + static_cast<uint64_t>(sl.t0) * 4096u * sizeof(float),
                          d_pf_q_gate_   + static_cast<uint64_t>(sl.t0) * 4096u * sizeof(float),
                          t1_base, d_sel_cur, /*selected_t1_slots=*/0ULL, d_nsel_cur,
                          d_pf_blk_to_t1_, /*tail_blk_id=*/-1, -1, -1,
                          static_cast<int32_t>(sl.m_pos), k_top, /*n_splits=*/1, /*kv_layout_mode=*/0,
                          d_pf_attn_out_ + static_cast<uint64_t>(sl.t0) * 4096u * sizeof(float),
                          0ULL, static_cast<int32_t>(sl.mB), comp_s)
                    : cuda_.launch_qsa_sparse_gqa_f16(
                          d_pf_q_cur_    + static_cast<uint64_t>(sl.t0) * 4096u * sizeof(float),
                          d_pf_q_gate_   + static_cast<uint64_t>(sl.t0) * 4096u * sizeof(float),
                          t1_base, d_sel_cur, /*selected_t1_slots=*/0ULL, d_nsel_cur,
                          d_pf_blk_to_t1_, /*tail_blk_id=*/-1, -1, -1,
                          static_cast<int32_t>(sl.m_pos), k_top, /*n_splits=*/1, /*kv_layout_mode=*/0,
                          d_pf_attn_out_ + static_cast<uint64_t>(sl.t0) * 4096u * sizeof(float),
                          0ULL, static_cast<int32_t>(sl.mB), comp_s);
            if (!ok_gqa || !cuda_.sync_stream(comp_s)) {
                if (ch_has_fetch[cur_ch]) tiered_kv_.release_fetch_pins(slot_id, il, cur_ch);
                if (mi + 1u < slices.size() && ch_has_fetch[next_ch]) tiered_kv_.release_fetch_pins(slot_id, il, next_ch);
                err = "Wave6 QSA prefill sparse GQA failed at blk." + std::to_string(il);
                return false;
            }
            if (ch_has_fetch[cur_ch]) {
                tiered_kv_.release_fetch_pins(slot_id, il, cur_ch);
                ch_has_fetch[cur_ch] = false;
            }
        }
        } // end else (!all_resident_t1)

        // 4. Batched attn_output GEMM [sB, 4096] -> [sB, 2048]
        double to0 = pf_prof ? (cuda_.sync_stream(comp_s), now_ms()) : 0.0;
        if (!prefill_exec_.launch_dense_gemm(lw.attn_output.desc.type, lw.attn_output.d_ptr,
                                             d_pf_attn_out_, d_out_s, 4096, n_embd, static_cast<int32_t>(sB),
                                             comp_s, err)) {
            return false;
        }
        if (pf_prof) { cuda_.sync_stream(comp_s); p_out += (now_ms() - to0); }
        st.t_qsa_attn_ms += (now_ms() - ta0);
    }
    if (pf_prof && il == 3) {
        std::fprintf(stderr,
                     "[PF_QSA L%02u pos=%u B=%u t1=%d/%d] qkv=%.2f wkv=%.2f idx_sc=%.2f idx_tk=%.2f gqa=%.2f out=%.2f ms\n",
                     il, base_pos, B, t1_hits, t1_hits + t1_misses, p_qkv, p_wkv, p_isc, p_itk, p_gqa, p_out);
    }
    return true;
}

bool Qwen4Engine::run_mtp_prefill_catchup_wave2(const std::vector<float>& h_emb_chunk, uint32_t base_pos, uint32_t B,
                                                uint32_t slot_id, std::string& err) {
    const uint32_t il = cfg_.n_layer(); // 40
    if (il >= layers_.size() || !layers_[il].is_mtp || !tiered_kv_.has_qsa(il)) return true;
    const LayerWeights& lw = layers_[il];
    const int32_t n_embd   = static_cast<int32_t>(cfg_.n_embd);
    const int32_t hc       = static_cast<int32_t>(cfg_.hc_count);
    const int32_t hc_dim   = static_cast<int32_t>(cfg_.hc_dim());
    const int32_t idx_hd   = static_cast<int32_t>(cfg_.indexer_head_dim);
    CUstream_t comp_s      = cuda_.compute_stream();

    // Upload chunk embeddings into d_pf_mixed_ [B, 2048] (100% free after Layer 39!).
    // d_pf_res_hc_alloc_ holds [h_{base_pos-1}, h_{base_pos}, ..., h_{base_pos+B-2}] contiguously at rows 0..B-1!
    if (!cuda_.h2d_async(d_pf_mixed_, h_emb_chunk.data(), static_cast<size_t>(B) * n_embd * sizeof(float), comp_s)) {
        err = "Wave2A MTP prefill catch-up emb H2D failed";
        return false;
    }

    // Process sB <= 256 tokens at a time:
    //   - d_pf_qkvz_ (24 MiB) holds eh_in [4*256, 4096] = 16 MiB
    //   - d_pf_block_out_ (16 MiB) holds blk.40 res_hc [256, 8192] = 8 MiB
    //   - d_pf_q_cur_ (8 MiB) holds blk.40 mixed [256, 2048] = 2 MiB
    constexpr uint32_t MTP_SUB_B = 256;
    std::vector<float> h_idx_k(static_cast<size_t>(MTP_SUB_B) * idx_hd);
    std::vector<float> h_k_cur(static_cast<size_t>(MTP_SUB_B) * 512u);
    std::vector<float> h_v_cur(static_cast<size_t>(MTP_SUB_B) * 512u);

    for (uint32_t b0 = 0; b0 < B; b0 += MTP_SUB_B) {
        const uint32_t sB      = std::min<uint32_t>(MTP_SUB_B, B - b0);
        const uint32_t sub_pos = base_pos + b0;
        const CUdeviceptr_t d_emb_s   = d_pf_mixed_        + static_cast<uint64_t>(b0) * n_embd * sizeof(float);
        const CUdeviceptr_t d_hprev_s = d_pf_res_hc_alloc_ + static_cast<uint64_t>(b0) * hc_dim * sizeof(float);

        if (!cuda_.launch_mtp_eh_pack_batch(d_emb_s, d_hprev_s, lw.nextn_enorm.d_ptr, lw.nextn_hnorm.d_ptr,
                                            d_pf_qkvz_, n_embd, hc, static_cast<int32_t>(sB), cfg_.rms_norm_eps, comp_s) ||
            !prefill_exec_.launch_dense_gemm(lw.nextn_eh_proj.desc.type, lw.nextn_eh_proj.d_ptr,
                                             d_pf_qkvz_, d_pf_block_out_, 2 * n_embd, n_embd,
                                             static_cast<int32_t>(sB * hc), comp_s, err)) {
            if (err.empty()) err = "Wave2A MTP prefill eh_proj failed";
            return false;
        }
        // HC Attn Mix on blk.40 res_hc (d_pf_block_out_ [sB, 8192]) -> mixed (d_pf_q_cur_ [sB, 2048])
        if (!run_hc_mix_prefill_wave2(lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                                      d_pf_block_out_, d_pf_q_cur_, 0ULL, sB, err)) {
            return false;
        }
        // Only idx_k, K (QK-Norm + IMRoPE), and V are needed to populate exact blk.40 KV cache!
        if (!prefill_exec_.launch_dense_gemm(lw.idx_k_proj.desc.type, lw.idx_k_proj.d_ptr, d_pf_q_cur_, d_pf_idx_k_, n_embd, idx_hd, static_cast<int32_t>(sB), comp_s, err) ||
            !prefill_exec_.launch_dense_gemm(lw.attn_k.desc.type,     lw.attn_k.d_ptr,     d_pf_q_cur_, d_pf_k_,     n_embd, 512,    static_cast<int32_t>(sB), comp_s, err) ||
            !prefill_exec_.launch_dense_gemm(lw.attn_v.desc.type,     lw.attn_v.d_ptr,     d_pf_q_cur_, d_pf_v_,     n_embd, 512,    static_cast<int32_t>(sB), comp_s, err) ||
            !cuda_.launch_imrope_rmsnorm_heads(d_pf_k_, lw.attn_k_norm.d_ptr, static_cast<int32_t>(cfg_.n_head_kv),
                                               static_cast<int32_t>(cfg_.head_dim), static_cast<int32_t>(sub_pos),
                                               static_cast<int32_t>(cfg_.rope_n_rot), cfg_.rope_freq_base,
                                               cfg_.rms_norm_eps, static_cast<int32_t>(sB), comp_s) ||
            !cuda_.d2h_async(h_idx_k.data(), d_pf_idx_k_, static_cast<size_t>(sB) * idx_hd * sizeof(float), comp_s) ||
            !cuda_.d2h_async(h_k_cur.data(), d_pf_k_,     static_cast<size_t>(sB) * 512u   * sizeof(float), comp_s) ||
            !cuda_.d2h_async(h_v_cur.data(), d_pf_v_,     static_cast<size_t>(sB) * 512u   * sizeof(float), comp_s) ||
            !cuda_.sync_stream(comp_s)) {
            if (err.empty()) err = "Wave2A MTP prefill KV projection failed";
            return false;
        }
        if (!tiered_kv_.write_kv_and_indexer_batch(slot_id, il, sub_pos, sB,
                                                   h_k_cur.data(), h_v_cur.data(),
                                                   h_idx_k.data(), lw.idx_k_norm.host_f32(), err)) {
            return false;
        }
    }
    return true;
}

bool Qwen4Engine::forward_trunk_prefill_chunk_wave2(const int32_t* tokens, uint32_t B, uint32_t base_pos,
                                                    uint32_t slot_id, bool need_final_logits,
                                                    bool need_mtp_catchup, const float* h_prev_before_chunk,
                                                    std::vector<float>& final_logits_out,
                                                    std::vector<float>* h_final_out,
                                                    StageTimings& st, std::string& err) {
    err.clear();
    if (!loaded_ || !prefill_fast_active_ || B == 0 || B > pf_chunk_c_ || !tokens) {
        err = "Invalid state/arguments for forward_trunk_prefill_chunk_wave2";
        return false;
    }
    // Ensure copy_stream is exclusively owned by prefill Ping-Pong & D2H (no concurrent async decode swap)
    drain_async_dynamic_swap();

    const uint32_t n_embd  = cfg_.n_embd;   // 2048
    const uint32_t hc      = cfg_.hc_count; // 4
    const uint32_t hc_dim  = cfg_.hc_dim(); // 8192
    const uint32_t n_ff    = cfg_.n_ff_exp; // 512
    const uint32_t n_exp   = cfg_.n_expert; // 256
    const uint32_t k_used  = cfg_.n_expert_used; // 8
    const uint32_t n_trunk = cfg_.n_layer();
    CUstream_t comp_s      = cuda_.compute_stream();
    CUstream_t copy_s      = cuda_.copy_stream();

    // 1. Fire QD=64 async IOCP PLE N-gram prefetch for all B chunk tokens BEFORE Layer 0!
    const int32_t prev1 = tiered_kv_.prev_token(slot_id, 1);
    const int32_t prev2 = tiered_kv_.prev_token(slot_id, 2);
    const bool use_ple  = cfg_.has_ple && ple_.is_open();
    const PleStats ple_before = use_ple ? ple_.stats() : PleStats{};
    std::vector<int32_t> ple_rows;
    if (use_ple) {
        ple_rows.resize(static_cast<size_t>(B) * cfg_.ple_n_heads);
        compute_ple_row_indices_sequential(cfg_, tokens, B, prev1, prev2, ple_rows.data());
        if (!ple_.prefetch_async(ple_rows.data(), ple_rows.size(), err)) return false;
    }
    for (uint32_t i = 0; i < B; ++i) tiered_kv_.push_token_history(slot_id, tokens[i]);

    // 2. Lookup B token embeddings -> H2D -> broadcast to d_pf_res_hc_ [B, 8192]
    std::vector<float> h_emb_chunk(static_cast<size_t>(B) * n_embd);
    if (!lookup_tok_embd_f32(tokens, B, h_emb_chunk.data(), err)) return false;

    if (need_mtp_catchup) {
        if (h_prev_before_chunk != nullptr) {
            if (!cuda_.h2d_async(d_pf_res_hc_alloc_, h_prev_before_chunk, hc_dim * sizeof(float), comp_s)) {
                err = "Wave2A prefill h_prev carry H2D failed";
                return false;
            }
        } else {
            cuda_.memset_zero_async(d_pf_res_hc_alloc_, hc_dim * sizeof(float), comp_s);
        }
    }
    if (!cuda_.h2d_async(d_pf_mixed_, h_emb_chunk.data(), h_emb_chunk.size() * sizeof(float), comp_s) ||
        !cuda_.launch_broadcast_hc_batch(d_pf_mixed_, d_pf_res_hc_,
                                         static_cast<int32_t>(n_embd), static_cast<int32_t>(hc),
                                         static_cast<int32_t>(B), comp_s)) {
        err = "Wave2A prefill embedding H2D/broadcast failed";
        return false;
    }

    // Reusable pinned host buffers for overlapped copy_stream D2H (falls back to vector if unpinned)
    std::vector<float>   h_router_fb(h_pf_router_pin_ ? 0 : static_cast<size_t>(B) * n_exp);
    std::vector<float>   h_moe_x_fb(h_pf_moe_x_pin_   ? 0 : static_cast<size_t>(B) * n_embd);
    float* const         h_router_ptr = h_pf_router_pin_ ? h_pf_router_pin_ : h_router_fb.data();
    float* const         h_moe_x_ptr  = h_pf_moe_x_pin_  ? h_pf_moe_x_pin_  : h_moe_x_fb.data();
    std::vector<int32_t> top_ids(static_cast<size_t>(B) * k_used);
    std::vector<float>   top_w(static_cast<size_t>(B) * k_used);

    // 3. Execute all 40 trunk layers with chunk size B (<= 4096)
    static const bool pf_prof = (std::getenv("QWEN4_PF_PROFILE") != nullptr && std::getenv("QWEN4_PF_PROFILE")[0] == '1');
    double sp_ple = 0, sp_hca = 0, sp_gdn_qkv = 0, sp_gdn_3st = 0, sp_gdn_out = 0, sp_qsa = 0;
    double sp_hcp1 = 0, sp_hcb = 0, sp_rtr = 0, sp_sh = 0, sp_d2h = 0, sp_moe_tot = 0, sp_moe_gpu = 0, sp_moe_cpu = 0, sp_hcp2 = 0;
    uint32_t sp_slabs = 0, sp_hot_p = 0, sp_gslab_p = 0, sp_cpu_p = 0;
    bool pending_hc_post = false;

    for (uint32_t il = 0; il < n_trunk; ++il) {
        const LayerWeights& lw = layers_[il];

        // Layer-1 PLE N-gram injection (B tokens sequential in registers!)
        if (lw.has_ple && use_ple) {
            std::vector<float> h_ple_emb(static_cast<size_t>(B) * n_embd);
            const double wait_before = ple_.stats().io_wait_ms;
            if (!ple_.wait_and_gather_f32(ple_rows.data(), ple_rows.size(), h_ple_emb.data(), err)) return false;
            st.ngram_io_wait_ms += (ple_.stats().io_wait_ms - wait_before);

            if (pf_prof) cuda_.sync_stream(comp_s);
            const double tp0 = now_ms();
            if (!cuda_.h2d_async(d_pf_mixed_, h_ple_emb.data(), h_ple_emb.size() * sizeof(float), comp_s)) {
                err = "Wave2A prefill PLE H2D failed";
                return false;
            }
            for (uint32_t b0 = 0; b0 < B; b0 += PF_SUB_B) {
                const int32_t sB = static_cast<int32_t>(std::min<uint32_t>(PF_SUB_B, B - b0));
                const CUdeviceptr_t d_in_s  = d_pf_mixed_  + static_cast<uint64_t>(b0) * n_embd * sizeof(float);
                const CUdeviceptr_t d_res_s = d_pf_res_hc_ + static_cast<uint64_t>(b0) * hc_dim * sizeof(float);
                if (!prefill_exec_.launch_dense_gemm(lw.ple_key.desc.type, lw.ple_key.d_ptr, d_in_s, d_pf_xn_, n_embd, hc_dim, sB, comp_s, err) ||
                    !prefill_exec_.launch_dense_gemm(lw.ple_value.desc.type, lw.ple_value.d_ptr, d_in_s, d_pf_block_out_, n_embd, n_embd, sB, comp_s, err) ||
                    !cuda_.launch_ple_inject_fused(d_res_s, d_pf_xn_, d_pf_block_out_,
                                                   lw.ple_norm_key.d_ptr, lw.ple_norm_query.d_ptr,
                                                   lw.ple_norm_conv.d_ptr, lw.d_ple_conv1d_f32,
                                                   d_ple_hist_slots_[slot_id], 0ULL, 0ULL,
                                                   sB, /*write_state=*/1, cfg_.rms_norm_eps, comp_s)) {
                    if (err.empty()) err = "Wave2A prefill PLE inject failed";
                    return false;
                }
            }
            if (pf_prof) cuda_.sync_stream(comp_s);
            const double tp_d = now_ms() - tp0;
            st.t_ple_compute_ms += tp_d;
            sp_ple += tp_d;
        }

        // Sub-block A: Fused (prev FFN post-combine + HC Attn Mix) -> GDN or QSA
        {
            if (pf_prof) cuda_.sync_stream(comp_s);
            const double th0 = now_ms();
            if (!run_hc_mix_prefill_wave2(lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                                          d_pf_res_hc_, d_pf_mixed_, d_pf_inj_, B, err,
                                          pending_hc_post ? d_pf_block_out_ : 0ULL,
                                          pending_hc_post ? d_pf_inj_       : 0ULL)) {
                return false;
            }
            pending_hc_post = false;
            if (pf_prof) cuda_.sync_stream(comp_s);
            const double th_d = now_ms() - th0;
            st.t_hc_ms += th_d;
            sp_hca += th_d;
        }

        if (lw.is_recurrent) {
            const double tg0 = now_ms();
            const size_t gi = static_cast<size_t>(gdn_layer_to_idx_[il]);
            const CUdeviceptr_t d_S    = d_gdn_S_all_[slot_id]    + gi * d_gdn_S_bytes_;
            const CUdeviceptr_t d_conv = d_gdn_conv_all_[slot_id] + gi * d_gdn_conv_bytes_;
            static const bool force_gdn_col = (std::getenv("QWEN4_FORCE_GDN_COL") != nullptr && std::getenv("QWEN4_FORCE_GDN_COL")[0] == '1');
            const bool has_gdn_chunkwy = !force_gdn_col && (cuda_.get_kernel("q4_gdn_prefill_chunkwy_f32") != nullptr);
            const bool has_gdn_3stage  = (cuda_.get_kernel("q4_gdn_prefill_col_f32") != nullptr) || has_gdn_chunkwy;
            const CUdeviceptr_t d_gdn_q_p  = d_pf_xn_;
            const CUdeviceptr_t d_gdn_k_p  = d_pf_xn_ + (4ULL << 20);
            const CUdeviceptr_t d_gdn_v_p  = d_pf_xn_ + (8ULL << 20);
            const CUdeviceptr_t d_gdn_g_p  = d_pf_lo_;
            const CUdeviceptr_t d_gdn_bt_p = d_pf_lo_ + (64ULL << 10);
            for (uint32_t b0 = 0; b0 < B; b0 += PF_SUB_B) {
                const int32_t sB = static_cast<int32_t>(std::min<uint32_t>(PF_SUB_B, B - b0));
                const CUdeviceptr_t d_mix_s = d_pf_mixed_     + static_cast<uint64_t>(b0) * n_embd * sizeof(float);
                const CUdeviceptr_t d_out_s = d_pf_block_out_ + static_cast<uint64_t>(b0) * n_embd * sizeof(float);
                double tga = pf_prof ? (cuda_.sync_stream(comp_s), now_ms()) : 0.0;
                bool ok_g =
                    prefill_exec_.launch_dense_gemm(lw.attn_qkv_gate.desc.type, lw.attn_qkv_gate.d_ptr, d_mix_s, d_pf_qkvz_, n_embd, 12288, sB, comp_s, err, PrefillProjKind::HEAVY_ATTN_QKV_OUT) &&
                    prefill_exec_.launch_dense_gemm(lw.ssm_beta_alpha.desc.type, lw.ssm_beta_alpha.d_ptr, d_mix_s, d_pf_ba_, n_embd, 64, sB, comp_s, err, PrefillProjKind::SENSITIVE_SSM_CTRL);
                double tgb = pf_prof ? (cuda_.sync_stream(comp_s), now_ms()) : 0.0;
                if (pf_prof) sp_gdn_qkv += (tgb - tga);
                if (ok_g) {
                    if (has_gdn_3stage && sB >= 4) {
                        ok_g =
                            cuda_.launch_gdn_prefill_prep(d_pf_qkvz_, d_pf_ba_,
                                                          lw.ssm_conv1d.d_ptr, lw.ssm_dt_bias.d_ptr, lw.ssm_a.d_ptr,
                                                          d_conv, d_gdn_q_p, d_gdn_k_p, d_gdn_v_p, /*z_out=*/0ULL,
                                                          d_gdn_g_p, d_gdn_bt_p, sB, 12288, /*z_sep=*/0ULL,
                                                          /*write_state=*/1, cfg_.rms_norm_eps, comp_s) &&
                            ((has_gdn_chunkwy && sB >= 16)
                                 ? cuda_.launch_gdn_prefill_chunkwy(d_gdn_q_p, d_gdn_k_p, d_gdn_v_p, d_gdn_g_p, d_gdn_bt_p,
                                                                    d_S, d_pf_q_cur_, sB, /*write_state=*/1, comp_s)
                                 : cuda_.launch_gdn_prefill_col(d_gdn_q_p, d_gdn_k_p, d_gdn_v_p, d_gdn_g_p, d_gdn_bt_p,
                                                                d_S, d_pf_q_cur_, sB, /*write_state=*/1, comp_s)) &&
                            cuda_.launch_gdn_prefill_norm_gate(d_pf_q_cur_, d_pf_qkvz_, lw.ssm_norm.d_ptr,
                                                               d_pf_q_cur_, sB, 12288, 8192, cfg_.rms_norm_eps, comp_s);
                    } else {
                        ok_g = cuda_.launch_gdn_step_fused(d_pf_qkvz_, d_pf_ba_,
                                                           lw.ssm_conv1d.d_ptr, lw.ssm_dt_bias.d_ptr, lw.ssm_a.d_ptr, lw.ssm_norm.d_ptr,
                                                           d_S, d_conv, d_pf_q_cur_, 0, 0, 0, 0, 0,
                                                           sB, 12288, 0ULL, /*write_state=*/1, cfg_.rms_norm_eps, comp_s);
                    }
                }
                double tgc = pf_prof ? (cuda_.sync_stream(comp_s), now_ms()) : 0.0;
                if (pf_prof) sp_gdn_3st += (tgc - tgb);
                if (ok_g) {
                    ok_g = prefill_exec_.launch_dense_gemm(lw.ssm_out.desc.type, lw.ssm_out.d_ptr, d_pf_q_cur_, d_out_s, 4096, n_embd, sB, comp_s, err);
                }
                if (pf_prof) { cuda_.sync_stream(comp_s); sp_gdn_out += (now_ms() - tgc); }
                if (!ok_g) {
                    if (err.empty()) err = "Wave2A prefill GDN failed at blk." + std::to_string(il);
                    return false;
                }
            }
            st.t_gdn_ms += (now_ms() - tg0);
        } else {
            double tq0 = pf_prof ? (cuda_.sync_stream(comp_s), now_ms()) : 0.0;
            if (!run_qsa_layer_prefill_wave2(il, slot_id, base_pos, B, st, err)) return false;
            if (pf_prof) { cuda_.sync_stream(comp_s); sp_qsa += (now_ms() - tq0); }
        }

        // Sub-block B: Fused (Sub-block A post-combine + HC FFN Mix) -> Overlapped Pinned D2H + Router + Shared + MoE
        {
            if (pf_prof) cuda_.sync_stream(comp_s);
            const double th2 = now_ms();
            if (!run_hc_mix_prefill_wave2(lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up,
                                          d_pf_res_hc_, d_pf_mixed_, d_pf_inj_, B, err,
                                          d_pf_block_out_, d_pf_inj_)) {
                return false;
            }
            if (pf_prof) cuda_.sync_stream(comp_s);
            const double th_d = now_ms() - th2;
            st.t_hc_ms += th_d;
            sp_hcb += th_d;
        }

        // Router [B, 256] + Shared Expert [B, 2048] overlapped with pinned copy_stream D2H of d_pf_mixed_ & d_pf_router_!
        const double tm0 = now_ms();
        const CUdeviceptr_t d_sh_out  = d_pf_qkvz_;   // [B, 2048] <= 32 MiB
        const CUdeviceptr_t d_sh_gate = d_pf_q_cur_;  // [B, 512]  <= 8 MiB
        const CUdeviceptr_t d_sh_up   = d_pf_q_gate_; // [B, 512]  <= 8 MiB
        const bool overlap_d2h = (!pf_prof && h_pf_moe_x_pin_ != nullptr && h_pf_router_pin_ != nullptr && ev_pf_mixed_ready_ != nullptr);
        bool ok_sh_pf = true;
        if (overlap_d2h) {
            ok_sh_pf =
                cuda_.record_event(ev_pf_mixed_ready_, comp_s) &&
                cuda_.wait_event(ev_pf_mixed_ready_, copy_s) &&
                cuda_.d2h_async(h_moe_x_ptr, d_pf_mixed_, static_cast<size_t>(B) * n_embd * sizeof(float), copy_s);
        }
        double tr0 = pf_prof ? (cuda_.sync_stream(comp_s), now_ms()) : 0.0;
        if (ok_sh_pf) {
            ok_sh_pf =
                cuda_.launch_matmul(lw.ffn_gate_inp.desc.type, lw.ffn_gate_inp.d_ptr,
                                    d_pf_mixed_, d_pf_router_, static_cast<int32_t>(n_embd),
                                    static_cast<int32_t>(n_exp), static_cast<int32_t>(B), comp_s) &&
                cuda_.launch_shared_gate_batch(d_pf_mixed_, lw.ffn_gate_inp_shexp.d_ptr, d_pf_shared_gate_,
                                               static_cast<int32_t>(n_embd), static_cast<int32_t>(B), comp_s);
        }
        if (ok_sh_pf && overlap_d2h) {
            ok_sh_pf =
                cuda_.record_event(ev_router_ready_, comp_s) &&
                cuda_.wait_event(ev_router_ready_, copy_s) &&
                cuda_.d2h_async(h_router_ptr, d_pf_router_, static_cast<size_t>(B) * n_exp * sizeof(float), copy_s);
        }
        double tr1 = pf_prof ? (cuda_.sync_stream(comp_s), now_ms()) : 0.0;
        if (pf_prof) sp_rtr += (tr1 - tr0);
        if (ok_sh_pf) {
            ok_sh_pf =
                prefill_exec_.launch_dense_gemm(lw.ffn_gate_shexp.desc.type, lw.ffn_gate_shexp.d_ptr,
                                                d_pf_mixed_, d_sh_gate, static_cast<int32_t>(n_embd),
                                                static_cast<int32_t>(n_ff), static_cast<int32_t>(B), comp_s, err, PrefillProjKind::HEAVY_MOE_FFN) &&
                prefill_exec_.launch_dense_gemm(lw.ffn_up_shexp.desc.type, lw.ffn_up_shexp.d_ptr,
                                                d_pf_mixed_, d_sh_up, static_cast<int32_t>(n_embd),
                                                static_cast<int32_t>(n_ff), static_cast<int32_t>(B), comp_s, err, PrefillProjKind::HEAVY_MOE_FFN) &&
                cuda_.launch_silu_mul(d_sh_gate, d_sh_up, d_sh_gate, static_cast<int32_t>(B * n_ff), comp_s) &&
                prefill_exec_.launch_dense_gemm(lw.ffn_down_shexp.desc.type, lw.ffn_down_shexp.d_ptr,
                                                d_sh_gate, d_sh_out, static_cast<int32_t>(n_ff),
                                                static_cast<int32_t>(n_embd), static_cast<int32_t>(B), comp_s, err, PrefillProjKind::HEAVY_MOE_FFN);
        }
        double tr2 = pf_prof ? (cuda_.sync_stream(comp_s), now_ms()) : 0.0;
        if (pf_prof) sp_sh += (tr2 - tr1);
        if (ok_sh_pf) {
            if (overlap_d2h) {
                ok_sh_pf = cuda_.sync_copy();
            } else {
                ok_sh_pf =
                    cuda_.d2h_async(h_router_ptr, d_pf_router_, static_cast<size_t>(B) * n_exp  * sizeof(float), comp_s) &&
                    cuda_.d2h_async(h_moe_x_ptr,  d_pf_mixed_,  static_cast<size_t>(B) * n_embd * sizeof(float), comp_s) &&
                    cuda_.sync_stream(comp_s);
            }
        }
        if (pf_prof) sp_d2h += (now_ms() - tr2);
        if (!ok_sh_pf) {
            if (err.empty()) err = "Wave2A prefill MoE router/shared failed at blk." + std::to_string(il);
            return false;
        }

        const bool track_calib = !calib_hit_counts_.empty() && il < n_trunk;
        const bool track_dyn   = opts_.dynamic_promote && il < n_trunk;
        if (track_calib && il == 0) calib_total_tokens_ += B;
        const size_t calib_layer_base = static_cast<size_t>(il) * n_exp;
        const uint32_t dyn_b_start = (B > 256u) ? (B - 256u) : 0u;
        for (uint32_t b = 0; b < B; ++b) {
            int32_t* ids_b = top_ids.data() + static_cast<size_t>(b) * k_used;
            ops::moe_route_top8(h_router_ptr + static_cast<size_t>(b) * n_exp,
                                n_exp, k_used,
                                ids_b,
                                top_w.data() + static_cast<size_t>(b) * k_used);
            if (track_calib) {
                for (uint32_t r = 0; r < k_used; ++r) {
                    const uint32_t eid = static_cast<uint32_t>(ids_b[r]);
                    if (eid < n_exp) ++calib_hit_counts_[calib_layer_base + eid];
                }
            }
            if (track_dyn && b >= dyn_b_start) {
                if (il == 0) planner_.begin_session_token();
                planner_.record_session_layer_hits(il, ids_b, k_used);
            }
        }

        PrefillMoELayerInputs moe_in{};
        moe_in.gate_type              = lw.ffn_gate_exps.desc.type;
        moe_in.up_type                = lw.ffn_up_exps.desc.type;
        moe_in.down_type              = lw.ffn_down_exps.desc.type;
        moe_in.h_cold_gate_ptrs       = lw.cold_exp_gate_ptrs.empty() ? nullptr : lw.cold_exp_gate_ptrs.data();
        moe_in.h_cold_up_ptrs         = lw.cold_exp_up_ptrs.empty()   ? nullptr : lw.cold_exp_up_ptrs.data();
        moe_in.h_cold_down_ptrs       = lw.cold_exp_down_ptrs.empty() ? nullptr : lw.cold_exp_down_ptrs.data();
        moe_in.gate_expert_bytes      = lw.expert_gate_bytes;
        moe_in.up_expert_bytes        = lw.expert_up_bytes;
        moe_in.down_expert_bytes      = lw.expert_down_bytes;
        moe_in.cold_ncl4_mask         = lw.cold_exp_is_ncl4.empty() ? nullptr : lw.cold_exp_is_ncl4.data();
        moe_in.ncl4_gate_expert_bytes = lw.ncl4_gate_bytes;
        moe_in.ncl4_up_expert_bytes   = lw.ncl4_up_bytes;
        moe_in.ncl4_down_expert_bytes = lw.ncl4_down_bytes;
        moe_in.enable_cpu_i16_madd    = opts_.cpu_i16_madd;
        moe_in.hot_exp_gate           = lw.hot_exp_gate.data();
        moe_in.hot_exp_up             = lw.hot_exp_up.data();
        moe_in.hot_exp_down           = lw.hot_exp_down.data();
        moe_in.d_shared_out      = d_sh_out;
        moe_in.d_shared_gate     = d_pf_shared_gate_;
        moe_in.top_ids           = top_ids.data();
        moe_in.top_weights       = top_w.data();
        moe_in.batch_tokens      = B;
        moe_in.n_embd            = n_embd;
        moe_in.n_ff_exp          = n_ff;
        moe_in.n_expert          = n_exp;
        moe_in.k_used            = k_used;
        moe_in.d_x               = d_pf_mixed_;
        moe_in.d_y               = d_pf_block_out_;
        moe_in.h_x               = h_moe_x_ptr;

        PrefillMoEExecStats moe_st{};
        if (!prefill_exec_.execute_moe_chunk(moe_in, &moe_st, err)) return false;
        st.t_moe_gpu_exp_ms += moe_st.gpu_ms;
        st.t_moe_cpu_exp_ms += moe_st.cpu_ms;
        st.t_moe_shared_ms  += std::max(0.0, (now_ms() - tm0) - moe_st.total_ms);
        if (pf_prof) {
            sp_moe_tot += moe_st.total_ms;
            sp_moe_gpu += moe_st.gpu_ms;
            sp_moe_cpu += moe_st.cpu_ms;
            sp_slabs   += moe_st.slabs_transferred;
            sp_hot_p   += moe_st.hot_pairs;
            sp_gslab_p += moe_st.gpu_slab_pairs;
            sp_cpu_p   += moe_st.cpu_pairs;
        }

        // Fuse FFN post-combine into next layer's HC Attn RMSNorm whenever next layer has no PLE!
        if (il + 1u < n_trunk && !(layers_[il + 1u].has_ple && use_ple)) {
            pending_hc_post = true;
        } else {
            double tp2 = pf_prof ? (cuda_.sync_stream(comp_s), now_ms()) : 0.0;
            if (!cuda_.launch_hc_post_combine(d_pf_res_hc_, d_pf_block_out_, d_pf_inj_,
                                              static_cast<int32_t>(n_embd), static_cast<int32_t>(hc),
                                              static_cast<int32_t>(B), comp_s)) {
                err = "Wave2A prefill HC FFN post-combine failed at blk." + std::to_string(il);
                return false;
            }
            if (pf_prof) { cuda_.sync_stream(comp_s); sp_hcp2 += (now_ms() - tp2); }
        }
    }
    if (pf_prof) {
        std::fprintf(stderr,
                     "[PF_CHUNK pos=%u B=%u tc=%s] ple=%.1f hca=%.1f gdn(qkv=%.1f 3st=%.1f out=%.1f) qsa=%.1f hcp1=%.1f hcb=%.1f rtr=%.1f sh=%.1f d2h=%.1f moe(tot=%.1f gpu=%.1f cpu=%.1f slabs=%u hotP=%u gslabP=%u cpuP=%u) hcp2=%.1f ms\n",
                     base_pos, B, prefill_tc_mode_name(prefill_exec_.tc_mode()),
                     sp_ple, sp_hca, sp_gdn_qkv, sp_gdn_3st, sp_gdn_out, sp_qsa,
                     sp_hcp1, sp_hcb, sp_rtr, sp_sh, sp_d2h,
                     sp_moe_tot, sp_moe_gpu, sp_moe_cpu, sp_slabs, sp_hot_p, sp_gslab_p, sp_cpu_p, sp_hcp2);
    }

    // 4. Extract final token wide residual h_final [8192] & optional full-vocab LM head logits!
    const CUdeviceptr_t d_last_hc = d_pf_res_hc_ + static_cast<uint64_t>(B - 1u) * hc_dim * sizeof(float);
    if (h_final_out) {
        h_final_out->resize(hc_dim);
        if (!cuda_.d2h_async(h_final_out->data(), d_last_hc, hc_dim * sizeof(float), comp_s)) {
            err = "Wave2A prefill final h_nextn D2H failed";
            return false;
        }
    }
    if (need_final_logits) {
        const double tl0 = now_ms();
        if (!run_output_head_wave1(output_hc_norm_, output_hc_down_, output_hc_up_,
                                   d_last_hc, /*greedy_tok_out=*/nullptr, final_logits_out, err)) {
            return false;
        }
        st.t_lm_head_ms += (now_ms() - tl0);
    } else if (!cuda_.sync_stream(comp_s)) {
        err = "Wave2A prefill chunk end sync failed";
        return false;
    }

    // 5. Optional batched blk.40 MTP QSA KV catch-up (uses d_pf_res_hc_alloc_ rows 0..B-1 -> 0 copies!)
    if (need_mtp_catchup) {
        if (!run_mtp_prefill_catchup_wave2(h_emb_chunk, base_pos, B, slot_id, err)) return false;
    }

    if (use_ple) {
        const PleStats& ps = ple_.stats();
        st.ngram_lookups     += (ps.total_lookups - ple_before.total_lookups);
        st.ngram_cache_hits  += (ps.cache_hits    - ple_before.cache_hits);
        st.ngram_nvme_reads  += (ps.nvme_reads    - ple_before.nvme_reads);
        st.ngram_nvme_bytes  += (ps.nvme_bytes    - ple_before.nvme_bytes);
        st.ngram_total_io_ms += (ps.total_io_ms   - ple_before.total_io_ms);
    }
    dump_step_counter_ += B;
    return true;
}

void Qwen4Engine::run_moe_layer_gpu_input(const LayerWeights& lw,
                                          CUdeviceptr_t d_x_2048,
                                          float* out_2048,
                                          StageTimings& st,
                                          std::string& err) {
    const uint32_t n_embd = cfg_.n_embd;        // 2048
    const uint32_t n_ff   = cfg_.n_ff_exp;      // 512
    const uint32_t n_exp  = cfg_.n_expert;      // 256
    const uint32_t k_used = cfg_.n_expert_used; // 8

    // 1. Run Router [2048, 256] on compute_stream, then async D2H mixed + router_logits on copy_stream
    //    WHILE immediately launching the independent Shared Expert on compute_stream!
    const double t_r0 = now_ms();
    if (!cuda_.launch_matmul(lw.ffn_gate_inp.desc.type, lw.ffn_gate_inp.d_ptr,
                             d_x_2048, d_router_logits_, n_embd, n_exp, 1) ||
        !cuda_.record_event(ev_router_ready_, cuda_.compute_stream()) ||
        !cuda_.wait_event(ev_router_ready_, cuda_.copy_stream()) ||
        !cuda_.d2h_async(h_pin_mixed_, d_x_2048, static_cast<size_t>(n_embd) * sizeof(float), cuda_.copy_stream()) ||
        !cuda_.d2h_async(h_pin_router_, d_router_logits_, static_cast<size_t>(n_exp) * sizeof(float), cuda_.copy_stream())) {
        err = "CUDA router / copy_stream launch failed on " + lw.ffn_gate_inp.desc.name;
        return;
    }

    const bool gpu_shared = lw.ffn_gate_shexp.on_gpu && lw.ffn_up_shexp.on_gpu && lw.ffn_down_shexp.on_gpu;
    const double t_sh0 = now_ms();
    if (gpu_shared) {
        bool ok_sh = cuda_.launch_matmul(lw.ffn_gate_shexp.desc.type, lw.ffn_gate_shexp.d_ptr, d_x_2048, d_exp_gate_, n_embd, n_ff, 1) &&
                     cuda_.launch_matmul(lw.ffn_up_shexp.desc.type,   lw.ffn_up_shexp.d_ptr,   d_x_2048, d_exp_up_,   n_embd, n_ff, 1) &&
                     cuda_.launch_silu_mul(d_exp_gate_, d_exp_up_, d_exp_gate_, n_ff) &&
                     cuda_.launch_matmul(lw.ffn_down_shexp.desc.type, lw.ffn_down_shexp.d_ptr, d_exp_gate_, d_exp_tmp_, n_ff, n_embd, 1) &&
                     cuda_.d2h_async(h_pin_shared_, d_exp_tmp_, static_cast<size_t>(n_embd) * sizeof(float));
        if (!ok_sh) {
            err = "CUDA shared expert async launch failed";
            return;
        }
    }

    // Wait ONLY for copy_stream so CPU can route & fire cold experts BEFORE shared expert finishes!
    if (!cuda_.sync_copy()) {
        err = "CUDA sync_copy failed for MoE router/input";
        return;
    }

    int32_t top_ids[8];
    float   top_w[8];
    ops::moe_route_top8(h_pin_router_, n_exp, k_used, top_ids, top_w);
    st.t_moe_router_ms += (now_ms() - t_r0);

    struct ExpertTask {
        uint32_t slot;
        int32_t  eid;
    };
    ExpertTask gpu_tasks[8];
    ExpertTask cpu_tasks[8];
    uint32_t n_gpu = 0, n_cpu = 0;

    for (uint32_t s = 0; s < k_used; ++s) {
        const int32_t eid = top_ids[s];
        if (static_cast<uint32_t>(eid) < lw.hot_exp_gate.size() && lw.hot_exp_gate[eid] != 0) {
            gpu_tasks[n_gpu++] = {s, eid};
        } else {
            cpu_tasks[n_cpu++] = {s, eid};
        }
    }

    // 2. Fire CPU cold experts asynchronously on persistent 14-thread pool (overlaps Shared + Hot GPU experts!)
    double cpu_ms_local = 0.0;
    const bool has_cpu_tasks = (n_cpu > 0);
    float cpu_hidden[8 * 512];
    if (has_cpu_tasks) {
        PersistentAsyncDispatcher::instance().launch([&]() {
            const double tc0 = now_ms();
            const uint8_t* base_g = lw.ffn_gate_exps.h_data.data();
            const uint8_t* base_u = lw.ffn_up_exps.h_data.data();
            const uint8_t* base_d = lw.ffn_down_exps.h_data.data();
            const GGMLType tg = lw.ffn_gate_exps.desc.type;
            const GGMLType tu = lw.ffn_up_exps.desc.type;
            const GGMLType td = lw.ffn_down_exps.desc.type;
            const size_t row_bg = ggml_row_nbytes(tg, n_embd);
            const size_t row_bu = ggml_row_nbytes(tu, n_embd);
            const size_t row_bd = ggml_row_nbytes(td, n_ff);
            const float* x_host = h_pin_mixed_;

            const int64_t total_gu = static_cast<int64_t>(n_cpu) * static_cast<int64_t>(n_ff);
            PersistentThreadPool::instance().parallel_for(total_gu, opts_.n_threads, [&](int64_t r0, int64_t r1) {
                for (int64_t idx = r0; idx < r1; ++idx) {
                    const size_t ci = static_cast<size_t>(idx / n_ff);
                    const size_t j  = static_cast<size_t>(idx % n_ff);
                    const int32_t eid = cpu_tasks[ci].eid;
                    const uint8_t* rg = base_g + static_cast<size_t>(eid) * lw.expert_gate_bytes + j * row_bg;
                    const uint8_t* ru = base_u + static_cast<size_t>(eid) * lw.expert_up_bytes   + j * row_bu;
                    const float gv = vec_dot_row_f32(tg, rg, x_host, n_embd);
                    const float uv = vec_dot_row_f32(tu, ru, x_host, n_embd);
                    cpu_hidden[ci * n_ff + j] = ops::silu_f32(gv) * uv;
                }
            });

            const int64_t total_dn = static_cast<int64_t>(n_cpu) * static_cast<int64_t>(n_embd);
            PersistentThreadPool::instance().parallel_for(total_dn, opts_.n_threads, [&](int64_t r0, int64_t r1) {
                for (int64_t idx = r0; idx < r1; ++idx) {
                    const size_t ci = static_cast<size_t>(idx / n_embd);
                    const size_t i  = static_cast<size_t>(idx % n_embd);
                    const ExpertTask& task = cpu_tasks[ci];
                    const uint8_t* rd = base_d + static_cast<size_t>(task.eid) * lw.expert_down_bytes + i * row_bd;
                    h_pin_exp_outs_[static_cast<size_t>(task.slot) * n_embd + i] =
                        vec_dot_row_f32(td, rd, cpu_hidden + ci * n_ff, n_ff);
                }
            });
            cpu_ms_local = now_ms() - tc0;
        });
    }

    // 3. Enqueue ALL GPU hot routed experts back-to-back on compute_stream (ZERO inter-expert syncs!)
    const double t_ge0 = now_ms();
    if (n_gpu > 0) {
        const GGMLType tg = lw.ffn_gate_exps.desc.type;
        const GGMLType tu = lw.ffn_up_exps.desc.type;
        const GGMLType td = lw.ffn_down_exps.desc.type;
        for (uint32_t gi = 0; gi < n_gpu; ++gi) {
            const ExpertTask& task = gpu_tasks[gi];
            float* dst = h_pin_exp_outs_ + static_cast<size_t>(task.slot) * n_embd;
            bool ok_e = cuda_.launch_matmul(tg, lw.hot_exp_gate[task.eid], d_x_2048, d_exp_gate_, n_embd, n_ff, 1) &&
                        cuda_.launch_matmul(tu, lw.hot_exp_up[task.eid],   d_x_2048, d_exp_up_,   n_embd, n_ff, 1) &&
                        cuda_.launch_silu_mul(d_exp_gate_, d_exp_up_, d_exp_gate_, n_ff) &&
                        cuda_.launch_matmul(td, lw.hot_exp_down[task.eid], d_exp_gate_, d_exp_tmp_, n_ff, n_embd, 1) &&
                        cuda_.d2h_async(dst, d_exp_tmp_, static_cast<size_t>(n_embd) * sizeof(float));
            if (!ok_e) {
                if (has_cpu_tasks) PersistentAsyncDispatcher::instance().wait();
                err = "CUDA hot routed expert async launch failed";
                return;
            }
        }
    }

    // Compute scalar shared gate on CPU while GPU runs
    double sg_dot = 0.0;
    const float* w_sg = lw.ffn_gate_inp_shexp.host_f32();
    for (uint32_t i = 0; i < n_embd; ++i) sg_dot += static_cast<double>(w_sg[i]) * h_pin_mixed_[i];
    const float shared_gate = ops::sigmoid_f32(static_cast<float>(sg_dot));

    if (!gpu_shared) {
        float g_buf[512], u_buf[512];
        matmul_cpu(lw.ffn_gate_shexp.desc.type, lw.ffn_gate_shexp.host_ptr(), h_pin_mixed_, g_buf, n_embd, n_ff, 1, opts_.n_threads);
        matmul_cpu(lw.ffn_up_shexp.desc.type,   lw.ffn_up_shexp.host_ptr(),   h_pin_mixed_, u_buf, n_embd, n_ff, 1, opts_.n_threads);
        for (uint32_t j = 0; j < n_ff; ++j) g_buf[j] = ops::silu_f32(g_buf[j]) * u_buf[j];
        matmul_cpu(lw.ffn_down_shexp.desc.type, lw.ffn_down_shexp.host_ptr(), g_buf, h_pin_shared_, n_ff, n_embd, 1, opts_.n_threads);
    }

    // Single compute_stream sync finishes Shared Expert + ALL GPU hot experts
    if (gpu_shared || n_gpu > 0) {
        if (!cuda_.sync()) {
            if (has_cpu_tasks) PersistentAsyncDispatcher::instance().wait();
            err = "CUDA compute_stream sync failed in MoE";
            return;
        }
    }
    const double t_gpu_done = now_ms();
    if (n_gpu > 0) st.t_moe_gpu_exp_ms += (t_gpu_done - t_ge0);
    else if (gpu_shared) st.t_moe_shared_ms += (t_gpu_done - t_sh0);

    if (has_cpu_tasks) {
        PersistentAsyncDispatcher::instance().wait();
        st.t_moe_cpu_exp_ms += cpu_ms_local;
    }

    // 4. Deterministic FP32 reduction in exact Top-8 rank order 0..7 + gated shared expert
    for (uint32_t i = 0; i < n_embd; ++i) {
        float acc = shared_gate * h_pin_shared_[i];
        for (uint32_t s = 0; s < k_used; ++s) {
            acc += top_w[s] * h_pin_exp_outs_[static_cast<size_t>(s) * n_embd + i];
        }
        out_2048[i] = acc;
    }
}

void Qwen4Engine::run_moe_layer(const LayerWeights& lw,
                                const float* x_2048,
                                float* out_2048,
                                StageTimings& st,
                                std::string& err) {
    const uint32_t n_embd = cfg_.n_embd;        // 2048
    const uint32_t n_ff   = cfg_.n_ff_exp;      // 512
    const uint32_t n_exp  = cfg_.n_expert;      // 256
    const uint32_t k_used = cfg_.n_expert_used; // 8

    // 1. Router: Softmax -> Top-8 -> Renormalize(clamp >= 2^-14)
    const double t_r0 = now_ms();
    float router_logits[256];
    if (!linear_forward(lw.ffn_gate_inp, x_2048, router_logits, n_embd, n_exp, err)) return;
    int32_t top_ids[8];
    float   top_w[8];
    ops::moe_route_top8(router_logits, n_exp, k_used, top_ids, top_w);
    st.t_moe_router_ms += (now_ms() - t_r0);

    // Partition Top-8 into GPU hot hits vs CPU cold experts
    struct ExpertTask {
        uint32_t slot; // 0..7 (preserves exact rank order for deterministic summation!)
        int32_t  eid;
    };
    std::vector<ExpertTask> gpu_tasks;
    std::vector<ExpertTask> cpu_tasks;
    gpu_tasks.reserve(k_used);
    cpu_tasks.reserve(k_used);

    const bool can_gpu = cuda_.is_ready();
    for (uint32_t s = 0; s < k_used; ++s) {
        const int32_t eid = top_ids[s];
        if (can_gpu && static_cast<uint32_t>(eid) < lw.hot_exp_gate.size() && lw.hot_exp_gate[eid] != 0) {
            gpu_tasks.push_back({s, eid});
        } else {
            cpu_tasks.push_back({s, eid});
        }
    }

    // Per-slot output buffers (guarantees 100% bitwise deterministic summation order 0..7!)
    std::vector<float> exp_outs(static_cast<size_t>(k_used) * n_embd, 0.0f);
    std::vector<float> shared_out(n_embd, 0.0f);

    // 2. Launch CPU cold experts asynchronously on PersistentAsyncDispatcher + PersistentThreadPool
    //    so they OVERLAP with GPU shared expert + GPU VRAM hot experts with ZERO per-layer thread spawns!
    double cpu_ms_local = 0.0;
    const bool has_cpu_tasks = !cpu_tasks.empty();
    std::vector<float> cpu_hidden;
    if (has_cpu_tasks) {
        cpu_hidden.resize(cpu_tasks.size() * n_ff);
        PersistentAsyncDispatcher::instance().launch([&]() {
            const double tc0 = now_ms();
            const uint8_t* base_g = lw.ffn_gate_exps.h_data.data();
            const uint8_t* base_u = lw.ffn_up_exps.h_data.data();
            const uint8_t* base_d = lw.ffn_down_exps.h_data.data();
            const GGMLType tg = lw.ffn_gate_exps.desc.type;
            const GGMLType tu = lw.ffn_up_exps.desc.type;
            const GGMLType td = lw.ffn_down_exps.desc.type;
            const size_t row_bg = ggml_row_nbytes(tg, n_embd);
            const size_t row_bu = ggml_row_nbytes(tu, n_embd);
            const size_t row_bd = ggml_row_nbytes(td, n_ff);
            const int64_t n_cpu = static_cast<int64_t>(cpu_tasks.size());

            // Phase A: flat parallel_for across all (cold_expert, j in 0..511) Gate+Up+SiLU rows
            const int64_t total_gu = n_cpu * static_cast<int64_t>(n_ff);
            PersistentThreadPool::instance().parallel_for(total_gu, opts_.n_threads, [&](int64_t r0, int64_t r1) {
                for (int64_t idx = r0; idx < r1; ++idx) {
                    const size_t ci = static_cast<size_t>(idx / n_ff);
                    const size_t j  = static_cast<size_t>(idx % n_ff);
                    const int32_t eid = cpu_tasks[ci].eid;
                    const uint8_t* rg = base_g + static_cast<size_t>(eid) * lw.expert_gate_bytes + j * row_bg;
                    const uint8_t* ru = base_u + static_cast<size_t>(eid) * lw.expert_up_bytes   + j * row_bu;
                    const float gv = vec_dot_row_f32(tg, rg, x_2048, n_embd);
                    const float uv = vec_dot_row_f32(tu, ru, x_2048, n_embd);
                    cpu_hidden[ci * n_ff + j] = ops::silu_f32(gv) * uv;
                }
            });

            // Phase B: flat parallel_for across all (cold_expert, i in 0..2047) Down projection rows
            const int64_t total_dn = n_cpu * static_cast<int64_t>(n_embd);
            PersistentThreadPool::instance().parallel_for(total_dn, opts_.n_threads, [&](int64_t r0, int64_t r1) {
                for (int64_t idx = r0; idx < r1; ++idx) {
                    const size_t ci = static_cast<size_t>(idx / n_embd);
                    const size_t i  = static_cast<size_t>(idx % n_embd);
                    const ExpertTask& task = cpu_tasks[ci];
                    const uint8_t* rd = base_d + static_cast<size_t>(task.eid) * lw.expert_down_bytes + i * row_bd;
                    exp_outs[static_cast<size_t>(task.slot) * n_embd + i] =
                        vec_dot_row_f32(td, rd, cpu_hidden.data() + ci * n_ff, n_ff);
                }
            });

            cpu_ms_local = now_ms() - tc0;
        });
    }

    // 3. Main thread concurrently executes Shared Expert + GPU hot routed experts on RTX 4060!
    //    Upload x_2048 to d_x_buf_ ONCE for all GPU experts + shared expert in this layer.
    const bool gpu_shared = can_gpu && lw.ffn_gate_shexp.on_gpu && lw.ffn_up_shexp.on_gpu && lw.ffn_down_shexp.on_gpu;
    if (can_gpu && (gpu_shared || !gpu_tasks.empty())) {
        if (!cuda_.h2d_async(d_x_buf_, x_2048, static_cast<size_t>(n_embd) * sizeof(float))) {
            if (has_cpu_tasks) PersistentAsyncDispatcher::instance().wait();
            err = "CUDA H2D failed for MoE input";
            return;
        }
    }

    // 3a. Shared expert with scalar sigmoid gate: sigmoid(dot(w_sg, x)) * down(silu(gate(x))*up(x))
    const double t_sh0 = now_ms();
    double sg_dot = 0.0;
    const float* w_sg = lw.ffn_gate_inp_shexp.host_f32();
    for (uint32_t i = 0; i < n_embd; ++i) sg_dot += static_cast<double>(w_sg[i]) * x_2048[i];
    const float shared_gate = ops::sigmoid_f32(static_cast<float>(sg_dot));

    if (gpu_shared) {
        bool ok_sh = cuda_.launch_matmul(lw.ffn_gate_shexp.desc.type, lw.ffn_gate_shexp.d_ptr, d_x_buf_, d_exp_gate_, n_embd, n_ff, 1) &&
                     cuda_.launch_matmul(lw.ffn_up_shexp.desc.type,   lw.ffn_up_shexp.d_ptr,   d_x_buf_, d_exp_up_,   n_embd, n_ff, 1) &&
                     cuda_.launch_silu_mul(d_exp_gate_, d_exp_up_, d_exp_gate_, n_ff) &&
                     cuda_.launch_matmul(lw.ffn_down_shexp.desc.type, lw.ffn_down_shexp.d_ptr, d_exp_gate_, d_exp_tmp_, n_ff, n_embd, 1) &&
                     cuda_.d2h(shared_out.data(), d_exp_tmp_, static_cast<size_t>(n_embd) * sizeof(float));
        if (!ok_sh) {
            if (has_cpu_tasks) PersistentAsyncDispatcher::instance().wait();
            err = "CUDA shared expert execution failed";
            return;
        }
    } else {
        float g_buf[512], u_buf[512];
        matmul_cpu(lw.ffn_gate_shexp.desc.type, lw.ffn_gate_shexp.host_ptr(), x_2048, g_buf, n_embd, n_ff, 1, opts_.n_threads);
        matmul_cpu(lw.ffn_up_shexp.desc.type,   lw.ffn_up_shexp.host_ptr(),   x_2048, u_buf, n_embd, n_ff, 1, opts_.n_threads);
        for (uint32_t j = 0; j < n_ff; ++j) g_buf[j] = ops::silu_f32(g_buf[j]) * u_buf[j];
        matmul_cpu(lw.ffn_down_shexp.desc.type, lw.ffn_down_shexp.host_ptr(), g_buf, shared_out.data(), n_ff, n_embd, 1, opts_.n_threads);
    }
    st.t_moe_shared_ms += (now_ms() - t_sh0);

    // 3b. GPU VRAM hot routed experts (zero H2D/D2H intermediate traffic — SiLU*up runs on-chip!)
    if (!gpu_tasks.empty()) {
        const double t_ge0 = now_ms();
        const GGMLType tg = lw.ffn_gate_exps.desc.type;
        const GGMLType tu = lw.ffn_up_exps.desc.type;
        const GGMLType td = lw.ffn_down_exps.desc.type;
        for (const auto& task : gpu_tasks) {
            float* dst = exp_outs.data() + static_cast<size_t>(task.slot) * n_embd;
            bool ok_e = cuda_.launch_matmul(tg, lw.hot_exp_gate[task.eid], d_x_buf_, d_exp_gate_, n_embd, n_ff, 1) &&
                        cuda_.launch_matmul(tu, lw.hot_exp_up[task.eid],   d_x_buf_, d_exp_up_,   n_embd, n_ff, 1) &&
                        cuda_.launch_silu_mul(d_exp_gate_, d_exp_up_, d_exp_gate_, n_ff) &&
                        cuda_.launch_matmul(td, lw.hot_exp_down[task.eid], d_exp_gate_, d_exp_tmp_, n_ff, n_embd, 1) &&
                        cuda_.d2h(dst, d_exp_tmp_, static_cast<size_t>(n_embd) * sizeof(float));
            if (!ok_e) {
                if (has_cpu_tasks) PersistentAsyncDispatcher::instance().wait();
                err = "CUDA hot routed expert execution failed";
                return;
            }
        }
        st.t_moe_gpu_exp_ms += (now_ms() - t_ge0);
    }

    if (has_cpu_tasks) {
        PersistentAsyncDispatcher::instance().wait();
        st.t_moe_cpu_exp_ms += cpu_ms_local;
    }

    // 4. Deterministic FP32 reduction in exact Top-8 rank order + gated shared expert
    for (uint32_t i = 0; i < n_embd; ++i) {
        float acc = shared_gate * shared_out[i];
        for (uint32_t s = 0; s < k_used; ++s) {
            acc += top_w[s] * exp_outs[static_cast<size_t>(s) * n_embd + i];
        }
        out_2048[i] = acc;
    }
}

bool Qwen4Engine::needs_layer_dump(const std::string& tag) const noexcept {
    if (!dump_all_layers_ && dump_layers_.empty()) return false;
    if (opts_.dump_layer_dir.empty()) return false;
    if (dump_all_layers_ || dump_layers_.count(tag) > 0) return true;
    if (tag == "model.input_embed" && dump_layers_.count("embed") > 0) return true;
    if (tag == "result_norm" && dump_layers_.count("final") > 0) return true;
    if (tag.rfind("l_last-", 0) == 0 && dump_layers_.count(tag.substr(7)) > 0) return true;
    return false;
}

void Qwen4Engine::maybe_dump_layer(const std::string& tag, const float* data, size_t n) {
    if (!needs_layer_dump(tag)) return;

    const std::string fname = opts_.dump_layer_dir + "/step" + std::to_string(dump_step_counter_) +
                              "_" + tag + ".f32.bin";
    std::ofstream ofs(fname, std::ios::binary | std::ios::trunc);
    if (ofs) {
        ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(float)));
    }
}

bool Qwen4Engine::forward_trunk_token(int32_t token_id, uint32_t pos, bool record_pending,
                                      bool compute_logits,
                                      std::vector<float>& logits_out,
                                      std::vector<float>* h_nextn_out,
                                      StageTimings& st, std::string& err) {
    if (wave1_fast_active_ && !record_pending) {
        return forward_trunk_token_wave1(token_id, pos, compute_logits, /*greedy_tok_out=*/nullptr,
                                         logits_out, h_nextn_out, st, err);
    }
    err.clear();
    if (!loaded_) {
        err = "Engine is not loaded";
        return false;
    }
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= cfg_.n_vocab) {
        err = "Token ID out of range: " + std::to_string(token_id);
        return false;
    }

    const uint32_t n_embd = cfg_.n_embd;   // 2048
    const uint32_t hc     = cfg_.hc_count; // 4
    const uint32_t hc_dim = cfg_.hc_dim(); // 8192

    // Record predecessors BEFORE pushing current token to history!
    const int32_t prev1 = cache_.prev_token(1);
    const int32_t prev2 = cache_.prev_token(2);

    // 1. Token embedding lookup (1 row = 4,096 B BF16 -> 2048 FP32)
    float emb_2048[2048];
    if (!lookup_tok_embd_f32(&token_id, 1, emb_2048, err)) return false;
    maybe_dump_layer("model.input_embed", emb_2048, n_embd);

    // Broadcast to 4 HC streams [8192]
    std::vector<float> res_hc;
    const bool use_gpu_trunk = gpu_trunk_active_;
    if (use_gpu_trunk) {
        if (!cuda_.h2d_async(d_emb_buf_, emb_2048, static_cast<size_t>(n_embd) * sizeof(float)) ||
            !cuda_.launch_broadcast_hc(d_emb_buf_, d_res_hc_, static_cast<int32_t>(n_embd), static_cast<int32_t>(hc))) {
            err = "CUDA H2D/broadcast failed on token embedding";
            return false;
        }
    } else {
        res_hc.resize(hc_dim);
        for (uint32_t c = 0; c < hc; ++c) {
            std::memcpy(res_hc.data() + static_cast<size_t>(c) * n_embd, emb_2048, n_embd * sizeof(float));
        }
    }

    // 2. Fire async QD=16 Direct-IO PLE N-gram prefetch NOW (BEFORE Layer 0 runs -> hides NVMe latency!)
    int32_t ple_rows[Qwen4Config::MAX_PLE_HEADS] = {};
    const bool use_ple = cfg_.has_ple && ple_.is_open();
    const PleStats ple_before = use_ple ? ple_.stats() : PleStats{};
    if (use_ple) {
        compute_ple_row_indices(cfg_, token_id, prev1, prev2, ple_rows);
        if (!ple_.prefetch_async(ple_rows, cfg_.ple_n_heads, err)) return false;
    }

    cache_.push_token_history(token_id);

    // Reusable per-layer activation buffers
    std::vector<float> mixed(n_embd);
    std::vector<float> block_out(n_embd);
    std::vector<float> qkvz(use_gpu_trunk ? 0 : 12288);
    std::vector<float> gdn_out(use_gpu_trunk ? 0 : 4096);
    std::vector<float> q_full(8192);
    std::vector<float> q_cur(4096), q_gate(4096);
    std::vector<float> attn_out(4096);
    std::vector<uint32_t> selected_toks;
    selected_toks.reserve(cfg_.qsa_max_selected_tokens());

    const uint32_t n_trunk = cfg_.n_layer();
    for (uint32_t il = 0; il < n_trunk; ++il) {
        const LayerWeights& lw = layers_[il];

        // Layer-1 PLE N-gram injection (runs BEFORE blk.1 hc_attn_mix!)
        if (lw.has_ple && use_ple) {
            float ple_emb[2048];
            const double wait_before = ple_.stats().io_wait_ms;
            if (!ple_.wait_and_gather_f32(ple_rows, cfg_.ple_n_heads, ple_emb, err)) return false;
            st.ngram_io_wait_ms += (ple_.stats().io_wait_ms - wait_before);
            maybe_dump_layer("ple_embd", ple_emb, n_embd);

            const double tp0 = now_ms();
            std::vector<float> ple_key_8192(hc_dim);
            std::vector<float> ple_val_2048(n_embd);
            std::vector<float> ple_conv_out_8192(hc_dim);
            if (!linear_forward(lw.ple_key,   ple_emb, ple_key_8192.data(), n_embd, hc_dim, err)) return false;
            if (!linear_forward(lw.ple_value, ple_emb, ple_val_2048.data(), n_embd, n_embd, err)) return false;

            if (use_gpu_trunk) {
                res_hc.resize(hc_dim);
                if (!cuda_.d2h(res_hc.data(), d_res_hc_, hc_dim * sizeof(float))) {
                    err = "CUDA D2H failed for Layer-1 PLE res_hc";
                    return false;
                }
            }

            ops::ple_inject_step(res_hc.data(),
                                 ple_key_8192.data(),
                                 ple_val_2048.data(),
                                 lw.ple_norm_key.host_f32(),
                                 lw.ple_norm_query.host_f32(),
                                 lw.ple_norm_conv.host_f32(),
                                 lw.ple_conv1d_f32.data(),
                                 cache_.ple_conv(),
                                 record_pending,
                                 cfg_,
                                 ple_conv_out_8192.data());
            if (use_gpu_trunk) {
                if (!cuda_.h2d_async(d_res_hc_, res_hc.data(), hc_dim * sizeof(float))) {
                    err = "CUDA H2D failed for Layer-1 PLE res_hc";
                    return false;
                }
            }
            st.t_ple_compute_ms += (now_ms() - tp0);
            // Upstream qwen4exp.cpp:1638-1640 dumps silu(conv1d) BEFORE residual add as "ple_conv_out-1"
            maybe_dump_layer("ple_conv_out-1", ple_conv_out_8192.data(), hc_dim);
        }

        if (use_gpu_trunk) {
            // ===== Wave 0 GPU-Resident Trunk Path (ZERO intermediate HC/GDN host round-trips!) =====
            {
                const double th0 = now_ms();
                if (!run_hc_mix_gpu(lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                                    d_res_hc_, d_mixed_, d_hc_inj_attn_, err)) {
                    return false;
                }
                st.t_hc_ms += (now_ms() - th0);
            }

            if (lw.is_recurrent) {
                const double tg0 = now_ms();
                const CUdeviceptr_t d_z_4096 = d_qkvz_ + 8192ULL * sizeof(float);
                if (!cuda_.launch_matmul(lw.attn_qkv_gate.desc.type, lw.attn_qkv_gate.d_ptr, d_mixed_, d_qkvz_, n_embd, 12288, 1) ||
                    !cuda_.launch_matmul(lw.ssm_beta_alpha.desc.type, lw.ssm_beta_alpha.d_ptr, d_mixed_, d_ba_, n_embd, 64, 1) ||
                    !cuda_.launch_gdn_conv_silu_l2(d_qkvz_, lw.ssm_conv1d.d_ptr, d_gdn_conv_[il],
                                                   d_gdn_q_, d_gdn_k_, d_gdn_v_, cfg_.rms_norm_eps) ||
                    !cuda_.launch_gdn_recurrence(d_gdn_q_, d_gdn_k_, d_gdn_v_, d_z_4096, d_ba_,
                                                 lw.ssm_dt_bias.d_ptr, lw.ssm_a.d_ptr, lw.ssm_norm.d_ptr,
                                                 d_gdn_S_[il], d_gdn_out_, cfg_.rms_norm_eps) ||
                    !cuda_.launch_matmul(lw.ssm_out.desc.type, lw.ssm_out.d_ptr, d_gdn_out_, d_block_out_, 4096, n_embd, 1) ||
                    !cuda_.launch_hc_post_combine(d_res_hc_, d_block_out_, d_hc_inj_attn_,
                                                  static_cast<int32_t>(n_embd), static_cast<int32_t>(hc), 1)) {
                    err = "CUDA GPU-resident GDN step failed at blk." + std::to_string(il);
                    return false;
                }
                st.t_gdn_ms += (now_ms() - tg0);
            } else {
                // QSA: launch all 5 input projections back-to-back on GPU from d_mixed_ with 1 single sync!
                const double ti0 = now_ms();
                float idx_k_raw[128], idx_q[512], k_cur[512], v_cur[512];
                if (!cuda_.launch_matmul(lw.idx_k_proj.desc.type, lw.idx_k_proj.d_ptr, d_mixed_, d_qsa_idx_k_, n_embd, cfg_.indexer_head_dim, 1) ||
                    !cuda_.launch_matmul(lw.idx_q_proj.desc.type, lw.idx_q_proj.d_ptr, d_mixed_, d_qsa_idx_q_, n_embd, cfg_.indexer_n_head * cfg_.indexer_head_dim, 1) ||
                    !cuda_.launch_matmul(lw.attn_q.desc.type, lw.attn_q.d_ptr, d_mixed_, d_qsa_q_full_, n_embd, 8192, 1) ||
                    !cuda_.launch_matmul(lw.attn_k.desc.type, lw.attn_k.d_ptr, d_mixed_, d_qsa_k_, n_embd, 512, 1) ||
                    !cuda_.launch_matmul(lw.attn_v.desc.type, lw.attn_v.d_ptr, d_mixed_, d_qsa_v_, n_embd, 512, 1) ||
                    !cuda_.d2h_async(idx_k_raw, d_qsa_idx_k_, 128 * sizeof(float)) ||
                    !cuda_.d2h_async(idx_q, d_qsa_idx_q_, 512 * sizeof(float)) ||
                    !cuda_.d2h_async(q_full.data(), d_qsa_q_full_, 8192 * sizeof(float)) ||
                    !cuda_.d2h_async(k_cur, d_qsa_k_, 512 * sizeof(float)) ||
                    !cuda_.d2h_async(v_cur, d_qsa_v_, 512 * sizeof(float)) ||
                    !cuda_.sync()) {
                    err = "CUDA QSA batched projection launch failed at blk." + std::to_string(il);
                    return false;
                }

                cache_.append_indexer_k(il, pos, idx_k_raw, lw.idx_k_norm.host_f32(), cfg_);
                for (uint32_t h = 0; h < cfg_.indexer_n_head; ++h) {
                    float* qh = idx_q + static_cast<size_t>(h) * cfg_.indexer_head_dim;
                    ops::rms_norm(qh, lw.idx_q_norm.host_f32(), qh, cfg_.indexer_head_dim, cfg_.rms_norm_eps);
                }
                ops::apply_imrope_heads(idx_q, cfg_.indexer_n_head, cfg_.indexer_head_dim,
                                        static_cast<int32_t>(pos), cfg_.rope_n_rot, cfg_.rope_freq_base);
                ops::qsa_select_tokens(idx_q, cache_.qsa(il), pos, cfg_, selected_toks);
                st.t_qsa_indexer_ms += (now_ms() - ti0);

                const double ta0 = now_ms();
                const uint32_t hd = cfg_.head_dim; // 256
                for (uint32_t h = 0; h < cfg_.n_head; ++h) {
                    const float* src = q_full.data() + static_cast<size_t>(h) * (2 * hd);
                    float*       qd  = q_cur.data()  + static_cast<size_t>(h) * hd;
                    float*       gd  = q_gate.data() + static_cast<size_t>(h) * hd;
                    ops::rms_norm(src, lw.attn_q_norm.host_f32(), qd, hd, cfg_.rms_norm_eps);
                    std::memcpy(gd, src + hd, hd * sizeof(float));
                }
                for (uint32_t hk = 0; hk < cfg_.n_head_kv; ++hk) {
                    float* kh = k_cur + static_cast<size_t>(hk) * hd;
                    ops::rms_norm(kh, lw.attn_k_norm.host_f32(), kh, hd, cfg_.rms_norm_eps);
                }
                ops::apply_imrope_heads(q_cur.data(), cfg_.n_head, hd,
                                        static_cast<int32_t>(pos), cfg_.rope_n_rot, cfg_.rope_freq_base);
                ops::apply_imrope_heads(k_cur, cfg_.n_head_kv, hd,
                                        static_cast<int32_t>(pos), cfg_.rope_n_rot, cfg_.rope_freq_base);

                if (!cache_.write_kv(il, pos, k_cur, v_cur, err)) return false;
                if (!ops::qsa_sparse_attn(q_cur.data(), q_gate.data(), il, cache_,
                                          selected_toks, attn_out.data(), cfg_, err)) return false;
                if (!cuda_.h2d_async(d_x_buf_, attn_out.data(), 4096 * sizeof(float)) ||
                    !cuda_.launch_matmul(lw.attn_output.desc.type, lw.attn_output.d_ptr, d_x_buf_, d_block_out_, 4096, n_embd, 1) ||
                    !cuda_.launch_hc_post_combine(d_res_hc_, d_block_out_, d_hc_inj_attn_,
                                                  static_cast<int32_t>(n_embd), static_cast<int32_t>(hc), 1)) {
                    err = "CUDA QSA output/HC combine failed at blk." + std::to_string(il);
                    return false;
                }
                st.t_qsa_attn_ms += (now_ms() - ta0);
            }

            // Sub-block B: HC FFN Pre-Mix (GPU) -> Concurrent MoE -> HC FFN Post-Combine (GPU)
            {
                const double th2 = now_ms();
                if (!run_hc_mix_gpu(lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up,
                                    d_res_hc_, d_mixed_, d_hc_inj_ffn_, err)) {
                    return false;
                }
                st.t_hc_ms += (now_ms() - th2);
            }

            run_moe_layer_gpu_input(lw, d_mixed_, h_pin_block_out_, st, err);
            if (!err.empty()) return false;

            {
                const double th3 = now_ms();
                if (!cuda_.h2d_async(d_block_out_, h_pin_block_out_, static_cast<size_t>(n_embd) * sizeof(float)) ||
                    !cuda_.launch_hc_post_combine(d_res_hc_, d_block_out_, d_hc_inj_ffn_,
                                                  static_cast<int32_t>(n_embd), static_cast<int32_t>(hc), 1)) {
                    err = "CUDA FFN HC post-combine failed at blk." + std::to_string(il);
                    return false;
                }
                st.t_hc_ms += (now_ms() - th3);
            }

            const std::string tag = "l_last-" + std::to_string(il);
            if (needs_layer_dump(tag)) {
                res_hc.resize(hc_dim);
                if (!cuda_.d2h(res_hc.data(), d_res_hc_, hc_dim * sizeof(float))) {
                    err = "CUDA D2H failed for layer dump " + tag;
                    return false;
                }
                maybe_dump_layer(tag, res_hc.data(), hc_dim);
            }
            continue;
        }

        // ===== Fallback Host-Orchestrated Path (--cpu-only or legacy PTX) =====
        // Sub-block A: HC Attention Pre-Mix
        float inject_attn[4] = {};
        {
            const double th0 = now_ms();
            run_hc_mix(lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                       res_hc.data(), mixed.data(), inject_attn, err);
            st.t_hc_ms += (now_ms() - th0);
            if (!err.empty()) return false;
        }

        // Sub-block A: GDN OR QSA
        if (lw.is_recurrent) {
            const double tg0 = now_ms();
            if (!linear_forward(lw.attn_qkv_gate, mixed.data(), qkvz.data(), n_embd, 12288, err)) return false;
            float ba[64];
            if (!linear_forward(lw.ssm_beta_alpha, mixed.data(), ba, n_embd, 64, err)) return false;

            ops::gdn_step(qkvz.data(),
                          qkvz.data() + 8192,
                          ba,
                          lw.ssm_conv1d.host_f32(),
                          lw.ssm_dt_bias.host_f32(),
                          lw.ssm_a.host_f32(),
                          lw.ssm_norm.host_f32(),
                          cache_.gdn(il),
                          record_pending,
                          gdn_out.data(),
                          cfg_,
                          opts_.n_threads);

            if (!linear_forward(lw.ssm_out, gdn_out.data(), block_out.data(), 4096, n_embd, err)) return false;
            st.t_gdn_ms += (now_ms() - tg0);
        } else {
            // QSA Step 1: Lightning Indexer (8.0x lossless pooled-key store + Top-512 block selection)
            const double ti0 = now_ms();
            float idx_k_raw[128];
            if (!linear_forward(lw.idx_k_proj, mixed.data(), idx_k_raw, n_embd, cfg_.indexer_head_dim, err)) return false;
            cache_.append_indexer_k(il, pos, idx_k_raw, lw.idx_k_norm.host_f32(), cfg_);

            float idx_q[512];
            if (!linear_forward(lw.idx_q_proj, mixed.data(), idx_q, n_embd,
                                cfg_.indexer_n_head * cfg_.indexer_head_dim, err)) return false;
            for (uint32_t h = 0; h < cfg_.indexer_n_head; ++h) {
                float* qh = idx_q + static_cast<size_t>(h) * cfg_.indexer_head_dim;
                ops::rms_norm(qh, lw.idx_q_norm.host_f32(), qh, cfg_.indexer_head_dim, cfg_.rms_norm_eps);
            }
            ops::apply_imrope_heads(idx_q, cfg_.indexer_n_head, cfg_.indexer_head_dim,
                                    static_cast<int32_t>(pos), cfg_.rope_n_rot, cfg_.rope_freq_base);
            ops::qsa_select_tokens(idx_q, cache_.qsa(il), pos, cfg_, selected_toks);
            st.t_qsa_indexer_ms += (now_ms() - ti0);

            // QSA Step 2: Q/Gate/K/V projections + QK-Norm + IMRoPE + Sparse GQA + Output Gate
            const double ta0 = now_ms();
            if (!linear_forward(lw.attn_q, mixed.data(), q_full.data(), n_embd, 8192, err)) return false;
            float k_cur[512], v_cur[512];
            if (!linear_forward(lw.attn_k, mixed.data(), k_cur, n_embd, 512, err)) return false;
            if (!linear_forward(lw.attn_v, mixed.data(), v_cur, n_embd, 512, err)) return false;

            const uint32_t hd = cfg_.head_dim; // 256
            for (uint32_t h = 0; h < cfg_.n_head; ++h) {
                const float* src = q_full.data() + static_cast<size_t>(h) * (2 * hd);
                float*       qd  = q_cur.data()  + static_cast<size_t>(h) * hd;
                float*       gd  = q_gate.data() + static_cast<size_t>(h) * hd;
                ops::rms_norm(src, lw.attn_q_norm.host_f32(), qd, hd, cfg_.rms_norm_eps);
                std::memcpy(gd, src + hd, hd * sizeof(float));
            }
            for (uint32_t hk = 0; hk < cfg_.n_head_kv; ++hk) {
                float* kh = k_cur + static_cast<size_t>(hk) * hd;
                ops::rms_norm(kh, lw.attn_k_norm.host_f32(), kh, hd, cfg_.rms_norm_eps);
            }

            ops::apply_imrope_heads(q_cur.data(), cfg_.n_head, hd,
                                    static_cast<int32_t>(pos), cfg_.rope_n_rot, cfg_.rope_freq_base);
            ops::apply_imrope_heads(k_cur, cfg_.n_head_kv, hd,
                                    static_cast<int32_t>(pos), cfg_.rope_n_rot, cfg_.rope_freq_base);

            if (!cache_.write_kv(il, pos, k_cur, v_cur, err)) return false;
            if (!ops::qsa_sparse_attn(q_cur.data(), q_gate.data(), il, cache_,
                                      selected_toks, attn_out.data(), cfg_, err)) return false;
            if (!linear_forward(lw.attn_output, attn_out.data(), block_out.data(), 4096, n_embd, err)) return false;
            st.t_qsa_attn_ms += (now_ms() - ta0);
        }

        // Sub-block A: HC Post-Combine
        {
            const double th1 = now_ms();
            ops::hc_post_combine(res_hc.data(), block_out.data(), inject_attn, n_embd, hc);
            st.t_hc_ms += (now_ms() - th1);
        }

        // Sub-block B: HC FFN Pre-Mix
        float inject_ffn[4] = {};
        {
            const double th2 = now_ms();
            run_hc_mix(lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up,
                       res_hc.data(), mixed.data(), inject_ffn, err);
            st.t_hc_ms += (now_ms() - th2);
            if (!err.empty()) return false;
        }

        // Sub-block B: 256-choose-8 MoE + Sigmoid Shared Expert (concurrent CPU + GPU)
        run_moe_layer(lw, mixed.data(), block_out.data(), st, err);
        if (!err.empty()) return false;

        // Sub-block B: HC FFN Post-Combine
        {
            const double th3 = now_ms();
            ops::hc_post_combine(res_hc.data(), block_out.data(), inject_ffn, n_embd, hc);
            st.t_hc_ms += (now_ms() - th3);
        }

        maybe_dump_layer("l_last-" + std::to_string(il), res_hc.data(), hc_dim);
    }

    if (use_gpu_trunk) {
        if (h_nextn_out || needs_layer_dump("h_nextn")) {
            res_hc.resize(hc_dim);
            if (!cuda_.d2h(res_hc.data(), d_res_hc_, hc_dim * sizeof(float))) {
                err = "CUDA D2H failed for h_nextn";
                return false;
            }
            if (h_nextn_out) *h_nextn_out = res_hc;
            maybe_dump_layer("h_nextn", res_hc.data(), hc_dim);
        }
        if (compute_logits) {
            const double tl0 = now_ms();
            if (!run_hc_mix_gpu(output_hc_norm_, output_hc_down_, output_hc_up_,
                                d_res_hc_, d_mixed_, 0, err)) {
                return false;
            }
            if (needs_layer_dump("result_norm")) {
                float final_2048[2048];
                if (!cuda_.d2h(final_2048, d_mixed_, n_embd * sizeof(float))) {
                    err = "CUDA D2H failed for result_norm dump";
                    return false;
                }
                maybe_dump_layer("result_norm", final_2048, n_embd);
            }
            logits_out.resize(cfg_.n_vocab);
            if (!cuda_.launch_matmul(output_weight_.desc.type, output_weight_.d_ptr,
                                     d_mixed_, d_y_buf_, n_embd, cfg_.n_vocab, 1) ||
                !cuda_.d2h(logits_out.data(), d_y_buf_, static_cast<size_t>(cfg_.n_vocab) * sizeof(float))) {
                err = "CUDA LM head execution failed";
                return false;
            }
            st.t_lm_head_ms += (now_ms() - tl0);
            maybe_dump_layer("result_output", logits_out.data(), cfg_.n_vocab);

            if (!all_finite(logits_out.data(), logits_out.size())) {
                err = "GATE_VETO_NONFINITE: NaN/Inf detected in trunk output logits at pos=" + std::to_string(pos);
                return false;
            }
        }
    } else {
        if (h_nextn_out) {
            *h_nextn_out = res_hc;
        }
        maybe_dump_layer("h_nextn", res_hc.data(), hc_dim);

        // Final HC Head Mixer (NO output_norm!) + LM Head Q6_K [2048, 248320]
        if (compute_logits) {
            const double tl0 = now_ms();
            float final_2048[2048];
            run_hc_mix(output_hc_norm_, output_hc_down_, output_hc_up_,
                       res_hc.data(), final_2048, nullptr, err);
            if (!err.empty()) return false;
            maybe_dump_layer("result_norm", final_2048, n_embd);

            logits_out.resize(cfg_.n_vocab);
            if (!linear_forward(output_weight_, final_2048, logits_out.data(), n_embd, cfg_.n_vocab, err)) {
                return false;
            }
            st.t_lm_head_ms += (now_ms() - tl0);
            maybe_dump_layer("result_output", logits_out.data(), cfg_.n_vocab);

            // Gate 0.4 hard NaN/Inf guard
            if (!all_finite(logits_out.data(), logits_out.size())) {
                err = "GATE_VETO_NONFINITE: NaN/Inf detected in trunk output logits at pos=" + std::to_string(pos);
                return false;
            }
        }
    }

    // Accumulate exact per-token delta of PLE telemetry (never overwrites with process-lifetime cumulative counts!)
    if (use_ple) {
        const PleStats& ps = ple_.stats();
        st.ngram_lookups     += (ps.total_lookups - ple_before.total_lookups);
        st.ngram_cache_hits  += (ps.cache_hits    - ple_before.cache_hits);
        st.ngram_nvme_reads  += (ps.nvme_reads    - ple_before.nvme_reads);
        st.ngram_nvme_bytes  += (ps.nvme_bytes    - ple_before.nvme_bytes);
        st.ngram_total_io_ms += (ps.total_io_ms   - ple_before.total_io_ms);
    }

    ++dump_step_counter_;
    return true;
}

bool Qwen4Engine::forward_mtp_step(int32_t token_id, uint32_t pos, const float* h_in_8192,
                                   bool compute_logits,
                                   std::vector<float>& logits_out,
                                   std::vector<float>& h_next_out,
                                   StageTimings& st, std::string& err) {
    if (wave1_fast_active_) {
        return forward_mtp_step_wave1(token_id, pos, h_in_8192, compute_logits, /*greedy_tok_out=*/nullptr,
                                      logits_out, &h_next_out, st, err);
    }
    err.clear();
    const uint32_t il = cfg_.n_layer(); // 40
    if (il >= layers_.size() || !layers_[il].is_mtp || !cache_.has_qsa(il)) {
        err = "MTP blk.40 is not loaded";
        return false;
    }
    const LayerWeights& lw = layers_[il];
    const uint32_t n_embd = cfg_.n_embd;   // 2048
    const uint32_t hc     = cfg_.hc_count; // 4
    const uint32_t hc_dim = cfg_.hc_dim(); // 8192

    // 1. Lookup token embedding [2048]
    float emb_2048[2048];
    if (!lookup_tok_embd_f32(&token_id, 1, emb_2048, err)) return false;

    // 2. Exact PR #33778 MTP norms:
    //    - nextn.hnorm is a SINGLE RMSNorm across ALL 8192 elements (NOT grouped!)
    //    - nextn.enorm is RMSNorm across 2048 elements, repeated across all 4 HC streams
    std::vector<float> h_norm(hc_dim);
    ops::rms_norm(h_in_8192, lw.nextn_hnorm.host_f32(), h_norm.data(), hc_dim, cfg_.rms_norm_eps);

    float e_norm[2048];
    ops::rms_norm(emb_2048, lw.nextn_enorm.host_f32(), e_norm, n_embd, cfg_.rms_norm_eps);

    // 3. Per-stream concat [e_norm(2048) ; h_norm_c(2048)] -> eh_proj [4096, 2048] -> res_hc [4, 2048]
    std::vector<float> res_hc(hc_dim);
    float eh_in[4096];
    std::memcpy(eh_in, e_norm, n_embd * sizeof(float));
    for (uint32_t c = 0; c < hc; ++c) {
        std::memcpy(eh_in + n_embd, h_norm.data() + static_cast<size_t>(c) * n_embd, n_embd * sizeof(float));
        if (!linear_forward(lw.nextn_eh_proj, eh_in, res_hc.data() + static_cast<size_t>(c) * n_embd,
                            2 * n_embd, n_embd, err)) {
            return false;
        }
    }

    // 4. blk.40 HC + QSA (with independent single-layer QSA KV & Indexer cache)
    float mixed[2048], block_out[2048], inject_attn[4] = {};
    run_hc_mix(lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
               res_hc.data(), mixed, inject_attn, err);
    if (!err.empty()) return false;

    float idx_k_raw[128], idx_q[512];
    if (!linear_forward(lw.idx_k_proj, mixed, idx_k_raw, n_embd, cfg_.indexer_head_dim, err)) return false;
    cache_.append_indexer_k(il, pos, idx_k_raw, lw.idx_k_norm.host_f32(), cfg_);

    if (!linear_forward(lw.idx_q_proj, mixed, idx_q, n_embd, cfg_.indexer_n_head * cfg_.indexer_head_dim, err)) return false;
    for (uint32_t h = 0; h < cfg_.indexer_n_head; ++h) {
        float* qh = idx_q + static_cast<size_t>(h) * cfg_.indexer_head_dim;
        ops::rms_norm(qh, lw.idx_q_norm.host_f32(), qh, cfg_.indexer_head_dim, cfg_.rms_norm_eps);
    }
    ops::apply_imrope_heads(idx_q, cfg_.indexer_n_head, cfg_.indexer_head_dim,
                            static_cast<int32_t>(pos), cfg_.rope_n_rot, cfg_.rope_freq_base);

    std::vector<uint32_t> selected_toks;
    ops::qsa_select_tokens(idx_q, cache_.qsa(il), pos, cfg_, selected_toks);

    std::vector<float> q_full(8192), q_cur(4096), q_gate(4096), attn_out(4096);
    float k_cur[512], v_cur[512];
    if (!linear_forward(lw.attn_q, mixed, q_full.data(), n_embd, 8192, err)) return false;
    if (!linear_forward(lw.attn_k, mixed, k_cur, n_embd, 512, err)) return false;
    if (!linear_forward(lw.attn_v, mixed, v_cur, n_embd, 512, err)) return false;

    const uint32_t hd = cfg_.head_dim;
    for (uint32_t h = 0; h < cfg_.n_head; ++h) {
        const float* src = q_full.data() + static_cast<size_t>(h) * (2 * hd);
        ops::rms_norm(src, lw.attn_q_norm.host_f32(), q_cur.data() + static_cast<size_t>(h) * hd, hd, cfg_.rms_norm_eps);
        std::memcpy(q_gate.data() + static_cast<size_t>(h) * hd, src + hd, hd * sizeof(float));
    }
    for (uint32_t hk = 0; hk < cfg_.n_head_kv; ++hk) {
        float* kh = k_cur + static_cast<size_t>(hk) * hd;
        ops::rms_norm(kh, lw.attn_k_norm.host_f32(), kh, hd, cfg_.rms_norm_eps);
    }
    ops::apply_imrope_heads(q_cur.data(), cfg_.n_head, hd,
                            static_cast<int32_t>(pos), cfg_.rope_n_rot, cfg_.rope_freq_base);
    ops::apply_imrope_heads(k_cur, cfg_.n_head_kv, hd,
                            static_cast<int32_t>(pos), cfg_.rope_n_rot, cfg_.rope_freq_base);

    if (!cache_.write_kv(il, pos, k_cur, v_cur, err)) return false;
    if (!ops::qsa_sparse_attn(q_cur.data(), q_gate.data(), il, cache_,
                              selected_toks, attn_out.data(), cfg_, err)) return false;
    if (!linear_forward(lw.attn_output, attn_out.data(), block_out, 4096, n_embd, err)) return false;
    ops::hc_post_combine(res_hc.data(), block_out, inject_attn, n_embd, hc);

    // 5. blk.40 HC + MoE
    float inject_ffn[4] = {};
    run_hc_mix(lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up,
               res_hc.data(), mixed, inject_ffn, err);
    if (!err.empty()) return false;

    StageTimings mtp_sub_st{};
    run_moe_layer(lw, mixed, block_out, mtp_sub_st, err);
    if (!err.empty()) return false;
    ops::hc_post_combine(res_hc.data(), block_out, inject_ffn, n_embd, hc);

    h_next_out = res_hc;

    // 6. blk.40 nextn.hc_head_* + shared trunk output.weight (Q6_K)
    if (compute_logits) {
        float head_2048[2048];
        run_hc_mix(lw.nextn_hc_head_norm, lw.nextn_hc_head_down, lw.nextn_hc_head_up,
                   res_hc.data(), head_2048, nullptr, err);
        if (!err.empty()) return false;

        logits_out.resize(cfg_.n_vocab);
        if (!linear_forward(output_weight_, head_2048, logits_out.data(), n_embd, cfg_.n_vocab, err)) {
            return false;
        }
        if (!all_finite(logits_out.data(), logits_out.size())) {
            err = "GATE_VETO_NONFINITE: NaN/Inf detected in MTP draft logits";
            return false;
        }
    }
    return true;
}

bool Qwen4Engine::generate(const std::vector<int32_t>& prompt_tokens,
                           int max_tokens, float temperature, int top_k, float top_p, uint64_t seed,
                           int n_probs, bool compute_prompt_logprobs, bool cache_prompt,
                           GenerationResult& out,
                           const std::function<void(int32_t, const std::string&)>& token_cb,
                           std::string& err,
                           uint32_t cache_anchor_pos,
                           const std::atomic<bool>* abort_flag) {
    err.clear();
    if (!loaded_) {
        err = "Engine is not loaded";
        return false;
    }
    if (prompt_tokens.empty()) {
        err = "Prompt token sequence is empty";
        return false;
    }
    if (prompt_tokens.size() + static_cast<size_t>(std::max(0, max_tokens)) > opts_.n_ctx) {
        err = "Requested prompt + max_tokens exceeds configured --ctx (" + std::to_string(opts_.n_ctx) + ")";
        return false;
    }

    const double t_e2e_start = now_ms();
    out = GenerationResult{};
    out.prompt_tokens = prompt_tokens;
    StageTimings& st = out.timings;

    const bool use_mtp = opts_.mtp_enabled && (layers_.size() > cfg_.n_layer()) &&
                         (use_tiered_kv_ ? tiered_kv_.has_qsa(cfg_.n_layer()) : cache_.has_qsa(cfg_.n_layer()));

    // Refresh MTP dynamic shortlist with current prompt tokens (0 extra VRAM copies!)
    if (use_mtp && !mtp_shortlist_.is_full_vocab()) {
        mtp_shortlist_.begin_request(prompt_tokens);
    }

    uint64_t rng_state = (seed == 0) ? 0x9E3779B97F4A7C15ULL : seed;
    std::vector<float> logits(cfg_.n_vocab);
    std::vector<float> h_trunk(cfg_.hc_dim(), 0.0f);
    std::vector<float> h_prev_for_mtp(cfg_.hc_dim(), 0.0f);
    std::vector<float> mtp_dummy_logits;
    std::vector<float> mtp_dummy_h;

    // Exact lossless 3-tier prefix matching when cache_prompt == true:
    //   Tier 1a: Exact identical prompt hit (reuse last_trunk_logits_ + h_trunk)
    //   Tier 1b: Live tail direct continuation (0 H2D, 0 truncate!)
    //   Tier 2:  4-token-aligned GDN+PLE checkpoint ring rollback (~5 ms H2D + O(1) QSA truncate)
    //   Tier 3:  Cold miss -> full reset_context()
    size_t cached_n = 0;
    const char* prefix_mode = "cold";
    if (cache_prompt && !compute_prompt_logprobs) {
        if (use_tiered_kv_ && gpu_trunk_active_) {
            const auto& hist = tiered_kv_.token_history(0);
            const size_t min_len = std::min(hist.size(), prompt_tokens.size());
            size_t lcp = 0;
            while (lcp < min_len && hist[lcp] == prompt_tokens[lcp]) ++lcp;

            const bool live_tail_mtp_ok =
                !use_mtp || (live_tail_mtp_synced_ && tiered_kv_.seq_len(0, cfg_.n_layer()) == hist.size());

            if (last_prompt_valid_ && !hist.empty() && lcp == hist.size() &&
                prompt_tokens.size() == hist.size() && live_tail_mtp_ok &&
                last_trunk_logits_.size() == cfg_.n_vocab && last_trunk_h_nextn_.size() == cfg_.hc_dim()) {
                cached_n    = hist.size();
                prefix_mode = "exact";
            } else if (live_tail_valid_ && !hist.empty() && live_tail_pos_ == hist.size() &&
                       lcp == hist.size() && prompt_tokens.size() > hist.size() &&
                       live_tail_mtp_ok && last_trunk_h_nextn_.size() == cfg_.hc_dim()) {
                cached_n    = hist.size();
                h_trunk     = last_trunk_h_nextn_;
                prefix_mode = "live_tail";
            } else if (lcp >= 4u && !prefix_ckpts_.empty()) {
                int best_idx = -1;
                const uint32_t mtp_len = use_mtp ? tiered_kv_.seq_len(0, cfg_.n_layer()) : 0u;
                for (size_t i = 0; i < prefix_ckpts_.size(); ++i) {
                    const auto& cp = prefix_ckpts_[i];
                    if (cp.pos <= lcp && cp.pos < prompt_tokens.size() &&
                        (!use_mtp || (cp.mtp_synced && mtp_len >= cp.pos))) {
                        best_idx = static_cast<int>(i);
                    }
                }
                if (best_idx >= 0) {
                    const uint32_t target_pos = prefix_ckpts_[static_cast<size_t>(best_idx)].pos;
                    if (!restore_prefix_checkpoint(static_cast<size_t>(best_idx), h_trunk, use_mtp, err)) {
                        return false;
                    }
                    cached_n    = target_pos;
                    prefix_mode = "ckpt";
                }
            }
        } else if (last_prompt_valid_) {
            const auto& hist = cache_.token_history();
            if (!hist.empty() && prompt_tokens.size() >= hist.size() &&
                std::equal(hist.begin(), hist.end(), prompt_tokens.begin())) {
                cached_n    = hist.size();
                prefix_mode = "exact";
            }
        }
    }
    if (cached_n == 0) {
        reset_context();
    } else {
        prefix_cache_hits_total_.fetch_add(1u, std::memory_order_relaxed);
        prefix_cached_tokens_total_.fetch_add(static_cast<uint64_t>(cached_n), std::memory_order_relaxed);
        std::fprintf(stderr,
                     "[qwen4-native] Prefix cache HIT (%s): cached=%zu/%zu (%.1f%%), new=%zu, ckpts=%zu/%u\n",
                     prefix_mode, cached_n, prompt_tokens.size(),
                     100.0 * static_cast<double>(cached_n) / static_cast<double>(prompt_tokens.size()),
                     prompt_tokens.size() - cached_n, prefix_ckpts_.size(), opts_.prefix_ckpts);
    }

    // Safety guard: on any unexpected error exit, invalidate prefix cache so subsequent turns never see partial state
    bool gen_clean_exit = false;
    struct CacheErrorGuard {
        Qwen4Engine* eng;
        bool& clean;
        ~CacheErrorGuard() {
            if (!clean) {
                eng->last_prompt_valid_ = false;
                eng->clear_prefix_checkpoints();
            }
        }
    } cache_err_guard{this, gen_clean_exit};

    st.cached_tokens = static_cast<int64_t>(cached_n);
    st.prompt_tokens = static_cast<int64_t>(prompt_tokens.size() - cached_n);

    // 1. Prefill stage
    const double t_pre0 = now_ms();
    const double pre_ngram_wait_start = st.ngram_io_wait_ms;
    const bool has_dumps  = dump_all_layers_ || !dump_layers_.empty();
    const bool want_ckpts = cache_prompt && (opts_.prefix_ckpts > 0) && use_tiered_kv_ &&
                            gpu_trunk_active_ && !compute_prompt_logprobs && !has_dumps;
    const uint32_t anchor_4 =
        (want_ckpts && cache_anchor_pos >= 16u && cache_anchor_pos <= prompt_tokens.size())
            ? (cache_anchor_pos & ~3u) : 0u;
    const uint32_t prefill_end_4 =
        (want_ckpts && prompt_tokens.size() >= 16u)
            ? (static_cast<uint32_t>(prompt_tokens.size()) & ~3u) : 0u;
    uint32_t last_ckpt_pos = static_cast<uint32_t>(cached_n);
    bool aborted_mid_pf = false;

    auto maybe_capture_pf_ckpt = [&](size_t cur_len) -> bool {
        if (!want_ckpts || cur_len == 0 || (cur_len % 4u) != 0u) return true;
        const uint32_t p32 = static_cast<uint32_t>(cur_len);
        const bool hit_anchor = (anchor_4 > 0u && p32 == anchor_4);
        const bool hit_pf_end = (prefill_end_4 > 0u && p32 == prefill_end_4 && p32 > last_ckpt_pos);
        const bool hit_period = (p32 >= last_ckpt_pos + 16384u);
        if (hit_anchor || hit_pf_end || hit_period) {
            if (!capture_prefix_checkpoint(p32, h_trunk.data(),
                                           /*is_anchor=*/hit_anchor, /*mtp_synced=*/use_mtp, err,
                                           /*is_turn_start=*/hit_pf_end)) {
                return false;
            }
            last_ckpt_pos = p32;
        }
        return true;
    };

    auto run_single_pf_token = [&](size_t i) -> bool {
        const bool is_last     = (i + 1 == prompt_tokens.size());
        const bool need_logits = is_last || compute_prompt_logprobs;

        // Keep MTP blk.40 QSA KV synchronized with trunk prompt prefix: pair (h_{i-1}, tok[i]) at pos=i
        if (use_mtp) {
            const float* h_in = (i == 0) ? h_prev_for_mtp.data() : h_trunk.data();
            if (wave1_fast_active_) {
                if (!sync_mtp_kv_catchup_wave2(&prompt_tokens[i], static_cast<uint32_t>(i),
                                               h_in, 1u, /*slot_id=*/0u, err)) {
                    return false;
                }
            } else {
                if (!forward_mtp_step(prompt_tokens[i], static_cast<uint32_t>(i), h_in,
                                      /*compute_logits=*/false, mtp_dummy_logits, mtp_dummy_h, st, err)) {
                    return false;
                }
            }
        }

        if (!forward_trunk_token(prompt_tokens[i], static_cast<uint32_t>(i),
                                 /*record_pending=*/false,
                                 /*compute_logits=*/need_logits,
                                 logits,
                                 (use_mtp || cache_prompt) ? &h_trunk : nullptr,
                                 st, err)) {
            return false;
        }

        if (compute_prompt_logprobs && !is_last) {
            const double ts0 = now_ms();
            GenerationResult::PosLogprobs pl;
            pl.pos       = static_cast<int32_t>(i);
            pl.token_id  = prompt_tokens[i + 1];
            uint64_t dummy_rng = rng_state;
            ops::sample_logits(logits.data(), cfg_.n_vocab, 0.0f, 1, 1.0f, dummy_rng,
                               std::max(n_probs, 64), &pl.topk, &pl.target_logp, pl.token_id);
            out.prompt_logprobs.push_back(std::move(pl));
            st.sampling_and_detok_ms += (now_ms() - ts0);
        }
        return maybe_capture_pf_ckpt(i + 1u);
    };

    size_t pos_off = cached_n;
    if (cached_n == prompt_tokens.size()) {
        // Exact full prompt hit! Reuse cached final logits & h_nextn
        logits  = last_trunk_logits_;
        h_trunk = last_trunk_h_nextn_;
    } else {
        if (cached_n > 0 && h_trunk.size() == cfg_.hc_dim() && last_trunk_h_nextn_.size() == cfg_.hc_dim() &&
            std::strcmp(prefix_mode, "ckpt") != 0) {
            h_trunk = last_trunk_h_nextn_;
        }
        const size_t remain_prompt = prompt_tokens.size() - cached_n;
        const bool use_chunked_pf  = wave1_fast_active_ && prefill_fast_active_ &&
                                     !compute_prompt_logprobs && !has_dumps && (remain_prompt >= 8u);
        bool ran_any_chunk = false;
        if (use_chunked_pf) {
            while (pos_off < prompt_tokens.size()) {
                if (abort_flag && abort_flag->load(std::memory_order_acquire)) {
                    aborted_mid_pf = true;
                    break;
                }
                const size_t rem = prompt_tokens.size() - pos_off;
                if (rem < 8u) break; // Finish final 1..7 tokens cleanly in per-token wave1 loop

                size_t target_end = std::min<size_t>(prompt_tokens.size(), pos_off + pf_chunk_c_);
                if (anchor_4 > pos_off && anchor_4 < target_end) {
                    target_end = anchor_4;
                }
                if (prefill_end_4 > pos_off && prefill_end_4 < target_end) {
                    target_end = prefill_end_4;
                }

                const size_t step_b = target_end - pos_off;
                if (step_b < 8u) {
                    // Small alignment span (1..7 tokens before anchor/prefill_end): run per-token wave1
                    if (ran_any_chunk) {
                        invalidate_all_qsa_t1_maps(0, 0u);
                        if (use_mtp) invalidate_qsa_t1_map(0, cfg_.n_layer(), 0u);
                        ran_any_chunk = false;
                    }
                    for (size_t i = pos_off; i < target_end; ++i) {
                        if (!run_single_pf_token(i)) return false;
                    }
                    pos_off = target_end;
                    continue;
                }

                const uint32_t B         = static_cast<uint32_t>(step_b);
                const bool is_last_chunk = (pos_off + B == prompt_tokens.size());
                const float* h_prev_ptr  = (pos_off == 0) ? nullptr : h_trunk.data();
                if (!forward_trunk_prefill_chunk_wave2(prompt_tokens.data() + pos_off, B,
                                                       static_cast<uint32_t>(pos_off), /*slot_id=*/0,
                                                       /*need_final_logits=*/is_last_chunk,
                                                       /*need_mtp_catchup=*/use_mtp,
                                                       h_prev_ptr,
                                                       logits,
                                                       (use_mtp || !is_last_chunk || cache_prompt) ? &h_trunk : nullptr,
                                                       st, err)) {
                    return false;
                }
                pos_off += B;
                ran_any_chunk = true;
                if (!maybe_capture_pf_ckpt(pos_off)) return false;
            }
            if (ran_any_chunk) {
                // Invalidate GPU-direct QSA T1 map so subsequent wave1/decode refreshes all updated T1 slots!
                invalidate_all_qsa_t1_maps(0, 0u);
                if (use_mtp) invalidate_qsa_t1_map(0, cfg_.n_layer(), 0u);
            }
        }
        if (!aborted_mid_pf) {
            for (size_t i = pos_off; i < prompt_tokens.size(); ++i) {
                if (abort_flag && abort_flag->load(std::memory_order_acquire)) {
                    aborted_mid_pf = true;
                    break;
                }
                if (!run_single_pf_token(i)) return false;
                pos_off = i + 1u;
            }
        }
    }

    const double pre_ngram_wait_delta = st.ngram_io_wait_ms - pre_ngram_wait_start;
    const double t_pre_wall = now_ms() - t_pre0;
    st.prefill_ms = std::max(0.0, t_pre_wall - pre_ngram_wait_delta - st.sampling_and_detok_ms);

    if (aborted_mid_pf) {
        if (use_tiered_kv_ && gpu_trunk_active_) {
            last_trunk_h_nextn_   = h_trunk;
            last_prompt_valid_    = false;
            live_tail_valid_      = (pos_off > 0);
            live_tail_pos_        = static_cast<uint32_t>(pos_off);
            live_tail_mtp_synced_ = use_mtp;
            live_tail_pos_atomic_.store(live_tail_pos_, std::memory_order_relaxed);
            if (active_qsa_fetch_layer_ >= 0 && cuda_.is_ready()) {
                cuda_.sync();
                tiered_kv_.release_fetch_pins(0, static_cast<uint32_t>(active_qsa_fetch_layer_));
                active_qsa_fetch_layer_ = -1;
            }
        }
        st.prompt_tokens = static_cast<int64_t>(pos_off > cached_n ? (pos_off - cached_n) : 0u);
        st.e2e_wall_ms   = now_ms() - t_e2e_start;
        gen_clean_exit   = true;
        return true;
    }

    // Cache final prompt state for exact cache_prompt=true continuation
    last_trunk_logits_  = logits;
    last_trunk_h_nextn_ = h_trunk;
    last_prompt_valid_  = true;
    if (use_tiered_kv_ && gpu_trunk_active_) {
        live_tail_valid_      = true;
        live_tail_pos_        = static_cast<uint32_t>(prompt_tokens.size());
        live_tail_mtp_synced_ = use_mtp;
        live_tail_pos_atomic_.store(live_tail_pos_, std::memory_order_relaxed);
    }

    if (max_tokens <= 0) {
        st.e2e_wall_ms = now_ms() - t_e2e_start;
        st.ttft_ms     = st.e2e_wall_ms;
        gen_clean_exit = true;
        return true;
    }

    // Helper to sample one token from `logits` and record timing/logprobs/streaming callback
    auto emit_from_logits = [&](const std::vector<float>& cur_logits, int32_t pos_idx) -> int32_t {
        const double ts0 = now_ms();
        std::vector<ops::LogprobEntry> topk;
        float chosen_logp = 0.0f;
        const int32_t tok = ops::sample_logits(cur_logits.data(), cfg_.n_vocab,
                                               temperature, top_k, top_p, rng_state,
                                               n_probs, (n_probs > 0 ? &topk : nullptr),
                                               (n_probs > 0 ? &chosen_logp : nullptr), /*target_id=*/-1);
        if (n_probs > 0) {
            GenerationResult::PosLogprobs gl;
            gl.pos         = pos_idx;
            gl.token_id    = tok;
            gl.target_logp = chosen_logp;
            gl.topk        = std::move(topk);
            out.gen_logprobs.push_back(std::move(gl));
        }
        const std::string piece = tokenizer_.token_to_piece(tok, /*special=*/false);
        out.generated_tokens.push_back(tok);
        out.generated_text += piece;
        ++st.emitted_tokens;
        if (st.emitted_tokens == 1) {
            st.ttft_ms = now_ms() - t_e2e_start;
        }
        if (token_cb) {
            token_cb(tok, piece);
        }
        st.sampling_and_detok_ms += (now_ms() - ts0);
        return tok;
    };

    // Fast helper to emit an already-selected token (GPU argmax or Leviathan stochastic sample)
    auto emit_known_token = [&](int32_t tok) -> int32_t {
        const double ts0 = now_ms();
        const std::string piece = tokenizer_.token_to_piece(tok, /*special=*/false);
        out.generated_tokens.push_back(tok);
        out.generated_text += piece;
        ++st.emitted_tokens;
        if (st.emitted_tokens == 1) {
            st.ttft_ms = now_ms() - t_e2e_start;
        }
        if (token_cb) {
            token_cb(tok, piece);
        }
        st.sampling_and_detok_ms += (now_ms() - ts0);
        return tok;
    };

    const bool fast_gpu_greedy = wave1_fast_active_ && (temperature <= 0.0f) &&
                                 (n_probs <= 0) && !needs_layer_dump("result_output");
    const bool fast_stoch_mtp  = wave1_fast_active_ && (temperature > 0.0f) &&
                                 (n_probs <= 0) && !needs_layer_dump("result_output") &&
                                 output_weight_.is_soa && (d_pf_mixed_ != 0) &&
                                 (static_cast<size_t>(pf_chunk_c_) * cfg_.n_embd >=
                                  static_cast<size_t>(MAX_DECODE_M) * cfg_.n_vocab);
    const bool fast_batched_mtp = fast_gpu_greedy || fast_stoch_mtp;

    // Emit first token (from prefill logits)
    uint32_t cur_pos = static_cast<uint32_t>(prompt_tokens.size());
    int32_t last_tok = emit_from_logits(logits, static_cast<int32_t>(cur_pos - 1));
    if (use_mtp && !mtp_shortlist_.is_full_vocab()) {
        mtp_shortlist_.add_dynamic_token(last_tok);
    }

    const bool stop_on_eos = (last_tok == cfg_.eos_token_id || last_tok == cfg_.ple_eos_token_id);
    if (stop_on_eos || st.emitted_tokens >= max_tokens ||
        (abort_flag && abort_flag->load(std::memory_order_acquire))) {
        if (use_tiered_kv_ && active_qsa_fetch_layer_ >= 0 && cuda_.is_ready()) {
            cuda_.sync();
            tiered_kv_.release_fetch_pins(0, static_cast<uint32_t>(active_qsa_fetch_layer_));
            active_qsa_fetch_layer_ = -1;
        }
        st.e2e_wall_ms = now_ms() - t_e2e_start;
        gen_clean_exit = true;
        return true;
    }

    // 2. Autoregressive Decode Loop (supports greedy MTP, exact Leviathan stochastic MTP, and standard decode!)
    std::vector<float> mtp_logits((fast_gpu_greedy || (fast_stoch_mtp && !mtp_shortlist_.is_full_vocab())) ? 0 : cfg_.n_vocab);
    std::vector<float> mtp_sl_logits;
    std::vector<float> verify_logits_batch;
    std::vector<ops::ProbEntry> p_dist;
    std::vector<float> mtp_h_cur(cfg_.hc_dim());
    std::vector<float> mtp_h_next(cfg_.hc_dim());
    const bool gpu_h_zero_copy = fast_batched_mtp && use_mtp &&
                                 (cuda_.get_kernel("q4_mtp_eh_pack_batch_f32") != nullptr) &&
                                 layers_[cfg_.n_layer()].nextn_enorm.on_gpu &&
                                 layers_[cfg_.n_layer()].nextn_hnorm.on_gpu;
    bool     h_trunk_on_gpu  = false;
    uint64_t gpu_h_trunk_off = 0;

    // Wave 6 Pipelined Epoch Promotion (0.00 ms stall for BOTH greedy & stochastic MTP!)
    const bool use_dyn_epoch = opts_.dynamic_promote && wave1_fast_active_ && fast_batched_mtp &&
                               (max_tokens >= 16) && !has_dumps && !compute_prompt_logprobs &&
                               (d_dyn_stage_ != 0) && (h_dyn_in_pin_ != nullptr) && (h_dyn_out_pin_ != nullptr) &&
                               (ev_dyn_copy_ != nullptr) && (ev_dyn_commit_ != nullptr);

    struct DynMidDecodeGuard {
        bool& flag;
        bool  prev;
        DynMidDecodeGuard(bool& f, bool v) : flag(f), prev(f) { flag = v; }
        ~DynMidDecodeGuard() { flag = prev; }
    } dyn_mid_guard(dyn_mid_decode_swap_ok_, (temperature > 0.0f) && !use_dyn_epoch);

    uint32_t dec_committed       = 0u;
    uint32_t last_decode_ckpt_pos = std::max<uint32_t>(last_ckpt_pos, cur_pos);
    if (use_dyn_epoch) {
        if (!launch_deterministic_dyn_epoch(err)) return false;
    }

    auto maybe_capture_decode_ckpt = [&](uint32_t pos_now, bool force_end) -> bool {
        if (!want_ckpts || pos_now == 0 || (pos_now % 4u) != 0u) return true;
        if (!force_end && pos_now < last_decode_ckpt_pos + 512u) return true;
        if (force_end && pos_now <= last_decode_ckpt_pos) return true;
        if (h_trunk_on_gpu) {
            h_trunk.resize(cfg_.hc_dim());
            if (!cuda_.d2h(h_trunk.data(), d_res_hc_ + gpu_h_trunk_off, cfg_.hc_dim() * sizeof(float))) {
                err = "Decode checkpoint h_trunk D2H failed";
                return false;
            }
        }
        if (!capture_prefix_checkpoint(pos_now, h_trunk.data(), /*is_anchor=*/false,
                                       /*mtp_synced=*/use_mtp, err, /*is_turn_start=*/false)) {
            return false;
        }
        last_decode_ckpt_pos = pos_now;
        return true;
    };

    while (st.emitted_tokens < max_tokens && cur_pos < opts_.n_ctx) {
        if (abort_flag && abort_flag->load(std::memory_order_acquire)) {
            break;
        }
        const int max_more_emit = static_cast<int>(max_tokens - st.emitted_tokens);
        const int max_more_pos  = static_cast<int>(opts_.n_ctx - cur_pos);
        const int max_to_epoch  = use_dyn_epoch
                                      ? static_cast<int>(DYN_EPOCH_TOKS - (dec_committed % DYN_EPOCH_TOKS))
                                      : max_more_emit;
        const int eff_step_lim  = std::min(max_more_emit, max_to_epoch);
        const int mtp_k_cap     = fast_batched_mtp
                                      ? std::min<int>({opts_.mtp_draft_max, MAX_DECODE_M - 1,
                                                       std::max(0, eff_step_lim - 1),
                                                       std::max(0, max_more_pos - 1)})
                                      : std::min<int>(opts_.mtp_draft_max, std::min(eff_step_lim, max_more_pos));

        if (use_mtp && temperature <= 0.0f && mtp_k_cap > 0) {
            // Exact Lossless Greedy MTP (Gate 4.9: 100.00% token-for-token equivalent to MTP-OFF)
            const int K = mtp_k_cap;
            // 2a. Draft K tokens autoregressively via blk.40 (Wave 6: zero D2H/H2D of h_trunk via GPU d_res_hc_!)
            const double td0 = now_ms();
            std::vector<int32_t> drafts;
            drafts.reserve(static_cast<size_t>(K));
            if (!h_trunk_on_gpu) mtp_h_cur = h_trunk;
            int32_t d_in = last_tok;
            for (int k = 0; k < K; ++k) {
                int32_t d_tok = -1;
                if (fast_gpu_greedy) {
                    const bool reuse_gpu_h = (k > 0);
                    const CUdeviceptr_t d_h_ovr = (!reuse_gpu_h && h_trunk_on_gpu) ? (d_res_hc_ + gpu_h_trunk_off) : 0ULL;
                    if (!forward_mtp_step_wave1(d_in, cur_pos + static_cast<uint32_t>(k),
                                                (reuse_gpu_h || d_h_ovr != 0) ? nullptr : mtp_h_cur.data(),
                                                /*compute_logits=*/true, &d_tok, mtp_logits,
                                                /*h_next_out=*/nullptr, st, err, reuse_gpu_h, d_h_ovr)) {
                        return false;
                    }
                } else {
                    if (!forward_mtp_step(d_in, cur_pos + static_cast<uint32_t>(k), mtp_h_cur.data(),
                                          /*compute_logits=*/true, mtp_logits, mtp_h_next, st, err)) {
                        return false;
                    }
                    uint64_t dummy_rng = rng_state;
                    d_tok = ops::sample_logits(mtp_logits.data(), cfg_.n_vocab,
                                               0.0f, 1, 1.0f, dummy_rng, 0, nullptr);
                    mtp_h_cur.swap(mtp_h_next);
                }
                drafts.push_back(d_tok);
                ++st.drafted_tokens;
                if (!mtp_shortlist_.is_full_vocab()) mtp_shortlist_.add_dynamic_token(d_tok);
                d_in = d_tok;
                if (d_tok == cfg_.eos_token_id || d_tok == cfg_.ple_eos_token_id) break;
            }
            st.mtp_draft_ms += (now_ms() - td0);

            // 2b. Verify [last_tok, d_1, ..., d_m] strictly against exact 40-layer trunk!
            const uint32_t verify_start_pos = cur_pos;
            std::vector<int32_t> verify_seq;
            verify_seq.push_back(last_tok);
            verify_seq.insert(verify_seq.end(), drafts.begin(), drafts.end());
            const int32_t M_ver = static_cast<int32_t>(verify_seq.size());

            if (fast_gpu_greedy && M_ver >= 2 && M_ver <= MAX_DECODE_M) {
                // ===== Wave 2B Batched M = K + 1 Option A Lossless GPU Verify (1 Weight Read for M Tokens!) =====
                const double tw0 = now_ms();
                const double ng_before = st.ngram_io_wait_ms;
                int32_t greedy_toks[MAX_DECODE_M] = {};
                std::vector<float> h_batch_all;
                if (!forward_trunk_verify_batch_wave2(verify_seq.data(), M_ver, verify_start_pos, /*slot_id=*/0,
                                                      greedy_toks, gpu_h_zero_copy ? nullptr : &h_batch_all, st, err)) {
                    return false;
                }
                const double ng_delta = st.ngram_io_wait_ms - ng_before;
                st.decode_core_ms += std::max(0.0, (now_ms() - tw0) - ng_delta);

                uint32_t n_accepted = 0;
                int32_t  next_tok   = -1;
                bool     hit_eos    = false;
                bool     hit_abort  = false;
                for (int32_t j = 0; j < M_ver; ++j) {
                    n_accepted = static_cast<uint32_t>(j + 1);
                    next_tok   = emit_known_token(greedy_toks[j]);
                    if (!mtp_shortlist_.is_full_vocab()) mtp_shortlist_.add_dynamic_token(next_tok);
                    if (next_tok == cfg_.eos_token_id || next_tok == cfg_.ple_eos_token_id) {
                        hit_eos = true;
                        break;
                    }
                    if (st.emitted_tokens >= max_tokens) {
                        break;
                    }
                    if (abort_flag && abort_flag->load(std::memory_order_acquire)) {
                        hit_abort = true;
                        break;
                    }
                    if (j < static_cast<int32_t>(drafts.size()) && next_tok == drafts[static_cast<size_t>(j)]) {
                        ++st.accepted_draft_tokens;
                        continue;
                    }
                    break; // First mismatch -> reject drafts[j..] (100% lossless!)
                }

                // 2c. Option A 0-ULP GPU Replay Commit + QSA Truncate + Unconditional blk.40 KV Sync
                const double tr0 = now_ms();
                const uint32_t hc_dim  = cfg_.hc_dim();
                const uint32_t new_pos = verify_start_pos + n_accepted;
                if (gpu_h_zero_copy) {
                    h_trunk_on_gpu  = true;
                    gpu_h_trunk_off = static_cast<uint64_t>(n_accepted - 1u) * hc_dim * sizeof(float);
                } else {
                    h_trunk_on_gpu = false;
                    h_trunk.assign(h_batch_all.begin() + static_cast<size_t>(n_accepted - 1u) * hc_dim,
                                   h_batch_all.begin() + static_cast<size_t>(n_accepted)      * hc_dim);
                }
                for (uint32_t r = 0; r < n_accepted; ++r) {
                    tiered_kv_.push_token_history(0, verify_seq[r]);
                }
                if (!commit_option_a_replay_wave2(/*slot_id=*/0, n_accepted, err)) {
                    return false;
                }
                if (opts_.dynamic_promote) {
                    if (!apply_session_dynamic_promotion(static_cast<int32_t>(n_accepted), err,
                                                         /*already_d2h=*/true, dyn_mid_decode_swap_ok_)) {
                        return false;
                    }
                }
                dec_committed += n_accepted;
                if (use_dyn_epoch && (dec_committed % DYN_EPOCH_TOKS == 0u)) {
                    if (!wait_and_commit_dynamic_swaps(err)) return false;
                    if (!hit_eos && !hit_abort && st.emitted_tokens < max_tokens) {
                        if (!launch_deterministic_dyn_epoch(err)) return false;
                    }
                }
                if (n_accepted < static_cast<uint32_t>(M_ver)) {
                    if (!tiered_kv_.truncate_all_trunk_qsa(0, new_pos, err)) {
                        return false;
                    }
                    invalidate_all_qsa_t1_maps(0, new_pos >> 2);
                }
                if (!tiered_kv_.truncate_qsa(0, cfg_.n_layer(), verify_start_pos + 1, err)) {
                    return false;
                }
                invalidate_qsa_t1_map(0, cfg_.n_layer(), (verify_start_pos + 1u) >> 2);
                // Always keep blk.40 QSA KV synced to new_pos so live-tail multi-turn continuation stays exact!
                if (n_accepted > 1u) {
                    if (!sync_mtp_kv_catchup_wave2(verify_seq.data() + 1u, verify_start_pos + 1u,
                                                   gpu_h_zero_copy ? nullptr : h_batch_all.data(),
                                                   n_accepted - 1u, /*slot_id=*/0u, err,
                                                   gpu_h_zero_copy ? d_res_hc_ : 0ULL)) {
                        return false;
                    }
                }
                st.mtp_verify_rollback_ms += (now_ms() - tr0);

                cur_pos  = new_pos;
                last_tok = next_tok;
                last_prompt_valid_ = false;
                if (!maybe_capture_decode_ckpt(cur_pos, /*force_end=*/false)) return false;
                if (hit_eos || hit_abort) break;
                continue;
            }

            // Sequential exact greedy verify fallback (non-fast_gpu_greedy / CPU / logprobs mode)
            if (!gpu_trunk_active_) {
                cache_.begin_speculative();
            }
            uint32_t n_accepted = 0; // count of tokens committed into trunk (always >= 1 for last_tok)
            int32_t  next_tok   = -1;
            bool     hit_eos    = false;
            std::vector<std::vector<float>> accepted_h;

            for (size_t j = 0; j < verify_seq.size(); ++j) {
                const double tw0 = now_ms();
                const double ng_before = st.ngram_io_wait_ms;
                int32_t greedy_tok = -1;
                if (fast_gpu_greedy) {
                    if (!forward_trunk_token_wave1(verify_seq[j], verify_start_pos + static_cast<uint32_t>(j),
                                                   /*compute_logits=*/true, &greedy_tok,
                                                   logits, &h_trunk, st, err)) {
                        return false;
                    }
                } else {
                    if (!forward_trunk_token(verify_seq[j], verify_start_pos + static_cast<uint32_t>(j),
                                             /*record_pending=*/!gpu_trunk_active_,
                                             /*compute_logits=*/true,
                                             logits, &h_trunk, st, err)) {
                        return false;
                    }
                }
                const double ng_delta = st.ngram_io_wait_ms - ng_before;
                st.decode_core_ms += std::max(0.0, (now_ms() - tw0) - ng_delta);
                accepted_h.push_back(h_trunk);
                n_accepted = static_cast<uint32_t>(j + 1);

                // Emit exact verified token from trunk logits / GPU argmax
                next_tok = fast_gpu_greedy
                               ? emit_known_token(greedy_tok)
                               : emit_from_logits(logits, static_cast<int32_t>(verify_start_pos + j));
                if (next_tok == cfg_.eos_token_id || next_tok == cfg_.ple_eos_token_id) {
                    hit_eos = true;
                    break;
                }
                if (st.emitted_tokens >= max_tokens) {
                    break;
                }

                // Exact greedy verification against draft[j] (= verify_seq[j + 1])
                if (j < drafts.size() && next_tok == drafts[j]) {
                    ++st.accepted_draft_tokens;
                    continue; // Draft accepted! Verify next draft token
                }
                break; // First mismatch -> stop immediately (100% lossless!)
            }

            // 2c. Commit exact accepted prefix + sync blk.40 QSA KV with true trunk h states
            const double tr0 = now_ms();
            const uint32_t new_pos = verify_start_pos + n_accepted;
            if (!use_tiered_kv_) {
                cache_.commit_speculative(n_accepted, new_pos);
                cache_.truncate_qsa(cfg_.n_layer(), verify_start_pos + 1);
            } else {
                if (!tiered_kv_.truncate_qsa(0, cfg_.n_layer(), verify_start_pos + 1, err)) {
                    return false;
                }
            }
            for (uint32_t r = 1; r < n_accepted; ++r) {
                if (!forward_mtp_step(verify_seq[r], verify_start_pos + r, accepted_h[r - 1].data(),
                                      /*compute_logits=*/false, mtp_dummy_logits, mtp_dummy_h, st, err)) {
                    return false;
                }
            }
            st.mtp_verify_rollback_ms += (now_ms() - tr0);

            cur_pos  = new_pos;
            last_tok = next_tok;
            last_prompt_valid_ = false; // context moved past prompt
            if (hit_eos) break;
        } else if (use_mtp && fast_stoch_mtp && mtp_k_cap > 0) {
            // ===== Exact Lossless Stochastic MTP (temperature > 0) via Leviathan Rejection Sampling =====
            // Guarantees output distribution == EXACT full-248,320-vocab trunk Top-K/Top-P p(x)!
            const int K = mtp_k_cap;
            const bool use_sl = !mtp_shortlist_.is_full_vocab();
            const double td0 = now_ms();
            std::vector<int32_t> drafts;
            std::vector<std::vector<ops::ProbEntry>> draft_dists;
            drafts.reserve(static_cast<size_t>(K));
            draft_dists.reserve(static_cast<size_t>(K));
            if (!h_trunk_on_gpu) mtp_h_cur = h_trunk;
            int32_t d_in = last_tok;
            for (int k = 0; k < K; ++k) {
                const bool reuse_gpu_h = (k > 0);
                const CUdeviceptr_t d_h_ovr = (!reuse_gpu_h && h_trunk_on_gpu) ? (d_res_hc_ + gpu_h_trunk_off) : 0ULL;
                if (!forward_mtp_step_wave1(d_in, cur_pos + static_cast<uint32_t>(k),
                                            (reuse_gpu_h || d_h_ovr != 0) ? nullptr : mtp_h_cur.data(),
                                            /*compute_logits=*/true, /*greedy_tok_out=*/nullptr, mtp_logits,
                                            /*h_next_out=*/nullptr, st, err, reuse_gpu_h, d_h_ovr,
                                            use_sl ? &mtp_sl_logits : nullptr)) {
                    return false;
                }
                std::vector<ops::ProbEntry> q_dist;
                if (use_sl) {
                    ops::build_top_kp_dist(mtp_sl_logits.data(), static_cast<uint32_t>(mtp_sl_logits.size()),
                                           temperature, top_k, top_p, q_dist,
                                           mtp_shortlist_.shortlist_orig_ids().data());
                } else {
                    ops::build_top_kp_dist(mtp_logits.data(), cfg_.n_vocab,
                                           temperature, top_k, top_p, q_dist, nullptr);
                }
                const int32_t d_tok = ops::sample_from_dist(q_dist, rng_state);
                drafts.push_back(d_tok);
                draft_dists.push_back(std::move(q_dist));
                ++st.drafted_tokens;
                if (use_sl) mtp_shortlist_.add_dynamic_token(d_tok);
                d_in = d_tok;
                if (d_tok == cfg_.eos_token_id || d_tok == cfg_.ple_eos_token_id) break;
            }
            st.mtp_draft_ms += (now_ms() - td0);

            const uint32_t verify_start_pos = cur_pos;
            std::vector<int32_t> verify_seq;
            verify_seq.push_back(last_tok);
            verify_seq.insert(verify_seq.end(), drafts.begin(), drafts.end());
            const int32_t M_ver = static_cast<int32_t>(verify_seq.size());

            // 2b. Single batched 40-layer trunk verify producing FULL 248,320-vocab logits in idle d_pf_mixed_!
            const double tw0 = now_ms();
            const double ng_before = st.ngram_io_wait_ms;
            std::vector<float> h_batch_all;
            if (!forward_trunk_verify_batch_wave2(verify_seq.data(), M_ver, verify_start_pos, /*slot_id=*/0,
                                                  /*greedy_toks_out=*/nullptr,
                                                  gpu_h_zero_copy ? nullptr : &h_batch_all, st, err,
                                                  &verify_logits_batch)) {
                return false;
            }
            const double ng_delta = st.ngram_io_wait_ms - ng_before;
            st.decode_core_ms += std::max(0.0, (now_ms() - tw0) - ng_delta);

            uint32_t n_accepted = 0;
            int32_t  next_tok   = -1;
            bool     hit_eos    = false;
            bool     hit_abort  = false;
            for (int32_t j = 0; j < M_ver; ++j) {
                const double ts_s0 = now_ms();
                const float* row_logits = verify_logits_batch.data() + static_cast<size_t>(j) * cfg_.n_vocab;
                ops::build_top_kp_dist(row_logits, cfg_.n_vocab, temperature, top_k, top_p, p_dist);
                int32_t chosen_tok = -1;
                bool    draft_ok   = false;
                if (j < static_cast<int32_t>(drafts.size())) {
                    draft_ok = ops::leviathan_accept_or_resample(
                        p_dist, draft_dists[static_cast<size_t>(j)],
                        drafts[static_cast<size_t>(j)], rng_state, chosen_tok);
                } else {
                    chosen_tok = ops::sample_from_dist(p_dist, rng_state);
                }
                st.sampling_and_detok_ms += (now_ms() - ts_s0);

                n_accepted = static_cast<uint32_t>(j + 1);
                next_tok   = emit_known_token(chosen_tok);
                if (use_sl) mtp_shortlist_.add_dynamic_token(next_tok);
                if (next_tok == cfg_.eos_token_id || next_tok == cfg_.ple_eos_token_id) {
                    hit_eos = true;
                    break;
                }
                if (st.emitted_tokens >= max_tokens) {
                    break;
                }
                if (abort_flag && abort_flag->load(std::memory_order_acquire)) {
                    hit_abort = true;
                    break;
                }
                if (draft_ok) {
                    ++st.accepted_draft_tokens;
                    continue;
                }
                break; // Rejected -> resampled from exact residual max(0, p - q) (100% unbiased!)
            }

            // 2c. Option A 0-ULP GPU Replay Commit + QSA Truncate + Unconditional blk.40 KV Sync
            const double tr0 = now_ms();
            const uint32_t hc_dim  = cfg_.hc_dim();
            const uint32_t new_pos = verify_start_pos + n_accepted;
            if (gpu_h_zero_copy) {
                h_trunk_on_gpu  = true;
                gpu_h_trunk_off = static_cast<uint64_t>(n_accepted - 1u) * hc_dim * sizeof(float);
            } else {
                h_trunk_on_gpu = false;
                h_trunk.assign(h_batch_all.begin() + static_cast<size_t>(n_accepted - 1u) * hc_dim,
                               h_batch_all.begin() + static_cast<size_t>(n_accepted)      * hc_dim);
            }
            for (uint32_t r = 0; r < n_accepted; ++r) {
                tiered_kv_.push_token_history(0, verify_seq[r]);
            }
            if (!commit_option_a_replay_wave2(/*slot_id=*/0, n_accepted, err)) {
                return false;
            }
            if (opts_.dynamic_promote) {
                if (!apply_session_dynamic_promotion(static_cast<int32_t>(n_accepted), err,
                                                     /*already_d2h=*/true, dyn_mid_decode_swap_ok_)) {
                    return false;
                }
            }
            dec_committed += n_accepted;
            if (use_dyn_epoch && (dec_committed % DYN_EPOCH_TOKS == 0u)) {
                if (!wait_and_commit_dynamic_swaps(err)) return false;
                if (!hit_eos && !hit_abort && st.emitted_tokens < max_tokens) {
                    if (!launch_deterministic_dyn_epoch(err)) return false;
                }
            }
            if (n_accepted < static_cast<uint32_t>(M_ver)) {
                if (!tiered_kv_.truncate_all_trunk_qsa(0, new_pos, err)) {
                    return false;
                }
                invalidate_all_qsa_t1_maps(0, new_pos >> 2);
            }
            if (!tiered_kv_.truncate_qsa(0, cfg_.n_layer(), verify_start_pos + 1, err)) {
                return false;
            }
            invalidate_qsa_t1_map(0, cfg_.n_layer(), (verify_start_pos + 1u) >> 2);
            if (n_accepted > 1u) {
                if (!sync_mtp_kv_catchup_wave2(verify_seq.data() + 1u, verify_start_pos + 1u,
                                               gpu_h_zero_copy ? nullptr : h_batch_all.data(),
                                               n_accepted - 1u, /*slot_id=*/0u, err,
                                               gpu_h_zero_copy ? d_res_hc_ : 0ULL)) {
                    return false;
                }
            }
            st.mtp_verify_rollback_ms += (now_ms() - tr0);

            cur_pos  = new_pos;
            last_tok = next_tok;
            last_prompt_valid_ = false;
            if (!maybe_capture_decode_ckpt(cur_pos, /*force_end=*/false)) return false;
            if (hit_eos || hit_abort) break;
        } else {
            // Standard single-token exact autoregressive decode (also handles 1-token epoch alignment step!)
            if (use_mtp) {
                const double tr_s0 = now_ms();
                if (wave1_fast_active_) {
                    if (!sync_mtp_kv_catchup_wave2(&last_tok, cur_pos,
                                                   h_trunk_on_gpu ? nullptr : h_trunk.data(),
                                                   1u, /*slot_id=*/0u, err,
                                                   h_trunk_on_gpu ? (d_res_hc_ + gpu_h_trunk_off) : 0ULL)) {
                        return false;
                    }
                } else {
                    if (!forward_mtp_step(last_tok, cur_pos, h_trunk.data(),
                                          /*compute_logits=*/false, mtp_dummy_logits, mtp_dummy_h, st, err)) {
                        return false;
                    }
                }
                st.mtp_verify_rollback_ms += (now_ms() - tr_s0);
            }
            const double tw0 = now_ms();
            const double ng_before = st.ngram_io_wait_ms;
            int32_t greedy_tok = -1;
            if (fast_gpu_greedy) {
                if (!forward_trunk_token_wave1(last_tok, cur_pos,
                                               /*compute_logits=*/true, &greedy_tok,
                                               logits, (use_mtp && !gpu_h_zero_copy) ? &h_trunk : (cache_prompt && !gpu_h_zero_copy ? &h_trunk : nullptr),
                                               st, err)) {
                    return false;
                }
                if (use_mtp && gpu_h_zero_copy) {
                    h_trunk_on_gpu  = true;
                    gpu_h_trunk_off = 0ULL;
                }
            } else {
                if (!forward_trunk_token(last_tok, cur_pos,
                                         /*record_pending=*/false,
                                         /*compute_logits=*/true,
                                         logits,
                                         (use_mtp || cache_prompt) ? &h_trunk : nullptr,
                                         st, err)) {
                    return false;
                }
                h_trunk_on_gpu = false;
            }
            const double ng_delta = st.ngram_io_wait_ms - ng_before;
            st.decode_core_ms += std::max(0.0, (now_ms() - tw0) - ng_delta);
            ++cur_pos;
            last_prompt_valid_ = false;

            last_tok = fast_gpu_greedy
                           ? emit_known_token(greedy_tok)
                           : emit_from_logits(logits, static_cast<int32_t>(cur_pos - 1));
            if (use_mtp && !mtp_shortlist_.is_full_vocab()) {
                mtp_shortlist_.add_dynamic_token(last_tok);
            }
            const bool hit_eos_s = (last_tok == cfg_.eos_token_id || last_tok == cfg_.ple_eos_token_id);
            ++dec_committed;
            if (use_dyn_epoch && (dec_committed % DYN_EPOCH_TOKS == 0u)) {
                const double tdyn0 = now_ms();
                if (!wait_and_commit_dynamic_swaps(err)) return false;
                if (!hit_eos_s && st.emitted_tokens < max_tokens) {
                    if (!launch_deterministic_dyn_epoch(err)) return false;
                }
                st.decode_core_ms += (now_ms() - tdyn0);
            }
            if (!maybe_capture_decode_ckpt(cur_pos, /*force_end=*/false)) return false;
            if (hit_eos_s) {
                break;
            }
        }
    }

    if (use_dyn_epoch) {
        const double tdyn0 = now_ms();
        if (!wait_and_commit_dynamic_swaps(err)) return false;
        st.decode_core_ms += (now_ms() - tdyn0);
    }

    // Preserve live-tail h_trunk + optional final decode-end checkpoint for multi-turn continuation!
    if (use_tiered_kv_ && gpu_trunk_active_) {
        if (h_trunk_on_gpu && cuda_.is_ready()) {
            h_trunk.resize(cfg_.hc_dim());
            if (!cuda_.d2h(h_trunk.data(), d_res_hc_ + gpu_h_trunk_off, cfg_.hc_dim() * sizeof(float))) {
                err = "Final h_trunk D2H failed at decode exit";
                return false;
            }
            h_trunk_on_gpu = false;
        }
        last_trunk_h_nextn_   = h_trunk;
        live_tail_valid_      = true;
        live_tail_pos_        = cur_pos;
        live_tail_mtp_synced_ = use_mtp;
        live_tail_pos_atomic_.store(cur_pos, std::memory_order_relaxed);
        if (!maybe_capture_decode_ckpt(cur_pos, /*force_end=*/true)) return false;
    }

    if (use_tiered_kv_ && active_qsa_fetch_layer_ >= 0 && cuda_.is_ready()) {
        cuda_.sync();
        tiered_kv_.release_fetch_pins(0, static_cast<uint32_t>(active_qsa_fetch_layer_));
        active_qsa_fetch_layer_ = -1;
    }

    if (wave1_fast_active_) {
        const auto hs = het_engine_.stats();
        const double cpu_ms = static_cast<double>(hs.total_cpu_ns) * 1e-6;
        const double avg_us = hs.requests_served ? (static_cast<double>(hs.total_cpu_ns) * 1e-3 / static_cast<double>(hs.requests_served)) : 0.0;
        std::fprintf(stderr,
                     "[qwen4-native] Wave1 HetStats: reqs=%llu, cold_jobs=%llu (%.2f/req), cpu_total=%.1f ms (%.1f us/req), graphs=%llu launches\n",
                     static_cast<unsigned long long>(hs.requests_served),
                     static_cast<unsigned long long>(hs.total_cold_jobs),
                     hs.requests_served ? (static_cast<double>(hs.total_cold_jobs) / static_cast<double>(hs.requests_served)) : 0.0,
                     cpu_ms, avg_us,
                     static_cast<unsigned long long>(graph_bank_.stats().total_launches));
    }

    st.e2e_wall_ms = now_ms() - t_e2e_start;
    gen_clean_exit = true;
    return true;
}

bool Qwen4Engine::save_calibrated_prior(const std::string& path, std::string& err) {
    if (calib_hit_counts_.empty() || calib_total_tokens_ == 0) {
        err = "No calibration routing hits recorded (ensure prompt >= 16 tokens in GPU prefill mode)";
        return false;
    }
    const uint32_t n_trunk = cfg_.n_layer();
    const uint32_t n_exp   = cfg_.n_expert;
    const double inv_tok   = 1.0 / static_cast<double>(calib_total_tokens_);
    for (uint32_t il = 0; il < n_trunk; ++il) {
        for (uint32_t e = 0; e < n_exp; ++e) {
            const uint64_t hits = calib_hit_counts_[static_cast<size_t>(il) * n_exp + e];
            // Floor at 1e-6 so even unseen experts remain positive and rank strictly below observed hits
            const float freq = static_cast<float>(std::max(1e-6, static_cast<double>(hits) * inv_tok));
            planner_.set_expert_frequency(il, e, freq);
        }
    }
    if (!planner_.save_freq_prior(path, err)) return false;
    std::fprintf(stderr,
                 "[qwen4-native] Saved Zipf Q4EP prior to %s (tokens=%llu, layers=%u, experts=%u)\n",
                 path.c_str(), static_cast<unsigned long long>(calib_total_tokens_), n_trunk, n_exp);
    return true;
}

} // namespace qwen4
