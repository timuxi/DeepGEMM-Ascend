#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/comm/mega_moe.hpp>
#include <deep_gemm/layout/mega_moe.hpp>
#include <deep_gemm/scheduler/mega_moe.hpp>
#include <deep_gemm/simd/mega_moe.hpp>

#include <c_api/asc_simd.h>
#include <c_api/cache_ctrl/cache_ctrl.h>
#include <simt_api/device_functions.h>
#include <simt_api/common_functions.h>

namespace deep_gemm::mega_moe {

using layout::BLOCK_M;
using layout::BLOCK_N;
using layout::kNumCompletionMBlocks;

constexpr uint32_t kNumL0Stages = 2;
constexpr uint32_t BLOCK_K = L0ASizeBytes / BLOCK_M;

template <uint32_t kMadM>
struct MMAConfig {
    static constexpr uint32_t MAD_M = kMadM;
    static constexpr uint32_t MAD_K = L0ASizeBytes / kNumL0Stages / MAD_M;
    static constexpr uint32_t MAD_N = (L0BSizeBytes / kNumL0Stages / MAD_K) < 128u ? (L0BSizeBytes / kNumL0Stages / MAD_K) : 128u;
    static_assert(MAD_M == 128 or MAD_M == BLOCK_M);
    static_assert(BLOCK_K % MAD_K == 0 and BLOCK_N % MAD_N == 0);
    static_assert(MAD_M * BLOCK_N * sizeof(float) <= L0CSizeBytes);
};

constexpr PipeEvent<PIPE_MTE1, PIPE_M> kL0Full{0};
constexpr PipeEvent<PIPE_M, PIPE_MTE1> kL0Empty{0};

constexpr uint32_t kNumL1AStages = 3, kNumL1BStages = kNumL1AStages, kNumSFStages = 4;
constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> kL1AFull{0}, kSFFull{kNumL1AStages};
constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> kL1AEmpty{0}, kSFEmpty{kNumL1AStages};
static_assert(kNumL1AStages + kNumSFStages <= 8);
constexpr IntraBlockEvent<0> kL1BFull{0}, kL1BEmpty{0};

constexpr uint32_t kNumFP4Stages = 4;
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kFP4Full{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kFP4Empty{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kNZFull{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_V> kNZEmpty{0};

constexpr PipeEvent<PIPE_V, PIPE_S> kMetadataDone{0};
constexpr IntraBlockEvent<0> kMetadataFull{2};

constexpr uint32_t kNumEpilogueStages = 2;
constexpr uint32_t STORE_BLOCK_M = BLOCK_M / kNumEpilogueStages;
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kTopkFull{1};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kTopkEmpty{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kQuantFull{0};
constexpr IntraBlockEvent<1> kLinear1Full{0}, kLinear1Empty{0};
constexpr IntraBlockEvent<1> kLinear2Full{kNumEpilogueStages}, kLinear2Empty{kNumEpilogueStages};

constexpr uint32_t kNumPullStages = 3;
constexpr uint32_t kNumCommRowsPerStep = 2;
constexpr uint32_t kNumPushStages = 3;
constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> kPullFull{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kPullEmpty{0};

constexpr uint32_t kNumReduceStages = 2;
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kReduceFull{5};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kReduceOutputFull{5};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kReduceEmpty{5};
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kCommDone{3};
constexpr uint32_t kCleanupReadyID = 4;
constexpr uint32_t kPayloadRetiredID = 14;

constexpr auto kWriteThroughShare = static_cast<asc_store_l2_cache_mode>(12);

template <const auto& kWorkspace>
struct CombineReduceState {
    static constexpr uint32_t kNumBitsPerWord = sizeof(uint32_t) * 8;
    uint32_t token_idx, channel_idx = 0, stage_idx = 0;
    uint32_t num_remaining_tokens;
    uint64_t ready_prefix = 0;
    uint32_t reduced_token_mask[ceil_div(kWorkspace.config.num_max_tokens_per_rank, kNumAIVs * kNumBitsPerWord)]{};
};

template <const auto& kWorkspace>
__aicore__ constexpr auto make_reduce_buffer(uint32_t addr = 0, uint32_t end_addr = UBSizeBytes) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr uint32_t kNumInputs = kConfig.num_topk;
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const uint32_t num_available_bytes = end_addr - addr;
    const uint32_t num_channels = num_available_bytes / (kNumReduceStages * kNumInputs * sizeof(bfloat16_t)) /
        kNumChannelsPerVector * kNumChannelsPerVector;
    return ub_ptr<bfloat16_t>(kNumInputs, kConfig.hidden < num_channels ? kConfig.hidden : num_channels, addr);
}

template <const auto& kWorkspace>
__aicore__ inline bool advance_combine_reduce(__gm__ uint8_t* buffer, __gm__ bfloat16_t* output,
                                              uint32_t num_tokens, CombineReduceState<kWorkspace>& state,
                                              const ub_ptr<bfloat16_t>& ub_reduce_inputs, uint32_t num_steps = ~0u) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr uint32_t kNumInputs = kConfig.num_topk;
    const uint32_t num_chunk_channels = ub_reduce_inputs.shape_n;
    const auto combine_input = kWorkspace.combine_input.get_ptr(buffer);
    auto& stage_idx = state.stage_idx;

    const auto emit_chunk = [&](uint32_t reduce_stage_idx, uint32_t token_idx, uint32_t channel_base,
                                uint32_t num_inputs, uint32_t num_channels) __aicore__ {
        notify<PIPE_MTE2, PIPE_V>(kReduceFull, reduce_stage_idx);
        const auto ub_inputs = ub_reduce_inputs[reduce_stage_idx].ptr();
        const auto ub_output = reinterpret_cast<__ubuf__ bfloat16_t*>(ub_inputs);
        wait<PIPE_MTE2, PIPE_V>(kReduceFull, reduce_stage_idx);
        vf_combine_reduce(ub_inputs, ub_output, num_inputs, num_channels);
        notify<PIPE_V, PIPE_MTE3>(kReduceOutputFull, reduce_stage_idx);
        wait<PIPE_V, PIPE_MTE3>(kReduceOutputFull, reduce_stage_idx);
        const auto output_row = output + static_cast<uint64_t>(token_idx) * kConfig.hidden;
        copy_ub_to_gm(output_row + channel_base, ub_output, 1, num_channels,
                      num_channels * sizeof(bfloat16_t), asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
        notify<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, reduce_stage_idx);
    };

    const auto is_route_ready = [&](uint32_t block_idx) __aicore__ {
        if (block_idx >= state.ready_prefix)
            state.ready_prefix = asc_load_dev(kWorkspace.combine_ready_prefix.get_ptr(buffer));
        return block_idx < state.ready_prefix;
    };

    while (state.num_remaining_tokens > 0) {
        const uint32_t token_idx = state.token_idx;
        const uint32_t next_token_idx = token_idx + kNumAIVs < num_tokens ? token_idx + kNumAIVs : token_idx % kNumAIVs;
        const uint32_t word_idx = token_idx / (kNumAIVs * state.kNumBitsPerWord);
        const uint32_t token_bit = 1u << (token_idx / kNumAIVs % state.kNumBitsPerWord);
        const uint32_t completed_mask = state.reduced_token_mask[word_idx];
        if (completed_mask & token_bit) {
            const uint32_t next_bit_idx = asc_ffz(static_cast<uint64_t>(completed_mask | (token_bit - 1u)));
            const uint32_t next_pending_token_idx = (word_idx * state.kNumBitsPerWord + next_bit_idx) * kNumAIVs + token_idx % kNumAIVs;
            state.token_idx = next_pending_token_idx < num_tokens ? next_pending_token_idx : token_idx % kNumAIVs;
            continue;
        }

        bool all_routes_valid = state.channel_idx == 0;
        if (state.channel_idx == 0) {
            uint64_t metadata = 0;
            for (uint32_t topk_slot_idx = 0; topk_slot_idx < kConfig.num_topk; ++ topk_slot_idx) {
                const uint32_t token_topk_idx = token_idx * kConfig.num_topk + topk_slot_idx;
                if (topk_slot_idx == 0 or token_topk_idx % 2 == 0)
                    metadata = asc_load_dev(kWorkspace.token_dst_metadata.template get_ptr<uint64_t>(buffer, token_topk_idx & ~1u));
                const uint32_t dst_metadata = static_cast<uint32_t>(metadata >> (32 * (token_topk_idx % 2)));
                if (dst_metadata == ~uint32_t{0}) {
                    all_routes_valid = false;
                } else if (not is_route_ready(dst_metadata)) {
                    state.token_idx = next_token_idx;
                    return false;
                }
            }
        }

        for (uint32_t channel_base = state.channel_idx; channel_base < kConfig.hidden; channel_base += num_chunk_channels) {
            const uint32_t num_channels = min(kConfig.hidden - channel_base, num_chunk_channels);
            wait<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, stage_idx);

            uint32_t num_inputs = 0;
            for (uint32_t topk_slot_idx = 0; topk_slot_idx < kNumInputs; ++ topk_slot_idx) {
                if (not all_routes_valid and
                    asc_load_dev(kWorkspace.token_dst_metadata.get_ptr(buffer, token_idx * kConfig.num_topk + topk_slot_idx)) == ~uint32_t{0})
                    continue;
                const auto src = combine_input + kConfig.get_combine_m_idx(topk_slot_idx, token_idx) * kConfig.hidden + channel_base;
                copy_gm_to_ub(ub_reduce_inputs[stage_idx].ptr() + num_inputs * num_channels,
                              src, 1, num_channels, num_channels * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_KEEP);
                ++ num_inputs;
            }
            emit_chunk(stage_idx, token_idx, channel_base, num_inputs, num_channels);
            stage_idx = (stage_idx + 1) % kNumReduceStages;
            state.channel_idx = channel_base + num_channels;
            if (state.channel_idx == kConfig.hidden) {
                state.channel_idx = 0;
                state.token_idx = next_token_idx;
                state.reduced_token_mask[word_idx] |= token_bit;
                -- state.num_remaining_tokens;
            }
            if (-- num_steps == 0)
                return state.num_remaining_tokens == 0;
        }
    }
    return true;
}

template <const auto& kWorkspace>
__aicore__ __forceinline__ void combine_reduce(__gm__ uint8_t* buffer, __gm__ bfloat16_t* output,
                                               uint32_t num_tokens, CombineReduceState<kWorkspace>& reduce) {
    notify<PIPE_MTE3, PIPE_S>(kCommDone);
    wait<PIPE_MTE3, PIPE_S>(kCommDone);
    constexpr auto ub_reduce_inputs = make_reduce_buffer<kWorkspace>(0, UBSizeBytes);
    static_assert(ub_reduce_inputs.shape_n > 0, "Combine UB overflow");
    comm::wait_until([&]() __aicore__ {
        return advance_combine_reduce<kWorkspace>(buffer, output, num_tokens, reduce, ub_reduce_inputs, ~0u);
    }, [&]() __aicore__ { comm::print_local_timeout(); });
}

// AIV0: FP4 weights -> FP8 NZ -> L1B
template <const auto& kWorkspace>
__aicore__ inline void aiv0_weight_pipeline(__gm__ uint8_t* buffer, uint32_t num_routed_m_blocks,
                                            const layout::Weights& weights, uint32_t core_idx) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr uint32_t FRAC_K = get_frac_k<uint8_t>();
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BLOCK_N, BLOCK_K, kNumL1AStages * L0ASizeBytes);
    constexpr ub_ptr<uint8_t> ub_fp4(1, L0BSizeBytes / 2);
    constexpr ub_ptr<uint8_t> ub_nz(1, L0BSizeBytes, ub_fp4.offset(kNumFP4Stages));

    notify<PIPE_V, PIPE_MTE2, kNumFP4Stages>(kFP4Empty);
    notify<PIPE_MTE3, PIPE_V, 1>(kNZEmpty);

    sched::LinearTaskState schedule{{0, 0}};
    sched::ExpertCursor<kWorkspace> expert_cursors[2]{};
    uint32_t fp4_stage_idx = 0, nz_stage_idx = 0;
    uint32_t l1b_stage_idx = 0;

    while (true) {
        sched::BlockPhase block_phase;
        const auto task_idx = sched::take_linear_task<kWorkspace>(num_routed_m_blocks, schedule, core_idx, block_phase);
        if (block_phase == sched::BlockPhase::kDone)
            break;

        const bool is_linear1 = block_phase == sched::BlockPhase::kLinear1;
        const uint32_t num_n_blocks = is_linear1 ? kConfig.get_num_linear1_n_blocks() : kConfig.get_num_linear2_n_blocks();
        const uint32_t num_k = is_linear1 ? kConfig.hidden : kConfig.intermediate_hidden;
        const uint32_t pool_block_idx = task_idx / num_n_blocks;
        const uint32_t n_block_idx = task_idx % num_n_blocks;
        const uint32_t layer_idx = is_linear1 ? 0 : 1;
        expert_cursors[layer_idx].advance_to(buffer, pool_block_idx);
        const auto weight_l2_hint = pool_block_idx + 1 < expert_cursors[layer_idx].pool_block_end ?
            asc_load_l2_cache_mode::NORMAL_LAST_VICTIM : (expert_cursors[layer_idx].num_expert_m_blocks > 1 ?
                asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP);
        const uint64_t weight_block_idx =
            static_cast<uint64_t>(expert_cursors[layer_idx].local_expert_idx) * num_n_blocks + n_block_idx;
        const auto weight_data = (is_linear1 ? weights.l1.data : weights.l2.data) +
                                 weight_block_idx * BLOCK_N * (num_k / 2);

        for (uint32_t k_idx = 0; k_idx < num_k; k_idx += BLOCK_K) {
            const uint32_t valid_k = min(BLOCK_K, num_k - k_idx);
            wait<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_stage_idx);
            copy_gm_to_ub(ub_fp4[fp4_stage_idx],
                          const_cast<__gm__ uint8_t*>(weight_data + static_cast<uint64_t>(k_idx) * BLOCK_N / 2),
                          valid_k * BLOCK_N / 2, weight_l2_hint);
            notify<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_stage_idx);

            wait<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_stage_idx);
            wait<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_stage_idx);
            vf_cast_fp4_to_fp8_scaled<BLOCK_N * BLOCK_K>(ub_fp4[fp4_stage_idx].ptr(), ub_nz[nz_stage_idx].ptr());
            notify<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_stage_idx);
            notify<PIPE_V, PIPE_MTE3>(kNZFull, nz_stage_idx);

            wait<PIPE_V, PIPE_MTE3>(kNZFull, nz_stage_idx);
            wait_intra_block<PIPE_MTE3, 0>(kL1BEmpty, l1b_stage_idx);
            asc_copy_ub2l1(l1b[l1b_stage_idx].template ptr<uint8_t>(), ub_nz[nz_stage_idx].ptr(), BLOCK_K / FRAC_K, BLOCK_N, 0, 0);
            notify_intra_block<PIPE_MTE3, 0>(kL1BFull, l1b_stage_idx);
            notify<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_stage_idx);
            fp4_stage_idx = (fp4_stage_idx + 1) % kNumFP4Stages;
            nz_stage_idx = 0;
            l1b_stage_idx = (l1b_stage_idx + 1) % kNumL1BStages;
        }
    }
}

// AIC: routed GEMMs
template <const auto& kWorkspace>
__aicore__ inline void aic_gemm_pipeline(__gm__ uint8_t* buffer, const layout::Weights& weights, uint32_t core_idx) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1a(BLOCK_M, BLOCK_K, 0);
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BLOCK_N, BLOCK_K, l1a.offset(kNumL1AStages));
    constexpr uint32_t kNumSFPairsPerChunk = (L1SizeBytes - l1b.offset(kNumL1BStages)) / (kNumSFStages * (BLOCK_M + BLOCK_N) * sizeof(int16_t));
    constexpr l1_ptr<int16_t> l1_sfa(BLOCK_M, kNumSFPairsPerChunk, l1b.offset(kNumL1BStages));
    constexpr l1_ptr<int16_t> l1_sfb(BLOCK_N, kNumSFPairsPerChunk, l1_sfa.offset(kNumSFStages));
    constexpr ub_ptr<bfloat16_t> ub_accum(STORE_BLOCK_M, BLOCK_N);
    static_assert(kNumSFPairsPerChunk > 0 and kNumSFPairsPerChunk % (BLOCK_K / MX_SF_DIVISOR) == 0);
    static_assert(l1_sfb.offset(kNumSFStages) <= L1SizeBytes, "L1 overflow");

    const auto num_issued_gemms_ptr = kWorkspace.progress.num_issued_gemms.get_ptr(buffer, core_idx);
    const auto routed_output = kWorkspace.routed.output.get_ptr(buffer);

    asc_set_mmad_direction_n();
    notify<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0Empty);
    notify<PIPE_MTE1, PIPE_MTE2, kNumL1AStages>(kL1AEmpty);
    notify<PIPE_MTE1, PIPE_MTE2, kNumSFStages>(kSFEmpty);

    sched::LinearTaskState schedule;
    sched::ExpertCursor<kWorkspace> expert_cursors[2]{};
    uint32_t l1_stage_idx = 0, sf_stage_idx = 0, num_issued_gemms = 0;
    bool routed_l1b_initialized = false;
    uint32_t l0a_stage_idx = 0, l0b_stage_idx = 0;
    bool wait_before_l0a_load = true;
    uint32_t num_routed_m_blocks = 0;
    bool metadata_ready = false;
    const auto routed_m_block_count_ptr = kWorkspace.routed_m_block_count.get_ptr(buffer);

    while (true) {
        sched::BlockPhase block_phase;
        const auto task_idx = sched::take_linear_task<kWorkspace>(
            num_routed_m_blocks, schedule, core_idx, block_phase, metadata_ready);
        if (block_phase == sched::BlockPhase::kDone)
            break;
        if (block_phase == sched::BlockPhase::kNone) {
            wait_intra_block<PIPE_S, 0>(kMetadataFull);
            num_routed_m_blocks = asc_load_dev(routed_m_block_count_ptr);
            metadata_ready = true;
            continue;
        }

        const bool is_linear1 = block_phase == sched::BlockPhase::kLinear1;
        const uint32_t intermediate_hidden = kConfig.intermediate_hidden;
        const uint32_t num_linear1_n_blocks = kConfig.get_num_linear1_n_blocks();
        const uint32_t num_n_blocks = is_linear1 ? num_linear1_n_blocks : kConfig.get_num_linear2_n_blocks();
        const uint32_t num_k = is_linear1 ? kConfig.hidden : intermediate_hidden;
        const uint32_t num_sf_pairs = num_k / MX_SF_DIVISOR;
        const uint32_t pool_block_idx = task_idx / num_n_blocks;
        const uint32_t n_block_idx = task_idx % num_n_blocks;
        const uint32_t layer_idx = is_linear1 ? 0 : 1;
        const uint32_t valid_m = expert_cursors[layer_idx].advance_to(buffer, pool_block_idx);
        const auto weight_sf_l2_hint = pool_block_idx + 1 < expert_cursors[layer_idx].pool_block_end ?
            asc_load_l2_cache_mode::NORMAL_LAST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP;
        const uint32_t aligned_valid_m = aligned(valid_m, FRAC_MN);
        const uint64_t weight_block_idx =
            static_cast<uint64_t>(expert_cursors[layer_idx].local_expert_idx) * num_n_blocks + n_block_idx;
        const uint64_t sf_offset = weight_block_idx * num_sf_pairs * BLOCK_N;
        const auto task_weights = is_linear1 ? weights.l1 : weights.l2;

        if (not routed_l1b_initialized) {
            l1_stage_idx = 0;
            notify_intra_block<PIPE_MTE1, 0, kNumL1BStages>(kL1BEmpty);
            routed_l1b_initialized = true;
        }

        const uint32_t input_block_idx = kConfig.get_ring_block_idx(pool_block_idx);
        const auto input_layout = is_linear1 ? kWorkspace.routed.l1_acts : kWorkspace.routed.l2_acts;
        const uint64_t input_m_idx = static_cast<uint64_t>(input_block_idx) * BLOCK_M;
        const auto input = input_layout.data.get_ptr(buffer, input_m_idx * num_k);
        const auto input_sf = input_layout.sf.get_ptr(buffer, input_m_idx * num_sf_pairs);

        const auto compute = [&]<uint32_t MAD_M>() __aicore__ {
            constexpr uint32_t MAD_N = MMAConfig<MAD_M>::MAD_N, MAD_K = MMAConfig<MAD_M>::MAD_K;
            constexpr l0a_ptr<float8_e4m3_t> l0a(MAD_M, MAD_K);
            constexpr l0b_ptr<float8_e4m3_t> l0b(MAD_N, MAD_K);
            constexpr l0c_ptr<float> l0c(MAD_M, MAD_N);
            for (uint32_t k_idx = 0; k_idx < num_k; k_idx += BLOCK_K) {
                const uint32_t valid_k = min(BLOCK_K, num_k - k_idx);
                const uint32_t sf_pair_idx = k_idx / MX_SF_DIVISOR;
                const uint32_t num_chunk_pairs = min(kNumSFPairsPerChunk, num_sf_pairs - sf_pair_idx);

                if (sf_pair_idx % kNumSFPairsPerChunk == 0) {
                    wait<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx);
                    copy_gm_to_l1_mx(l1_sfb[sf_stage_idx],
                                     gm_ptr<int16_t, Major::MN>(BLOCK_N, reinterpret_cast<uintptr_t>(task_weights.sf + sf_offset + sf_pair_idx * BLOCK_N)),
                                     BLOCK_N, num_chunk_pairs, weight_sf_l2_hint);
                }

                if (k_idx == 0) {
                    comm::wait_for_block<kWorkspace>(buffer,
                                                     is_linear1 ? layout::kDispatched : layout::kLinear1Ready,
                                                     pool_block_idx,
                                                     is_linear1 ? kNumAICores : num_linear1_n_blocks);
                }

                wait<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx);
                copy_gm_to_l1(l1a[l1_stage_idx],
                              gm_ptr<float8_e4m3_t, Major::K>(num_k, reinterpret_cast<uintptr_t>(input + k_idx)),
                              valid_m, valid_k, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                notify<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx);

                if (sf_pair_idx % kNumSFPairsPerChunk == 0) {
                    if (is_linear1) {
                        copy_gm_to_l1_mx(l1_sfa[sf_stage_idx],
                                         gm_ptr<int16_t, Major::K>(num_sf_pairs, reinterpret_cast<uintptr_t>(input_sf + sf_pair_idx)),
                                         valid_m, num_chunk_pairs, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    } else {
                        copy_gm_to_l1_mx(l1_sfa[sf_stage_idx],
                                         gm_ptr<int16_t, Major::MN>(BLOCK_M, reinterpret_cast<uintptr_t>(input_sf + sf_pair_idx * BLOCK_M)),
                                         valid_m, num_chunk_pairs, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    }
                    notify<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx);
                }

                wait<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx);
                wait_intra_block<PIPE_MTE1, 0>(kL1BFull, l1_stage_idx);

                for (uint32_t k_mad_idx = 0; k_mad_idx < valid_k; k_mad_idx += MAD_K) {
                    const uint32_t sf_pair_idx_in_chunk = (sf_pair_idx + k_mad_idx / MX_SF_DIVISOR) % kNumSFPairsPerChunk;
                    const auto l0a_mad = l0a[l0a_stage_idx].as_mad_aligned(aligned_valid_m, MAD_K);
                    if (wait_before_l0a_load)
                        wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx);
                    copy_l1_to_l0a(l0a_mad, l1a[l1_stage_idx], 0, k_mad_idx);
                    if (sf_pair_idx % kNumSFPairsPerChunk == 0 and k_mad_idx == 0)
                        wait<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx);
                    copy_l1_to_l0a_mx(l0a_mad, l1_sfa[sf_stage_idx], 0, sf_pair_idx_in_chunk, MAD_K);
                    const bool is_last_k = k_idx + k_mad_idx + MAD_K == num_k;

                    for (uint32_t n_idx = 0; n_idx < BLOCK_N; n_idx += MAD_N) {
                        const auto l0c_mad = l0c[n_idx / MAD_N].as_mad_aligned(aligned_valid_m, MAD_N);
                        if (n_idx != 0 or not wait_before_l0a_load)
                            wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx);
                        const auto l0b_stage = l0b_ptr<float8_e4m3_t>(MAD_N, MAD_K, l0b_stage_idx * (L0BSizeBytes / kNumL0Stages));
                        copy_l1_to_l0b(l0b_stage, l1b[l1_stage_idx], n_idx, k_mad_idx);
                        copy_l1_to_l0b_mx(l0b_stage, l1_sfb[sf_stage_idx], n_idx, sf_pair_idx_in_chunk, MAD_K);
                        notify<PIPE_MTE1, PIPE_M>(kL0Full, l0b_stage_idx);
                        wait<PIPE_MTE1, PIPE_M>(kL0Full, l0b_stage_idx);
                        mad(l0c_mad, l0a_mad, l0b_stage, aligned_valid_m, MAD_N, MAD_K,
                            is_last_k ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                            k_idx + k_mad_idx == 0);
                        notify<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx);
                        l0b_stage_idx = (l0b_stage_idx + 1) % kNumL0Stages;
                        if (not is_last_k)
                            continue;

                        if (n_idx == 0 and block_phase == sched::BlockPhase::kLinear2 and pool_block_idx >= kConfig.get_num_ring_blocks()) {
                            const uint32_t block_end = ceil_div(pool_block_idx - kConfig.get_num_ring_blocks() + 1, kNumCompletionMBlocks) * kNumCompletionMBlocks;
                            comm::wait_for_block<kWorkspace>(buffer, layout::kCombineSent, block_end - 1, kNumAICores);
                        }
                        const uint32_t fix_step_m = is_linear1 ? STORE_BLOCK_M : valid_m;
                        for (uint32_t m_idx_in_block = 0; m_idx_in_block < valid_m; m_idx_in_block += fix_step_m) {
                            const uint32_t fix_stage_idx = is_linear1 ? m_idx_in_block / STORE_BLOCK_M : num_issued_gemms % kNumEpilogueStages;
                            if (n_idx == 0)
                                wait_intra_block<PIPE_FIX, 1>(is_linear1 ? kLinear1Empty : kLinear2Empty, fix_stage_idx);
                            if (is_linear1) {
                                copy_l0c_to_ub(ub_ptr<bfloat16_t>(STORE_BLOCK_M, BLOCK_N, ub_accum[fix_stage_idx].addr + n_idx * sizeof(bfloat16_t)), l0c_mad.offset_nz_m(m_idx_in_block),
                                               min(STORE_BLOCK_M, valid_m - m_idx_in_block), MAD_N, asc_dual_dst_mode::DUAL_DST_DISABLE, 1);
                            } else {
                                const uint64_t output_m_idx = kConfig.get_ring_m_idx(pool_block_idx);
                                copy_l0c_to_gm(routed_output + output_m_idx * kConfig.hidden + n_block_idx * BLOCK_N + n_idx, l0c_mad, valid_m, MAD_N, kConfig.hidden, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
                            }
                            if (n_idx + MAD_N == BLOCK_N)
                                notify_intra_block<PIPE_FIX, 1>(is_linear1 ? kLinear1Full : kLinear2Full, fix_stage_idx);
                        }
                    }
                    wait_before_l0a_load = BLOCK_N == MAD_N;
                    l0a_stage_idx = (l0a_stage_idx + 1) % kNumL0Stages;
                }

                notify_intra_block<PIPE_MTE1, 0>(kL1BEmpty, l1_stage_idx);
                notify<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx);
                l1_stage_idx = (l1_stage_idx + 1) % kNumL1AStages;
                if ((sf_pair_idx + BLOCK_K / MX_SF_DIVISOR) % kNumSFPairsPerChunk == 0 or k_idx + valid_k == num_k) {
                    notify<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx);
                    sf_stage_idx = (sf_stage_idx + 1) % kNumSFStages;
                }
            }
        };
        if (valid_m <= 128)
            compute.template operator()<128>();
        else
            compute.template operator()<BLOCK_M>();

        asc_store_dev(num_issued_gemms_ptr, ++ num_issued_gemms);
    }

    asc_sync_block_wait(PIPE_S, kCleanupReadyID);
    asc_sync_inter_arrive(PIPE_MTE2, kPayloadRetiredID);
    asc_sync_inter_wait(PIPE_S, kPayloadRetiredID);
    for (uint32_t stage_idx = 0; stage_idx < layout::kNumProgressStages; ++ stage_idx)
        for (uint32_t counter_idx = core_idx; counter_idx < num_routed_m_blocks * layout::kNumProgressShards; counter_idx += kNumAICores)
            asc_store_dev(kWorkspace.progress.blocks.get_ptr(buffer, stage_idx * kWorkspace.num_max_progress_blocks * layout::kNumProgressShards + counter_idx), uint32_t{0});
    asc_store_dev(kWorkspace.progress.num_issued_gemms.get_ptr(buffer, core_idx), uint32_t{0});
    asc_store_dev(kWorkspace.progress.metadata_ready.get_ptr(buffer, core_idx), uint8_t{0});
    if (core_idx == 0) {
        asc_store_dev(kWorkspace.combine_ready_prefix.get_ptr(buffer), uint64_t{0});
        asc_store_dev(kWorkspace.routed_m_block_count.get_ptr(buffer), uint32_t{0});
        asc_store_dev(kWorkspace.metadata_global_ready.get_ptr(buffer), uint8_t{0});
    }
    asc_sync_data_barrier(DSB_DDR);
}

// AIV1: epilogue, local dispatch, and local combine
template <const auto& kWorkspace>
__aicore__ inline void aiv1_epilogue_comm(__gm__ uint8_t* buffer, __gm__ bfloat16_t* output,
                                          uint32_t num_tokens, CombineReduceState<kWorkspace>& reduce,
                                          float activation_clamp, uint32_t core_idx) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr uint32_t kNumOutputSFPairs = 2;
    constexpr uint32_t kNumUBAlignmentBytes = 32;

    constexpr ub_ptr<bfloat16_t> ub_accum(STORE_BLOCK_M, BLOCK_N);
    constexpr ub_ptr<float> ub_route_weights(1, STORE_BLOCK_M, ub_accum.offset(kNumEpilogueStages));
    constexpr ub_ptr<int16_t> ub_output_sf(kNumOutputSFPairs, STORE_BLOCK_M, ub_route_weights.offset(1));
    constexpr ub_ptr<float8_e4m3_t> ub_pull_token(1, kConfig.hidden, ub_output_sf.offset(kNumEpilogueStages));
    constexpr ub_ptr<int16_t> ub_pull_sf(1, aligned(kConfig.num_input_sf_pairs * sizeof(int16_t), kNumUBAlignmentBytes) / sizeof(int16_t),
                                         ub_pull_token.offset(kNumPullStages));
    constexpr ub_ptr<uint32_t> ub_progress_delta(1, kNumUBAlignmentBytes / sizeof(uint32_t),
                                                 aligned(ub_pull_sf.offset(kNumPullStages), kNumUBAlignmentBytes));
    constexpr ub_ptr<bfloat16_t> ub_push_token(1, kConfig.hidden, ub_progress_delta.offset(1));
    constexpr auto ub_reduce_inputs = make_reduce_buffer<kWorkspace>(ub_push_token.offset(kNumPushStages));
    static_assert(ub_reduce_inputs.offset(kNumReduceStages) <= UBSizeBytes and ub_reduce_inputs.shape_n > 0, "AIV1 UB overflow");

    notify_intra_block<PIPE_MTE3, 1, kNumEpilogueStages>(kLinear1Empty);
    notify_intra_block<PIPE_S, 1, kNumEpilogueStages>(kLinear2Empty);
    notify<PIPE_V, PIPE_MTE2>(kTopkEmpty);
    notify<PIPE_MTE3, PIPE_MTE2, kNumPullStages>(kPullEmpty);

    const auto routed_output = kWorkspace.routed.output.get_ptr(buffer);
    uint32_t num_routed_m_blocks = 0;
    bool metadata_ready = false;
    const auto routed_m_block_count_ptr = kWorkspace.routed_m_block_count.get_ptr(buffer);

    for (uint32_t i = 0; i < ub_progress_delta.shape_n; ++ i)
        ub_progress_delta.ptr()[i] = i == 0;
    asc_sync_data_barrier(DSB_UB);

    const auto publish_block_progress = [&](layout::ProgressStage stage, uint32_t slot_idx) __aicore__ {
        const auto progress = kWorkspace.progress.blocks.get_ptr(buffer, kConfig.get_progress_idx(stage, slot_idx, core_idx % layout::kNumProgressShards, kWorkspace.num_max_progress_blocks));
        if (stage == layout::kLinear2Ready) {
            asc_atomic_add(progress, uint32_t{1});
            return;
        }
        asc_sync_data_barrier(DSB_DDR);
        asc_sync_pipe(PIPE_MTE3);
        asc_set_atomic_add_int32();
        copy_ub_to_gm(progress, ub_progress_delta.ptr(), 1, ub_progress_delta.shape_n, kNumUBAlignmentBytes, asc_store_l2_cache_mode::NORMAL_LAST_VICTIM);
        asc_set_atomic_none();
    };

    const auto num_issued_gemms_ptr = kWorkspace.progress.num_issued_gemms.get_ptr(buffer, core_idx);

    struct DispatchPullState {
        uint32_t pool_block_idx = 0;
        uint32_t stage_idx = 0;
        uint32_t m_idx_in_block;
        uint32_t valid_m = 0;
        uint32_t expert_m_begin = 0;
        sched::ExpertCursor<kWorkspace> expert;
    };
    DispatchPullState pull{.m_idx_in_block = core_idx};

    const auto advance_dispatch_pull = [&]() __aicore__ {
        if (pull.pool_block_idx >= kConfig.get_num_ring_blocks() and
                not comm::is_block_ready<kWorkspace>(buffer, layout::kLinear1Ready,
                                                     pull.pool_block_idx - kConfig.get_num_ring_blocks(),
                                                     kConfig.get_num_linear1_n_blocks()))
            return;

        if (pull.m_idx_in_block == core_idx) {
            uint32_t expert_m_begin = 0;
            pull.valid_m = pull.expert.advance_to(buffer, pull.pool_block_idx, &expert_m_begin);
            pull.expert_m_begin = expert_m_begin;
            if (pull.valid_m == 0)
                return;
        }

        for (uint32_t step_idx = 0; step_idx < kNumCommRowsPerStep and pull.m_idx_in_block < pull.valid_m; ++ step_idx) {
            const uint32_t m_idx_in_block = pull.m_idx_in_block;
            pull.m_idx_in_block += kNumAICores;
            const uint32_t stage_idx = pull.stage_idx;
            pull.stage_idx = (pull.stage_idx + 1) % kNumPullStages;
            const uint64_t pool_m_idx = static_cast<uint64_t>(pull.pool_block_idx) * BLOCK_M + m_idx_in_block;
            const uint64_t ring_m_idx = kConfig.get_ring_m_idx(pull.pool_block_idx, m_idx_in_block);

            const uint32_t src_slot_idx = pull.expert_m_begin + m_idx_in_block;
            const uint32_t token_topk_idx = asc_load_dev(kWorkspace.expert_token_topk_idx.get_ptr(
                buffer, kConfig.get_src_metadata_idx(pull.expert.local_expert_idx, src_slot_idx)));
            const uint32_t src_token_idx = token_topk_idx / kConfig.num_topk;
            const uint32_t topk_slot_idx = token_topk_idx % kConfig.num_topk;

            wait<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);
            copy_gm_to_ub(ub_pull_token[stage_idx],
                          kWorkspace.input.acts.data.get_ptr(buffer, static_cast<uint64_t>(src_token_idx) * kConfig.hidden),
                          kConfig.hidden, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            copy_gm_to_ub(ub_pull_sf[stage_idx].ptr(),
                          kWorkspace.input.acts.sf.get_ptr(buffer, static_cast<uint64_t>(src_token_idx) * kConfig.num_input_sf_pairs),
                          1, kConfig.num_input_sf_pairs, kConfig.num_input_sf_pairs * sizeof(int16_t),
                          asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            notify<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);

            wait<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);
            copy_ub_to_gm(kWorkspace.routed.l1_acts.data.get_ptr(buffer, ring_m_idx * kConfig.hidden),
                          ub_pull_token[stage_idx].ptr(), 1, kConfig.hidden,
                          kConfig.hidden, kWriteThroughShare);
            copy_ub_to_gm(kWorkspace.routed.l1_acts.sf.get_ptr(buffer, ring_m_idx * kConfig.num_input_sf_pairs),
                          ub_pull_sf[stage_idx].ptr(), 1, kConfig.num_input_sf_pairs,
                          kConfig.num_input_sf_pairs * sizeof(int16_t), kWriteThroughShare);
            notify<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);

            const auto weight_bits = asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(
                kWorkspace.input.topk_weights.get_ptr(buffer, token_topk_idx)));
            asc_store_dev(kWorkspace.routed.topk_weights.template get_ptr<uint32_t>(buffer, pool_m_idx), weight_bits);
            const uint64_t combine_m_idx = kConfig.get_combine_m_idx(topk_slot_idx, src_token_idx);
            asc_store_dev(kWorkspace.routed.src_metadata.get_ptr(buffer, pool_m_idx), static_cast<uint32_t>(combine_m_idx));
            asc_store_dev(kWorkspace.token_dst_metadata.get_ptr(buffer, token_topk_idx), pull.pool_block_idx);
        }

        if (pull.m_idx_in_block >= pull.valid_m) {
            publish_block_progress(layout::kDispatched, pull.pool_block_idx);
            ++ pull.pool_block_idx;
            pull.m_idx_in_block = core_idx;
        }
    };

    struct EpilogueState {
        sched::LinearTaskState schedule;
        sched::ExpertCursor<kWorkspace> expert;
        uint32_t task_idx;
        uint32_t valid_m;
        sched::BlockPhase phase = sched::BlockPhase::kNone;
        uint32_t m_idx_in_block = 0;
        uint32_t num_completed_gemms = 0;
    };
    EpilogueState epi{};

    const auto advance_epilogue = [&]() __aicore__ {
        if (epi.phase == sched::BlockPhase::kNone)
            epi.task_idx = sched::take_linear_task<kWorkspace>(
                num_routed_m_blocks, epi.schedule, core_idx, epi.phase, metadata_ready);

        if (not metadata_ready and asc_load_dev(kWorkspace.progress.metadata_ready.get_ptr(buffer, core_idx)) == layout::kMetadataComplete) {
            asc_sync_data_barrier(DSB_DDR);
            num_routed_m_blocks = asc_load_dev(routed_m_block_count_ptr);
            metadata_ready = true;
        }
        if (epi.phase == sched::BlockPhase::kNone or epi.phase == sched::BlockPhase::kDone)
            return;
        if (epi.m_idx_in_block == 0 and asc_load_dev(num_issued_gemms_ptr) == epi.num_completed_gemms)
            return;

        const bool is_linear1 = epi.phase == sched::BlockPhase::kLinear1;
        const uint32_t num_n_blocks = is_linear1 ? kConfig.get_num_linear1_n_blocks() : kConfig.get_num_linear2_n_blocks();
        const uint32_t pool_block_idx = epi.task_idx / num_n_blocks;

        if (not is_linear1) {
            wait_intra_block<PIPE_S, 1>(kLinear2Full, epi.num_completed_gemms % kNumEpilogueStages);
            notify_intra_block<PIPE_S, 1>(kLinear2Empty, epi.num_completed_gemms % kNumEpilogueStages);
        } else {
            if (epi.m_idx_in_block == 0 and pool_block_idx >= kConfig.get_num_ring_blocks() and
                    not comm::is_block_ready<kWorkspace>(buffer, layout::kLinear2Ready,
                                                         pool_block_idx - kConfig.get_num_ring_blocks(),
                                                         kConfig.get_num_linear2_n_blocks()))
                return;

            if (epi.m_idx_in_block == 0)
                epi.valid_m = epi.expert.advance_to(buffer, pool_block_idx);
            const uint32_t stage_idx = epi.m_idx_in_block / STORE_BLOCK_M;
            const uint32_t stage_m_begin = stage_idx * STORE_BLOCK_M;
            const uint32_t stage_valid_m = min(STORE_BLOCK_M, epi.valid_m - stage_m_begin);
            const auto route_weights = kWorkspace.routed.topk_weights.get_ptr(
                buffer, static_cast<uint64_t>(pool_block_idx) * BLOCK_M + stage_m_begin);
            wait<PIPE_V, PIPE_MTE2>(kTopkEmpty);
            copy_gm_to_ub(ub_route_weights.ptr(), route_weights, 1, stage_valid_m,
                          stage_valid_m * sizeof(float), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            notify<PIPE_MTE2, PIPE_V>(kTopkFull);
            wait_intra_block<PIPE_V, 1>(kLinear1Full, stage_idx);
            wait<PIPE_MTE2, PIPE_V>(kTopkFull);

            const auto ub_input = ub_accum[stage_idx].ptr();
            const auto ub_output = reinterpret_cast<__ubuf__ float8_e4m3_t*>(ub_input);
            const auto ub_output_sf_ptr = ub_output_sf[stage_idx].ptr();
            vf_swiglu_quant<STORE_BLOCK_M>(ub_input, ub_output, ub_output_sf_ptr, ub_route_weights.ptr(),
                                           stage_valid_m, activation_clamp);
            epi.m_idx_in_block += stage_valid_m;

            notify<PIPE_V, PIPE_MTE2>(kTopkEmpty);
            notify<PIPE_V, PIPE_MTE3>(kQuantFull);
            wait<PIPE_V, PIPE_MTE3>(kQuantFull);

            const uint32_t n_block_idx = epi.task_idx % num_n_blocks;
            const uint64_t output_m_idx = static_cast<uint64_t>(kConfig.get_ring_block_idx(pool_block_idx)) * BLOCK_M;
            const auto dst_layout = kWorkspace.routed.l2_acts;
            const uint32_t num_cols = num_n_blocks * (BLOCK_N / 2);
            const uint32_t num_sf_pairs = num_cols / MX_SF_DIVISOR;
            const auto dst = dst_layout.data.get_ptr(buffer,
                (output_m_idx + stage_m_begin) * num_cols + n_block_idx * (BLOCK_N / 2));
            const auto dst_sf = dst_layout.sf.get_ptr(buffer,
                output_m_idx * num_sf_pairs + n_block_idx * kNumOutputSFPairs * BLOCK_M + stage_m_begin);

            copy_ub_to_gm(dst, ub_ptr<float8_e4m3_t>(STORE_BLOCK_M, BLOCK_N / 2, ub_accum[stage_idx].addr),
                          stage_valid_m, BLOCK_N / 2, num_cols, kWriteThroughShare);
            copy_ub_to_gm(dst_sf, ub_output_sf[stage_idx],
                          kNumOutputSFPairs, stage_valid_m, BLOCK_M * sizeof(int16_t), kWriteThroughShare);
            notify_intra_block<PIPE_MTE3, 1>(kLinear1Empty, stage_idx);

            if (epi.m_idx_in_block != epi.valid_m)
                return;
            epi.m_idx_in_block = 0;
        }

        ++ epi.num_completed_gemms;
        publish_block_progress(is_linear1 ? layout::kLinear1Ready : layout::kLinear2Ready, pool_block_idx);
        epi.phase = sched::BlockPhase::kNone;
    };

    struct CombinePushState {
        sched::ExpertCursor<kWorkspace> expert;
        uint32_t stage_idx = 0;
        uint32_t pool_block_idx = 0;
        uint32_t m_idx_in_block;
        uint32_t valid_m = 0;
    };
    CombinePushState push{.m_idx_in_block = core_idx};

    const auto advance_combine_push = [&]() __aicore__ {
        if (push.pool_block_idx == num_routed_m_blocks or (push.m_idx_in_block == core_idx and
                not comm::is_block_ready<kWorkspace>(buffer, layout::kLinear2Ready,
                                                     push.pool_block_idx,
                                                     kConfig.get_num_linear2_n_blocks())))
            return;

        const uint32_t pool_block_idx = push.pool_block_idx;
        if (push.m_idx_in_block == core_idx)
            push.valid_m = push.expert.advance_to(buffer, pool_block_idx);
        const auto src_metadata_base = kWorkspace.routed.src_metadata.get_ptr(buffer, static_cast<uint64_t>(pool_block_idx) * BLOCK_M);
        const auto src_block = routed_output + kConfig.get_ring_m_idx(pool_block_idx) * kConfig.hidden;

        for (uint32_t step_idx = 0; step_idx < kNumCommRowsPerStep and push.m_idx_in_block < push.valid_m; ++ step_idx) {
            const uint32_t m_idx_in_block = push.m_idx_in_block;
            push.m_idx_in_block += kNumAICores;
            const uint32_t stage_idx = push.stage_idx;
            push.stage_idx = (push.stage_idx + 1) % kNumPushStages;
            const uint32_t combine_m_idx = asc_load_dev(src_metadata_base + m_idx_in_block);
            const auto src = src_block + m_idx_in_block * kConfig.hidden;

            asc_lock(PIPE_MTE2, stage_idx);
            copy_gm_to_ub(ub_push_token[stage_idx], src,
                          kConfig.hidden * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_DROP);
            asc_unlock(PIPE_MTE2, stage_idx);

            const auto dst = kWorkspace.combine_input.get_ptr(
                buffer, static_cast<uint64_t>(combine_m_idx) * kConfig.hidden);
            asc_lock(PIPE_MTE3, stage_idx);
            copy_ub_to_gm(dst, ub_push_token[stage_idx].ptr(), 1, kConfig.hidden,
                          kConfig.hidden * sizeof(bfloat16_t), asc_store_l2_cache_mode::NOTALLOC_CLEAN);
            asc_unlock(PIPE_MTE3, stage_idx);
        }

        if (push.m_idx_in_block >= push.valid_m) {
            push.m_idx_in_block = core_idx;
            ++ push.pool_block_idx;
            if (push.pool_block_idx % kNumCompletionMBlocks == 0 or push.pool_block_idx == num_routed_m_blocks)
                publish_block_progress(layout::kCombineSent, push.pool_block_idx - 1);
        }
    };

    uint64_t published_prefix = core_idx == 0 ? 0 : ~uint64_t{0};
    const auto advance_combine_completion = [&]() __aicore__ {
        if (published_prefix == ~uint64_t{0})
            return;
        const uint32_t pool_block_end = min(static_cast<uint32_t>(published_prefix) + kNumCompletionMBlocks, num_routed_m_blocks);
        if (push.pool_block_idx < pool_block_end)
            return;
        if (pool_block_end != 0 and not comm::is_block_ready<kWorkspace>(
                buffer, layout::kCombineSent, pool_block_end - 1, kNumAICores))
            return;
        published_prefix = pool_block_end == num_routed_m_blocks ? ~uint64_t{0} : pool_block_end;
        asc_sync_data_barrier(DSB_DDR);
        asc_store_dev(kWorkspace.combine_ready_prefix.get_ptr(buffer), published_prefix);
    };

    comm::wait_until([&]() __aicore__ {
        if (metadata_ready)
            advance_combine_completion();
        advance_epilogue();

        const bool pull_finished = metadata_ready and pull.pool_block_idx == num_routed_m_blocks;
        if (pull_finished and epi.phase == sched::BlockPhase::kDone and
            published_prefix == ~uint64_t{0} and push.pool_block_idx == num_routed_m_blocks)
            return true;

        if (not pull_finished and metadata_ready)
            advance_dispatch_pull();
        if (metadata_ready)
            advance_combine_push();
        if (pull_finished and epi.m_idx_in_block == 0)
            advance_combine_reduce<kWorkspace>(buffer, output, num_tokens, reduce, ub_reduce_inputs, 2);
        return false;
    }, [&]() __aicore__ { comm::print_local_timeout(); });

    combine_reduce<kWorkspace>(buffer, output, num_tokens, reduce);
}

template <uint32_t kNumExperts, uint32_t kNumMaxTokensPerRank, uint32_t kNumTopk,
          uint32_t kHidden, uint32_t kIntermediateHidden, uint32_t kNumMaxProgressBlocks = 0>
__global__ __mix__(1, 2) void mega_moe_impl(__gm__ bfloat16_t* output, __gm__ uint8_t* buffer,
                                            const layout::Weights weights, uint32_t num_tokens,
                                            float activation_clamp) {
    static constexpr layout::Workspace kWorkspace{
        {kNumExperts, kNumMaxTokensPerRank, kNumTopk, kHidden, kIntermediateHidden}, kNumMaxProgressBlocks};
    constexpr auto& kConfig = kWorkspace.config;
    static_assert(kWorkspace.num_max_progress_blocks >= kConfig.get_num_max_progress_blocks());
    static_assert(kConfig.get_num_max_m_blocks() < 0x00ffffffu);
    static_assert(kConfig.get_num_ring_blocks() >= kNumCompletionMBlocks or
                  kConfig.get_num_ring_blocks() == kConfig.get_num_max_m_blocks());
    static_assert(kConfig.hidden / BLOCK_N <= UINT8_MAX and
                  kConfig.intermediate_hidden / (BLOCK_N / 2) <= UINT8_MAX);
    static_assert((kConfig.hidden / BLOCK_N) % kNumLocalityDomains == 0 and
                  (kConfig.intermediate_hidden / (BLOCK_N / 2)) % kNumLocalityDomains == 0);
    static_assert(kNumExperts <= layout::kNumMaxExperts);

    asc_init();
    const uint32_t core_idx = static_cast<uint32_t>(block_idx);

    if ASCEND_IS_AIC {
        aic_gemm_pipeline<kWorkspace>(buffer, weights, core_idx);
        return;
    }

    const uint32_t subblock_idx = static_cast<uint32_t>(asc_get_sub_block_id());
    const uint32_t aiv_idx = 2 * core_idx + subblock_idx;
    const uint32_t num_reduce_tokens = num_tokens > aiv_idx ? ceil_div(num_tokens - aiv_idx, kNumAIVs) : 0;
    CombineReduceState<kWorkspace> reduce{.token_idx = aiv_idx, .num_remaining_tokens = num_reduce_tokens};
    notify<PIPE_MTE3, PIPE_MTE2, kNumReduceStages>(kReduceEmpty);

    if (subblock_idx == 0) {
        if (core_idx == 0) {
            asc_vf_call<comm::build_metadata<kWorkspace>>(
                dim3(layout::kNumDispatchThreads, 1, 1), buffer, num_tokens);
            notify<PIPE_V, PIPE_S>(kMetadataDone);
            wait<PIPE_V, PIPE_S>(kMetadataDone);
            asc_sync_data_barrier(DSB_DDR);
            asc_store_dev(kWorkspace.metadata_global_ready.get_ptr(buffer), layout::kMetadataComplete);
            asc_sync_data_barrier(DSB_DDR);
        } else {
            comm::wait_until([&]() __aicore__ {
                return asc_load_dev(kWorkspace.metadata_global_ready.get_ptr(buffer)) == layout::kMetadataComplete;
            }, [&]() __aicore__ { comm::print_local_timeout(); });
            asc_sync_data_barrier(DSB_DDR);
        }
        const uint32_t num_routed_m_blocks = asc_load_dev(kWorkspace.routed_m_block_count.get_ptr(buffer));
        asc_store_dev(kWorkspace.progress.metadata_ready.get_ptr(buffer, core_idx), layout::kMetadataComplete);
        notify_intra_block<PIPE_S, 0>(kMetadataFull);

        aiv0_weight_pipeline<kWorkspace>(buffer, num_routed_m_blocks, weights, core_idx);
        combine_reduce<kWorkspace>(buffer, output, num_tokens, reduce);
    } else {
        aiv1_epilogue_comm<kWorkspace>(buffer, output, num_tokens, reduce, activation_clamp, core_idx);
    }
    asc_sync_block_arrive(PIPE_MTE2, kCleanupReadyID);
    notify<PIPE_MTE3, PIPE_S>(kCommDone);
    wait<PIPE_MTE3, PIPE_S>(kCommDone);
}

}  // namespace deep_gemm::mega_moe
