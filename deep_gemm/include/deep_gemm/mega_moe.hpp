#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/mega_moe.hpp>
#include <deep_gemm/simd/mega_moe.hpp>

#include <c_api/asc_simd.h>
#include <c_api/cache_ctrl/cache_ctrl.h>
#include <simt_api/device_functions.h>
#include <simt_api/common_functions.h>

namespace deep_gemm::mega_moe {

using layout::BLOCK_M;
using layout::BLOCK_N;

constexpr uint32_t kNumL0Stages = 2;
constexpr uint32_t BLOCK_K = L0ASizeBytes / BLOCK_M;

template <uint32_t kMadM>
struct MMAConfig {
    static constexpr uint32_t MAD_M = kMadM;
    static constexpr uint32_t MAD_K = L0ASizeBytes / kNumL0Stages / MAD_M;
    static constexpr uint32_t MAD_N_MAX = (L0BSizeBytes / kNumL0Stages / MAD_K) < 128u ? (L0BSizeBytes / kNumL0Stages / MAD_K) : 128u;
    static constexpr uint32_t MAD_N = MAD_N_MAX < BLOCK_N ? MAD_N_MAX : BLOCK_N;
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

constexpr uint32_t kNumReduceStages = 2;
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kReduceFull{5};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kReduceOutputFull{5};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kReduceEmpty{5};
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kStoresDone{3};
constexpr uint32_t kCleanupReadyID = 4;
constexpr uint32_t kPayloadRetiredID = 14;

constexpr auto kWriteThroughShare = static_cast<asc_store_l2_cache_mode>(12);

// template <const auto& kWorkspace>
// __aicore__ constexpr auto make_reduce_buffer(uint32_t addr = 0, uint32_t end_addr = UBSizeBytes) {
//     constexpr auto& kConfig = kWorkspace.config;
//     constexpr uint32_t kNumInputs = kConfig.num_topk;
//     constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
//     const uint32_t num_available_bytes = end_addr - addr;
//     const uint32_t num_channels = num_available_bytes / (kNumReduceStages * kNumInputs * sizeof(bfloat16_t)) /
//         kNumChannelsPerVector * kNumChannelsPerVector;
//     return ub_ptr<bfloat16_t>(kNumInputs, kConfig.hidden < num_channels ? kConfig.hidden : num_channels, addr);
// }

// template <const auto& kWorkspace>
// __aicore__ inline void reduce_topk(__gm__ uint8_t* buffer, __gm__ bfloat16_t* output,
//                                    uint32_t num_tokens, uint32_t aiv_idx) {
//     if (aiv_idx >= num_tokens)
//         return;
//     notify<PIPE_MTE3, PIPE_S>(kStoresDone);
//     wait<PIPE_MTE3, PIPE_S>(kStoresDone);
//     constexpr auto ub_reduce_inputs = make_reduce_buffer<kWorkspace>();
//     static_assert(ub_reduce_inputs.shape_n > 0, "TopK UB overflow");
//     constexpr auto& kConfig = kWorkspace.config;
//     constexpr uint32_t kNumInputs = kConfig.num_topk;
//     const uint32_t num_chunk_channels = ub_reduce_inputs.shape_n;
//     const auto rows = kWorkspace.routed.output.get_ptr(buffer);
//     uint32_t stage_idx = 0;
//     const uint32_t blocks = asc_load_dev(kWorkspace.routed_m_block_count.get_ptr(buffer));
//     for (uint32_t block = 0; block < blocks; ++ block)
//         comm::wait_for_block<kWorkspace>(buffer, layout::kLinear2Ready, block, kConfig.get_num_linear2_n_blocks());
//     asc_sync_data_barrier(DSB_DDR);

//     const auto emit_chunk = [&](uint32_t reduce_stage_idx, uint32_t token_idx, uint32_t channel_base,
//                                 uint32_t num_inputs, uint32_t num_channels) __aicore__ {
//         notify<PIPE_MTE2, PIPE_V>(kReduceFull, reduce_stage_idx);
//         const auto ub_inputs = ub_reduce_inputs[reduce_stage_idx].ptr();
//         const auto ub_output = reinterpret_cast<__ubuf__ bfloat16_t*>(ub_inputs);
//         wait<PIPE_MTE2, PIPE_V>(kReduceFull, reduce_stage_idx);
//         vf_combine_reduce(ub_inputs, ub_output, num_inputs, num_channels);
//         notify<PIPE_V, PIPE_MTE3>(kReduceOutputFull, reduce_stage_idx);
//         wait<PIPE_V, PIPE_MTE3>(kReduceOutputFull, reduce_stage_idx);
//         const auto output_row = output + static_cast<uint64_t>(token_idx) * kConfig.hidden;
//         copy_ub_to_gm(output_row + channel_base, ub_output, 1, num_channels,
//                       num_channels * sizeof(bfloat16_t), asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
//         notify<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, reduce_stage_idx);
//     };

//     for (uint32_t token_idx = aiv_idx; token_idx < num_tokens; token_idx += kNumAIVs) {
//         for (uint32_t channel_base = 0; channel_base < kConfig.hidden; channel_base += num_chunk_channels) {
//             const uint32_t num_channels = min(kConfig.hidden - channel_base, num_chunk_channels);
//             wait<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, stage_idx);

//             uint32_t num_inputs = 0;
//             for (uint32_t topk_slot_idx = 0; topk_slot_idx < kNumInputs; ++ topk_slot_idx) {
//                 const uint32_t row = asc_load_dev(kWorkspace.route_row.get_ptr(buffer, token_idx * kNumInputs + topk_slot_idx));
//                 if (row == ~uint32_t{0})
//                     continue;
//                 const auto src = rows + static_cast<uint64_t>(row) * kConfig.hidden + channel_base;
//                 copy_gm_to_ub(ub_reduce_inputs[stage_idx].ptr() + num_inputs * num_channels,
//                               src, 1, num_channels, num_channels * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_KEEP);
//                 ++ num_inputs;
//             }
//             emit_chunk(stage_idx, token_idx, channel_base, num_inputs, num_channels);
//             stage_idx = (stage_idx + 1) % kNumReduceStages;
//         }
//     }
// }

// AIV0: FP4 weights -> FP8 NZ -> L1B (dense: all experts x all tokens x N blocks)
template <const auto& kWorkspace>
__aicore__ inline void aiv0_weight_pipeline(__gm__ uint8_t* buffer, uint32_t num_tokens,
                                            const layout::Weights& weights, uint32_t core_idx) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr uint32_t FRAC_K = get_frac_k<uint8_t>();
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BLOCK_N, BLOCK_K, kNumL1AStages * L0ASizeBytes);
    constexpr ub_ptr<uint8_t> ub_fp4(1, L0BSizeBytes / 2);
    constexpr ub_ptr<uint8_t> ub_nz(1, L0BSizeBytes, ub_fp4.offset(kNumFP4Stages));

    notify<PIPE_V, PIPE_MTE2, kNumFP4Stages>(kFP4Empty);
    notify<PIPE_MTE3, PIPE_V, 1>(kNZEmpty);

    uint32_t fp4_stage_idx = 0, nz_stage_idx = 0;
    uint32_t l1b_stage_idx = 0;
    const uint32_t num_n_blocks = kConfig.get_num_linear1_n_blocks();
    const uint32_t num_k = kConfig.hidden;
    const uint32_t num_routes = num_tokens * kConfig.num_topk;
    const uint64_t total_tasks = static_cast<uint64_t>(num_routes) * num_n_blocks;
    const auto topk_idx = kWorkspace.input.topk_idx.get_ptr(buffer);

    for (uint64_t task_idx = core_idx; task_idx < total_tasks; task_idx += kNumAICores) {
        const uint32_t route_idx = static_cast<uint32_t>(task_idx / num_n_blocks);
        const int64_t selected_expert = asc_load_dev(topk_idx + route_idx);
        if (selected_expert < 0 or selected_expert >= static_cast<int64_t>(kConfig.num_experts))
            continue;
        const uint32_t n_block_idx = static_cast<uint32_t>(task_idx % num_n_blocks);
        const uint32_t expert_idx = static_cast<uint32_t>(selected_expert);
        const uint64_t weight_block_idx =
            static_cast<uint64_t>(expert_idx) * num_n_blocks + n_block_idx;
        const auto weight_data = weights.l1.data + weight_block_idx * BLOCK_N * (num_k / 2);

        for (uint32_t k_idx = 0; k_idx < num_k; k_idx += BLOCK_K) {
            const uint32_t valid_k = min(BLOCK_K, num_k - k_idx);
            wait<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_stage_idx);
            copy_gm_to_ub(ub_fp4[fp4_stage_idx],
                          const_cast<__gm__ uint8_t*>(weight_data + static_cast<uint64_t>(k_idx) * BLOCK_N / 2),
                          valid_k * BLOCK_N / 2, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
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

// AIC: GEMM1 only (dense: all experts x all tokens x N blocks)
template <const auto& kWorkspace>
__aicore__ inline void aic_gemm_pipeline(__gm__ uint8_t* buffer, const layout::Weights& weights,
                                         uint32_t core_idx, uint32_t num_tokens) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr uint32_t kResidentM = 16;
    constexpr uint32_t kNumK = kConfig.hidden;
    constexpr uint32_t kNumSFPairs = kNumK / MX_SF_DIVISOR;
    static_assert(kNumK % BLOCK_K == 0 and kNumK % BLOCK_N == 0);
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1a_resident(kResidentM, kNumK, 0);
    constexpr l1_ptr<int16_t> l1_sfa_resident(kResidentM, kNumSFPairs, l1a_resident.offset(1));
    // Keep the L1B base identical to AIV0's UB->L1 destination offset.
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BLOCK_N, BLOCK_K, kNumL1AStages * L0ASizeBytes);
    constexpr uint32_t kNumSFPairsPerChunk = (L1SizeBytes - l1b.offset(kNumL1BStages)) / (kNumSFStages * (BLOCK_M + BLOCK_N) * sizeof(int16_t));
    constexpr l1_ptr<int16_t> l1_sfa(BLOCK_M, kNumSFPairsPerChunk, l1b.offset(kNumL1BStages));
    constexpr l1_ptr<int16_t> l1_sfb(BLOCK_N, kNumSFPairsPerChunk, l1_sfa.offset(kNumSFStages));
    constexpr ub_ptr<bfloat16_t> ub_accum(STORE_BLOCK_M, BLOCK_N);
    static_assert(l1_sfa_resident.offset(1) <= kNumL1AStages * L0ASizeBytes, "resident L1A overflow");
    static_assert(kNumSFPairsPerChunk > 0 and kNumSFPairsPerChunk % (BLOCK_K / MX_SF_DIVISOR) == 0);
    static_assert(l1_sfb.offset(kNumSFStages) <= L1SizeBytes, "L1 overflow");

    // Load the complete left matrix and its MX scales once; reuse across all experts/N blocks.
    const auto input_base = kWorkspace.input.acts.data.get_ptr(buffer);
    const auto input_sf_base = kWorkspace.input.acts.sf.get_ptr(buffer);
    copy_gm_to_l1(l1a_resident,
                  gm_ptr<float8_e4m3_t, Major::K>(kNumK, reinterpret_cast<uintptr_t>(input_base)),
                  num_tokens, kNumK, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
    copy_gm_to_l1_mx(l1_sfa_resident,
                     gm_ptr<int16_t, Major::K>(kNumSFPairs, reinterpret_cast<uintptr_t>(input_sf_base)),
                     num_tokens, kNumSFPairs, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
    notify<PIPE_MTE2, PIPE_MTE1>(kL1AFull, 0);
    wait<PIPE_MTE2, PIPE_MTE1>(kL1AFull, 0);

    asc_set_mmad_direction_n();
    notify<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0Empty);
    notify<PIPE_MTE1, PIPE_MTE2, kNumSFStages>(kSFEmpty);
    notify_intra_block<PIPE_MTE1, 0, kNumL1BStages>(kL1BEmpty);

    uint32_t l1_stage_idx = 0, sf_stage_idx = 0;
    uint32_t l0a_stage_idx = 0, l0b_stage_idx = 0;
    bool wait_before_l0a_load = true;

    const uint32_t num_n_blocks = kConfig.get_num_linear1_n_blocks();
    const uint32_t num_k = kNumK;
    const uint32_t num_sf_pairs = kNumSFPairs;
    const uint32_t num_routes = num_tokens * kConfig.num_topk;
    const uint64_t total_tasks = static_cast<uint64_t>(num_routes) * num_n_blocks;
    const auto topk_idx = kWorkspace.input.topk_idx.get_ptr(buffer);
    const uint32_t valid_m = num_tokens;
    const uint32_t aligned_valid_m = aligned(valid_m, FRAC_MN);

    for (uint64_t task_idx = core_idx; task_idx < total_tasks; task_idx += kNumAICores) {
        const uint32_t route_idx = static_cast<uint32_t>(task_idx / num_n_blocks);
        const int64_t selected_expert = asc_load_dev(topk_idx + route_idx);
        if (selected_expert < 0 or selected_expert >= static_cast<int64_t>(kConfig.num_experts))
            continue;
        const uint32_t n_block_idx = static_cast<uint32_t>(task_idx % num_n_blocks);
        const uint32_t expert_idx = static_cast<uint32_t>(selected_expert);
        const uint64_t weight_block_idx =
            static_cast<uint64_t>(expert_idx) * num_n_blocks + n_block_idx;
        const uint64_t sf_offset = weight_block_idx * num_sf_pairs * BLOCK_N;
        const auto task_weights = weights.l1;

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
                                     BLOCK_N, num_chunk_pairs, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    notify<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx);
                }

                // Left matrix and its scales are resident in L1; only stream L1B from AIV0.
                wait_intra_block<PIPE_MTE1, 0>(kL1BFull, l1_stage_idx);

                for (uint32_t k_mad_idx = 0; k_mad_idx < valid_k; k_mad_idx += MAD_K) {
                    const uint32_t sf_pair_idx_in_chunk = (sf_pair_idx + k_mad_idx / MX_SF_DIVISOR) % kNumSFPairsPerChunk;
                    const uint32_t sf_pair_idx_global = sf_pair_idx + k_mad_idx / MX_SF_DIVISOR;
                    const auto l0a_mad = l0a[l0a_stage_idx].as_mad_aligned(aligned_valid_m, MAD_K);
                    if (wait_before_l0a_load)
                        wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx);
                    copy_l1_to_l0a(l0a_mad, l1a_resident, 0, k_idx + k_mad_idx);
                    if (sf_pair_idx % kNumSFPairsPerChunk == 0 and k_mad_idx == 0)
                        wait<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx);
                    copy_l1_to_l0a_mx(l0a_mad, l1_sfa_resident, 0, sf_pair_idx_global, MAD_K);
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

                        for (uint32_t m_idx_in_block = 0; m_idx_in_block < valid_m; m_idx_in_block += STORE_BLOCK_M) {
                            const uint32_t fix_stage_idx = m_idx_in_block / STORE_BLOCK_M;
                            if (n_idx == 0)
                                wait_intra_block<PIPE_FIX, 1>(kLinear1Empty, fix_stage_idx);
                            copy_l0c_to_ub(ub_ptr<bfloat16_t>(STORE_BLOCK_M, BLOCK_N, ub_accum[fix_stage_idx].addr + n_idx * sizeof(bfloat16_t)), l0c_mad.offset_nz_m(m_idx_in_block),
                                           min(STORE_BLOCK_M, valid_m - m_idx_in_block), MAD_N, asc_dual_dst_mode::DUAL_DST_DISABLE, 1);
                            if (n_idx + MAD_N == BLOCK_N)
                                notify_intra_block<PIPE_FIX, 1>(kLinear1Full, fix_stage_idx);
                        }
                    }
                    wait_before_l0a_load = BLOCK_N == MAD_N;
                    l0a_stage_idx = (l0a_stage_idx + 1) % kNumL0Stages;
                }

                notify_intra_block<PIPE_MTE1, 0>(kL1BEmpty, l1_stage_idx);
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
    }

    asc_sync_block_wait(PIPE_S, kCleanupReadyID);
    asc_sync_inter_arrive(PIPE_MTE2, kPayloadRetiredID);
    asc_sync_inter_wait(PIPE_S, kPayloadRetiredID);
    asc_sync_data_barrier(DSB_DDR);
}

// AIV1: only consumes the GEMM1 L0C->UB handshake; epilogue is disabled.
template <const auto& kWorkspace>
__aicore__ inline void aiv1_epilogue(__gm__ uint8_t* buffer, uint32_t num_tokens, uint32_t core_idx) {
    constexpr auto& kConfig = kWorkspace.config;
    notify_intra_block<PIPE_MTE3, 1, kNumEpilogueStages>(kLinear1Empty);

    const uint32_t num_n_blocks = kConfig.get_num_linear1_n_blocks();
    const uint32_t num_routes = num_tokens * kConfig.num_topk;
    const uint64_t total_tasks = static_cast<uint64_t>(num_routes) * num_n_blocks;
    const auto topk_idx = kWorkspace.input.topk_idx.get_ptr(buffer);
    const uint32_t num_stages = layout::ceil_div(num_tokens, STORE_BLOCK_M);
    for (uint64_t task_idx = core_idx; task_idx < total_tasks; task_idx += kNumAICores) {
        const uint32_t route_idx = static_cast<uint32_t>(task_idx / num_n_blocks);
        const int64_t selected_expert = asc_load_dev(topk_idx + route_idx);
        if (selected_expert < 0 or selected_expert >= static_cast<int64_t>(kConfig.num_experts))
            continue;
        for (uint32_t stage_idx = 0; stage_idx < num_stages; ++ stage_idx) {
            wait_intra_block<PIPE_S, 1>(kLinear1Full, stage_idx);
            notify_intra_block<PIPE_S, 1>(kLinear1Empty, stage_idx);
        }
    }
}

template <uint32_t kNumExperts, uint32_t kNumMaxTokensPerRank, uint32_t kNumTopk,
          uint32_t kHidden, uint32_t kIntermediateHidden, uint32_t kNumMaxProgressBlocks = 0>
__global__ __mix__(1, 2) void mega_moe_impl(__gm__ bfloat16_t* output, __gm__ uint8_t* buffer,
                                            const layout::Weights weights, uint32_t num_tokens,
                                            float activation_clamp) {
    static constexpr layout::Workspace kWorkspace{
        {kNumExperts, kNumMaxTokensPerRank, kNumTopk, kHidden, kIntermediateHidden}, kNumMaxProgressBlocks};
    constexpr auto& kConfig = kWorkspace.config;
    static_assert(kNumMaxTokensPerRank <= 16, "resident L1A requires M <= 16");
    static_assert(kWorkspace.num_max_progress_blocks >= kConfig.get_num_max_progress_blocks());
    static_assert(kConfig.get_num_max_m_blocks() < 0x00ffffffu);
    static_assert(kConfig.hidden / BLOCK_N <= UINT8_MAX and
                  kConfig.get_num_linear1_n_blocks() <= UINT8_MAX);
    static_assert((kConfig.hidden / BLOCK_N) % kNumLocalityDomains == 0);
    static_assert(kNumExperts <= layout::kNumMaxExperts);

    asc_init();
    const uint32_t core_idx = static_cast<uint32_t>(block_idx);
    const uint32_t subblock_idx = static_cast<uint32_t>(asc_get_sub_block_id());

    if ASCEND_IS_AIC {
        aic_gemm_pipeline<kWorkspace>(buffer, weights, core_idx, num_tokens);
        return;
    }

    if (subblock_idx == 0) {
        aiv0_weight_pipeline<kWorkspace>(buffer, num_tokens, weights, core_idx);
    } else {
        aiv1_epilogue<kWorkspace>(buffer, num_tokens, core_idx);
    }
    // reduce_topk<kWorkspace>(buffer, output, num_tokens, aiv_idx);
    asc_sync_block_arrive(PIPE_MTE2, kCleanupReadyID);
    notify<PIPE_MTE3, PIPE_S>(kStoresDone);
    wait<PIPE_MTE3, PIPE_S>(kStoresDone);
}

}  // namespace deep_gemm::mega_moe
