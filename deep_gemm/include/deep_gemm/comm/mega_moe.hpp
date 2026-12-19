#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/mega_moe.hpp>

#include <simt_api/device_functions.h>
#include <simt_api/common_functions.h>
#include <utils/debug/asc_assert.h>

namespace deep_gemm::mega_moe::comm {

template <typename pred_t, typename print_timeout_t>
__aicore__ __forceinline__ void wait_until(const pred_t& pred, const print_timeout_t& print_timeout) {
    constexpr uint64_t kNumTimeoutCycles = 60ull * 1'000'000'000;
    const auto start_cycle = static_cast<uint64_t>(asc_get_system_cycle());
    while (not pred()) {
        if (static_cast<uint64_t>(asc_get_system_cycle()) - start_cycle >= kNumTimeoutCycles) {
            print_timeout();
            trap();
        }
    }
}

__aicore__ inline void print_local_timeout() {
    __asc_aicore::printf("MegaMoE TP local wait timeout: core=%u\n", block_idx);
}

template <const auto& kWorkspace>
__aicore__ inline bool is_block_ready(__gm__ uint8_t* buffer, layout::ProgressStage stage,
                                      uint32_t progress_slot_idx, uint32_t num_expected_completions) {
    constexpr auto& kConfig = kWorkspace.config;
    uint32_t completed = 0;
    #pragma unroll
    for (uint32_t shard_idx = 0; shard_idx < layout::kNumProgressShards; ++ shard_idx)
        completed += asc_load_dev(kWorkspace.progress.blocks.template get_ptr<uint8_t>(buffer,
            kConfig.get_progress_idx(stage, progress_slot_idx, shard_idx, kWorkspace.num_max_progress_blocks)));
    return completed >= num_expected_completions;
}

__aicore__ __forceinline__ void backoff(uint64_t cycles = 64u) {
    const auto until = static_cast<uint64_t>(asc_get_system_cycle()) + cycles;
    while (static_cast<uint64_t>(asc_get_system_cycle()) < until) {}
}

template <const auto& kWorkspace>
__aicore__ inline void wait_for_block(__gm__ uint8_t* buffer, layout::ProgressStage stage,
                                      uint32_t progress_slot_idx, uint32_t num_expected_completions) {
    wait_until([&]() __aicore__ {
        if (is_block_ready<kWorkspace>(buffer, stage, progress_slot_idx, num_expected_completions))
            return true;
        backoff();
        return false;
    }, [&]() __aicore__ { print_local_timeout(); });
}

// Local metadata: count routes per expert, compact route indices, build destination block metadata.
template <const auto& kWorkspace>
__simt_vf__ __aicore__ __launch_bounds__(layout::kNumDispatchThreads)
void build_metadata(__gm__ uint8_t* buffer, uint32_t num_tokens) {
    constexpr auto& kConfig = kWorkspace.config;
    const uint32_t thread_idx = threadIdx.x;
    __ubuf__ uint32_t ub_counts[kConfig.num_experts];
    static_assert(sizeof(ub_counts) <= UBSizeBytes, "Metadata UB overflow");

    const auto topk_idx = kWorkspace.input.topk_idx.get_ptr(buffer);
    const auto expert_token_topk_idx = kWorkspace.expert_token_topk_idx.get_ptr(buffer);
    const auto token_dst_metadata = kWorkspace.token_dst_metadata.get_ptr(buffer);
    const uint32_t num_routes = num_tokens * kConfig.num_topk;

    for (uint32_t e = thread_idx; e < kConfig.num_experts; e += layout::kNumDispatchThreads)
        ub_counts[e] = 0;
    for (uint32_t i = thread_idx; i < num_routes; i += layout::kNumDispatchThreads)
        token_dst_metadata[i] = ~uint32_t{0};
    asc_syncthreads();

    for (uint32_t i = thread_idx; i < num_routes; i += layout::kNumDispatchThreads) {
        const int64_t expert = topk_idx[i];
        if (expert < 0 or expert >= static_cast<int64_t>(kConfig.num_experts))
            continue;
        const uint32_t e = static_cast<uint32_t>(expert);
        const uint32_t slot = asc_atomic_add(ub_counts + e, 1u);
        expert_token_topk_idx[kConfig.get_src_metadata_idx(e, slot)] = i;
    }
    asc_syncthreads();

    if (thread_idx == 0) {
        uint32_t total_m_blocks = 0;
        for (uint32_t e = 0; e < kConfig.num_experts; ++ e) {
            const uint32_t count = ub_counts[e];
            auto count_ptr = kWorkspace.expert_token_count.get_ptr(buffer, e);
            count_ptr[0] = count;
            total_m_blocks += simt::ceil_div(count, layout::BLOCK_M);
        }
        auto total_ptr = kWorkspace.routed_m_block_count.get_ptr(buffer);
        total_ptr[0] = total_m_blocks;
    }
    asc_threadfence();
}

}  // namespace deep_gemm::mega_moe::comm
