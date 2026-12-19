#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/mega_moe.hpp>

namespace deep_gemm::mega_moe::sched {

enum class BlockPhase : uint32_t {kNone, kLinear1, kLinear2, kDone};

struct LinearTaskState {
    uint32_t task_base[2]{};
};

template <const auto& kWorkspace>
struct ExpertCursor {
    uint32_t pool_block_end = 0;
    uint32_t local_expert_idx = ~uint32_t{0};
    uint32_t num_expert_tokens = 0;
    uint32_t num_expert_m_blocks = 0;

    __aicore__ uint32_t advance_to(__gm__ uint8_t* buffer, uint32_t pool_block_idx, uint32_t* expert_m_begin = nullptr) {
        constexpr auto& kConfig = kWorkspace.config;
        while (pool_block_idx >= pool_block_end) {
            ++ local_expert_idx;
            assert(local_expert_idx < kConfig.num_experts);
            num_expert_tokens = asc_load_dev(kWorkspace.expert_token_count.get_ptr(buffer, local_expert_idx));
            num_expert_m_blocks = ceil_div(num_expert_tokens, layout::BLOCK_M);
            pool_block_end += num_expert_m_blocks;
        }
        const uint32_t expert_m_block_idx = pool_block_idx + num_expert_m_blocks - pool_block_end;
        const uint32_t num_m_fracs = ceil_div(num_expert_tokens, FRAC_MN);
        const uint32_t num_m_fracs_per_block = num_m_fracs / num_expert_m_blocks;
        const uint32_t num_larger_m_blocks = num_m_fracs % num_expert_m_blocks;
        const uint32_t m_begin = (expert_m_block_idx * num_m_fracs_per_block +
                                  min(expert_m_block_idx, num_larger_m_blocks)) * FRAC_MN;
        if (expert_m_begin != nullptr)
            *expert_m_begin = m_begin;
        const uint32_t aligned_valid_m = (num_m_fracs_per_block + (expert_m_block_idx < num_larger_m_blocks)) * FRAC_MN;
        return min(aligned_valid_m, num_expert_tokens - m_begin);
    }
};

template <const auto& kWorkspace>
__aicore__ inline uint32_t take_linear_task(uint32_t num_routed_m_blocks, LinearTaskState& state,
                                            uint32_t core_idx, BlockPhase& block_phase, bool metadata_ready = true) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr uint32_t num_local_n_blocks[]{
        kConfig.get_num_linear1_n_blocks() / kNumLocalityDomains,
        kConfig.get_num_linear2_n_blocks() / kNumLocalityDomains};
    if (not metadata_ready) {
        block_phase = BlockPhase::kNone;
        return ~uint32_t{0};
    }
    const uint32_t num_tasks[]{num_routed_m_blocks * num_local_n_blocks[0],
                               num_routed_m_blocks * num_local_n_blocks[1]};
    const auto& [num_l1_tasks, num_l2_tasks] = num_tasks;
    auto& [l1_base, l2_base] = state.task_base;
    const uint32_t domain_idx = core_idx / kNumAICoresPerDomain;
    const uint32_t local_core_idx = core_idx % kNumAICoresPerDomain;

    while (true) {
        if (l1_base >= num_l1_tasks and l2_base >= num_l2_tasks) {
            block_phase = BlockPhase::kDone;
            return ~uint32_t{0};
        }
        bool is_linear1 = l2_base >= num_l2_tasks;
        if (not is_linear1 and l1_base < num_l1_tasks) {
            const uint32_t required_linear1_task_end = ceil_div(min(l2_base + kNumAICoresPerDomain, num_l2_tasks),
                                                                num_local_n_blocks[1]) * num_local_n_blocks[0];
            is_linear1 = l1_base < required_linear1_task_end + kNumAICoresPerDomain;
        }
        const BlockPhase phase = is_linear1 ? BlockPhase::kLinear1 : BlockPhase::kLinear2;
        const uint32_t phase_offsets[]{0, num_l1_tasks};
        const uint32_t phase_idx = is_linear1 ? 0 : 1;
        const uint32_t local_task_idx = state.task_base[phase_idx] +
            (local_core_idx + kNumAICoresPerDomain - phase_offsets[phase_idx] % kNumAICoresPerDomain) % kNumAICoresPerDomain;
        state.task_base[phase_idx] += kNumAICoresPerDomain;
        if (local_task_idx < num_tasks[phase_idx]) {
            block_phase = phase;
            const uint32_t local_n = num_local_n_blocks[phase_idx];
            const uint32_t pool_block_idx = local_task_idx / local_n;
            const uint32_t n_block_idx = domain_idx * local_n + local_task_idx % local_n;
            return pool_block_idx * (local_n * kNumLocalityDomains) + n_block_idx;
        }
    }
}

}  // namespace deep_gemm::mega_moe::sched
