#pragma once

#include <cstdint>
#include <type_traits>

#include <deep_gemm/common.hpp>

namespace deep_gemm::mega_moe::layout {

constexpr uint32_t BLOCK_M = 256, BLOCK_N = 256;
constexpr uint32_t kNumCompletionMBlocks = 16;
constexpr uint32_t kNumProgressShards = 4;
constexpr uint8_t kMetadataComplete = 2;
constexpr uint32_t kNumMaxExperts = 512;
constexpr uint64_t kNumBufferAlignmentBytes = 512;
constexpr uint32_t kNumDispatchThreads = 512;

enum ProgressStage : uint32_t {
    kDispatched,
    kLinear1Ready,
    kLinear2Ready,
    kCombineSent,
    kNumProgressStages
};

template <typename lhs_t, typename rhs_t>
static constexpr __aicore__ auto ceil_div(lhs_t value, rhs_t divisor) -> decltype(value + divisor) {
    return (value + divisor - 1) / divisor;
}

struct Config {
    uint32_t num_experts;
    uint32_t num_max_tokens_per_rank;
    uint32_t num_topk;
    uint32_t hidden;
    uint32_t intermediate_hidden;

    const uint32_t num_input_sf_pairs = hidden / MX_SF_DIVISOR;
    const uint32_t num_src_slots_per_expert = aligned(num_max_tokens_per_rank * num_topk, uint32_t{kL2SectorBytes / sizeof(uint32_t)});
    const uint64_t num_src_indices = static_cast<uint64_t>(num_experts) * num_src_slots_per_expert;
    const uint64_t num_full_pool_rows = get_num_max_m_blocks() * BLOCK_M;
    const uint64_t num_ring_rows = static_cast<uint64_t>(get_num_ring_blocks()) * BLOCK_M;

    constexpr __aicore__ uint32_t get_num_linear1_n_blocks() const { return intermediate_hidden / (BLOCK_N / 2); }
    constexpr __aicore__ uint32_t get_num_linear2_n_blocks() const { return hidden / BLOCK_N; }

    constexpr __aicore__ uint64_t get_num_max_m_blocks() const {
        return ceil_div(static_cast<uint64_t>(num_max_tokens_per_rank) * num_topk, BLOCK_M) + num_experts;
    }

    constexpr __aicore__ uint32_t get_num_max_progress_blocks() const {
        return static_cast<uint32_t>(get_num_max_m_blocks());
    }

    constexpr __aicore__ uint32_t get_num_ring_blocks() const {
        const uint32_t num_compute_blocks = 1 + ceil_div(kNumAICores, hidden / BLOCK_N) +
                                            ceil_div(3 * kNumAICores, intermediate_hidden / (BLOCK_N / 2));
        const uint32_t num_ring = aligned(num_compute_blocks + 2 * kNumCompletionMBlocks, kNumCompletionMBlocks);
        return get_num_max_m_blocks() < num_ring ? static_cast<uint32_t>(get_num_max_m_blocks()) : num_ring;
    }

    constexpr __aicore__ __attribute__((always_inline)) uint32_t get_progress_idx(
        ProgressStage stage, uint32_t progress_slot_idx, uint32_t shard_idx, uint32_t num_max_progress_blocks) const {
        return (stage * num_max_progress_blocks + progress_slot_idx) * kNumProgressShards + shard_idx;
    }

    constexpr __aicore__ __attribute__((always_inline)) uint64_t get_src_metadata_idx(
        uint32_t local_expert_idx, uint32_t slot_idx) const {
        return static_cast<uint64_t>(local_expert_idx) * num_src_slots_per_expert + slot_idx;
    }

    constexpr __aicore__ __attribute__((always_inline)) uint64_t get_combine_m_idx(uint64_t slot_idx, uint64_t token_idx) const {
        return slot_idx * num_max_tokens_per_rank + token_idx;
    }

    constexpr __aicore__ uint32_t get_ring_block_idx(uint32_t pool_block_idx) const {
        const uint32_t num_ring = get_num_ring_blocks();
        return num_ring == get_num_max_m_blocks() ? pool_block_idx : pool_block_idx % num_ring;
    }

    constexpr __aicore__ uint64_t get_ring_m_idx(uint32_t pool_block_idx, uint32_t m_idx_in_block = 0) const {
        return static_cast<uint64_t>(get_ring_block_idx(pool_block_idx)) * BLOCK_M + m_idx_in_block;
    }
};

template <typename dtype_t, uint64_t kStrideBytes = sizeof(dtype_t)>
struct Buffer {
    static_assert(kStrideBytes >= sizeof(dtype_t) and kStrideBytes % alignof(dtype_t) == 0);
    uint64_t offset;

    constexpr __aicore__ Buffer(uint64_t& next_offset, uint64_t num_elements, uint64_t alignment = kStrideBytes):
        offset(aligned(next_offset, alignment)) { next_offset = offset + num_elements * kStrideBytes; }

    template <typename view_t = dtype_t, typename base_t>
    constexpr __aicore__ __attribute__((always_inline)) __gm__ view_t* get_ptr(base_t base, uint64_t entry_idx = 0) const {
        static_assert(std::is_pointer_v<base_t> or std::is_same_v<base_t, uint64_t>,
                      "Buffer base must be a pointer or a uint64_t address");
        const auto address = __builtin_bit_cast(uintptr_t, base) + offset + entry_idx * kStrideBytes;
        return __builtin_bit_cast(__gm__ view_t*, address);
    }
};

struct LinearWeights {
    __gm__ const uint8_t* data;
    __gm__ const int16_t* sf;
};

struct Weights {
    LinearWeights l1;
    LinearWeights l2;
};

struct Workspace {
private:
#ifdef __CCE__
    using fp8_t = float8_e4m3_t;
    using bf16_t = bfloat16_t;
#else
    using fp8_t = uint8_t;
    using bf16_t = uint16_t;
#endif

public:
    struct FP8Buffer {
        Buffer<fp8_t> data;
        Buffer<int16_t> sf;

        constexpr __aicore__ FP8Buffer(uint64_t& offset, uint64_t num_rows, uint32_t num_cols):
            data{offset, num_rows * num_cols, kNumBufferAlignmentBytes},
            sf{offset, num_rows * ceil_div(num_cols, MX_SF_DIVISOR), kNumBufferAlignmentBytes} {}
    };

    Config config;
    uint32_t num_max_progress_blocks;

    uint64_t next_offset = 0;
    Buffer<uint8_t, kL2SectorBytes> metadata_global_ready{next_offset, 1};
    Buffer<uint64_t, kL2SectorBytes> combine_ready_prefix{next_offset, 1};
    Buffer<uint32_t, kL2SectorBytes> routed_m_block_count{next_offset, 1};

    struct {
        Buffer<uint32_t, kL2SectorBytes> blocks;
        Buffer<uint32_t, kL2SectorBytes> num_issued_gemms;
        Buffer<uint8_t, kL2SectorBytes> metadata_ready;
    } progress{
        .blocks = {next_offset, static_cast<uint64_t>(kNumProgressStages) * num_max_progress_blocks * kNumProgressShards},
        .num_issued_gemms = {next_offset, kNumAICores},
        .metadata_ready = {next_offset, kNumAICores},
    };

    Buffer<uint32_t, kL2SectorBytes> expert_token_count{next_offset, config.num_experts};
    Buffer<uint32_t> expert_token_topk_idx{next_offset, config.num_src_indices, kNumBufferAlignmentBytes};

    struct {
        FP8Buffer acts;
        Buffer<int64_t> topk_idx;
        Buffer<float> topk_weights;
    } input{
        .acts = {next_offset, config.num_max_tokens_per_rank, config.hidden},
        .topk_idx = {next_offset, static_cast<uint64_t>(config.num_max_tokens_per_rank) * config.num_topk, kNumBufferAlignmentBytes},
        .topk_weights = {next_offset, static_cast<uint64_t>(config.num_max_tokens_per_rank) * config.num_topk, kNumBufferAlignmentBytes},
    };

    struct {
        FP8Buffer l1_acts;
        Buffer<float> topk_weights;
        Buffer<uint32_t> src_metadata;
        FP8Buffer l2_acts;
        Buffer<bf16_t> output;
    } routed{
        .l1_acts = {next_offset, config.num_ring_rows, config.hidden},
        .topk_weights = {next_offset, config.num_full_pool_rows, kNumBufferAlignmentBytes},
        .src_metadata = {next_offset, config.num_full_pool_rows, kNumBufferAlignmentBytes},
        .l2_acts = {next_offset, config.num_ring_rows, config.intermediate_hidden},
        .output = {next_offset, config.num_ring_rows * config.hidden, kNumBufferAlignmentBytes},
    };

    Buffer<bf16_t> combine_input{
        next_offset, static_cast<uint64_t>(config.num_topk) * config.num_max_tokens_per_rank * config.hidden,
        kNumBufferAlignmentBytes};

    Buffer<uint32_t> token_dst_metadata{
        next_offset, static_cast<uint64_t>(config.num_max_tokens_per_rank) * config.num_topk, kNumBufferAlignmentBytes};

    const uint64_t num_aligned_bytes = aligned(next_offset, 2 * 1024 * 1024);

    constexpr __aicore__ Workspace(Config config, uint32_t num_max_progress_blocks = 0):
        config(config), num_max_progress_blocks(num_max_progress_blocks ? num_max_progress_blocks : config.get_num_max_progress_blocks()) {}
};

}  // namespace deep_gemm::mega_moe::layout
