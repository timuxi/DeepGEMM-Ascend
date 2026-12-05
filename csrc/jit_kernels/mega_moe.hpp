#pragma once

#include <cstdlib>
#include <string_view>

#include <torch/types.h>

#include <deep_gemm/layout/mega_moe.hpp>
#include <deep_gemm/mega_moe_timer.hpp>

#include "../jit/jit.hpp"

namespace deep_gemm {

struct MegaMoEArgs {
    const mega_moe::layout::Workspace& workspace;

    mega_moe::layout::SymBuffer sym_buffer;
    const torch::Tensor& y;
    int32_t* cumulative_local_expert_recv_stats;
    mega_moe::layout::Weights weights;
    uint32_t num_tokens;
    float activation_clamp;
    void* rms_weight;
    float rms_eps;
    std::optional<bool> low_latency;
    int64_t* timer;
    const int32_t* replay_routes = nullptr;
};

static void launch_mega_moe(const MegaMoEArgs& args) {
    const auto& workspace = args.workspace;
    const auto& config = workspace.config;
    const auto num_local_experts = config.num_experts / config.num_ranks;
    bool is_low_latency = false;
    if (args.low_latency.has_value()) {
        is_low_latency = args.low_latency.value();
        if (is_low_latency)
            DJ_HOST_ASSERT(args.num_tokens <= mega_moe::layout::kNumFastSrcSlotsPerExpert);
    } else {
        // Derive a cross-rank-consistent default from registered capacity.
        const auto num_expected_m_blocks = num_local_experts *
            ceil_div(uint64_t{config.num_max_tokens_per_rank} * config.num_topk,
                     uint64_t{num_local_experts} * mega_moe::layout::BLOCK_M);
        is_low_latency = num_local_experts <= mega_moe::layout::kNumCompletionMBlocks and
                         num_expected_m_blocks <= mega_moe::layout::kNumCompletionMBlocks;
    }
    const char* combine_format = "BFloat16";
    if (is_low_latency) {
        const char* choice = std::getenv("DG_MEGA_MOE_LL_COMBINE");
        const std::string_view mode = choice == nullptr ? "mxfp8" : choice;
        if (mode == "mxfp8") {
            const char* optimize = std::getenv("DG_LL_FP8_COMBINE");
            combine_format = optimize != nullptr and std::string_view(optimize) == "1" ? "MxFp8Optimized" : "MxFp8";
        }
        else if (mode == "half_bf16")
            combine_format = "HalfBFloat16";
        else
            DJ_HOST_ASSERT(mode == "bf16", "DG_MEGA_MOE_LL_COMBINE must be mxfp8, bf16 or half_bf16");
    }
    const auto read_switch = [](const char* name, std::string_view enabled, bool default_value = false) {
        const char* value = std::getenv(name);
        if (value == nullptr)
            return default_value;
        if (std::string_view(value) == "0")
            return false;
        DJ_HOST_ASSERT(std::string_view(value) == enabled, "{} must be 0 or {}", name, enabled);
        return true;
    };
    const unsigned send_offset = read_switch("DG_LL_COMBINE_SEND_OFFSET", "16") ? 16u : 0u;
    const bool send_replay = read_switch("DG_LL_COMBINE_SEND_REPLAY", "1");
    DJ_HOST_ASSERT(is_low_latency or (send_offset == 0 and not send_replay), "Combine sender diagnostics require low_latency=True");
    const bool ep64_bs256 = config.num_ranks == 64 and args.num_tokens == 256 and config.num_max_tokens_per_rank == 256 and
                            config.hidden == 5120 and config.num_topk == 6 and config.num_experts == 384 and
                            config.num_shared_experts == 1 and args.y.scalar_type() == torch::kBFloat16 and args.rms_weight == nullptr;
    const std::string_view wire_format(combine_format);
    bool grouped_quant = false, interleave_rows = false, batch_send = false;
    if (not send_replay and send_offset == 0 and (wire_format == "MxFp8" or wire_format == "MxFp8Optimized")) {
        const bool optimize_send = read_switch("DG_LL_COMBINE_OPTIMIZED_SEND", "1", true);
        // The grouped quantizer consumes four adjacent MX32 groups from one row.
        grouped_quant = config.hidden % (4 * mega_moe::layout::kCombineMxGroup) == 0 and
                        read_switch("DG_LL_COMBINE_GROUPED_QUANT", "1", optimize_send);
        interleave_rows = optimize_send and ep64_bs256 and wire_format == "MxFp8Optimized";
        batch_send = optimize_send and read_switch("DG_LL_COMBINE_BATCH_SEND", "1");
    }
    if (send_replay) {
        DJ_HOST_ASSERT(ep64_bs256,
                       "Send replay requires EP64, BS/capacity 256, H=5120, E=384, topk=6, shared=1 and BF16 output without RMSNorm");
        DJ_HOST_ASSERT(std::string_view(combine_format) == "BFloat16" or std::string_view(combine_format) == "MxFp8Optimized",
                       "Send replay requires BF16 or optimized MXFP8 combine");
        DJ_HOST_ASSERT(args.replay_routes != nullptr or runtime->get_dry_run(), "Send replay requires captured destination rows");
    }
    const auto sender_template_args = (interleave_rows or grouped_quant or batch_send or send_replay or send_offset != 0)
        ? std::format(", {}, {}, {}, {}, {}", send_offset, send_replay, interleave_rows, grouped_quant, batch_send) : "";
    const auto code = std::format(R"(
#include <deep_gemm/mega_moe.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::mega_moe_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, deep_gemm::mega_moe::layout::CombineWireFormat::{}, {}{}>);
}}

)",
        config.num_ranks, config.num_experts, config.num_shared_experts, config.num_max_tokens_per_rank,
        config.num_topk, config.hidden, config.intermediate_hidden,
        is_low_latency, workspace.num_max_progress_blocks,
        args.y.scalar_type() == torch::kFloat32 ? "float" : "bfloat16_t",
        args.rms_weight != nullptr, combine_format, args.timer != nullptr, sender_template_args);
    if (runtime->get_dry_run()) {
        jit->compile_without_load("mega_moe", code);
        return;
    }
    const auto kernel = jit->compile("mega_moe", code);

    const auto stream = get_current_npu_stream();
    const char* vector_timer = std::getenv("DG_LL_COMBINE_PROFILE_SYNC");
    const uint32_t trace_vector_completion =
        args.timer != nullptr and vector_timer != nullptr and std::string_view(vector_timer) == "1";
    // Replay and RMSNorm are mutually exclusive. Keep the launch ABI used by existing native extensions.
    const void* rms_weight_or_replay_routes = send_replay ? static_cast<const void*>(args.replay_routes) : args.rms_weight;
    jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores},
                args.y.data_ptr(), args.cumulative_local_expert_recv_stats, args.weights, args.num_tokens, args.activation_clamp,
                args.sym_buffer, rms_weight_or_replay_routes, args.rms_eps, args.timer, trace_vector_completion);
}

} // namespace deep_gemm
