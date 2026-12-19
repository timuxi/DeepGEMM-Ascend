#pragma once

#include <format>

#include <torch/types.h>

#include <deep_gemm/layout/mega_moe.hpp>

#include "../jit/jit.hpp"

namespace deep_gemm {

struct MegaMoETPArgs {
    const mega_moe::layout::Workspace& workspace;
    const torch::Tensor& buffer;
    const torch::Tensor& y;
    mega_moe::layout::Weights weights;
    uint32_t num_tokens;
    float activation_clamp;
};

static void launch_mega_moe_tp(const MegaMoETPArgs& args) {
    const auto& config = args.workspace.config;
    const auto code = std::format(R"(
#include <deep_gemm/mega_moe.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::mega_moe_impl<{}, {}, {}, {}, {}, {}>);
}}

)",
        config.num_experts, config.num_max_tokens_per_rank, config.num_topk, config.hidden,
        config.intermediate_hidden, args.workspace.num_max_progress_blocks);
    if (runtime->get_dry_run()) {
        jit->compile_without_load("mega_moe_tp", code);
        return;
    }
    const auto kernel = jit->compile("mega_moe_tp", code);
    const auto stream = get_current_npu_stream();
    jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores},
                args.y.data_ptr(), args.buffer.data_ptr(), args.weights, args.num_tokens,
                args.activation_clamp);
}

}  // namespace deep_gemm
