#pragma once

#include <format>

#include <torch/types.h>

#include "../jit/jit.hpp"

namespace deep_gemm {

struct MegaMoETPArgs {
    const torch::Tensor& x;
    const torch::Tensor& x_sf;
    const torch::Tensor& topk_idx;
    const torch::Tensor& topk_weights;
    const torch::Tensor& l1_weights;
    const torch::Tensor& l1_scale;
    const torch::Tensor& l2_weights;
    const torch::Tensor& l2_scale;
    const torch::Tensor& y;
    uint32_t num_tokens;
    uint32_t num_experts;
    uint32_t num_topk;
    uint32_t hidden;
    uint32_t intermediate;
    float activation_clamp;
};

static void launch_mega_moe_tp(const MegaMoETPArgs& args) {
    const auto code = std::format(R"(
#include <deep_gemm/mega_moe_tp.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::mega_moe_tp_kernel<{}, {}, {}, {}>);
}}

)",
        args.num_experts, args.num_topk, args.hidden, args.intermediate);
    if (runtime->get_dry_run()) {
        jit->compile_without_load("mega_moe_tp", code);
        return;
    }
    const auto kernel = jit->compile("mega_moe_tp", code);
    const auto stream = get_current_npu_stream();
    jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores},
                args.x.data_ptr(), args.x_sf.data_ptr(), args.topk_idx.data_ptr(), args.topk_weights.data_ptr(),
                args.l1_weights.data_ptr(), args.l1_scale.data_ptr(), args.l2_weights.data_ptr(), args.l2_scale.data_ptr(),
                args.y.data_ptr(), args.num_tokens, args.activation_clamp);
}

}  // namespace deep_gemm
