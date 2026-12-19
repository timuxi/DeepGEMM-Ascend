#pragma once

#include <cmath>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

#include <c10/core/DeviceGuard.h>
#include <deep_jit/utils/exception.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/torch.h>

#include <deep_gemm/layout/mega_moe.hpp>

#include "../jit_kernels/mega_moe_tp.hpp"

namespace deep_gemm::mega_moe {

namespace py = pybind11;

namespace {

constexpr int64_t kMXBlock = 32;

at::Tensor NormalizeScale(const at::Tensor& scale, at::IntArrayRef prefix, int64_t k,
                          const at::Device& device, const char* name) {
    DJ_HOST_ASSERT(scale.device() == device, "{} must be on the same NPU device as x", name);
    DJ_HOST_ASSERT(scale.is_contiguous(), "{} must be contiguous", name);
    DJ_HOST_ASSERT(k > 0 and k % kMXBlock == 0, "K must be divisible by 32");
    DJ_HOST_ASSERT(scale.dim() == static_cast<int64_t>(prefix.size()) + 1, "{} rank mismatch", name);
    for (int64_t i = 0; i < static_cast<int64_t>(prefix.size()); ++i)
        DJ_HOST_ASSERT(scale.size(i) == prefix[i], "{} shape mismatch", name);
    const int64_t scale_k = k / kMXBlock;
    auto shape = prefix.vec();
    shape.push_back(scale_k);
    if (scale.scalar_type() == at::kByte) {
        DJ_HOST_ASSERT(scale.size(-1) == scale_k, "{} must have shape [..., K/32]", name);
        return scale;
    }
    if (scale.scalar_type() == at::kShort) {
        DJ_HOST_ASSERT(k % 64 == 0 and scale.size(-1) == k / 64,
                       "{} int16 scales must have shape [..., K/64]", name);
        return scale.view(at::kByte).reshape(shape);
    }
    if (scale.scalar_type() == at::kInt) {
        DJ_HOST_ASSERT(k % 128 == 0 and scale.size(-1) == k / 128,
                       "{} int32 scales must have shape [..., K/128]", name);
        return scale.view(at::kByte).reshape(shape);
    }
    DJ_HOST_ASSERT(false, "{} scales must be uint8, packed int16 or packed int32 E8M0 bytes", name);
}

layout::LinearWeights CheckTransformedWeight(const std::tuple<at::Tensor, at::Tensor>& weights_tuple,
                                             int64_t num_experts, uint32_t num_n_blocks, uint32_t num_k,
                                             const at::Device& device, const char* name) {
    const auto& [weights, weights_sf] = weights_tuple;
    DJ_HOST_ASSERT(weights.device() == device and weights_sf.device() == device,
                   "{} must be on the same NPU device as x", name);
    DJ_HOST_ASSERT(weights.scalar_type() == at::kChar and weights.is_contiguous(),
                   "{} transformed weight must be contiguous int8", name);
    DJ_HOST_ASSERT(weights_sf.scalar_type() == at::kShort and weights_sf.is_contiguous(),
                   "{} transformed scale must be contiguous int16", name);
    const int64_t weight_shape[]{num_experts, num_n_blocks, layout::BLOCK_N, num_k / 2};
    const int64_t sf_shape[]{num_experts, num_n_blocks, num_k / MX_SF_DIVISOR, layout::BLOCK_N};
    DJ_HOST_ASSERT(weights.sizes() == at::IntArrayRef(weight_shape), "{} transformed weight shape mismatch", name);
    DJ_HOST_ASSERT(weights_sf.sizes() == at::IntArrayRef(sf_shape), "{} transformed scale shape mismatch", name);
    return {static_cast<const uint8_t*>(weights.data_ptr()), static_cast<const int16_t*>(weights_sf.data_ptr())};
}

}  // namespace

static at::Tensor mega_moe_tp_compute(
    const at::Tensor& x,
    const at::Tensor& x_sf,
    const at::Tensor& topk_idx,
    const at::Tensor& topk_weights,
    const std::tuple<at::Tensor, at::Tensor>& l1_weights_tuple,
    const std::tuple<at::Tensor, at::Tensor>& l2_weights_tuple,
    const std::optional<double>& activation_clamp_opt) {
    DJ_HOST_ASSERT(x.dim() == 2 and x.scalar_type() == at::kFloat8_e4m3fn and x.is_contiguous(),
                   "x must be contiguous FP8 E4M3 [T, H]");
    const auto device = x.device();
    DJ_HOST_ASSERT(device.type() == c10::DeviceType::PrivateUse1, "x must be on an NPU device");
    const int64_t num_tokens = x.size(0);
    const int64_t hidden = x.size(1);
    DJ_HOST_ASSERT(num_tokens > 0 and hidden > 0 and hidden % 32 == 0, "invalid x shape");
    DJ_HOST_ASSERT(topk_idx.device() == device and topk_idx.scalar_type() == at::kLong and topk_idx.is_contiguous() and
                       topk_idx.dim() == 2 and topk_idx.size(0) == num_tokens,
                   "topk_idx must be contiguous int64 [T, K] on the same NPU");
    DJ_HOST_ASSERT(topk_weights.device() == device and topk_weights.scalar_type() == at::kFloat and
                       topk_weights.is_contiguous() and topk_weights.sizes() == topk_idx.sizes(),
                   "topk_weights must be contiguous FP32 [T, K] on the same NPU");
    const int64_t num_topk = topk_idx.size(1);
    DJ_HOST_ASSERT(num_topk > 0 and num_topk <= 32, "invalid topk");

    const auto& [l1_weight, l1_sf] = l1_weights_tuple;
    const auto& [l2_weight, l2_sf] = l2_weights_tuple;
    DJ_HOST_ASSERT(l1_weight.dim() == 4 and l2_weight.dim() == 4, "weights must be transformed 4D tensors");
    const int64_t num_experts = l1_weight.size(0);
    const int64_t num_l1_n_blocks = l1_weight.size(1);
    const int64_t num_l2_n_blocks = l2_weight.size(1);
    const int64_t intermediate = l1_weight.size(2) * num_l1_n_blocks / 2;
    DJ_HOST_ASSERT(num_experts > 0 and num_experts <= layout::kNumMaxExperts, "invalid expert count");
    DJ_HOST_ASSERT(intermediate >= 512 and intermediate % layout::BLOCK_N == 0, "invalid intermediate_local");
    DJ_HOST_ASSERT(hidden % (layout::BLOCK_N * kNumLocalityDomains) == 0, "hidden must be divisible by 512");
    DJ_HOST_ASSERT(l1_weight.size(2) == layout::BLOCK_N and l2_weight.size(2) == layout::BLOCK_N,
                   "weights must use BLOCK_N transformed layout");
    DJ_HOST_ASSERT(l2_weight.size(0) == num_experts and l2_weight.size(3) * 2 == intermediate and
                       num_l2_n_blocks == hidden / layout::BLOCK_N and num_l1_n_blocks == intermediate / (layout::BLOCK_N / 2),
                   "weight shapes do not match");

    const auto l1 = CheckTransformedWeight(l1_weights_tuple, num_experts,
                                           static_cast<uint32_t>(num_l1_n_blocks),
                                           static_cast<uint32_t>(hidden), device, "l1_weights");
    const auto l2 = CheckTransformedWeight(l2_weights_tuple, num_experts,
                                           static_cast<uint32_t>(num_l2_n_blocks),
                                           static_cast<uint32_t>(intermediate), device, "l2_weights");
    (void)l1_sf;
    (void)l2_sf;

    auto x_scale = NormalizeScale(x_sf, {num_tokens}, hidden, device, "x_sf");

    auto ids_cpu = topk_idx.to(at::kCPU).contiguous();
    const auto* ids = ids_cpu.data_ptr<int64_t>();
    for (int64_t i = 0; i < num_tokens * num_topk; ++i)
        DJ_HOST_ASSERT(ids[i] == -1 or (ids[i] >= 0 and ids[i] < num_experts),
                       "topk_idx values must be -1 or in [0, num_experts)");

    float activation_clamp = std::numeric_limits<float>::infinity();
    if (activation_clamp_opt.has_value()) {
        DJ_HOST_ASSERT(std::isfinite(*activation_clamp_opt) and *activation_clamp_opt >= 0.0,
                       "activation_clamp must be finite and non-negative");
        activation_clamp = static_cast<float>(c10::BFloat16(*activation_clamp_opt));
    }

    const auto config = layout::Config{static_cast<uint32_t>(num_experts),
                                       static_cast<uint32_t>(num_tokens), static_cast<uint32_t>(num_topk),
                                       static_cast<uint32_t>(hidden), static_cast<uint32_t>(intermediate)};
    const layout::Workspace workspace{config, 0};
    auto buffer = at::zeros({static_cast<int64_t>(workspace.num_aligned_bytes)},
                            x.options().dtype(at::kByte));
    auto view = [&](uint64_t offset, at::IntArrayRef shape, at::ScalarType dtype) {
        const auto num_bytes = c10::multiply_integers(shape) * c10::elementSize(dtype);
        DJ_HOST_ASSERT(offset <= static_cast<uint64_t>(buffer.nbytes()) and
                           num_bytes <= static_cast<uint64_t>(buffer.nbytes()) - offset,
                       "workspace slice out of range");
        return at::from_blob(static_cast<uint8_t*>(buffer.data_ptr()) + offset, shape,
                             buffer.options().dtype(dtype));
    };

    view(workspace.input.acts.data.offset, {num_tokens, hidden}, at::kFloat8_e4m3fn).copy_(x);
    auto x_sf_i16 = x_scale.view(at::kShort).reshape({num_tokens, hidden / 64});
    view(workspace.input.acts.sf.offset, {num_tokens, hidden / 64}, at::kShort).copy_(x_sf_i16);
    view(workspace.input.topk_idx.offset, {num_tokens, num_topk}, at::kLong).copy_(topk_idx);
    view(workspace.input.topk_weights.offset, {num_tokens, num_topk}, at::kFloat).copy_(topk_weights);

    auto y = at::empty({num_tokens, hidden}, x.options().dtype(at::kBFloat16));
    launch_mega_moe_tp({
        .workspace = workspace,
        .buffer = buffer,
        .y = y,
        .weights = {l1, l2},
        .num_tokens = static_cast<uint32_t>(num_tokens),
        .activation_clamp = activation_clamp,
    });
    return y;
}

static void register_apis(py::module_& m) {
    m.def("_mega_moe_tp_compute", &mega_moe_tp_compute,
          py::arg("x"), py::arg("x_sf"), py::arg("topk_idx"), py::arg("topk_weights"),
          py::arg("l1_weights"), py::arg("l2_weights"), py::arg("activation_clamp") = py::none());
}

}  // namespace deep_gemm::mega_moe
