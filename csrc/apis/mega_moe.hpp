#pragma once

#include <cmath>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

#include <deep_jit/utils/exception.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/torch.h>

#include "../jit_kernels/mega_moe_tp.hpp"

namespace deep_gemm::mega_moe {

namespace py = pybind11;

namespace {

constexpr int64_t kMXBlock = 32;

bool IsPackedFP4(at::ScalarType dtype) {
    return dtype == at::kByte or dtype == at::kChar;
}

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

struct WeightShape {
    int64_t experts;
    int64_t n;
    int64_t k;
};

WeightShape CheckWeight(const std::tuple<torch::Tensor, torch::Tensor>& weights,
                        const at::Device& device, const char* name) {
    const auto& [weight, scale] = weights;
    DJ_HOST_ASSERT(weight.device() == device, "{} weight must be on the same NPU device as x", name);
    DJ_HOST_ASSERT(weight.dim() == 3, "{} weight must be [E, N, K/2]", name);
    DJ_HOST_ASSERT(weight.is_contiguous(), "{} weight must be contiguous", name);
    DJ_HOST_ASSERT(IsPackedFP4(weight.scalar_type()), "{} weight must be packed FP4 int8/uint8", name);
    DJ_HOST_ASSERT(scale.device() == device, "{} scale must be on the same NPU device as x", name);
    const int64_t k = weight.size(2) * 2;
    return {weight.size(0), weight.size(1), k};
}

}  // namespace

static torch::Tensor mega_moe_tp_compute(
    const torch::Tensor& x,
    const torch::Tensor& x_sf,
    const torch::Tensor& topk_idx,
    const torch::Tensor& topk_weights,
    const std::tuple<torch::Tensor, torch::Tensor>& l1_weights_tuple,
    const std::tuple<torch::Tensor, torch::Tensor>& l2_weights_tuple,
    const std::optional<double>& activation_clamp_opt) {
    DJ_HOST_ASSERT(x.dim() == 2 and x.scalar_type() == at::kFloat8_e4m3fn and x.is_contiguous(),
                   "x must be contiguous FP8 E4M3 [T, H]");
    const auto device = x.device();
    DJ_HOST_ASSERT(device.type() == c10::DeviceType::PrivateUse1, "x must be on an NPU device");
    const int64_t num_tokens = x.size(0);
    const int64_t hidden = x.size(1);
    DJ_HOST_ASSERT(num_tokens > 0 and hidden > 0 and hidden % kMXBlock == 0, "invalid x shape");

    DJ_HOST_ASSERT(topk_idx.device() == device and topk_idx.scalar_type() == at::kLong and
                       topk_idx.is_contiguous() and topk_idx.dim() == 2 and topk_idx.size(0) == num_tokens,
                   "topk_idx must be contiguous int64 [T, K] on the same NPU");
    DJ_HOST_ASSERT(topk_weights.device() == device and topk_weights.scalar_type() == at::kFloat and
                       topk_weights.is_contiguous() and topk_weights.sizes() == topk_idx.sizes(),
                   "topk_weights must be contiguous FP32 [T, K] on the same NPU");
    const int64_t num_topk = topk_idx.size(1);
    DJ_HOST_ASSERT(num_topk > 0 and num_topk <= 32, "invalid topk");

    const auto l1 = CheckWeight(l1_weights_tuple, device, "l1_weights");
    const auto l2 = CheckWeight(l2_weights_tuple, device, "l2_weights");
    DJ_HOST_ASSERT(l1.experts > 0 and l1.experts == l2.experts, "l1/l2 expert counts must match");
    DJ_HOST_ASSERT(l1.k == hidden, "l1 weight K must equal hidden");
    DJ_HOST_ASSERT(l1.n % 2 == 0 and l2.n == hidden and l2.k * 2 == l1.n,
                   "l2 weight must be [E, H, intermediate_local] matching l1 [E, 2*intermediate_local, H]");
    const int64_t intermediate = l1.n / 2;
    DJ_HOST_ASSERT(intermediate > 0 and intermediate % kMXBlock == 0, "intermediate_local must be divisible by 32");
    DJ_HOST_ASSERT(hidden <= 8192 and intermediate <= 4096, "hidden/intermediate exceeds kernel UB budget");

    const auto& [l1_weight, l1_scale_in] = l1_weights_tuple;
    const auto& [l2_weight, l2_scale_in] = l2_weights_tuple;
    auto x_scale = NormalizeScale(x_sf, {num_tokens}, hidden, device, "x_sf");
    auto l1_scale = NormalizeScale(l1_scale_in, {l1.experts, l1.n}, l1.k, device, "l1_weights");
    auto l2_scale = NormalizeScale(l2_scale_in, {l2.experts, l2.n}, l2.k, device, "l2_weights");

    auto ids_cpu = topk_idx.to(at::kCPU).contiguous();
    const auto* ids = ids_cpu.data_ptr<int64_t>();
    for (int64_t i = 0; i < num_tokens * num_topk; ++i) {
        DJ_HOST_ASSERT(ids[i] == -1 or (ids[i] >= 0 and ids[i] < l1.experts),
                       "topk_idx values must be -1 or in [0, num_experts)");
    }

    float activation_clamp = std::numeric_limits<float>::infinity();
    if (activation_clamp_opt.has_value()) {
        DJ_HOST_ASSERT(std::isfinite(*activation_clamp_opt) and *activation_clamp_opt >= 0.0,
                       "activation_clamp must be finite and non-negative");
        activation_clamp = static_cast<float>(*activation_clamp_opt);
    }

    auto y = at::empty({num_tokens, hidden}, x.options().dtype(at::kFloat));
    launch_mega_moe_tp({
        .x = x,
        .x_sf = x_scale,
        .topk_idx = topk_idx,
        .topk_weights = topk_weights,
        .l1_weights = l1_weight,
        .l1_scale = l1_scale,
        .l2_weights = l2_weight,
        .l2_scale = l2_scale,
        .y = y,
        .num_tokens = static_cast<uint32_t>(num_tokens),
        .num_experts = static_cast<uint32_t>(l1.experts),
        .num_topk = static_cast<uint32_t>(num_topk),
        .hidden = static_cast<uint32_t>(hidden),
        .intermediate = static_cast<uint32_t>(intermediate),
        .activation_clamp = activation_clamp,
    });
    return y.to(at::kBFloat16);
}

static void register_apis(py::module_& m) {
    m.def("_mega_moe_tp_compute", &mega_moe_tp_compute,
          py::arg("x"), py::arg("x_sf"), py::arg("topk_idx"), py::arg("topk_weights"),
          py::arg("l1_weights"), py::arg("l2_weights"), py::arg("activation_clamp") = py::none());
}

}  // namespace deep_gemm::mega_moe
