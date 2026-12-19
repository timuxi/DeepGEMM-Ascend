#pragma once

#include <array>
#include <cmath>
#include <optional>
#include <tuple>
#include <vector>

#include <deep_jit/utils/exception.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/torch.h>

namespace deep_gemm::mega_moe {

namespace py = pybind11;

namespace {

constexpr int64_t kMXBlock = 32;

bool IsPackedFP4(at::ScalarType dtype) {
    return dtype == at::kByte or dtype == at::kChar;
}

// Normalize E8M0 scales to one byte per 32-element K block.
at::Tensor NormalizeScale(const at::Tensor& scale, at::IntArrayRef prefix, int64_t k,
                          const at::Device& device, const char* name) {
    DJ_HOST_ASSERT(scale.device() == device, "{} must be on the same NPU device as x", name);
    DJ_HOST_ASSERT(scale.is_contiguous(), "{} must be contiguous", name);
    DJ_HOST_ASSERT(k % kMXBlock == 0, "K must be divisible by 32");
    DJ_HOST_ASSERT(scale.dim() == prefix.size() + 1, "{} rank mismatch", name);
    for (int64_t i = 0; i < prefix.size(); ++i) {
        DJ_HOST_ASSERT(scale.size(i) == prefix[i], "{} prefix shape mismatch", name);
    }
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
        return scale.view(at::kByte).reshape(shape).contiguous();
    }
    if (scale.scalar_type() == at::kInt) {
        DJ_HOST_ASSERT(k % 128 == 0 and scale.size(-1) == k / 128,
                       "{} int32 scales must have shape [..., K/128]", name);
        return scale.view(at::kByte).reshape(shape).contiguous();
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
    DJ_HOST_ASSERT(weight.dim() == 3, "{} weight must be [E, N, K] or packed [E, N, K/2]", name);
    DJ_HOST_ASSERT(weight.is_contiguous(), "{} weight must be contiguous", name);
    const auto dtype = weight.scalar_type();
    DJ_HOST_ASSERT(IsPackedFP4(dtype) or dtype == at::kFloat8_e4m3fn,
                   "{} weight must be packed FP4 int8/uint8 or FP8 E4M3", name);
    const int64_t k = weight.size(2) * (IsPackedFP4(dtype) ? 2 : 1);
    return {weight.size(0), weight.size(1), k};
}

at::Tensor DequantWeight(const at::Tensor& weight, const at::Tensor& scale_bytes,
                         at::ScalarType output_dtype) {
    const int64_t n = weight.size(0);
    const int64_t k = weight.size(1) * (IsPackedFP4(weight.scalar_type()) ? 2 : 1);
    const int64_t num_blocks = k / kMXBlock;

    auto scale = at::exp2(scale_bytes.reshape({n, num_blocks}).to(at::kFloat) - 127.0);
    auto scale_expanded = scale.unsqueeze(-1).expand({n, num_blocks, kMXBlock}).reshape({n, k});

    at::Tensor values;
    if (IsPackedFP4(weight.scalar_type())) {
        static constexpr std::array<float, 16> kFP4Table{
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
        auto table = at::from_blob(const_cast<float*>(kFP4Table.data()), {16},
                                   at::TensorOptions().dtype(at::kFloat))
                         .clone()
                         .to(weight.device());
        auto bytes = weight.view(at::kByte);
        auto packed = bytes.to(at::kInt);
        auto low = at::bitwise_and(packed, 15).reshape({-1}).to(at::kLong);
        auto high = (packed / 16).reshape({-1}).to(at::kLong);
        values = at::stack({table.index_select(0, low), table.index_select(0, high)}, -1).reshape({n, k});
    } else {
        values = weight.to(at::kFloat);
    }
    return (values * scale_expanded).to(output_dtype).contiguous();
}

at::Tensor DequantInput(const at::Tensor& x, const at::Tensor& scale_bytes, int64_t hidden) {
    const int64_t tokens = x.size(0);
    auto values = x.to(at::kFloat);
    auto scale = at::exp2(scale_bytes.reshape({tokens, hidden / kMXBlock}).to(at::kFloat) - 127.0);
    auto scale_expanded = scale.unsqueeze(-1).expand({tokens, hidden / kMXBlock, kMXBlock}).reshape({tokens, hidden});
    return (values * scale_expanded).to(at::kBFloat16).contiguous();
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
    DJ_HOST_ASSERT(num_topk > 0, "topk_idx must be nonempty");

    const auto l1 = CheckWeight(l1_weights_tuple, device, "l1_weights");
    const auto l2 = CheckWeight(l2_weights_tuple, device, "l2_weights");
    DJ_HOST_ASSERT(l1.experts > 0 and l1.experts == l2.experts, "l1/l2 expert counts must match");
    DJ_HOST_ASSERT(l1.k == hidden, "l1 weight K must equal hidden");
    DJ_HOST_ASSERT(l1.n % 2 == 0 and l2.n == hidden and l2.k * 2 == l1.n,
                   "l2 weight must be [E, H, intermediate_local] matching l1 [E, 2*intermediate_local, H]");
    const int64_t intermediate = l1.n / 2;
    DJ_HOST_ASSERT(intermediate > 0 and intermediate % kMXBlock == 0, "intermediate_local must be divisible by 32");

    const auto [l1_weight, l1_scale_in] = l1_weights_tuple;
    const auto [l2_weight, l2_scale_in] = l2_weights_tuple;
    auto x_scale = NormalizeScale(x_sf, {num_tokens}, hidden, device, "x_sf");
    auto l1_scale = NormalizeScale(l1_scale_in, {l1.experts, l1.n}, l1.k, device, "l1_weights");
    auto l2_scale = NormalizeScale(l2_scale_in, {l2.experts, l2.n}, l2.k, device, "l2_weights");

    auto ids_cpu = topk_idx.to(at::kCPU).contiguous();
    auto weights_cpu = topk_weights.to(at::kCPU).contiguous();
    const auto* ids = ids_cpu.data_ptr<int64_t>();
    const auto* weights = weights_cpu.data_ptr<float>();
    const int64_t num_routes = num_tokens * num_topk;
    for (int64_t i = 0; i < num_routes; ++i) {
        DJ_HOST_ASSERT(ids[i] == -1 or (ids[i] >= 0 and ids[i] < l1.experts),
                       "topk_idx values must be -1 or in [0, num_experts)");
    }

    auto x_bf16 = DequantInput(x, x_scale, hidden);
    auto output = at::zeros({num_tokens, hidden}, x.options().dtype(at::kFloat));
    const auto index_options = at::TensorOptions().dtype(at::kLong).device(at::kCPU);
    const auto weight_options = at::TensorOptions().dtype(at::kFloat).device(at::kCPU);

    for (int64_t expert = 0; expert < l1.experts; ++expert) {
        std::vector<int64_t> rows;
        std::vector<float> route_weights;
        rows.reserve(num_routes);
        route_weights.reserve(num_routes);
        for (int64_t token = 0; token < num_tokens; ++token) {
            for (int64_t slot = 0; slot < num_topk; ++slot) {
                const int64_t route = token * num_topk + slot;
                if (ids[route] == expert) {
                    rows.push_back(token);
                    route_weights.push_back(weights[route]);
                }
            }
        }
        if (rows.empty()) {
            continue;
        }

        auto row_index = at::from_blob(rows.data(), {static_cast<int64_t>(rows.size())}, index_options)
                             .to(device, /*non_blocking=*/false);
        auto route_weight = at::from_blob(route_weights.data(), {static_cast<int64_t>(route_weights.size())},
                                          weight_options)
                                .to(device, /*non_blocking=*/false);

        auto x_rows = x_bf16.index_select(0, row_index);
        auto w1 = DequantWeight(l1_weight[expert], l1_scale[expert], at::kBFloat16);
        auto hidden_state = at::matmul(x_rows, w1.transpose(0, 1));
        auto gate = hidden_state.narrow(1, 0, intermediate);
        auto up = hidden_state.narrow(1, intermediate, intermediate);
        if (activation_clamp_opt.has_value()) {
            DJ_HOST_ASSERT(std::isfinite(*activation_clamp_opt) and *activation_clamp_opt >= 0.0,
                           "activation_clamp must be finite and non-negative");
            const auto clamp = static_cast<float>(*activation_clamp_opt);
            gate = at::clamp_max(gate, clamp);
            up = at::clamp(up, -clamp, clamp);
        }
        auto activated = at::silu(gate) * up;
        auto w2 = DequantWeight(l2_weight[expert], l2_scale[expert], at::kBFloat16);
        auto contribution = at::matmul(activated, w2.transpose(0, 1)).to(at::kFloat);
        contribution.mul_(route_weight.unsqueeze(1));
        output.index_add_(0, row_index, contribution);
    }
    return output.to(at::kBFloat16);
}

static void register_apis(py::module_& m) {
    m.def("_mega_moe_tp_compute", &mega_moe_tp_compute,
          py::arg("x"), py::arg("x_sf"), py::arg("topk_idx"), py::arg("topk_weights"),
          py::arg("l1_weights"), py::arg("l2_weights"), py::arg("activation_clamp") = py::none());
}

}  // namespace deep_gemm::mega_moe
