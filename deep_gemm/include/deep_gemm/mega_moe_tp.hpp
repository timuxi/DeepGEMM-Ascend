#pragma once

#include <cstdint>

#include <deep_gemm/ascend.hpp>
#include <c_api/asc_simd.h>
#include <simt_api/device_functions.h>
#include <simt_api/common_functions.h>
#include <simt_api/math_functions.h>

namespace deep_gemm::mega_moe {

inline constexpr uint32_t kNumTPThreads = 512;

__simt_callee__ __aicore__ inline float decode_fp8_e4m3(uint32_t code) {
    const uint32_t sign = (code >> 7) & 1u;
    const uint32_t exponent = (code >> 3) & 0xFu;
    const uint32_t mantissa = code & 0x7u;
    if (exponent == 0) {
        const float value = static_cast<float>(mantissa) * (1.0f / 512.0f);
        return sign ? -value : value;
    }
    const uint32_t bits = (sign << 31) | ((exponent + 120u) << 23) | (mantissa << 20);
    return __uint_as_float(bits);
}

__simt_callee__ __aicore__ inline float decode_e8m0(uint32_t exponent) {
    if (exponent == 0)
        return __uint_as_float(0x00400000u);  // 2^-127
    if (exponent >= 255)
        return __uint_as_float(0x7f800000u);
    return __uint_as_float(exponent << 23);
}

__simt_callee__ __aicore__ inline float decode_fp4(uint32_t code) {
    float magnitude = 0.0f;
    switch (code & 0x7u) {
        case 0: magnitude = 0.0f; break;
        case 1: magnitude = 0.5f; break;
        case 2: magnitude = 1.0f; break;
        case 3: magnitude = 1.5f; break;
        case 4: magnitude = 2.0f; break;
        case 5: magnitude = 3.0f; break;
        case 6: magnitude = 4.0f; break;
        default: magnitude = 6.0f; break;
    }
    return (code & 0x8u) ? -magnitude : magnitude;
}

template <uint32_t kNumExperts, uint32_t kNumTopk, uint32_t kHidden, uint32_t kIntermediate>
__simt_vf__ __aicore__ __launch_bounds__(kNumTPThreads) inline void mega_moe_tp_token_vf(
    __gm__ const uint8_t* x,
    __gm__ const uint8_t* x_sf,
    __gm__ const int64_t* topk_idx,
    __gm__ const float* topk_weights,
    __gm__ const uint8_t* w1,
    __gm__ const uint8_t* w1_sf,
    __gm__ const uint8_t* w2,
    __gm__ const uint8_t* w2_sf,
    __gm__ float* y,
    uint32_t token_idx,
    float activation_clamp) {
    constexpr uint32_t kHiddenPacked = kHidden / 2;
    constexpr uint32_t kIntermediatePacked = kIntermediate / 2;
    constexpr uint32_t kHiddenBlocks = kHidden / 32;
    constexpr uint32_t kIntermediateBlocks = kIntermediate / 32;

    __ubuf__ float ub_x[kHidden];
    __ubuf__ float ub_u[kIntermediate];
    __ubuf__ float ub_y[kHidden];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint64_t token_offset = static_cast<uint64_t>(token_idx) * kHidden;
    const uint64_t token_sf_offset = static_cast<uint64_t>(token_idx) * kHiddenBlocks;

    for (uint32_t h = tid; h < kHidden; h += kNumTPThreads) {
        ub_x[h] = decode_fp8_e4m3(x[token_offset + h]) * decode_e8m0(x_sf[token_sf_offset + h / 32]);
        ub_y[h] = 0.0f;
    }
    asc_syncthreads();

    for (uint32_t slot = 0; slot < kNumTopk; ++slot) {
        const int64_t expert = topk_idx[static_cast<uint64_t>(token_idx) * kNumTopk + slot];
        if (expert < 0 or expert >= static_cast<int64_t>(kNumExperts))
            continue;
        const float route_weight = topk_weights[static_cast<uint64_t>(token_idx) * kNumTopk + slot];
        const uint32_t e = static_cast<uint32_t>(expert);

        const auto* w1_e = w1 + static_cast<uint64_t>(e) * (2 * kIntermediate) * kHiddenPacked;
        const auto* s1_e = w1_sf + static_cast<uint64_t>(e) * (2 * kIntermediate) * kHiddenBlocks;
        for (uint32_t i = tid; i < kIntermediate; i += kNumTPThreads) {
            const auto* wg = w1_e + static_cast<uint64_t>(i) * kHiddenPacked;
            const auto* wu = w1_e + static_cast<uint64_t>(kIntermediate + i) * kHiddenPacked;
            const auto* sg = s1_e + static_cast<uint64_t>(i) * kHiddenBlocks;
            const auto* su = s1_e + static_cast<uint64_t>(kIntermediate + i) * kHiddenBlocks;
            float gate = 0.0f;
            float up = 0.0f;
            for (uint32_t j = 0; j < kHidden; ++j) {
                const float x_value = ub_x[j];
                const uint32_t byte_g = wg[j >> 1];
                const uint32_t byte_u = wu[j >> 1];
                const uint32_t code_g = (j & 1u) ? (byte_g >> 4) : (byte_g & 0xFu);
                const uint32_t code_u = (j & 1u) ? (byte_u >> 4) : (byte_u & 0xFu);
                gate += x_value * decode_fp4(code_g) * decode_e8m0(sg[j >> 5]);
                up += x_value * decode_fp4(code_u) * decode_e8m0(su[j >> 5]);
            }
            if (gate > activation_clamp)
                gate = activation_clamp;
            if (up > activation_clamp)
                up = activation_clamp;
            if (up < -activation_clamp)
                up = -activation_clamp;
            ub_u[i] = gate / (1.0f + expf(-gate)) * up;
        }
        asc_syncthreads();

        const auto* w2_e = w2 + static_cast<uint64_t>(e) * kHidden * kIntermediatePacked;
        const auto* s2_e = w2_sf + static_cast<uint64_t>(e) * kHidden * kIntermediateBlocks;
        for (uint32_t h = tid; h < kHidden; h += kNumTPThreads) {
            const auto* wr = w2_e + static_cast<uint64_t>(h) * kIntermediatePacked;
            const auto* sr = s2_e + static_cast<uint64_t>(h) * kIntermediateBlocks;
            float acc = 0.0f;
            for (uint32_t i = 0; i < kIntermediate; ++i) {
                const uint32_t byte_w = wr[i >> 1];
                const uint32_t code = (i & 1u) ? (byte_w >> 4) : (byte_w & 0xFu);
                acc += ub_u[i] * decode_fp4(code) * decode_e8m0(sr[i >> 5]);
            }
            ub_y[h] += route_weight * acc;
        }
        asc_syncthreads();
    }

    for (uint32_t h = tid; h < kHidden; h += kNumTPThreads)
        y[token_offset + h] = ub_y[h];
}

template <uint32_t kNumExperts, uint32_t kNumTopk, uint32_t kHidden, uint32_t kIntermediate>
__global__ __mix__(1, 2) void mega_moe_tp_kernel(
    __gm__ const uint8_t* x,
    __gm__ const uint8_t* x_sf,
    __gm__ const int64_t* topk_idx,
    __gm__ const float* topk_weights,
    __gm__ const uint8_t* w1,
    __gm__ const uint8_t* w1_sf,
    __gm__ const uint8_t* w2,
    __gm__ const uint8_t* w2_sf,
    __gm__ float* y,
    uint32_t num_tokens,
    float activation_clamp) {
    asc_init();
    if ASCEND_IS_AIC
        return;

    const uint32_t aiv_idx = 2 * static_cast<uint32_t>(block_idx) + static_cast<uint32_t>(asc_get_sub_block_id());
    for (uint32_t token_idx = aiv_idx; token_idx < num_tokens; token_idx += 2 * kNumAICores) {
        asc_vf_call<mega_moe_tp_token_vf<kNumExperts, kNumTopk, kHidden, kIntermediate>>(
            dim3(kNumTPThreads, 1, 1), x, x_sf, topk_idx, topk_weights, w1, w1_sf, w2, w2_sf, y,
            token_idx, activation_clamp);
        asc_sync_pipe(PIPE_ALL);
    }
}

}  // namespace deep_gemm::mega_moe
