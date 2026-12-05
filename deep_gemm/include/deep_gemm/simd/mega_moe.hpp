#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/mega_moe.hpp>

#include <c_api/asc_simd.h>

namespace deep_gemm::mega_moe {

// The packed half starts midway through the destination row. Forward vector
// traversal consumes the source before its bytes are overwritten.
template <uint32_t H>
__simd_vf__ inline void expand_activation_row(__ubuf__ uint8_t* row) {
    constexpr uint32_t lanes = sizeof(vector_uint8_t);
    static_assert(H % lanes == 0);
    auto src = row + H / 2;
    auto dst = row;
    auto mask = asc_create_mask_b8(PAT_ALL);
    vector_uint8_t shift, nibble_mask, sign_mask, zero, half;
    asc_duplicate_scalar(reinterpret_cast<vector_uint16_t&>(shift), uint16_t{0x0400});
    asc_duplicate_scalar(nibble_mask, uint8_t{7});
    asc_duplicate_scalar(sign_mask, uint8_t{8});
    asc_duplicate_scalar(zero, uint8_t{0});
    asc_duplicate_scalar(half, uint8_t{0x30});
    for (uint32_t h = 0; h < H; h += lanes) {
        vector_uint8_t codes, mag, sign, value;
        vector_bool is_zero, is_half;
        asc_loadalign_upsample_postupdate(codes, src, lanes / 2);
        asc_shiftright(reinterpret_cast<vector_int8_t&>(codes), reinterpret_cast<vector_int8_t&>(codes), reinterpret_cast<vector_int8_t&>(shift), mask);
        asc_and(mag, codes, nibble_mask, mask);
        asc_and(sign, codes, sign_mask, mask);
        asc_shiftleft_scalar(sign, sign, 4, mask);
        asc_shiftleft_scalar(value, mag, 2, mask);
        asc_add_scalar(value, value, uint8_t{0x30}, mask);
        asc_eq_scalar(is_zero, mag, uint8_t{0}, mask);
        asc_eq_scalar(is_half, mag, uint8_t{1}, mask);
        asc_select(value, zero, value, is_zero);
        asc_select(value, half, value, is_half);
        asc_or(value, value, sign, mask);
        asc_storealign_postupdate(dst, value, lanes, mask);
    }
}

// Round to E2M1 with ties to the even code. All levels fit the FP8 cube carrier exactly.
__simd_callee__ __attribute__((always_inline)) inline void round_to_e2m1(vector_float& value, vector_bool active) {
    vector_float magnitude, bias, rounded;
    vector_uint32_t exponent, sign, mask;
    asc_abs(magnitude, value, active);
    asc_min_scalar(magnitude, magnitude, 6.0f, active);
    asc_max_scalar(bias, magnitude, 1.0f, active);
    asc_duplicate_scalar(mask, 0x7f800000u);
    asc_and(exponent, reinterpret_cast<vector_uint32_t&>(bias), mask, active);
    // At these biases FP32 spacing is 0.5, 1, or 2. Addition rounds
    // exactly to the nearest even E2M1 level, including transition ties.
    asc_add_scalar(reinterpret_cast<vector_uint32_t&>(bias), exponent, 22u << 23, active);
    asc_add(rounded, magnitude, bias, active);
    asc_sub(rounded, rounded, bias, active);
    asc_duplicate_scalar(mask, 0x80000000u);
    asc_and(sign, reinterpret_cast<vector_uint32_t&>(value), mask, active);
    asc_or(reinterpret_cast<vector_uint32_t&>(value),
           reinterpret_cast<vector_uint32_t&>(rounded), sign, active);
}

// Linear1 epilogue: SwiGLU and E2M1 quantization
template <bool kApplyRouteWeight, uint32_t STORE_BLOCK_M>
__simd_vf__ inline void vf_swiglu_quant(__ubuf__ bfloat16_t* input, __ubuf__ float8_e4m3_t* output,
                                        __ubuf__ int16_t* output_sf, __ubuf__ float* route_weights,
                                        uint32_t valid_m, float activation_clamp) {
    constexpr uint32_t kNumRowsPerIteration = 1;
    constexpr uint32_t kNumPairsPerRow = (layout::BLOCK_N / 2) / MX_SF_DIVISOR;
    constexpr uint32_t kNumPairs = kNumRowsPerIteration * kNumPairsPerRow;
    static_assert(layout::BLOCK_N == 256);

    const vector_bool group_mask_b32 = asc_create_mask_b32(PAT_VL32);
    const vector_bool pair_mask_b32 = asc_create_mask_b32(PAT_VL64);
    const auto high_group_mask_b32 = asc_not(group_mask_b32, pair_mask_b32);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    vector_int32_t arange_b32;
    vector_uint32_t high_group_idx;
    asc_arange(arange_b32, 0);
    asc_add_scalar(high_group_idx, reinterpret_cast<vector_uint32_t&>(arange_b32), MX_SF_DIVISOR / 2, group_mask_b32);
    vector_uint32_t exponent_mask, inv_scale_bias;
    asc_duplicate_scalar(exponent_mask, 0x7f800000u);
    asc_duplicate_scalar(inv_scale_bias, 0x7f000000u);  // (2 * 127) << 23

    auto gate_ptr = input;
    auto up_ptr = input + layout::BLOCK_N / 2;
    auto output_ptr = reinterpret_cast<__ubuf__ uint8_t*>(output);

    for (uint32_t m_idx = 0; m_idx < valid_m; m_idx += kNumRowsPerIteration) {
        // Load gate/up as FP32
        vector_float gate[kNumPairs], up[kNumPairs], value[kNumPairs];
        #pragma unroll
        for (uint32_t m_offset = 0; m_offset < kNumRowsPerIteration; ++ m_offset) {
            const uint32_t pair_idx = m_offset * kNumPairsPerRow;
            vector_bfloat16_t gate_bf16, up_bf16;
            asc_loadalign_postupdate(gate_bf16, gate_ptr, layout::BLOCK_N);
            asc_loadalign_postupdate(up_bf16, up_ptr, layout::BLOCK_N);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(gate[pair_idx]),
                      reinterpret_cast<vector_bfloat16_t&>(gate[pair_idx + 1]), zero_bf16, gate_bf16);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(up[pair_idx]),
                      reinterpret_cast<vector_bfloat16_t&>(up[pair_idx + 1]), zero_bf16, up_bf16);
        }

        // Load route weights; odd tails use the allocated padding row
        vector_float route_weight[kNumRowsPerIteration];
        if constexpr (kApplyRouteWeight) {
            asc_loadalign_brc_postupdate(route_weight[0], route_weights, 1);

        }

        // Clamp gate above and up on both sides
        #pragma unroll
        for (uint32_t pair_idx = 0; pair_idx < kNumPairs; ++ pair_idx) {
            asc_min_scalar(gate[pair_idx], gate[pair_idx], activation_clamp, pair_mask_b32);
            asc_min_scalar(up[pair_idx], up[pair_idx], activation_clamp, pair_mask_b32);
            asc_max_scalar(up[pair_idx], up[pair_idx], -activation_clamp, pair_mask_b32);
            asc_exp_sub(value[pair_idx], reinterpret_cast<vector_float&>(zero_bf16), gate[pair_idx], pair_mask_b32);
        }

        // SwiGLU: gate * up / (1 + exp(-gate))
        #pragma unroll
        for (uint32_t pair_idx = 0; pair_idx < kNumPairs; ++ pair_idx) {
            asc_add_scalar(value[pair_idx], value[pair_idx], 1.0f, pair_mask_b32);
            asc_div(value[pair_idx], gate[pair_idx], value[pair_idx], pair_mask_b32);
            asc_mul(value[pair_idx], value[pair_idx], up[pair_idx], pair_mask_b32);
            if constexpr (kApplyRouteWeight)
                asc_mul(value[pair_idx], value[pair_idx], route_weight[pair_idx / kNumPairsPerRow], pair_mask_b32);
        }

        // Reduce amax for both 32-channel groups in each SF pair
        #pragma unroll
        for (uint32_t pair_idx = 0; pair_idx < kNumPairs; ++ pair_idx) {
            const uint32_t m_offset = pair_idx / kNumPairsPerRow;
            const uint32_t sf_pair_idx = pair_idx % kNumPairsPerRow;
            vector_uint32_t bits[2];
            asc_abs(reinterpret_cast<vector_float&>(bits[0]), value[pair_idx], pair_mask_b32);
            asc_reduce_max(bits[1], bits[0], high_group_mask_b32);
            asc_reduce_max(bits[0], bits[0], group_mask_b32);
            asc_duplicate(bits[0], bits[0], pair_mask_b32);
            asc_duplicate(bits[1], bits[1], pair_mask_b32);

            asc_select(bits[0], bits[0], bits[1], group_mask_b32);
            vector_uint32_t inv_scale_bits;
            vector_bool finite;
            if constexpr (kApplyRouteWeight) {
                // DynamicMxQuantV3 scaleAlg=2 uses the rounded FP32 reciprocal product.
                vector_bool zero_peak, normal;
                vector_uint32_t ratio, rounded, zero, nan_recip;
                asc_lt_scalar(finite, bits[0], 0x7f800000u, pair_mask_b32);
                asc_eq_scalar(zero_peak, bits[0], 0u, pair_mask_b32);
                asc_mul_scalar(reinterpret_cast<vector_float&>(ratio), reinterpret_cast<vector_float&>(bits[0]),
                               1.0f / 7.25f, pair_mask_b32);
                asc_ge_scalar(normal, ratio, 0x00800000u, pair_mask_b32);
                asc_add_scalar(rounded, ratio, 0x007fffffu, pair_mask_b32);
                asc_and(rounded, rounded, exponent_mask, pair_mask_b32);
                asc_duplicate_scalar(zero, 0u);
                asc_select(bits[0], rounded, zero, normal);
                asc_select(bits[0], bits[0], exponent_mask, finite);
                asc_sub(inv_scale_bits, inv_scale_bias, bits[0], pair_mask_b32);
                asc_duplicate_scalar(nan_recip, 0x7f810000u);
                asc_select(inv_scale_bits, inv_scale_bits, nan_recip, finite);
                asc_select(inv_scale_bits, zero, inv_scale_bits, zero_peak);
            } else {
                asc_max_scalar(bits[0], bits[0], 0x38d1b717u, pair_mask_b32);
                asc_add_scalar(bits[0], bits[0], 0x003fffffu, pair_mask_b32);
                asc_and(bits[0], bits[0], exponent_mask, pair_mask_b32);
                asc_add_scalar(reinterpret_cast<vector_int32_t&>(bits[0]),
                               reinterpret_cast<vector_int32_t&>(bits[0]), -0x01000000, pair_mask_b32);
                asc_min_scalar(bits[0], bits[0], 0x7f000000u, pair_mask_b32);
                asc_sub(inv_scale_bits, inv_scale_bias, bits[0], pair_mask_b32);
            }
            asc_mul(value[pair_idx], value[pair_idx], reinterpret_cast<vector_float&>(inv_scale_bits), pair_mask_b32);

            round_to_e2m1(value[pair_idx], pair_mask_b32);
            if constexpr (kApplyRouteWeight) {
                vector_float mag;
                vector_uint32_t code, sign, one, zero;
                vector_bool half, is_zero;
                asc_abs(mag, value[pair_idx], pair_mask_b32);
                asc_eq_scalar(half, mag, 0.5f, pair_mask_b32);
                asc_eq_scalar(is_zero, mag, 0.0f, pair_mask_b32);
                asc_shiftright_scalar(code, reinterpret_cast<vector_uint32_t&>(mag), 22, pair_mask_b32);
                asc_add_scalar(code, code, uint32_t(-252), pair_mask_b32);
                asc_duplicate_scalar(one, 1u);
                asc_duplicate_scalar(zero, 0u);
                asc_select(code, one, code, half);
                asc_select(code, zero, code, is_zero);
                asc_shiftright_scalar(sign, reinterpret_cast<vector_uint32_t&>(value[pair_idx]), 31, pair_mask_b32);
                asc_shiftleft_scalar(sign, sign, 3, pair_mask_b32);
                asc_or(code, code, sign, pair_mask_b32);
                asc_select(code, code, zero, finite);
                asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(output_ptr), code, pair_mask_b32);
            } else {
                vector_fp8_e4m3fn_t value_fp8;
                asc_float2e4m3_rn_sat(value_fp8, value[pair_idx], pair_mask_b32, ASC_DISPERSE_FIRST_QUARTER);
                asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(output_ptr),
                                            reinterpret_cast<vector_uint32_t&>(value_fp8), pair_mask_b32);
            }
            output_ptr += MX_SF_DIVISOR;

            // Pack both group scales into int16 entries indexed by SF pair and row
            asc_shiftright_scalar(bits[0], bits[0], 23, pair_mask_b32);
            asc_gather(bits[1], bits[0], high_group_idx);
            vector_uint8_t packed_sf_half, unused_sf_half;
            asc_intlv(packed_sf_half, unused_sf_half, reinterpret_cast<vector_uint8_t&>(bits[0]),
                      reinterpret_cast<vector_uint8_t&>(bits[1]));
            asc_storealign_1st(output_sf + sf_pair_idx * STORE_BLOCK_M,
                               reinterpret_cast<vector_int16_t&>(packed_sf_half), m_idx + m_offset);
        }
    }
}

__simd_vf__ inline void pack_routed_rows(__ubuf__ uint8_t* data, uint32_t rows) {
    constexpr uint32_t cols = layout::BLOCK_N / 2;
    static_assert(cols == 128);
    const auto mask = asc_create_mask_b16(PAT_VL64);
    for (uint32_t m = 0; m < rows; ++m) {
        vector_uint16_t pairs, high;
        asc_loadalign(pairs, reinterpret_cast<__ubuf__ uint16_t*>(data + m * cols));
        asc_shiftright_scalar(high, pairs, 4, mask);
        asc_or(pairs, pairs, high, mask);
        asc_storealign_pack(reinterpret_cast<__ubuf__ uint16_t*>(data + m * (cols / 2)), pairs, mask);
    }
}

template <typename rmsnorm_type>
__simd_callee__ inline void load_as_float(vector_float& value, __ubuf__ rmsnorm_type* ptr) {
    static_assert(std::is_same_v<rmsnorm_type, float> or std::is_same_v<rmsnorm_type, bfloat16_t>);
    if constexpr (std::is_same_v<rmsnorm_type, float>)
        asc_loadalign(value, ptr);
    else {
        asc_loadalign_unpack(reinterpret_cast<vector_bfloat16_t&>(value), ptr);
        asc_bfloat162float(value, reinterpret_cast<vector_bfloat16_t&>(value), asc_create_mask_b16(PAT_ALL), ASC_POSITION_EVEN);
    }
}

// E4M3 combine uses an E8M0 scale for each 32-channel group. The shared
// exponent is the maximum BF16 exponent minus E4M3 emax, as in ops-transformer.
template <uint32_t kHidden, bool kInPlace = false, bool kGroupedQuant = false>
__simd_vf__ inline void vf_quantize_combine_row(__ubuf__ bfloat16_t* input, __ubuf__ uint8_t* output,
                                                __ubuf__ uint8_t* scale_scratch = nullptr) {
    constexpr uint32_t kGroup = layout::kCombineMxGroup;
    constexpr uint32_t kPair = 2 * kGroup;
    static_assert(kHidden % kPair == 0);
    static_assert(not kInPlace or layout::supports_inplace_combine(kHidden));
    static_assert(not kGroupedQuant or (kHidden % (2 * kPair) == 0 and kGroup == 32 and sizeof(vector_uint16_t) == 256));
    // In-place payload stores trail the input reader. Scales need a separate
    // destination until every BF16 channel has been consumed.
    const auto scale_output = kInPlace ? scale_scratch : output + kHidden;
    const auto low_group = asc_create_mask_b32(PAT_VL32);
    const auto full = asc_create_mask_b32(PAT_VL64);
    const auto high_group = asc_not(low_group, full);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    vector_int32_t lane;
    vector_uint32_t high_lane, exponent_mask, inverse_bias, zero, fp32_nan;
    asc_arange(lane, 0);
    asc_add_scalar(high_lane, reinterpret_cast<vector_uint32_t&>(lane), kGroup, low_group);
    asc_duplicate_scalar(exponent_mask, 0x7f800000u);
    asc_duplicate_scalar(inverse_bias, 0x7f000000u);  // Two FP32 exponent biases.
    asc_duplicate_scalar(zero, 0u);
    asc_duplicate_scalar(fp32_nan, 0x7fc00000u);
    const auto encode_scale = [&](vector_uint32_t amax, vector_uint32_t& scale, vector_uint32_t& reciprocal) __simd_callee__ {
        asc_max_scalar(scale, amax, 0x04000000u, full);
        asc_add_scalar(reinterpret_cast<vector_int32_t&>(scale),
                       reinterpret_cast<vector_int32_t&>(scale), -0x04000000, full);
        asc_sub(reciprocal, inverse_bias, scale, full);
        const auto nonfinite = asc_eq(amax, exponent_mask, full);
        asc_select(scale, exponent_mask, scale, nonfinite);
        asc_select(reciprocal, zero, reciprocal, asc_eq(amax, zero, full));
        asc_select(reciprocal, fp32_nan, reciprocal, nonfinite);
    };
    vector_uint16_t bf16_exponent_mask;
    vector_uint32_t group_indices[2];
    if constexpr (kGroupedQuant) {
        asc_duplicate_scalar(bf16_exponent_mask, uint16_t(0x7f80));
        asc_shiftright_scalar(group_indices[0], reinterpret_cast<vector_uint32_t&>(lane), 5, full);
        asc_add_scalar(group_indices[1], group_indices[0], 2u, full);
    }
    if constexpr (kHidden / kGroup % kDataBlockBytes != 0) {
        vector_uint8_t zeros;
        asc_duplicate_scalar(zeros, uint8_t{0});
        asc_storealign(scale_output + (kHidden / kGroup / kDataBlockBytes) * kDataBlockBytes,
                       zeros, asc_create_mask_b8(PAT_VL32));
    }

    for (uint32_t base = 0; base < kHidden; base += 2 * kPair) {
        vector_bfloat16_t bf16;
        vector_float values[2];
        if constexpr (kInPlace)
            asc_loadalign_postupdate(bf16, input, 2 * kPair);
        else
            asc_loadalign(bf16, input + base);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(values[0]),
                  reinterpret_cast<vector_bfloat16_t&>(values[1]), zero_bf16, bf16);
        vector_uint32_t group_reciprocals;
        if constexpr (kGroupedQuant) {
            // A 32-byte datablock holds 16 BF16 channels. Pair adjacent datablock
            // maxima to form four MX32 exponents in the low lanes, in wire order.
            const auto full_b16 = asc_create_mask_b16(PAT_ALL);
            vector_uint16_t half_max, even, odd;
            asc_and(half_max, reinterpret_cast<vector_uint16_t&>(bf16), bf16_exponent_mask, full_b16);
            asc_reduce_max_datablock(half_max, half_max, full_b16);
            asc_deintlv(even, odd, half_max, half_max);
            asc_max(even, even, odd, full_b16);
            vector_uint32_t amax, unused, scale;
            asc_intlv(reinterpret_cast<vector_uint16_t&>(amax), reinterpret_cast<vector_uint16_t&>(unused),
                      reinterpret_cast<vector_uint16_t&>(zero_bf16), even);
            encode_scale(amax, scale, group_reciprocals);

            vector_uint16_t codes16;
            vector_uint8_t codes8;
            asc_shiftright_scalar(scale, scale, 23, full);
            asc_pack_to_low(codes16, scale);
            asc_pack_to_low(codes8, codes16);
            asc_storealign_1st(reinterpret_cast<__ubuf__ uint32_t*>(scale_output),
                               reinterpret_cast<vector_uint32_t&>(codes8), base / (2 * kPair));
        }
        #pragma unroll
        for (uint32_t pair = 0; pair < 2; ++ pair) {
            vector_uint32_t scale, reciprocal;
            if constexpr (kGroupedQuant) {
                asc_gather(reciprocal, group_reciprocals, group_indices[pair]);
            } else {
                vector_uint32_t amax, high;
                asc_abs(reinterpret_cast<vector_float&>(amax), values[pair], full);
                asc_and(amax, amax, exponent_mask, full);
                asc_reduce_max(high, amax, high_group);
                asc_reduce_max(amax, amax, low_group);
                asc_duplicate(amax, amax, full);
                asc_duplicate(high, high, full);
                asc_select(amax, amax, high, low_group);
                encode_scale(amax, scale, reciprocal);
            }
            asc_mul(values[pair], values[pair], reinterpret_cast<vector_float&>(reciprocal), full);
            // Clip the finite E4M3 range before casting: the next encoding is NaN.
            constexpr float kE4M3Max = 448.0f;
            asc_max_scalar(values[pair], values[pair], -kE4M3Max, full);
            asc_min_scalar(values[pair], values[pair], kE4M3Max, full);

            vector_fp8_e4m3fn_t packed;
            asc_float2e4m3_rn_sat(packed, values[pair], full, ASC_DISPERSE_FIRST_QUARTER);
            const uint32_t channel = base + pair * kPair;
            asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(output + channel),
                                        reinterpret_cast<vector_uint32_t&>(packed), full);
            if constexpr (not kGroupedQuant) {
                asc_shiftright_scalar(scale, scale, 23, full);
                vector_uint32_t high;
                asc_gather(high, scale, high_lane);
                vector_uint8_t scale_pair, unused;
                asc_intlv(scale_pair, unused, reinterpret_cast<vector_uint8_t&>(scale),
                          reinterpret_cast<vector_uint8_t&>(high));
                asc_storealign_1st(reinterpret_cast<__ubuf__ uint16_t*>(scale_output),
                                   reinterpret_cast<vector_uint16_t&>(scale_pair), channel / kPair);
            }
        }
    }
    if constexpr (kInPlace) {
        asc_mem_bar(VST_VLD);
        vector_uint16_t scales;
        asc_loadalign(scales, reinterpret_cast<__ubuf__ uint16_t*>(scale_output));
        uint32_t words = aligned(kHidden / kGroup, kDataBlockBytes) / sizeof(uint16_t);
        asc_storealign(reinterpret_cast<__ubuf__ uint16_t*>(output + kHidden), scales, asc_update_mask_b16(words));
    }
}

__simd_callee__ inline void load_combine_mxfp8(vector_float& value, __ubuf__ uint8_t* payload,
                                             __ubuf__ uint8_t* scales, uint32_t scale_index, vector_bool mask) {
    const auto lower = asc_create_mask_b32(PAT_VL32);
    constexpr uint32_t kScalesPerVector = sizeof(vector_uint32_t);
    vector_uint32_t scale_window, packed, index;
    asc_loadalign(scale_window, reinterpret_cast<__ubuf__ uint32_t*>(
        scales + scale_index / kScalesPerVector * kScalesPerVector));
    asc_duplicate_scalar(index, scale_index % kScalesPerVector / sizeof(uint32_t));
    asc_gather(packed, scale_window, index);
    if (scale_index % sizeof(uint32_t) != 0)
        asc_shiftright_scalar(packed, packed, 16, mask);
    vector_uint32_t lo, hi, byte_mask, zero, min_scale, fp32_nan;
    asc_duplicate_scalar(byte_mask, 255u);
    asc_duplicate_scalar(zero, 0u);
    asc_duplicate_scalar(min_scale, 0x00400000u);  // E8M0 code 0 is 2^-127.
    asc_duplicate_scalar(fp32_nan, 0x7fc00000u);   // E8M0 code 255 is NaN.
    asc_and(lo, packed, byte_mask, mask);
    asc_shiftright_scalar(hi, packed, 8, mask);
    asc_and(hi, hi, byte_mask, mask);
    asc_select(lo, lo, hi, lower);
    const auto min_exponent = asc_eq(lo, zero, mask);
    const auto nan_exponent = asc_eq(lo, byte_mask, mask);
    asc_shiftleft_scalar(lo, lo, 23, mask);
    asc_select(lo, min_scale, lo, min_exponent);
    asc_select(lo, fp32_nan, lo, nan_exponent);

    vector_fp8_e4m3fn_t data;
    asc_loadalign_unpack4(data, reinterpret_cast<__ubuf__ fp8_e4m3fn_t*>(payload));
    asc_e4m32float(value, data, mask, ASC_DISPERSE_FIRST_QUARTER);
    asc_mul(value, value, reinterpret_cast<vector_float&>(lo), mask);
}

// Each reverse tile reuses one expanded scale window per route.
// The first row becomes the BF16 output after its inputs have been consumed.
template <uint32_t kHidden, bool kHasShared>
__simd_vf__ inline void vf_combine_reduce_mxfp8(__ubuf__ bfloat16_t* inputs,
                                              __ubuf__ uint8_t* first_row_scales,
                                              uint32_t num_inputs) {
    static_assert(layout::supports_inplace_combine(kHidden));
    constexpr uint32_t kChannels = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    constexpr uint32_t kLanes = sizeof(vector_float) / sizeof(float);
    constexpr uint32_t kGroupsPerHalf = kLanes / layout::kCombineMxGroup;
    const auto full = asc_create_mask_b32(PAT_ALL);
    const uint32_t routed = num_inputs - kHasShared;
    if (routed != 0) {
        vector_uint16_t scales;
        asc_loadalign(scales, reinterpret_cast<__ubuf__ uint16_t*>(inputs + kHidden / 2));
        uint32_t words = kHidden / layout::kCombineMxGroup / sizeof(uint16_t);
        asc_storealign(reinterpret_cast<__ubuf__ uint16_t*>(first_row_scales), scales, asc_update_mask_b16(words));
        asc_mem_bar(VST_VLD);
    }
    vector_uint32_t groups, zero, invalid_code, min_exponent, nan;
    vector_bfloat16_t zero_bf16;
    asc_arange(reinterpret_cast<vector_int32_t&>(groups), 0);
    asc_shiftright_scalar(groups, groups, 5, full);
    asc_duplicate_scalar(zero, 0u);
    asc_duplicate_scalar(invalid_code, 255u);
    asc_duplicate_scalar(min_exponent, 0x00400000u);
    asc_duplicate_scalar(nan, 0x7fc00000u);
    asc_duplicate_scalar(zero_bf16, 0);
    constexpr uint32_t kVectors = kHidden % (2 * kChannels) == 0 ? 4 : 2;
    constexpr uint32_t kStep = kVectors * kLanes;
    // One scale window serves all vectors in a tile. Descending stores keep row 0 in place.
    for (uint32_t end = kHidden; end > 0; end -= kStep) {
        const uint32_t channel = end - kStep;
        const uint32_t group = channel / layout::kCombineMxGroup;
        const uint32_t group_in_window = group % kLanes;
        vector_uint32_t indices[kVectors];
        vector_float sums[kVectors];
        #pragma unroll
        for (uint32_t v = 0; v < kVectors; ++v) {
            asc_add_scalar(indices[v], groups, group_in_window + v * kGroupsPerHalf, full);
            asc_duplicate_scalar(sums[v], 0.0f);
        }
        for (uint32_t route = 0; route < routed; ++route) {
            const auto row = reinterpret_cast<__ubuf__ uint8_t*>(inputs + route * kHidden);
            const auto scales = (route == 0 ? first_row_scales : row + kHidden) + group - group_in_window;
            vector_uint8_t raw_scales;
            vector_uint32_t expanded;
            asc_loadalign_unpack4(raw_scales, scales);
            asc_uint82uint32(expanded, raw_scales, full, ASC_DISPERSE_FIRST_QUARTER);
            const auto is_zero = asc_eq(expanded, zero, full);
            const auto is_invalid = asc_eq(expanded, invalid_code, full);
            asc_shiftleft_scalar(expanded, expanded, 23, full);
            asc_select(expanded, min_exponent, expanded, is_zero);
            asc_select(expanded, nan, expanded, is_invalid);
            #pragma unroll
            for (uint32_t v = 0; v < kVectors; ++v) {
                vector_uint32_t scale;
                vector_fp8_e4m3fn_t packed;
                vector_float value;
                asc_gather(scale, expanded, indices[v]);
                asc_loadalign_unpack4(packed, reinterpret_cast<__ubuf__ fp8_e4m3fn_t*>(row + channel + v * kLanes));
                asc_e4m32float(value, packed, full, ASC_DISPERSE_FIRST_QUARTER);
                asc_mul(value, value, reinterpret_cast<vector_float&>(scale), full);
                asc_add(sums[v], sums[v], value, full);
            }
        }
        if constexpr (kHasShared) {
            #pragma unroll
            for (uint32_t v = 0; v < kVectors; v += 2) {
                vector_bfloat16_t shared;
                vector_float lo, hi;
                asc_loadalign(shared, inputs + routed * kHidden + channel + v * kLanes);
                asc_intlv(reinterpret_cast<vector_bfloat16_t&>(lo), reinterpret_cast<vector_bfloat16_t&>(hi), zero_bf16, shared);
                asc_add(sums[v], sums[v], lo, full);
                asc_add(sums[v + 1], sums[v + 1], hi, full);
            }
        }
        #pragma unroll
        for (uint32_t v = 0; v < kVectors; ++v) {
            vector_bfloat16_t out;
            asc_float2bfloat16_rn(out, sums[v], full, ASC_POSITION_EVEN);
            asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(inputs + channel + v * kLanes),
                                reinterpret_cast<vector_float&>(out), full);
        }
    }
}

// Accumulate in route order. Shared expert rows always use the existing BF16 slot.
template <bool kRMSNorm, bool kPackedFp8, bool kHasShared, typename rmsnorm_type>
__simd_vf__ inline void vf_combine_reduce(__ubuf__ bfloat16_t* inputs, __ubuf__ rmsnorm_type* output,
                                          uint32_t num_inputs, uint32_t num_channels, __ubuf__ float* row_square_sum,
                                          bool is_first_chunk, uint32_t scale_offset) {
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    auto output_ptr = output;

    vector_float square_sum;
    if constexpr (kRMSNorm) {
        if (is_first_chunk)
            asc_duplicate_scalar(square_sum, 0.0f);
        else
            asc_loadalign(square_sum, row_square_sum);
    }

    for (uint32_t channel_idx = 0; channel_idx < num_channels; channel_idx += kNumChannelsPerVector) {
        vector_float sum0, sum1;
        asc_duplicate_scalar(sum0, 0.0f);
        asc_duplicate_scalar(sum1, 0.0f);
        auto input_ptr = inputs + channel_idx;
        for (uint32_t input_idx = 0; input_idx < num_inputs; ++ input_idx) {
            vector_float value0, value1;
            if (kPackedFp8 and input_idx < num_inputs - kHasShared) {
                const auto row = reinterpret_cast<__ubuf__ uint8_t*>(input_ptr - channel_idx);
                const auto data = row + channel_idx;
                const auto scales = row + num_channels;
                const uint32_t scale_index = scale_offset + channel_idx / layout::kCombineMxGroup;
                constexpr uint32_t kVec = kNumChannelsPerVector / 2;
                load_combine_mxfp8(value0, data, scales, scale_index, mask_b32);
                load_combine_mxfp8(value1, data + kVec, scales, scale_index + kVec / layout::kCombineMxGroup, mask_b32);
                input_ptr += num_channels;
            } else {
                vector_bfloat16_t value;
                asc_loadalign_postupdate(value, input_ptr, num_channels);
                asc_intlv(reinterpret_cast<vector_bfloat16_t&>(value0),
                          reinterpret_cast<vector_bfloat16_t&>(value1), zero_bf16, value);
            }
            asc_add(sum0, sum0, value0, mask_b32);
            asc_add(sum1, sum1, value1, mask_b32);
        }

        // Store output; RMS uses the rounded BF16 values
        if constexpr (std::is_same_v<rmsnorm_type, bfloat16_t>) {
            vector_bfloat16_t output0, output1;
            asc_float2bfloat16_rn(output0, sum0, mask_b32, ASC_POSITION_EVEN);
            asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(output_ptr), reinterpret_cast<vector_float&>(output0), mask_b32);
            output_ptr += kNumChannelsPerVector / 2;
            asc_float2bfloat16_rn(output1, sum1, mask_b32, ASC_POSITION_EVEN);
            asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(output_ptr), reinterpret_cast<vector_float&>(output1), mask_b32);
            output_ptr += kNumChannelsPerVector / 2;
            if constexpr (kRMSNorm) {
                asc_bfloat162float(sum0, output0, mask_b16, ASC_POSITION_EVEN);
                asc_bfloat162float(sum1, output1, mask_b16, ASC_POSITION_EVEN);
            }
        } else {
            asc_storealign_postupdate(output_ptr, sum0, kNumChannelsPerVector / 2, mask_b32);
            asc_storealign_postupdate(output_ptr, sum1, kNumChannelsPerVector / 2, mask_b32);
        }

        // Accumulate square sums in ascending 64-channel order
        if constexpr (kRMSNorm) {
            asc_mul(sum0, sum0, sum0, mask_b32);
            asc_add(square_sum, square_sum, sum0, mask_b32);
            asc_mul(sum1, sum1, sum1, mask_b32);
            asc_add(square_sum, square_sum, sum1, mask_b32);
        }
    }
    if constexpr (kRMSNorm)
        asc_storealign(row_square_sum, square_sum, mask_b32);
}

// Normalize the combined output in FP32.
template <uint32_t kHidden, typename rmsnorm_type>
__simd_vf__ inline void vf_rms_norm(__ubuf__ rmsnorm_type* row, __ubuf__ rmsnorm_type* weight,
                                    float rms_eps, __ubuf__ float* row_square_sum) {
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_float) / sizeof(float);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_float inv_rms, value, weight_value, one;
    asc_loadalign(inv_rms, row_square_sum);
    asc_reduce_sum(inv_rms, inv_rms, mask_b32);
    asc_duplicate(inv_rms, inv_rms, mask_b32);
    asc_duplicate_scalar(one, 1.0f, mask_b32);
    asc_mul_scalar(inv_rms, inv_rms, 1.0f / kHidden, mask_b32);
    asc_add_scalar(inv_rms, inv_rms, rms_eps, mask_b32);
    asc_sqrt(inv_rms, inv_rms, mask_b32);
    asc_div(inv_rms, one, inv_rms, mask_b32);
    for (uint32_t channel_idx = 0; channel_idx < kHidden; channel_idx += kNumChannelsPerVector) {
        load_as_float(value, row + channel_idx);
        load_as_float(weight_value, weight + channel_idx);
        asc_mul(value, value, inv_rms, mask_b32);
        asc_mul(value, value, weight_value, mask_b32);
        if constexpr (std::is_same_v<rmsnorm_type, float>) {
            asc_storealign(row + channel_idx, value, mask_b32);
        } else {
            vector_bfloat16_t packed;
            asc_float2bfloat16_rn(packed, value, mask_b32, ASC_POSITION_EVEN);
            asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(row + channel_idx), reinterpret_cast<vector_float&>(packed), mask_b32);
        }
    }
}

} // namespace deep_gemm::mega_moe
