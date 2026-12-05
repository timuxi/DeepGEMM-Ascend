"""CPU reference for row-major E2M1 activations with one E8M0 scale per 32 values."""
import torch


def pack_mxfp4(x, *, swiglu_scale_max=None):
    if x.device.type != "cpu" or x.ndim != 2 or x.shape[1] % 64:
        raise ValueError("expected CPU activations shaped [tokens, multiple of 64]")
    groups = x.float().reshape(x.shape[0], x.shape[1] // 32, 32)
    peak = groups.abs().amax(dim=-1)
    if swiglu_scale_max is None:
        exponent = torch.where(peak > 0, torch.ceil(torch.log2(peak / 6)), 0)
    else:
        ratio_bits = (peak * (1.0 / swiglu_scale_max)).view(torch.int32)
        biased = ratio_bits >> 23
        carry = (biased > 0) & (biased < 254) & ((ratio_bits & 0x7fffff) != 0)
        exponent = torch.where(peak.isfinite(), biased + carry, 255) - 127
    if swiglu_scale_max is None:
        exponent = exponent.clamp(-127, 127)
    magnitude = torch.ldexp(groups.abs(), -exponent.int().unsqueeze(-1))
    cuts = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device="cpu")
    code = torch.bucketize(magnitude, cuts)
    # At a midpoint, choose the even E2M1 code.
    code += ((code % 2 == 1) & (magnitude == cuts[code.clamp_max(6)])).long()
    code = (code | (groups.signbit().long() << 3)).byte()
    if swiglu_scale_max is not None:
        code = torch.where(peak.isfinite().unsqueeze(-1), code, 0)
    code = code.reshape_as(x)
    packed = code[:, ::2] | (code[:, 1::2] << 4)
    return packed, (exponent + 127).byte().contiguous().view(torch.int16)


def unpack_mxfp4(packed, sf):
    code = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1)
    levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device="cpu")
    values = levels[(code & 7).long()]
    values = torch.where(code >= 8, -values, values)
    exponent = sf.contiguous().view(torch.uint8).int() - 127
    return torch.ldexp(values, exponent.repeat_interleave(32, dim=1))
