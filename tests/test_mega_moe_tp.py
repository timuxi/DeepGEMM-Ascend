import os

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

import deep_gemm


def make_fp4_weights(experts, n, k, device):
    weight = torch.randint(-128, 128, (experts, n, k // 2), dtype=torch.int8, device="cpu").to(device)
    scale = torch.randint(120, 132, (experts, n, k // 32), dtype=torch.uint8, device="cpu")
    return weight, scale.to(device).view(torch.int16)


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    group = dist.group.WORLD
    rank, world = dist.get_rank(group), dist.get_world_size(group)

    torch.manual_seed(0)
    num_tokens, hidden, intermediate_global, num_experts, topk = 8, 512, 1024, 4, 2
    intermediate_local = intermediate_global // world
    device = torch.device("npu", local_rank)

    x = torch.randn((num_tokens, hidden), dtype=torch.float32, device="cpu").to(device).to(torch.float8_e4m3fn)
    x_sf = torch.randint(120, 132, (num_tokens, hidden // 32), dtype=torch.uint8, device="cpu").to(device)
    x_sf = x_sf.view(torch.int16)
    topk_idx = torch.randint(0, num_experts, (num_tokens, topk), dtype=torch.int64, device="cpu").to(device)
    topk_weights = torch.softmax(torch.randn(num_tokens, topk, device="cpu"), dim=-1).to(device)

    w1 = make_fp4_weights(num_experts, 2 * intermediate_local, hidden, device)
    w2 = make_fp4_weights(num_experts, hidden, intermediate_local, device)

    output = deep_gemm.mega_moe_tp(
        x, x_sf, topk_idx, topk_weights, w1, w2, group, activation_clamp=7.0
    )
    torch.npu.synchronize()
    assert output.shape == (num_tokens // world, hidden), output.shape
    assert torch.isfinite(output.float()).all(), "output has non-finite values"

    if rank == 0:
        print(f"TP mega_moe OK: world={world} y={tuple(output.shape)}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
