# MegaMoE TP (DeepGEMM-Ascend)

本目录是 `DeepGEMM-Ascend` 的 MegaMoE TP 改造版：移除了原 MegaMoE 的 EP dispatch/combine 通信路径与对称缓冲区，内部拆成 **纯计算** 和 **reduce-scatter** 两个模块，对外只暴露一个接口 `deep_gemm.mega_moe_tp`。

Git 信息：
- 上游基线：`deepseek-ai/DeepGEMM-Ascend` `main`（`fd5d22d`），remote `upstream`
- 个人 fork：`https://github.com/timuxi/DeepGEMM-Ascend`，remote `origin`
- 当前分支：`feat/mega_moe_tp`（已推送到 fork）
- 本地 fork 路径：`/home/xcy/mega_moe_tp/DeepGEMM-Ascend`

## 目录结构

```text
DeepGEMM-Ascend/
├── PROJECT.md                     # 本项目说明
├── README.md                      # 上游 DeepGEMM-Ascend 说明（含 TP 章节）
├── setup.py / build.sh            # Host 扩展构建入口
├── csrc/
│   ├── apis/mega_moe.hpp          # TP 纯计算 Host 入口与参数校验
│   ├── jit_kernels/mega_moe_tp.hpp # Ascend C kernel JIT 启动器
│   └── ...                        # 其余 DeepGEMM-Ascend Host 扩展
├── deep_gemm/
│   ├── __init__.py                # 仅导出 mega_moe_tp
│   ├── include/deep_gemm/mega_moe_tp.hpp  # TP Ascend C device kernel
│   ├── _C.cpython-311-aarch64-linux-gnu.so  # 已编译 Host 扩展
│   ├── mega/
│   │   ├── __init__.py            # 导出 mega_moe_tp
│   │   ├── inference.py           # 唯一对外接口，串联内部两模块
│   │   ├── compute.py             # 内部模块 1：本地纯计算
│   │   └── reduce_scatter.py      # 内部模块 2：token 维 reduce-scatter
│   └── ...                        # 其余 DeepGEMM-Ascend Python 包
├── scripts/generate_pyi.py        # 扩展存根生成脚本
├── stubs/_C.pyi                   # 扩展类型存根
├── tests/
│   └── test_mega_moe_tp.py        # 2 卡 NPU TP 运行测试
├── third-party/                   # DeepJIT / magic_enum 等构建依赖
└── dist/
    └── deep_gemm-0.1.6-cp311-cp311-linux_aarch64.whl  # 已验证构建产物
```

## 对外接口

```python
import deep_gemm

y = deep_gemm.mega_moe_tp(
    x,                 # FP8 E4M3 [T, H]，NPU
    x_sf,              # E8M0 [T, H/32] uint8，或打包 int16 [T, H/64] / int32 [T, H/128]
    topk_idx,          # int64 [T, K]，-1 表示忽略，其余在 [0, E)
    topk_weights,      # FP32 [T, K]
    l1_weights,        # 本地 TP 权重切片 (weight, scale)
    l2_weights,        # 本地 TP 权重切片 (weight, scale)
    tp_group,          # TP ProcessGroup
    *,
    activation_clamp=None,   # 可选，非负有限值
    output=None,             # 可选，预分配 BF16 [T / TP, H]
)
# 返回 BF16 [T / TP, H]
```

语义：

1. 每个 TP rank 持有全部 token 和相同路由，以及本 rank 的中间维权重切片 `I_local = I / TP`。
2. 内部先调用纯计算模块，得到每个 rank 的 partial 输出 `[T, H]`。
3. 再对 partial 输出沿 token 维做 TP 组内 `SUM` reduce-scatter，得到 `[T / TP, H]`。
4. 要求 `T > 0` 且 `T % TP == 0`。

## 内部两个模块

### 1. 纯计算模块

- 文件：`deep_gemm/mega/compute.py`
- 底层：`csrc/apis/mega_moe.hpp` 校验参数后，经 `csrc/jit_kernels/mega_moe_tp.hpp` 通过 DeepJIT 启动 `deep_gemm/include/deep_gemm/mega_moe_tp.hpp` 中的 Ascend C kernel
- Device kernel：`__global__ __mix__(1, 2) mega_moe_tp_kernel`，每个 AIV 通过 `__simt_vf__` 执行 token 级本地 MoE 计算（FP8 E4M3 输入解码、E8M0 scale、FP4 E2M1 权重解码、GMM1 + SwiGLU + GMM2 + top-k 加权累加），不做任何跨卡通信，返回 partial `[T, H]` BF16。
- kernel 仅支持本地 TP 路由所需的纯计算：无 EP dispatch/combine、无 shared expert、无 RMSNorm、无低时延分支。

### 2. Reduce-scatter 模块

- 文件：`deep_gemm/mega/reduce_scatter.py`
- 行为：调用 TP ProcessGroup 的 `reduce_scatter_tensor`，沿 token 维做 `SUM` 归约分片，返回 `[T / TP, H]` BF16。

### 对外收口

- 公开文件：`deep_gemm/mega/inference.py`
- `deep_gemm/mega/__init__.py` 与 `deep_gemm/__init__.py` 只导出 `mega_moe_tp`，不暴露内部两个模块。

## 权重布局

本地 TP 切片宽度 `I_local = I / TP`：

| 权重 | weight 布局 | scale 布局 |
| --- | --- | --- |
| `l1_weights` | packed FP4 E2M1 `[E, 2*I_local, H/2]` int8/uint8 | E8M0 `[E, 2*I_local, H/32]` uint8，或打包 int16 `[E, 2*I_local, H/64]` / int32 `[E, 2*I_local, H/128]` |
| `l2_weights` | packed FP4 E2M1 `[E, H, I_local/2]` int8/uint8 | E8M0 `[E, H, I_local/32]` uint8，或打包 int16/int32 |

说明：`l1_weights` 原始 GMM1 权重沿输出维前一半为 Gate，后一半为 Up；scale 以 E8M0 字节存储，每 32 个 K 元素一个 scale。

## 已清理的 EP 内容

- 删除设备侧 EP MegaMoE 实现：`deep_gemm/include/deep_gemm/mega_moe.hpp`、`comm/mega_moe.hpp`、`layout/mega_moe.hpp`、`layout/sym_buffer.hpp`、`scheduler/mega_moe.hpp`、`simd/mega_moe.hpp`、`comm/urma.hpp`
- 删除 Host/JIT/通信辅助：`csrc/jit_kernels/mega_moe.hpp`、`csrc/backends/hccl.hpp`、`csrc/backends/urma.hpp`
- 删除旧 Python 接口与参数：`SymmBuffer`、`get_symm_buffer_size_for_mega_moe`、`fp8_fp4_mega_moe`、`transform_weights_for_mega_moe` 以及 shared expert、RMSNorm、low latency、timer、cumulative stats、recipe/activation/fast_math 等
- 旧测试 `tests/test_mega_moe.py` 替换为 `tests/test_mega_moe_tp.py`

## 编译

环境要求与上游 DeepGEMM-Ascend 相同：Linux aarch64、Ascend950、CANN、匹配的 PyTorch/torch_npu、`third-party/deep-jit` 头文件。

本机已验证构建命令：

```bash
cd /home/xcy/mega_moe_tp/DeepGEMM-Ascend
source /home/dy/megamoe_env.sh
export CPLUS_INCLUDE_PATH=/opt/megamoe64/cxx-patch
export DG_USE_LOCAL_VERSION=0
python setup.py bdist_wheel
```

产物位于 `dist/deep_gemm-0.1.6-cp311-cp311-linux_aarch64.whl`。若在通用环境构建，只需加载对应 CANN 与 PyTorch/torch_npu 环境后执行：

```bash
cd /home/xcy/mega_moe_tp/DeepGEMM-Ascend
python setup.py bdist_wheel
```

## 运行测试

测试脚本：`tests/test_mega_moe_tp.py`

已验证命令：

```bash
cd /home/xcy/mega_moe_tp/DeepGEMM-Ascend
source /home/dy/megamoe_env.sh
export CPLUS_INCLUDE_PATH=/opt/megamoe64/cxx-patch   # bisheng 运行时编译 kernel 需要
export PYTHONPATH=/home/xcy/mega_moe_tp/DeepGEMM-Ascend         # 源码目录已带编译好的 _C.so
export ASCEND_RT_VISIBLE_DEVICES=0,1
export HCCL_SOCKET_IFNAME=enp35s0f2
export HCCL_IF_IP=$(ip -4 addr show enp35s0f2 | grep -oP "inet \K[0-9.]+")
export HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_BUFFSIZE=1024 USE_LIBUV=1
export HCCL_OP_EXPANSION_MODE=AIV
export MASTER_ADDR=127.0.0.1 MASTER_PORT=29695
timeout 180 torchrun --nproc-per-node 2 --master-addr 127.0.0.1 --master-port 29695 tests/test_mega_moe_tp.py
```

预期输出：

```text
TP mega_moe OK: world=2 y=(4, 256)
```

## 说明与限制

- 当前纯计算是独立 Ascend C device kernel，采用 SIMT VF 逐 token 计算；与上游 Cube 融合 kernel 的数值路径不同，不保证逐位精度一致。
- 已用确定性小输入核对过 FP8/FP4/E8M0 解码、GMM1/SwiGLU/GMM2 计算正确性，并跑通 2 卡 TP reduce-scatter。
- 支持的外形：`H % 32 == 0`、`I_local % 32 == 0`、`H <= 8192`、`I_local <= 4096`，FP4 E2M1 路由权重。
