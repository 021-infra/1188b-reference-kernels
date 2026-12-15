# 1188B 真实算子优化 kernel 关键信息总结

目前有 20 个 1188B 训练热点算子的 MUSA 优化 kernel。每个子目录含且仅含 4 个源文件：
`binding.cpp`（pybind 绑定）/ `kernel.mu`（MUSA 设备核）/ `kernel.py`（`kernel_function` 入口）/ `setup.py`（torch_musa 扩展编译）。

## 性能与精度（验收实测）

- 形状口径：真实 profiler 形状（seq 131072 / CP 8 / TP 8 / 每卡 16384 tokens；MoE 有效行数 R=86,016）。
- 性能口径：isolated（25 warm + 50 reps，逐次 sync + L2 flush，中位数），8×MTT S5000。
- 精度口径：`allclose(atol=rtol=1e-5)`（`.float()` 后比较，形状先核同），附逐位等状态。
  case40 起的 bf16 算子同样按 `atol=rtol=1e-5` 验收：kernel 复刻了 torch 的舍入顺序
  （`bf16(x * bf16(sigmoid(x)))`、禁用 FMA 收缩），因此 bf16 用例全部**逐位相等**，
  无需放宽到 1188B 套件的 `1e-2/1e-1`。

### 第一批：case06–case20

| case | 算子（真实训练 kernel） | reference (ms) | **本 kernel (ms)** | vs profiler 平均 | vs reference | 精度@1e-5 |
|---|---|---|---|---|---|---|
| case06_cp_seq_chunk_index_select | triton_poi_fused_index_select_0（3.64ms） | 12.9356 | **2.0448** | **1.78x** | 6.33x | ✅（逐位等） |
| case12_moe_row_id_map_pass2 | _row_id_map_pass_2_kernel（4.24ms） | 0.9719 | **0.4580** | **9.26x** | 2.12x | ✅（int64 逐位等） |
| case15_moe_unpermute_mask_fwd | moe_unpermute_mask<...,8>（3.27ms） | 16.0839 | **1.3131** | **2.49x** | 12.25x | ✅（max\|diff\|≤1.19e-07） |
| case17_moe_permute_with_mask_map | permute_with_mask_map<...,true>（3.11ms） | 9.1297 | **2.5681** | **1.21x** | 3.56x | ✅（bf16/fp32 位等比） |
| case20_mla_rope_fwd_kv | rotary_fwd_kv_kernel（2.09ms） | 3.3719 | **2.0304** | **1.03x** | 1.66x | ✅（逐位等） |

### 第二批：case40–case51

| case | 算子 | dtype | reference (ms) | **本 kernel (ms)** | vs reference | 精度 |
|---|---|---|---|---|---|---|
| case40_mla_rope_fwd_q | MLA YaRN RoPE forward for Q（原地） | bf16 | 7.3211 | **1.8308** | **4.00x** | ✅ 逐位等 |
| case42_triton_to_copy_cat | cast + concat 两个 1-D 张量 | bf16 | 1.0174 | **0.4853** | **2.10x** | ✅ 逐位等 |
| case43_triton_to_copy_mul_silu | `silu(x) * y` | bf16 | 0.2988 | **0.1876** | **1.59x** | ✅ 逐位等 |
| case46_swiglu_fwd | `silu(gate) * up` | bf16 | 0.4886 | **0.1795** | **2.72x** | ✅ 逐位等 |
| case47_swiglu_bwd | swiglu 反向 | bf16 | 1.8838 | **0.8496** | **2.22x** | ✅ 逐位等 |
| case48_ternary_select | `where(cond, a, b)` | fp32 | 0.0138 | **0.0094** | **1.47x** | ✅ 逐位等 |
| case49_log_fp32 | 逐元素 `log` | fp32 | 0.0107 | **0.0091** | **1.18x** | ✅ max\|diff\|=9.5e-07 |
| case51_exp_fp32 | 逐元素 `exp` | fp32 | 0.0110 | **0.0069** | **1.59x** | ✅ max\|diff\|=7.6e-06 |

> 第二批的 reference / kernel 耗时由 `kernel_tests/test_caseNN.py` 的批量窗口口径测得
> （25 warmup + 3×100 次调用，取三个窗口每调用均值的**中位数**），与第一批的 isolated
> 口径不同，两表数值不可直接横向比较。

### 第三批：case52–case58

| case | 算子 | dtype | reference (ms) | **本 kernel (ms)** | vs reference | 精度 |
|---|---|---|---|---|---|---|
| case52_add_scalar_fp32 | `x + 1.0` | fp32 | 0.0183 | **0.0066** | **2.75x** | ✅ 逐位等 |
| case53_pow_fp32 | `torch.pow(x, 2.0)` | fp32 | 0.0113 | **0.0068** | **1.66x** | ✅ 逐位等 |
| case54_mul_scalar_fp32 | `x * 2.0` | fp32 | 0.0140 | **0.0073** | **1.93x** | ✅ 逐位等 |
| case55_cast_long_to_fp32 | `x.float()` | int64→fp32 | 0.0124 | **0.0078** | **1.60x** | ✅ 逐位等 |
| case56_identity_u8 | `x.clone()` | uint8 | 0.0124 | **0.0064** | **1.95x** | ✅ 逐位等 |
| case57_identity_long | `x.clone()` | int64 | 0.0130 | **0.0096** | **1.35x** | ✅ 逐位等 |
| case58_truediv_uncontig_fp32 | `x / 2.0`（非连续转置视图） | fp32 | 0.0115 | **0.0066** | **1.74x** | ✅ 逐位等 |

> 第三批与第二批同为批量窗口口径（25 warmup + 5 blocks × 3 windows × 100 次调用，
> 交错测量取中位数），两批可横向比较。
>
> **口径说明（必读）**：这 7 个算子在归档 `metrics.json` 中的 `vs_seed` 全部为
> `1.0000`，即归档的“优化 kernel”与 seed kernel 是同一份实现——它们**不是**优化
> 收益，而是 seed 质量本身就已快于 eager PyTorch。上表 `vs reference` 是本仓库
> 同进程实测值，与归档 `vs_pytorch` 的对照如下：
>
> | case | 归档 vs_pytorch | 本仓库实测 vs reference | 一致性 |
> |---|---:|---:|---|
> | case52 | 1.0001 | 2.75x | ❌ 不一致（见下） |
> | case53 | 2.0141 | 1.66x | ✅ 同量级 |
> | case54 | 1.2583 | 1.93x | ✅ 同量级 |
> | case55 | 1.2288 | 1.60x | ✅ 同量级 |
> | case56 | 2.2674 | 1.95x | ✅ 同量级 |
> | case57 | 1.4923 | 1.35x | ✅ 同量级 |
> | case58 | 1.7552 | 1.74x | ✅ 一致 |
>
> case52（归档 `ew30_add_scalar_fp32`）的归档绝对耗时 `best_time_ms = 313.63 ms`
> 是**异常值**：8192 个 fp32 元素（64 KiB）不可能耗时 313 ms，且其
> `vs_pytorch = 1.00009` 说明归档时两侧基本打平。本仓库同进程实测为 reference
> 0.0183 ms / kernel 0.0066 ms（2.75x），与“纯 launch 开销主导”的预期相符。
> 因此 case52 的归档加速比不可采信，以本表实测为准。

## 形状通用性

- case12 / case17：T/E/H/R 全部运行时推导（R = max(row_id_map)+1），无形状硬编码；
- case15 / case20：按输入张量运行维度取形；
- case06：纯位拷贝 kernel，天然形状无关；
- case40 / case42 / case43 / case46 / case47 / case48 / case49 / case51：按输入张量运行维度取形，
  元素总数与尾维由 host 侧推导，无固定 batch 假设；
- case52–case58：按输入张量运行维度取形；case58 额外按 `is_non_overlapping_and_dense()`
  在“物理连续”与“带 stride 的二维”两条路径间切换，非连续转置视图走后者。

## 构建与使用

```bash
# 每个 case 目录下（需 torch_musa 环境，MTT S5000 已验证）：
python3 setup.py build_ext --inplace
```

```python
import sys
sys.path.insert(0, 'kernel_results/case17_moe_permute_with_mask_map')
from kernel import kernel_function   # (x, row_id_map, probs) -> (out[R,H], permuted_probs[R])
```

```python
import sys
sys.path.insert(0, 'kernel_results/case40_mla_rope_fwd_q')
from kernel import kernel_function   # (q, cos, sin) -> q（原地旋转 q[..., 128:192]）
```