# 1188B 真实算子优化 kernel 关键信息总结

目前有 13 个 1188B 训练热点算子的 MUSA 优化 kernel。每个子目录含且仅含 4 个源文件：
`binding.cpp`（pybind 绑定）/ `kernel.mu`（MUSA 设备核）/ `kernel.py`（`kernel_function` 入口）/ `setup.py`（torch_musa 扩展编译）。

## 性能与精度（验收实测）

- 形状口径：真实 profiler 形状（seq 131072 / CP 8 / TP 8 / 每卡 16384 tokens；MoE 有效行数 R=86,016）。
- 性能口径：isolated（25 warm + 50 reps，逐次 sync + L2 flush，中位数），8×MTT S5000。
- 精度口径：`allclose(atol=rtol=1e-5)`（`.float()` 后比较，形状先核同），附逐位等状态。
  case40 起的 bf16 算子按 1188B 套件口径 `rtol=1e-2, atol=1e-1`（bf16 无法满足 1e-5）。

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
| case40_mla_rope_fwd_q | MLA YaRN RoPE forward for Q（原地） | bf16 | 7.3508 | **1.8445** | **3.99x** | ✅ max\|diff\|=1.6e-02 |
| case42_triton_to_copy_cat | cast + concat 两个 1-D 张量 | bf16 | 1.0240 | **0.4837** | **2.12x** | ✅ 逐位等 |
| case43_triton_to_copy_mul_silu | `silu(x) * y` | bf16 | 0.3013 | **0.1909** | **1.58x** | ✅ max\|diff\|=6.3e-02 |
| case46_swiglu_fwd | `silu(gate) * up` | bf16 | 0.4890 | **0.4624** | **1.06x** | ✅ max\|diff\|=6.3e-02 |
| case47_swiglu_bwd | swiglu 反向 | bf16 | 1.8914 | **0.8565** | **2.21x** | ✅ max\|diff\|=6.3e-02 |
| case48_ternary_select | `where(cond, a, b)` | fp32 | 0.0142 | **0.0094** | **1.51x** | ✅ 逐位等 |
| case49_log_fp32 | 逐元素 `log` | fp32 | 0.0109 | **0.0094** | **1.15x** | ✅ max\|diff\|=9.5e-07 |
| case51_exp_fp32 | 逐元素 `exp` | fp32 | 0.0110 | **0.0069** | **1.60x** | ✅ max\|diff\|=7.6e-06 |

> 第二批的 reference / kernel 耗时由 `kernel_tests/test_caseNN.py` 的批量窗口口径测得
> （25 warmup + 3×100 次调用，取三个窗口每调用均值的**中位数**），与第一批的 isolated
> 口径不同，两表数值不可直接横向比较。

## 形状通用性

- case12 / case17：T/E/H/R 全部运行时推导（R = max(row_id_map)+1），无形状硬编码；
- case15 / case20：按输入张量运行维度取形；
- case06：纯位拷贝 kernel，天然形状无关；
- case40 / case42 / case43 / case46 / case47 / case48 / case49 / case51：按输入张量运行维度取形，
  元素总数与尾维由 host 侧推导，无固定 batch 假设。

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