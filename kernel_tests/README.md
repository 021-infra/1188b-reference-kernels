# kernel_tests — 优化 kernel 独立复测目录

为 `../kernel_results/` 下各优化 kernel 提供**单算子可独立复现**的精度 + 性能验证。
每个 `test_caseNN.py` 自包含：加载被测程序（按 `KERNEL_CASES_DIR` → 仓库平级
`../kernel_cases/caseNN_*.py` 顺序解析）→ 调用对应优化 kernel →
按标准口径校验精度 → 计时 reference 与 kernel → 打印判定并落盘样本。

## 目录内容

| 文件 / 目录 | 说明 |
|---|---|
| `test_case06.py` | case06 `cp_seq_chunk_index_select` 测试（e-5 容差口径） |
| `test_case12.py` | case12 `moe_row_id_map_pass2` 测试（int64 逐位等口径） |
| `test_case15.py` | case15 `moe_unpermute_mask_fwd` 测试（e-5 容差口径） |
| `test_case17.py` | case17 `moe_permute_with_mask_map` 测试（bf16/fp32 位等比口径） |
| `test_case20.py` | case20 `mla_rope_fwd_kv` 测试（e-5 容差口径） |
| `test_case40.py` | case40 `mla_rope_fwd_q` 测试（1e-5 容差口径） |
| `test_case42.py` | case42 `triton_to_copy_cat` 测试（1e-5 容差口径） |
| `test_case43.py` | case43 `triton_to_copy_mul_silu` 测试（1e-5 容差口径） |
| `test_case46.py` | case46 `swiglu_fwd` 测试（1e-5 容差口径） |
| `test_case47.py` | case47 `swiglu_bwd` 测试（1e-5 容差口径） |
| `test_case48.py` | case48 `ternary_select` 测试（1e-5 容差口径） |
| `test_case49.py` | case49 `log_fp32` 测试（1e-5 容差口径） |
| `test_case51.py` | case51 `exp_fp32` 测试（1e-5 容差口径） |
| `test_case52.py` | case52 `add_scalar_fp32` 测试（1e-5 容差口径） |
| `test_case53.py` | case53 `pow_fp32` 测试（1e-5 容差口径） |
| `test_case54.py` | case54 `mul_scalar_fp32` 测试（1e-5 容差口径） |
| `test_case55.py` | case55 `cast_long_to_fp32` 测试（1e-5 容差口径） |
| `test_case56.py` | case56 `identity_u8` 测试（1e-5 容差口径） |
| `test_case57.py` | case57 `identity_long` 测试（1e-5 容差口径） |
| `test_case58.py` | case58 `truediv_uncontig_fp32` 测试（1e-5 容差口径） |
| `results/` | 运行时自动创建；存放逐次计时样本与判定 JSON（属产物，不入库） |

> 被测程序（eager PyTorch reference + 真实形状输入构造器，固定 seed 可复现）**不随本目录**：
> 仓库内统一由平级目录 `../kernel_cases/caseNN_*.py` 提供（`kernel_tests/` 与
> `kernel_cases/` 平级，克隆后默认命中）；在本目录单独使用时，可用
> `KERNEL_CASES_DIR` 环境变量显式指定 case 文件所在目录。

## 测试输入

- 被测优化 kernel 来自 `../kernel_results/<case>/`（脚本内带路径回退：先查 `../kernel_results/`，再查 `../`）。
- 输入张量由 case 文件（`../kernel_cases/caseNN_*.py`）按固定 seed 生成，为真实 profiler 形状：
  seq 131072 / CP 8 / TP 8 / 每卡 16384 tokens；MoE 有效行数 R=86,016。
  各 case 输入：case06 `k_ag(2,65536,16,192)+v_ag(2,65536,16,128)+idx(2)`；
  case12 `routing_map(16384,320) bool`；case15 `pin(86016,8192) bf16 + row_id_map(320,16384) int64`；
  case17 `x(16384,8192) bf16 + row_id_map(16384,320) int64 + probs(16384,320) fp32`；
  case20 `kv(16384,1,128,256) + k_pos_emb(16384,1,1,64) + cos/sin(16384,1,1,64)`；
  case40 `q(16384,1,128,192) bf16 + cos/sin(16384,1,1,64)`；
  case42 `a(44972480,) bf16 + b(44972480,) bf16`；
  case43 `x(41597184,) bf16 + y(41597184,) bf16`；
  case46 `x(16384,5120) bf16`；
  case47 `dout(16384,2560) bf16 + x(16384,5120) bf16`；
  case48 `cond(1310720,) bool + a/b(1310720,) fp32`；
  case49 `x(1310720,) fp32`；case51 `x(1310720,) fp32`；
  case52 `x(8192,) fp32`；case53 `x(8192,) fp32`；case54 `x(8192,) fp32`；
  case55 `x(8192,) int64`；case56 `x(8192,) uint8`；case57 `x(8192,) int64`；
  case58 `x(8192,8) fp32` 的转置视图 `x.t()`（非连续）。

## 测试条件

- 硬件/栈：MTT S5000，PyTorch + torch_musa（`setup.py build_ext --inplace` 编译环境）。
- 精度口径（case06–case20）：`allclose(atol=rtol=1e-5)`（输入经 `.float()` 后比较，形状先逐一核对）；
  case12/17 因语义为整数索引图 / 纯位拷贝，额外要求 `torch.equal` 逐位一致。
- 精度口径（case40–case58）：同样为 `allclose(atol=rtol=1e-5)`。kernel 复刻了 torch 的
  舍入顺序（bf16 `silu` 按 `bf16(x * bf16(sigmoid(x)))` 两次舍入、RoPE 禁用 FMA 收缩），
  因此 6 个 bf16 用例全部**逐位相等**；case49/case51 的 fp32 超越函数仅末位 ULP 差异
  （9.5e-07 / 7.6e-06）；case52–case58 为纯算术/拷贝/类型转换，全部**逐位相等**。
  逐位等状态一并打印，但不作为判定条件。
- 性能口径（case06–case20，isolated）：25 次 warmup + 50 次计时 reps；每次 rep 前 `synchronize`
  + 256MB L2 冲刷；Event 对计时，取 50 次**中位数**。
- 性能口径（case40–case58，批量窗口）：25 次 warmup，随后 3 个计时窗口各 100 次调用，
  取三个窗口每调用均值的**中位数**。与官方 `benchmark_cases` 口径一致（批量循环，
  而非逐次 sync + L2 冲刷——后者会把每次 launch 的 host 侧开销计入）。
- 达标判定（VERDICT）：
  - case06–case20：精度通过 **且** kernel 中位数快于 profiler 真实平均
    （case06 3.64 / case12 4.24 / case15 3.27 / case17 3.11 / case20 2.09 ms）。
  - case40–case58：精度通过 **且** kernel 中位数快于 PyTorch reference 中位数；
    profiler 平均仅作信息打印（它是 trace 推导值，非同进程实测）。
  - 脚本以退出码 0=PASS、1=FAIL 返回。

## 测试步骤

```bash
cd kernel_tests
python3 test_case06.py        # 单算子复现（其余同理：test_case12/15/17/20/40/42/43/46/47/48/49/51/52/53/54/55/56/57/58）
for t in test_case06 test_case12 test_case15 test_case17 test_case20; do python3 $t.py; done   # 第一批全量
for t in test_case40 test_case42 test_case43 test_case46 test_case47 test_case48 test_case49 test_case51; do python3 $t.py; done   # 第二批全量
for t in test_case52 test_case53 test_case54 test_case55 test_case56 test_case57 test_case58; do python3 $t.py; done   # 第三批全量

# 若 case 文件不在 ../kernel_cases（例如只拉了 kernel_tests），显式指定目录：
KERNEL_CASES_DIR=/path/to/case_dir python3 test_case06.py
```

- 首次运行若对应 case 目录无已编译扩展，脚本自动执行 `setup.py build_ext --inplace`（需 torch_musa）。

## 测试输出

屏幕摘要（每算子一块）：输入形状、精度结果（容差 / 逐位等 / max|diff|）、
reference 与 kernel 的中位耗时、**vs reference 与 vs profiler 加速比**、VERDICT。
同时写盘 `results/test_caseNN.json`：逐窗口计时样本 + 全部判定键值，可据此自行汇总性能表格。

## 预期结果（提交时实测）

### 第一批（isolated 口径）

| case | 精度@1e-5 | kernel (ms) | vs profiler | vs reference |
|---|---|---|---|---|
| case06 | ✅ 逐位等 | 2.045 | 1.78x | 6.33x |
| case12 | ✅ 逐位等 | 0.458 | 9.26x | 2.10x |
| case15 | ✅（max\|diff\|≤1.2e-07） | 1.304 | 2.51x | 12.32x |
| case17 | ✅ 位等比 | 2.560 | 1.22x | 3.58x |
| case20 | ✅ 逐位等 | 2.031 | 1.03x | 1.66x |

### 第二批（批量窗口口径）

| case | 精度@1e-5 | kernel (ms) | reference (ms) | vs reference |
|---|---|---|---|---|
| case40 | ✅ 逐位等 | 1.8308 | 7.3211 | 4.00x |
| case42 | ✅ 逐位等 | 0.4853 | 1.0174 | 2.10x |
| case43 | ✅ 逐位等 | 0.1876 | 0.2988 | 1.59x |
| case46 | ✅ 逐位等 | 0.1795 | 0.4886 | 2.72x |
| case47 | ✅ 逐位等 | 0.8496 | 1.8838 | 2.22x |
| case48 | ✅ 逐位等 | 0.0094 | 0.0138 | 1.47x |
| case49 | ✅ max\|diff\|=9.5e-07 | 0.0091 | 0.0107 | 1.18x |
| case51 | ✅ max\|diff\|=7.6e-06 | 0.0069 | 0.0110 | 1.59x |

### 第三批（批量窗口口径）

| case | 精度@1e-5 | kernel (ms) | reference (ms) | vs reference |
|---|---|---|---|---|
| case52 | ✅ 逐位等 | 0.0066 | 0.0183 | 2.75x |
| case53 | ✅ 逐位等 | 0.0068 | 0.0113 | 1.66x |
| case54 | ✅ 逐位等 | 0.0073 | 0.0140 | 1.93x |
| case55 | ✅ 逐位等 | 0.0078 | 0.0124 | 1.60x |
| case56 | ✅ 逐位等 | 0.0064 | 0.0124 | 1.95x |
| case57 | ✅ 逐位等 | 0.0096 | 0.0130 | 1.35x |
| case58 | ✅ 逐位等 | 0.0066 | 0.0115 | 1.74x |

注：第三批 7 例全部逐位相等。这 7 例在归档中 `vs_seed = 1.0000`（归档 kernel 即
seed kernel），因此上表是“seed 质量 vs eager PyTorch”，**不是**优化收益；case52 的
归档绝对耗时 313.63 ms 为异常值，不可采信（详见 `../kernel_results/README.md`）。

注：case15 的微小差异来自 reference 侧 fp32 `index_add_` 累加顺序的逐次非确定（1 个 bf16 LSB）；
case20 加速余量小系训练 kernel 已贴 HBM 带宽极限（约 1.16 TB/s）所致。不同机器/驱动下
绝对耗时会有正常漂移，但精度判定与"快于 reference"结论应保持一致。