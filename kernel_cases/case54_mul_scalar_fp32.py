"""ew32_mul_scalar_fp32（真实形状版）— fp32 标量乘（loss 缩放）:
          void musa::dnn::unary::kernel_unary<float, musa::dnn::unary::MulOp, float, float, float, 128>(...)

形状来源（唯一权威）:
  算子清单/性能 : 1188B_profiler_unique_ops_by_category_zf.xlsx / sheet "逐元素与激活" / 第 32 行
  真实输入形状  : 021-1188B-real-ops-11-11-record.xlsx
  trace         : x1w_1188B_128k_ac-full_rank-8.json（seq 131072 / CP 8 / TP 8 / 每卡 16384 tokens）
  记录          : numel = 8×128×8 = 8192（grid×block×vec 反推）
  上层          : —
  profiler 真实平均: 0.0038 ms（224 次调用）
  grid/block    : [8,1,1] / [128,1,1]
  自洽校核      : numel = 8192；有效带宽 = 17.2 GB/s（65536 B / 3.8 us），
                  数据量极小，纯 launch 开销主导（~2–5 us）。

语义（逐元素/类型转换/填充）:
  参考实现: x * 2.0

注意: unary MulOp 为标量乘（与 ew09 的 double 参数版本区分）。
"""
import torch
import torch.nn as nn

# ---- real per-rank dims (1188B, seq 131072 / CP 8 / TP 8) ----
NUMEL = 8192      # 由 grid×block×vec 反推（或 record 中显式给出）
SHAPE = "1-D 8192 fp32"

CASE = {
    "id": 32,
    "name": "mul_scalar_fp32",
    "kernel": "void musa::dnn::unary::kernel_unary<float, musa::dnn::unary::MulOp, float, float, float, 128>(...)",
    "subclass": "逐元素/类型转换/填充",
    "upstream": "—",
    "csv_row": 32,
    "calls": 224,
    "profiler_avg_ms": 0.003814,
    "dtype": "fp32",
    "shape_provenance": "1188B_profiler_unique_ops_by_category_zf.xlsx + "
                        "021-1188B-real-ops-11-11-record.xlsx "
                        "(x1w_1188B_128k_ac-full_rank-8.json)",
    "backward": False,
}


class Model(nn.Module):
    """fp32 标量乘（loss 缩放）"""

    def __init__(self):
        super().__init__()
        pass

    def forward(self, x):
        return x * 2.0


def get_init_inputs():
    return []


def get_inputs():
    torch.manual_seed(20261204)
    return [torch.randn(8192)]
