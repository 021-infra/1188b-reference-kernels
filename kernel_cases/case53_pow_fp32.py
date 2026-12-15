"""ew31_pow_fp32（真实形状版）— fp32 逐元素幂（方差 / 平方）:
          void musa::dnn::unary::kernel_unary<float, musa::dnn::unary::PowOp, float, float, double, 128>(...)

形状来源（唯一权威）:
  算子清单/性能 : 1188B_profiler_unique_ops_by_category_zf.xlsx / sheet "逐元素与激活" / 第 31 行
  真实输入形状  : 021-1188B-real-ops-11-11-record.xlsx
  trace         : x1w_1188B_128k_ac-full_rank-8.json（seq 131072 / CP 8 / TP 8 / 每卡 16384 tokens）
  记录          : numel = 32×128×8 = 32,768（grid×block×vec 反推）
  上层          : —
  profiler 真实平均: 0.0067 ms（129 次调用）
  grid/block    : [32,1,1] / [128,1,1]
  自洽校核      : numel = 32768；有效带宽 = 39.2 GB/s（262144 B / 6.7 us），
                  受 launch 开销与访存模式共同影响。

语义（逐元素/类型转换/填充）:
  参考实现: torch.pow(x, 2.0)

注意: PowOp 标量指数（平方 / 开方）。
"""
import torch
import torch.nn as nn

# ---- real per-rank dims (1188B, seq 131072 / CP 8 / TP 8) ----
NUMEL = 32768      # 由 grid×block×vec 反推（或 record 中显式给出）
SHAPE = "1-D 32,768 fp32"

CASE = {
    "id": 31,
    "name": "pow_fp32",
    "kernel": "void musa::dnn::unary::kernel_unary<float, musa::dnn::unary::PowOp, float, float, double, 128>(...)",
    "subclass": "逐元素/类型转换/填充",
    "upstream": "—",
    "csv_row": 31,
    "calls": 129,
    "profiler_avg_ms": 0.006685,
    "dtype": "fp32",
    "shape_provenance": "1188B_profiler_unique_ops_by_category_zf.xlsx + "
                        "021-1188B-real-ops-11-11-record.xlsx "
                        "(x1w_1188B_128k_ac-full_rank-8.json)",
    "backward": False,
}


class Model(nn.Module):
    """fp32 逐元素幂（方差 / 平方）"""

    def __init__(self):
        super().__init__()
        pass

    def forward(self, x):
        return torch.pow(x, 2.0)


def get_init_inputs():
    return []


def get_inputs():
    torch.manual_seed(20261204)
    return [torch.randn(32768)]
