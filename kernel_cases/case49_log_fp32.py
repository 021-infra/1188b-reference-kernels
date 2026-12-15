"""ew20_log_fp32（真实形状版）— fp32 逐元素 log（aux loss / 概率归一化）:
          void musa::dnn::unary::kernel_unary<float, musa::dnn::unary::LogOp, float, float, double, 128>(...)

形状来源（唯一权威）:
  算子清单/性能 : 1188B_profiler_unique_ops_by_category_zf.xlsx / sheet "逐元素与激活" / 第 20 行
  真实输入形状  : 021-1188B-real-ops-11-11-record.xlsx
  trace         : x1w_1188B_128k_ac-full_rank-8.json（seq 131072 / CP 8 / TP 8 / 每卡 16384 tokens）
  记录          : numel = 1280×1024 = 1,310,720（grid×block 反推）
  上层          : —
  profiler 真实平均: 0.0126 ms（128 次调用）
  grid/block    : [1280,1,1] / [1024,1,1]
  自洽校核      : numel = 1310720；有效带宽 = 835.5 GB/s（10485760 B / 12.6 us），
                  接近 HBM 有效带宽上界（memory-bound）。

语义（逐元素/类型转换/填充）:
  参考实现: torch.log(x)

注意: 输入加 1e-6 避免 log(0)。
"""
import torch
import torch.nn as nn

# ---- real per-rank dims (1188B, seq 131072 / CP 8 / TP 8) ----
NUMEL = 1310720      # 由 grid×block×vec 反推（或 record 中显式给出）
SHAPE = "1-D 1,310,720 fp32"

CASE = {
    "id": 20,
    "name": "log_fp32",
    "kernel": "void musa::dnn::unary::kernel_unary<float, musa::dnn::unary::LogOp, float, float, double, 128>(...)",
    "subclass": "逐元素/类型转换/填充",
    "upstream": "—",
    "csv_row": 20,
    "calls": 128,
    "profiler_avg_ms": 0.012550,
    "dtype": "fp32",
    "shape_provenance": "1188B_profiler_unique_ops_by_category_zf.xlsx + "
                        "021-1188B-real-ops-11-11-record.xlsx "
                        "(x1w_1188B_128k_ac-full_rank-8.json)",
    "backward": False,
}


class Model(nn.Module):
    """fp32 逐元素 log（aux loss / 概率归一化）"""

    def __init__(self):
        super().__init__()
        pass

    def forward(self, x):
        return torch.log(x)


def get_init_inputs():
    return []


def get_inputs():
    torch.manual_seed(20261204)
    return [torch.rand(1310720) + 1e-6]
