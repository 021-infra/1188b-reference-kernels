"""ew37_truediv_uncontig_fp32（真实形状版）— fp32 非连续张量标量除（转置视图）:
          void musa::dnn::unary::kernel_unary_uncontig<float, musa::dnn::unary::TrueDivOp, float, musa::dnn::DeviceTensor<unsigned int, musa::dnn::FastDivmodU32>, float, float, 128>(...)

形状来源（唯一权威）:
  算子清单/性能 : 1188B_profiler_unique_ops_by_category_zf.xlsx / sheet "逐元素与激活" / 第 37 行
  真实输入形状  : 021-1188B-real-ops-11-11-record.xlsx
  trace         : x1w_1188B_128k_ac-full_rank-8.json（seq 131072 / CP 8 / TP 8 / 每卡 16384 tokens）
  记录          : numel = 32×128×8 = 32,768（grid×block×vec 反推）；输入为非连续视图
  上层          : —
  profiler 真实平均: 0.0078 ms（64 次调用）
  grid/block    : [32,1,1] / [128,1,1]
  自洽校核      : numel = 32768；有效带宽 = 33.4 GB/s（262144 B / 7.8 us），
                  受 launch 开销与访存模式共同影响。

语义（逐元素/类型转换/填充）:
  参考实现: x / 2.0

注意: kernel_unary_uncontig 走 DeviceTensor 索引路径，比连续版慢约 1.7×。
"""
import torch
import torch.nn as nn

# ---- real per-rank dims (1188B, seq 131072 / CP 8 / TP 8) ----
NUMEL = 32768      # 由 grid×block×vec 反推（或 record 中显式给出）
SHAPE = "(4, 8192) 转置视图 → 1-D 32,768 fp32"

CASE = {
    "id": 37,
    "name": "truediv_uncontig_fp32",
    "kernel": "void musa::dnn::unary::kernel_unary_uncontig<float, musa::dnn::unary::TrueDivOp, float, musa::dnn::DeviceTensor<unsigned int, musa::dnn::FastDivmodU32>, float, float, 128>(...)",
    "subclass": "逐元素/类型转换/填充",
    "upstream": "—",
    "csv_row": 37,
    "calls": 64,
    "profiler_avg_ms": 0.007844,
    "dtype": "fp32",
    "shape_provenance": "1188B_profiler_unique_ops_by_category_zf.xlsx + "
                        "021-1188B-real-ops-11-11-record.xlsx "
                        "(x1w_1188B_128k_ac-full_rank-8.json)",
    "backward": False,
}


class Model(nn.Module):
    """fp32 非连续张量标量除（转置视图）"""

    def __init__(self):
        super().__init__()
        pass

    def forward(self, x):
        return x / 2.0


def get_init_inputs():
    return []


def get_inputs():
    torch.manual_seed(20261204)
    return [torch.randn(8192, 4).t()]
