"""ew17_ternary_select（真实形状版）— 三目 select（掩码选择）:
          void musa::dnn::internal::KernelTernaryElem<musa::dnn::internal::SelectOp, bool, float, float, float, bool, musa::dnn::DeviceTensor<unsigned int, musa::dnn::FastDivmodU32> >(...)

形状来源（唯一权威）:
  算子清单/性能 : 1188B_profiler_unique_ops_by_category_zf.xlsx / sheet "逐元素与激活" / 第 17 行
  真实输入形状  : 021-1188B-real-ops-11-11-record.xlsx
  trace         : x1w_1188B_128k_ac-full_rank-8.json（seq 131072 / CP 8 / TP 8 / 每卡 16384 tokens）
  记录          : numel = 1280×1024 = 1,310,720（grid×block 反推）
  上层          : —
  profiler 真实平均: 0.0620 ms（64 次调用）
  grid/block    : [1280,1,1] / [1024,1,1]
  自洽校核      : numel = 1310720；有效带宽 = 274.9 GB/s（17039360 B / 62.0 us），
                  受 launch 开销与访存模式共同影响。

语义（逐元素/类型转换/填充）:
  参考实现: torch.where(cond, a, b)

注意: 等价 torch.where；用于 CP / MoE 掩码选择。
"""
import torch
import torch.nn as nn

# ---- real per-rank dims (1188B, seq 131072 / CP 8 / TP 8) ----
NUMEL = 1310720      # 由 grid×block×vec 反推（或 record 中显式给出）
SHAPE = "cond bool + a,b fp32，1-D 1,310,720"

CASE = {
    "id": 17,
    "name": "ternary_select",
    "kernel": "void musa::dnn::internal::KernelTernaryElem<musa::dnn::internal::SelectOp, bool, float, float, float, bool, musa::dnn::DeviceTensor<unsigned int, musa::dnn::FastDivmodU32> >(...)",
    "subclass": "逐元素/类型转换/填充",
    "upstream": "—",
    "csv_row": 17,
    "calls": 64,
    "profiler_avg_ms": 0.061989,
    "dtype": "fp32",
    "shape_provenance": "1188B_profiler_unique_ops_by_category_zf.xlsx + "
                        "021-1188B-real-ops-11-11-record.xlsx "
                        "(x1w_1188B_128k_ac-full_rank-8.json)",
    "backward": False,
}


class Model(nn.Module):
    """三目 select（掩码选择）"""

    def __init__(self):
        super().__init__()
        pass

    def forward(self, cond, a, b):
        return torch.where(cond, a, b)


def get_init_inputs():
    return []


def get_inputs():
    torch.manual_seed(20261204)
    return [torch.rand(1310720) > 0.5,
            torch.randn(1310720),
            torch.randn(1310720)]
