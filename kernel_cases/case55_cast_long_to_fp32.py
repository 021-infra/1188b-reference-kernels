"""ew33_cast_long_to_fp32（真实形状版）— int64 → fp32 类型转换（索引转浮点）:
          void musa::dnn::unary::kernel_unary<long, musa::dnn::unary::CastOp, long, float, long, 128>(...)

形状来源（唯一权威）:
  算子清单/性能 : 1188B_profiler_unique_ops_by_category_zf.xlsx / sheet "逐元素与激活" / 第 33 行
  真实输入形状  : 021-1188B-real-ops-11-11-record.xlsx
  trace         : x1w_1188B_128k_ac-full_rank-8.json（seq 131072 / CP 8 / TP 8 / 每卡 16384 tokens）
  记录          : numel = 64×128×8 = 65,536（grid×block×vec 反推）
  上层          : —
  profiler 真实平均: 0.0062 ms（128 次调用）
  grid/block    : [64,1,1] / [128,1,1]
  自洽校核      : numel = 65536；有效带宽 = 126.7 GB/s（786432 B / 6.2 us），
                  受 launch 开销与访存模式共同影响。

语义（逐元素/类型转换/填充）:
  参考实现: x.float()

注意: 索引 / 计数转浮点参与后续计算。
"""
import torch
import torch.nn as nn

# ---- real per-rank dims (1188B, seq 131072 / CP 8 / TP 8) ----
NUMEL = 65536      # 由 grid×block×vec 反推（或 record 中显式给出）
SHAPE = "1-D 65,536 int64 → fp32"

CASE = {
    "id": 33,
    "name": "cast_long_to_fp32",
    "kernel": "void musa::dnn::unary::kernel_unary<long, musa::dnn::unary::CastOp, long, float, long, 128>(...)",
    "subclass": "逐元素/类型转换/填充",
    "upstream": "—",
    "csv_row": 33,
    "calls": 128,
    "profiler_avg_ms": 0.006208,
    "dtype": "int64",
    "shape_provenance": "1188B_profiler_unique_ops_by_category_zf.xlsx + "
                        "021-1188B-real-ops-11-11-record.xlsx "
                        "(x1w_1188B_128k_ac-full_rank-8.json)",
    "backward": False,
}


class Model(nn.Module):
    """int64 → fp32 类型转换（索引转浮点）"""

    def __init__(self):
        super().__init__()
        pass

    def forward(self, x):
        return x.float()


def get_init_inputs():
    return []


def get_inputs():
    torch.manual_seed(20261204)
    return [torch.randint(0, 100000, (65536,), dtype=torch.int64)]
