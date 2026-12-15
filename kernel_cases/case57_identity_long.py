"""ew35_identity_long（真实形状版）— int64 恒等拷贝（索引缓冲复制）:
          void musa::dnn::unary::kernel_unary<long, musa::dnn::unary::IdentityOp, long, long, long, 128>(...)

形状来源（唯一权威）:
  算子清单/性能 : 1188B_profiler_unique_ops_by_category_zf.xlsx / sheet "逐元素与激活" / 第 35 行
  真实输入形状  : 021-1188B-real-ops-11-11-record.xlsx
  trace         : x1w_1188B_128k_ac-full_rank-8.json（seq 131072 / CP 8 / TP 8 / 每卡 16384 tokens）
  记录          : numel = 4×128×8 = 4096（grid×block×vec 反推）
  上层          : —
  profiler 真实平均: 0.0023 ms（304 次调用）
  grid/block    : [4,1,1] / [128,1,1]
  自洽校核      : numel = 4096；有效带宽 = 29.0 GB/s（65536 B / 2.3 us），
                  受 launch 开销与访存模式共同影响。

语义（逐元素/类型转换/填充）:
  参考实现: x.clone()

注意: int64 索引缓冲复制。
"""
import torch
import torch.nn as nn

# ---- real per-rank dims (1188B, seq 131072 / CP 8 / TP 8) ----
NUMEL = 4096      # 由 grid×block×vec 反推（或 record 中显式给出）
SHAPE = "1-D 4096 int64"

CASE = {
    "id": 35,
    "name": "identity_long",
    "kernel": "void musa::dnn::unary::kernel_unary<long, musa::dnn::unary::IdentityOp, long, long, long, 128>(...)",
    "subclass": "逐元素/类型转换/填充",
    "upstream": "—",
    "csv_row": 35,
    "calls": 304,
    "profiler_avg_ms": 0.002262,
    "dtype": "int64",
    "shape_provenance": "1188B_profiler_unique_ops_by_category_zf.xlsx + "
                        "021-1188B-real-ops-11-11-record.xlsx "
                        "(x1w_1188B_128k_ac-full_rank-8.json)",
    "backward": False,
}


class Model(nn.Module):
    """int64 恒等拷贝（索引缓冲复制）"""

    def __init__(self):
        super().__init__()
        pass

    def forward(self, x):
        return x.clone()


def get_init_inputs():
    return []


def get_inputs():
    torch.manual_seed(20261204)
    return [torch.randint(0, 100000, (4096,), dtype=torch.int64)]
