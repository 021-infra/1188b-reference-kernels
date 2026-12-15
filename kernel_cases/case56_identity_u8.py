"""ew34_identity_u8（真实形状版）— uint8 恒等拷贝（掩码 / 布局字节搬运）:
          void musa::dnn::unary::kernel_unary<unsigned char, musa::dnn::unary::IdentityOp, unsigned int, unsigned char, unsigned char, 128>(...)

形状来源（唯一权威）:
  算子清单/性能 : 1188B_profiler_unique_ops_by_category_zf.xlsx / sheet "逐元素与激活" / 第 34 行
  真实输入形状  : 021-1188B-real-ops-11-11-record.xlsx
  trace         : x1w_1188B_128k_ac-full_rank-8.json（seq 131072 / CP 8 / TP 8 / 每卡 16384 tokens）
  记录          : numel = 8×128×8 = 8192（grid×block×vec 反推）
  上层          : —
  profiler 真实平均: 0.0024 ms（304 次调用）
  grid/block    : [8,1,1] / [128,1,1]
  自洽校核      : numel = 8192；有效带宽 = 6.7 GB/s（16384 B / 2.4 us），
                  数据量极小，纯 launch 开销主导（~2–5 us）。

语义（逐元素/类型转换/填充）:
  参考实现: x.clone()

注意: uint8 字节级恒等拷贝。
"""
import torch
import torch.nn as nn

# ---- real per-rank dims (1188B, seq 131072 / CP 8 / TP 8) ----
NUMEL = 8192      # 由 grid×block×vec 反推（或 record 中显式给出）
SHAPE = "1-D 8192 uint8"

CASE = {
    "id": 34,
    "name": "identity_u8",
    "kernel": "void musa::dnn::unary::kernel_unary<unsigned char, musa::dnn::unary::IdentityOp, unsigned int, unsigned char, unsigned char, 128>(...)",
    "subclass": "逐元素/类型转换/填充",
    "upstream": "—",
    "csv_row": 34,
    "calls": 304,
    "profiler_avg_ms": 0.002439,
    "dtype": "uint8",
    "shape_provenance": "1188B_profiler_unique_ops_by_category_zf.xlsx + "
                        "021-1188B-real-ops-11-11-record.xlsx "
                        "(x1w_1188B_128k_ac-full_rank-8.json)",
    "backward": False,
}


class Model(nn.Module):
    """uint8 恒等拷贝（掩码 / 布局字节搬运）"""

    def __init__(self):
        super().__init__()
        pass

    def forward(self, x):
        return x.clone()


def get_init_inputs():
    return []


def get_inputs():
    torch.manual_seed(20261204)
    return [torch.randint(0, 255, (8192,), dtype=torch.uint8)]
