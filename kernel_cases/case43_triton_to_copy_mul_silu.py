"""ew05_triton_to_copy_mul_silu（真实形状版）— Triton 融合 cast + mul + SiLU（SwiGLU 前向）:
          triton_poi_fused__to_copy_mul_silu_0

形状来源（唯一权威）:
  算子清单/性能 : 1188B_profiler_unique_ops_by_category_zf.xlsx / sheet "逐元素与激活" / 第 5 行
  真实输入形状  : 021-1188B-real-ops-11-11-record.xlsx
  trace         : x1w_1188B_128k_ac-full_rank-8.json（seq 131072 / CP 8 / TP 8 / 每卡 16384 tokens）
  记录          : 融合 cast + mul + silu；numel = 324978×128 = 41,597,184（grid×block 反推）
  上层          : self（Triton 融合 kernel，无 aten 父算子）
  profiler 真实平均: 1.4910 ms（128 次调用）
  grid/block    : [324978,1,1] / [128,1,1]
  自洽校核      : numel = 41597184；有效带宽 = 167.4 GB/s（249583104 B / 1491.0 us），
                  受 launch 开销与访存模式共同影响。

语义（激活函数-SwiGLU/SiLU）:
  参考实现: torch.nn.functional.silu(x) * y

注意: SwiGLU 前向的 gate/up 相乘 + 激活，被 Triton 融合为单 kernel。
"""
import torch
import torch.nn as nn

# ---- real per-rank dims (1188B, seq 131072 / CP 8 / TP 8) ----
NUMEL = 41597184      # 由 grid×block×vec 反推（或 record 中显式给出）
SHAPE = "silu(x) * y，1-D 41,597,184"

CASE = {
    "id": 5,
    "name": "triton_to_copy_mul_silu",
    "kernel": "triton_poi_fused__to_copy_mul_silu_0",
    "subclass": "激活函数-SwiGLU/SiLU",
    "upstream": "self（Triton 融合 kernel，无 aten 父算子）",
    "csv_row": 5,
    "calls": 128,
    "profiler_avg_ms": 1.491021,
    "dtype": "bf16",
    "shape_provenance": "1188B_profiler_unique_ops_by_category_zf.xlsx + "
                        "021-1188B-real-ops-11-11-record.xlsx "
                        "(x1w_1188B_128k_ac-full_rank-8.json)",
    "backward": False,
}


class Model(nn.Module):
    """Triton 融合 cast + mul + SiLU（SwiGLU 前向）"""

    def __init__(self):
        super().__init__()
        pass

    def forward(self, x, y):
        return torch.nn.functional.silu(x) * y


def get_init_inputs():
    return []


def get_inputs():
    torch.manual_seed(20261204)
    return [torch.randn(41597184).to(torch.bfloat16),
            torch.randn(41597184).to(torch.bfloat16)]
