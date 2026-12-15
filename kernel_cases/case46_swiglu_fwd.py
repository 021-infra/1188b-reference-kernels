"""ew10_swiglu_fwd（真实形状版）— SwiGLU 前向（MoE shared expert / dense FFN）:
          void musa::dnn::(anonymous namespace)::KernelSwiGlu<__mt_bfloat16, musa::dnn::FastDivmodU32>(...)

形状来源（唯一权威）:
  算子清单/性能 : 1188B_profiler_unique_ops_by_category_zf.xlsx / sheet "逐元素与激活" / 第 10 行
  真实输入形状  : 021-1188B-real-ops-11-11-record.xlsx
  trace         : x1w_1188B_128k_ac-full_rank-8.json（seq 131072 / CP 8 / TP 8 / 每卡 16384 tokens）
  记录          : x(16384,5120) → y(16384,2560)；numel = 5120×1024×8 = 41,943,040 = 16384×2560
  上层          : aten::_fused_swiglu_forward（128 次）
  profiler 真实平均: 0.1773 ms（128 次调用）
  grid/block    : [5120,1,1] / [1024,1,1]
  自洽校核      : numel = 41943040；有效带宽 = 946.0 GB/s（167772160 B / 177.3 us），
                  接近 HBM 有效带宽上界（memory-bound）。

语义（激活函数-SwiGLU/SiLU）:
  参考实现: silu(x[..., :2560]) * x[..., 2560:]

注意: 5120 = 2 × 2560（moe_ffn_hidden_size），前一半为 gate、后一半为 up。
"""
import torch
import torch.nn as nn

# ---- real per-rank dims (1188B, seq 131072 / CP 8 / TP 8) ----
NUMEL = 41943040      # 由 grid×block×vec 反推（或 record 中显式给出）
SHAPE = "x (16384, 5120) bf16 → y (16384, 2560)"

CASE = {
    "id": 10,
    "name": "swiglu_fwd",
    "kernel": "void musa::dnn::(anonymous namespace)::KernelSwiGlu<__mt_bfloat16, musa::dnn::FastDivmodU32>(...)",
    "subclass": "激活函数-SwiGLU/SiLU",
    "upstream": "aten::_fused_swiglu_forward（128 次）",
    "csv_row": 10,
    "calls": 128,
    "profiler_avg_ms": 0.177341,
    "dtype": "bf16",
    "shape_provenance": "1188B_profiler_unique_ops_by_category_zf.xlsx + "
                        "021-1188B-real-ops-11-11-record.xlsx "
                        "(x1w_1188B_128k_ac-full_rank-8.json)",
    "backward": False,
}


class Model(nn.Module):
    """SwiGLU 前向（MoE shared expert / dense FFN）"""

    def __init__(self):
        super().__init__()
        pass

    def forward(self, x):
        gate, up = x.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate) * up


def get_init_inputs():
    return []


def get_inputs():
    torch.manual_seed(20261204)
    return [torch.randn(16384, 5120).to(torch.bfloat16)]
