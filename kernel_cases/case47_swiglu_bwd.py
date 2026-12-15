"""ew11_swiglu_bwd（真实形状版）— SwiGLU 反向（MoE shared expert / dense FFN）:
          void musa::dnn::(anonymous namespace)::KernelSwiGluBwd<__mt_bfloat16, musa::dnn::FastDivmodU32>(...)

形状来源（唯一权威）:
  算子清单/性能 : 1188B_profiler_unique_ops_by_category_zf.xlsx / sheet "逐元素与激活" / 第 11 行
  真实输入形状  : 021-1188B-real-ops-11-11-record.xlsx
  trace         : x1w_1188B_128k_ac-full_rank-8.json（seq 131072 / CP 8 / TP 8 / 每卡 16384 tokens）
  记录          : dout(16384,2560) + x(16384,5120) → dx(16384,5120)；numel = 5120×1024×8 = 41,943,040 = 16384×2560
  上层          : aten::_fused_swiglu_backward（64 次）
  profiler 真实平均: 0.3010 ms（64 次调用）
  grid/block    : [5120,1,1] / [1024,1,1]
  自洽校核      : numel = 41943040；有效带宽 = 836.2 GB/s（251658240 B / 301.0 us），
                  接近 HBM 有效带宽上界（memory-bound）。

语义（激活函数-SwiGLU/SiLU）:
  参考实现: dgate = dout*up*σ(gate)*(1+gate*(1-σ(gate))); dup = dout*silu(gate)

注意: d/dx[ silu(g)·u ] = u·σ(g)(1+g(1-σ(g)))；d/du = silu(g)。NUMEL 按 dout 元素计（16384×2560），输出 dx 为其 2 倍。
"""
import torch
import torch.nn as nn

# ---- real per-rank dims (1188B, seq 131072 / CP 8 / TP 8) ----
NUMEL = 41943040      # 由 grid×block×vec 反推（或 record 中显式给出）
SHAPE = "dout (16384, 2560) + x (16384, 5120) → dx (16384, 5120)"

CASE = {
    "id": 11,
    "name": "swiglu_bwd",
    "kernel": "void musa::dnn::(anonymous namespace)::KernelSwiGluBwd<__mt_bfloat16, musa::dnn::FastDivmodU32>(...)",
    "subclass": "激活函数-SwiGLU/SiLU",
    "upstream": "aten::_fused_swiglu_backward（64 次）",
    "csv_row": 11,
    "calls": 64,
    "profiler_avg_ms": 0.300959,
    "dtype": "bf16",
    "shape_provenance": "1188B_profiler_unique_ops_by_category_zf.xlsx + "
                        "021-1188B-real-ops-11-11-record.xlsx "
                        "(x1w_1188B_128k_ac-full_rank-8.json)",
    "backward": False,
}


class Model(nn.Module):
    """SwiGLU 反向（MoE shared expert / dense FFN）"""

    def __init__(self):
        super().__init__()
        pass

    def forward(self, dout, x):
        gate, up = x.chunk(2, dim=-1)
        sig = torch.sigmoid(gate)
        dgate = dout * up * sig * (1.0 + gate * (1.0 - sig))
        dup = dout * torch.nn.functional.silu(gate)
        return torch.cat([dgate, dup], dim=-1)


def get_init_inputs():
    return []


def get_inputs():
    torch.manual_seed(20261204)
    return [torch.randn(16384, 2560).to(torch.bfloat16),
            torch.randn(16384, 5120).to(torch.bfloat16)]
