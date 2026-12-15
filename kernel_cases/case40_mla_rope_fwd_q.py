"""attn05（真实形状版）— MLA YaRN RoPE forward for Q（原地）: rotary_fwd_q_kernel

形状来源（唯一权威）:
  算子清单/性能 : 1188B_profiler_unique_ops_by_category_zf.xlsx / sheet "Attention与RoPE" / 第 5 行
  真实输入形状  : 021-1188B-real-ops-11-11-record.xlsx
  trace         : x1w_1188B_128k_ac-full_rank-8.json（seq 131072 / CP 8 / 每卡 16384 tokens）
  记录          : q(16384,1,128,192) + cos,sin(16384,1,1,64) -> q(16384,1,128,192)（原地 RoPE）
  profiler 真实平均: 0.44 ms（128 次调用）
  grid/block    : [16384,2,1] / [128,1,1]
  自洽校核      : 读 q 16384*128*192*2B = 0.80GB + cos/sin 4MB + 写 q 0.80GB ≈ 1.61GB/次；
                  1.61GB / 0.44ms ≈ 3.66 TB/s（读+写同址，L2 命中率高，故有效带宽偏高）。

语义: 对 q 的最后 64 维（qk_pos_emb 部分）做 half-split 旋转，前 128 维（nope）保持不变。
      q[..., 128:192] 的 64 维按 (x1,x2) 交错配对旋转。
注意: 旧 kernel_cases 版 SEQ=4096 作废；仅 S 4096->16384。
"""

import torch
import torch.nn as nn

# ---- real per-rank dims (xlsx record, 128k seq / CP 8) ----
SEQ = 16384
BATCH = 1
NHEADS = 128
K_DIM = 128
EMB = 64

CASE = {
    "id": 5,
    "name": "mla_rope_fwd_q",
    "kernel": "rotary_fwd_q_kernel",
    "subclass": "Attention与RoPE",
    "calls": 64,
    "dtype": "bf16",
    "csv_row": 5,
    "profiler_avg_ms": 0.4384,
    "shape_provenance": "1188B_profiler_unique_ops_by_category_zf.xlsx + "
                        "021-1188B-real-ops-11-11-record.xlsx "
                        "(x1w_1188B_128k_ac-full_rank-8.json)",
    "backward": False,
}


class Model(nn.Module):
    """原地对 q[..., K_DIM:] 做 half-split RoPE。"""

    def __init__(self, k_dim=K_DIM, emb=EMB):
        super().__init__()
        self.k_dim = k_dim
        self.emb = emb

    def forward(self, q, cos, sin):
        half = self.emb // 2
        x = q[..., self.k_dim:].float()
        x1, x2 = x[..., 0::2], x[..., 1::2]
        c1, s1 = cos[..., :half], sin[..., :half]
        c2, s2 = cos[..., half:], sin[..., half:]
        left = x1 * c1 - x2 * s1
        right = x2 * c2 + x1 * s2
        q[..., self.k_dim:] = torch.cat([left, right], dim=-1).to(q.dtype)
        return q


def get_init_inputs():
    return [K_DIM, EMB]


def get_inputs():
    torch.manual_seed(20261204)
    q = torch.randn(SEQ, BATCH, NHEADS, K_DIM + EMB).to(torch.bfloat16)
    theta = 1.0 / (10000.0 ** (torch.arange(0, EMB, 2, dtype=torch.float32) / EMB))
    pos = torch.arange(SEQ, dtype=torch.float32)
    ang = pos[:, None] * theta[None, :]
    cos = torch.cat([ang.cos(), ang.cos()], dim=-1).view(SEQ, 1, 1, EMB)
    sin = torch.cat([ang.sin(), ang.sin()], dim=-1).view(SEQ, 1, 1, EMB)
    return [q, cos, sin]
