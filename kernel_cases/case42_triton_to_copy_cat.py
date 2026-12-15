"""ew04_triton_to_copy_cat（真实形状版）— Triton 融合 cast + cat（CP 反向 packed dq/dk 拼接）:
          triton_poi_fused__to_copy_cat_0

形状来源（唯一权威）:
  算子清单/性能 : 1188B_profiler_unique_ops_by_category_zf.xlsx / sheet "逐元素与激活" / 第 4 行
  真实输入形状  : 021-1188B-real-ops-11-11-record.xlsx
  trace         : x1w_1188B_128k_ac-full_rank-8.json（seq 131072 / CP 8 / TP 8 / 每卡 16384 tokens）
  记录          : 融合 cast + cat；numel = 702695×128 = 89,944,960（grid×block 反推）
  上层          : self（Triton 融合 kernel，无 aten 父算子）
  profiler 真实平均: 3.7946 ms（64 次调用）
  grid/block    : [702695,1,1] / [128,1,1]
  自洽校核      : numel = 89944960；有效带宽 = 142.2 GB/s（539669760 B / 3794.6 us），
                  受 launch 开销与访存模式共同影响。

语义（逐元素/类型转换/填充）:
  参考实现: torch.cat([a.float(), b.float()], dim=0)

注意: Triton 自动融合产生，无对应单一 aten 算子；reference 用 cat + float 复现语义。
"""
import torch
import torch.nn as nn

# ---- real per-rank dims (1188B, seq 131072 / CP 8 / TP 8) ----
NUMEL = 89944960      # 由 grid×block×vec 反推（或 record 中显式给出）
SHAPE = "cat([a, b]) 1-D 89,944,960（a,b 各 44,972,480）"

CASE = {
    "id": 4,
    "name": "triton_to_copy_cat",
    "kernel": "triton_poi_fused__to_copy_cat_0",
    "subclass": "逐元素/类型转换/填充",
    "upstream": "self（Triton 融合 kernel，无 aten 父算子）",
    "csv_row": 4,
    "calls": 64,
    "profiler_avg_ms": 3.794564,
    "dtype": "bf16",
    "shape_provenance": "1188B_profiler_unique_ops_by_category_zf.xlsx + "
                        "021-1188B-real-ops-11-11-record.xlsx "
                        "(x1w_1188B_128k_ac-full_rank-8.json)",
    "backward": False,
}


class Model(nn.Module):
    """Triton 融合 cast + cat（CP 反向 packed dq/dk 拼接）"""

    def __init__(self):
        super().__init__()
        pass

    def forward(self, a, b):
        return torch.cat([a.float(), b.float()], dim=0)


def get_init_inputs():
    return []


def get_inputs():
    torch.manual_seed(20261204)
    return [torch.randn(44972480).to(torch.bfloat16),
            torch.randn(44972480).to(torch.bfloat16)]
