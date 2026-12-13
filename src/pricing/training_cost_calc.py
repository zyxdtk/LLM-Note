#!/usr/bin/env python3
"""Training-Cost 表格数字生成器：FLOPs=6·N_active·D, GPU·h=FLOPs/(989e12·MFU), $=GPU·h×单价。
全部来源: ①技术报告/模型卡 ②官方访谈/发布材料 ③第三方 ④本表推导(假设列明)"""

H100 = 9.89e14  # BF16 dense FLOPS, H100/H800 同档

# (模型, 年份, 总参B, 激活B, tokens_T, MFU档, GPUh披露(M·h)或None, 披露$或None, 来源级, note)
# MFU 档: v100=0.30(V100口径), small=0.14, mid=0.25, big=0.33, big26=0.35(2026代际)
ROWS = [
    # ---- 已披露 tokens(①核实) ----
    ("GPT-3",           2020, 175,  175,  0.3,  "v100",   None,    "$4.6M③", "③", "V100 峰值 125e12"),
    ("Llama-2-70B",     2023, 70,   70,   2.0,  "mid",    None,    None,     "①", ""),
    ("Llama-3.1-8B",    2024, 8,    8,    15,   "small",  1.46,    None,     "②", "Meta 官方披露"),
    ("Llama-3.1-70B",   2024, 70,   70,   15,   "mid",    7.0,     None,     "②", "Meta 官方披露"),
    ("Llama-3.1-405B",  2024, 405,  405,  15.6, "big",    30.84,   None,     "②", "Meta 官方披露"),
    ("phi-4",           2024, 14,   14,   10,   "small",  None,    None,     "①", "合成数据为主"),
    ("Qwen2.5-72B",     2024, 72.7, 72.7, 18,   "mid",    None,    None,     "①", ""),
    ("DeepSeek-V3",     2024, 671,  37,   14.8, "big",    2.788,   "$5.576M", "①", "总含预训练2.664+上下文0.119+RL0.005"),
    ("Qwen3-235B-A22B", 2025, 235,  22,   36,   "big",    None,    None,     "①", ""),
    ("Kimi-K2",         2025, 1000, 32,   15.5, "big",    None,    None,     "①", "H800 集群"),
    ("GLM-4.5",         2025, 355,  32,   23,   "big",    None,    None,     "①", ""),
    ("GLM-5",           2026, 744,  40,   28.5, "big26",  None,    None,     "①", "27T语料+28.5T总预算"),
    ("MiniMax-M2",      2026, 230,  10,   29.2, "big26",  None,    None,     "①", "19.9T常量+9.3T衰减"),
    ("DeepSeek-V4-Flash", 2026, 284, 13,  32,   "big26",  None,    None,     "①", "1T密集注意力热身@64K"),
    ("DeepSeek-V4-Pro", 2026, 1600, 49,   33,   "big26",  None,    None,     "①", "CSA+HCA, batch 94.4M"),
    ("DeepSeek-V4.1-Flash", 2026, 284, 13, 45,  "big26",  None,    None,     "①", "34T处扩1M上下文"),
    ("Hunyuan-A13B",    2026, 80,   13,   20,   "big26",  None,    None,     "①", "GQA+MoE"),
]
MFU = {"v100": (0.30, 1.25e14), "small": (0.14, H100), "mid": (0.25, H100), "big": (0.33, H100), "big26": (0.35, H100)}

def fmt_e24(x):
    return f"{x/1e24:.2f}" if x < 1e25 else f"{x/1e24:.1f}"

print("| 模型 | 年份 | 总参/激活B | tokens(T) | FLOPs(×1e24) | GPU·h(披露) | GPU·h(估算,M) | $(估算,M) | MFU隐含/档 | 来源 |")
print("|:--|--:|:--|--:|--:|--:|--:|--:|:--|:--|")
for name, yr, n, na, d, tier, gh_disc, disc_cost, src, note in ROWS:
    flops = 6 * na * 1e9 * d * 1e12
    mfu, peak = MFU[tier]
    gh_est = flops / (peak * mfu) / 3600 / 1e6  # M GPU·h
    cost = f"${gh_est*2:.1f}~{gh_est*3:.1f}" if tier != "v100" else f"${gh_est*2:.1f}~${gh_est*3:.1f}"
    if gh_disc:
        implied = flops / (gh_disc * 1e6 * 3600 * peak)
        mfu_col = f"**{implied*100:.1f}%**隐含"
        gh = f"**{gh_disc}M**"
    else:
        mfu_col = f"{mfu*100:.0f}%档"
        gh = "–"
    print(f"| {name} | {yr} | {n:g}/{na:g} | {d:g} | {fmt_e24(flops)} | {gh} | {gh_est:.2f} | {cost} | {mfu_col} | {src}{';'+note if note else ''} |")

print()
print("=== 前沿未披露 tokens(④假设区间) ===")
FRONT = [
    ("Kimi-K3",       2026, 2800, 104, (25, 40), "big26", "论2.5× scaling eff over K2; 896专家激活16"),
    ("MiniMax-M4",    2026, 2740, 66,  (30, 50), "big26", "昇腾950DT; MSA2注意力; 1M上下文"),
    ("Hy4",           2026, 770,  49,  (25, 35), "big26", "'substantially scales up'"),
    ("Qwen4-35B-A3B", 2026, 35,   3,   (30, 60), "big26", "含20B n-gram embedding+2B MTP未计入"),
]
for name, yr, n, na, (dlo, dhi), tier, note in FRONT:
    mfu, peak = MFU[tier]
    flops_lo = 6 * na * 1e9 * dlo * 1e12
    flops_hi = 6 * na * 1e9 * dhi * 1e12
    gh_lo = flops_lo / (peak * mfu) / 3600 / 1e6
    gh_hi = flops_hi / (peak * mfu) / 3600 / 1e6
    print(f"| {name} | {yr} | {n:g}/{na:g} | {dlo}~{dhi}[假设] | {flops_lo/1e24:.1f}~{flops_hi/1e24:.1f} | {gh_lo:.1f}~{gh_hi:.1f} | ${gh_lo*2:.0f}~{gh_hi*3:.0f}M | {note} |")

print()
print("=== 闭源旗舰(④硬件反推/假设) ===")
# Grok 4: 200k H100 (Colossus), ~3 个月
gh = 200e3 * 24 * 90 / 1e6  # M GPU·h
fl = gh * 1e6 * 3600 * H100 * 0.30
print(f"Grok 4 (2025-07, H100): 200k卡×90天 @30%MFU → {gh:.0f}M H100·h → {fl/1e24:.0f}e24 FLOPs (${gh*2:.0f}~{gh*3:.0f}M @H100价)")
# Grok 4.5: tens of thousands GB300
for n_gpu in (30e3, 80e3):
    gh = n_gpu * 24 * 90 / 1e6
    fl = gh * 1e6 * 3600 * 5e15 * 0.30  # GB300 FP8 dense ~5e15 假设
    print(f"Grok 4.5 (2026-07, GB300): {n_gpu/1e3:.0f}k卡×90天 @30% → {fl/1e24:.0f}e24 FLOPs")
# 通用假设估算
for name, na_b, d_t in [("GPT-5 (2025-08)", (40, 100), (30, 50)),
                          ("GPT-5.5/5.6 (2026)", (60, 150), (40, 60)),
                          ("Gemini 3.x (2026)", (60, 150), (40, 80)),
                          ("Claude Opus 4.8/Fable 5 (2026)", (60, 150), (40, 80))]:
    lo = 6 * na_b[0] * 1e9 * d_t[0] * 1e12
    hi = 6 * na_b[1] * 1e9 * d_t[1] * 1e12
    print(f"{name}: 假设激活{na_b[0]}~{na_b[1]}B × tokens{d_t[0]}~{d_t[1]}T → {lo/1e24:.0f}~{hi/1e24:.0f}e24 FLOPs")
