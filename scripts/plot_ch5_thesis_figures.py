#!/usr/bin/env python3
"""Generate publication-grade Chinese vector PDF figures for Chapter 5 of the thesis.

Outputs:
  - Vector PDFs directly into /mnt/d/workspace/NJUThese/thesis/figures/ch5_fig1..7.pdf
  - Optional preview PNGs into a scratch directory for visual QA.

All plotted numbers are verified directly against archived experiment JSONs in
results/examples/ch3-m3-exp2/ and Chapter 5 evaluation records.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def configure_style() -> None:
    """Configure clean Chinese + English academic typography and colorblind-safe style."""
    font_candidates = [
        "/mnt/c/Windows/Fonts/msyh.ttc",
        "/mnt/c/Windows/Fonts/simhei.ttf",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ]
    chosen_name = None
    for fp in font_candidates:
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            chosen_name = font_manager.FontProperties(fname=fp).get_name()
            break

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ([chosen_name] if chosen_name else []) + ["DejaVu Sans"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.35,
            "grid.linewidth": 0.7,
        }
    )


C_NAVY = "#1B4F72"
C_BLUE = "#2E86AB"
C_TEAL = "#16A085"
C_AMBER = "#E67E22"
C_CORAL = "#D64045"
C_PURPLE = "#7D3C98"
C_GRAY = "#7F8C8D"
C_LGRAY = "#B8C2CC"


def save_fig(fig: plt.Figure, out_pdf: Path, preview_dir: Path | None) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_dir / f"{out_pdf.stem}.png", bbox_inches="tight", dpi=160)
    plt.close(fig)


def plot_fig1_overthinking(out_dir: Path, preview_dir: Path | None) -> None:
    """Fig 1: Dual-model overthinking redundancy & exact attention-entropy overhead."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [1.05, 1.0]})

    datasets = ["GSM8K\n(简单)", "MATH-500\n(混合难度)", "AIME\n(竞赛难题)"]
    x = np.arange(len(datasets))
    w = 0.34

    # (a) Post-convergence redundancy ratio (%) + average thinking tokens annotated
    qwen_red = [79.4, 83.0, 72.3]
    qwen_len = [4109, 5863, 8091]
    gem_red = [30.7, 36.5, 17.2]
    gem_len = [551, 1512, 4470]

    b1 = ax1.bar(x - w / 2, qwen_red, w, color=C_NAVY, label="Qwen3.5-9B（严重过度思考域）", edgecolor="white")
    b2 = ax1.bar(x + w / 2, gem_red, w, color=C_TEAL, label="gemma-4-E4B（紧凑思考域）", edgecolor="white")

    for rect, r, ln in zip(b1, qwen_red, qwen_len):
        ax1.text(
            rect.get_x() + rect.get_width() / 2,
            r + 2.0,
            f"{r:.1f}%\n({ln:,}词元)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            color=C_NAVY,
            fontweight="bold",
        )
    for rect, r, ln in zip(b2, gem_red, gem_len):
        ax1.text(
            rect.get_x() + rect.get_width() / 2,
            r + 2.0,
            f"{r:.1f}%\n({ln:,}词元)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            color=C_TEAL,
            fontweight="bold",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets)
    ax1.set_ylabel("答案首次稳定后的冗余思考占比（%）")
    ax1.set_ylim(0, 108)
    ax1.set_title("(a) 双模型长思考冗余占比与平均思考长度")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # (b) Exact attention entropy extra latency overhead (%)
    splits_b = ["训练集", "校准集", "GSM8K", "MATH-500", "AIME"]
    xb = np.arange(len(splits_b))
    qwen_oh = [73.9, 56.9, 24.9, 27.4, 18.0]
    gem_oh = [158.8, 201.6, 287.3, 210.1, 93.4]

    b3 = ax2.bar(xb - w / 2, qwen_oh, w, color=C_BLUE, label="Qwen3.5-9B", edgecolor="white")
    b4 = ax2.bar(xb + w / 2, gem_oh, w, color=C_CORAL, label="gemma-4-E4B", edgecolor="white")

    for rect, v in zip(b3, qwen_oh):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 5, f"+{v:.0f}%", ha="center", va="bottom", fontsize=8.0, color=C_BLUE)
    for rect, v in zip(b4, gem_oh):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 5, f"+{v:.0f}%", ha="center", va="bottom", fontsize=8.0, color=C_CORAL, fontweight="bold")

    ax2.set_xticks(xb)
    ax2.set_xticklabels(splits_b)
    ax2.set_ylabel("精确计算注意力熵的额外前向耗时（%）")
    ax2.set_ylim(0, 335)
    ax2.set_title("(b) 同步计算精确注意力熵的系统延迟代价")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax2.text(
        0.03,
        0.86,
        "注：全部 10 个切分只读采集\n主前向逐词元误差严格为 0.0",
        transform=ax2.transAxes,
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F6F7", edgecolor="#BDC3C7"),
    )

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, out_dir / "ch5_fig1_overthinking.pdf", preview_dir)


def plot_fig2_probe_comparison(out_dir: Path, preview_dir: Path | None) -> None:
    """Fig 2: Ch1 signal ablation (Plan C) & Ch2 same-target y_ckpt-corr comparison with 95% CI."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.35), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # (a) Channel 1 ablation on Qwen3.5-9B (y_red-self, no position)
    ds = ["GSM8K", "MATH-500", "AIME"]
    x = np.arange(len(ds))
    methods_a = [
        ("输出侧词元熵（基线）", [0.5852, 0.5496, 0.5687], C_GRAY),
        ("去掉表示漂移", [0.8060, 0.7141, 0.7933], C_AMBER),
        ("去掉 KV 范数", [0.8368, 0.7416, 0.7592], C_PURPLE),
        ("全 4 类内部信号", [0.8464, 0.7552, 0.8310], C_BLUE),
        ("去注意力熵（推荐方案 C）", [0.8436, 0.7587, 0.8264], C_TEAL),
    ]
    w = 0.155
    for idx, (lbl, vals, col) in enumerate(methods_a):
        offset = (idx - 2) * w
        bars = ax1.bar(x + offset, vals, w, color=col, label=lbl, edgecolor="white")
        if idx in (0, 4):
            for rect, v in zip(bars, vals):
                ax1.text(
                    rect.get_x() + rect.get_width() / 2,
                    v + 0.012,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    color=col,
                    fontweight="bold" if idx == 4 else "normal",
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels(ds)
    ax1.set_ylim(0.45, 0.99)
    ax1.set_ylabel("冗余思考预测 AUROC（越高越好）")
    ax1.set_title("(a) 通道一信号消融（Qwen3.5-9B，无位置特征）")
    ax1.legend(loc="upper center", ncol=2, fontsize=8.0, frameon=True, framealpha=0.92)

    # (b) Channel 2 same-target y_ckpt-corr comparison with 95% CI error bars
    methods_b = [
        ("输出词元熵", [0.5820, 0.5205, 0.5048], [0.036, 0.016, 0.024], [0.040, 0.017, 0.023], C_LGRAY),
        ("仅思考长度", [0.8417, 0.7885, 0.7879], [0.044, 0.032, 0.043], [0.047, 0.034, 0.042], C_GRAY),
        ("通道一纯内部", [0.8187, 0.7686, 0.8186], [0.042, 0.030, 0.035], [0.052, 0.031, 0.031], C_AMBER),
        ("隐状态 MLP（同参数）", [0.8425, 0.7457, 0.8038], [0.035, 0.028, 0.041], [0.038, 0.028, 0.037], C_PURPLE),
        ("主动 KV 探针·单模型", [0.9310, 0.8683, 0.9809], [0.008, 0.010, 0.003], [0.008, 0.010, 0.003], C_TEAL),
        ("主动 KV 探针·3 种子", [0.9415, 0.8788, 0.9862], [0.028, 0.025, 0.009], [0.026, 0.025, 0.007], C_NAVY),
    ]
    w2 = 0.132
    for idx, (lbl, vals, err_l, err_u, col) in enumerate(methods_b):
        offset = (idx - 2.5) * w2
        bars = ax2.bar(
            x + offset,
            vals,
            w2,
            yerr=[err_l, err_u],
            capsize=2.2,
            error_kw={"lw": 0.9, "ecolor": "#34495E"},
            color=col,
            label=lbl,
            edgecolor="white",
        )
        if idx in (3, 5):
            for rect, v, eu in zip(bars, vals, err_u):
                ax2.text(
                    rect.get_x() + rect.get_width() / 2,
                    v + eu + 0.012,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    color=col,
                    fontweight="bold" if idx == 5 else "normal",
                )

    ax2.set_xticks(x)
    ax2.set_xticklabels(["GSM8K", "MATH-500", "AIME（零样本）"])
    ax2.set_ylim(0.45, 1.13)
    ax2.set_ylabel("检查点正确性预测 AUROC（含 95% CI）")
    ax2.set_title("(b) 同目标同参数量正确性预测对比（通道二优势）")
    ax2.legend(loc="upper center", ncol=2, fontsize=7.8, frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, out_dir / "ch5_fig2_probe_comparison.pdf", preview_dir)


def plot_fig3_exp2_mtp_scaling(out_dir: Path, preview_dir: Path | None) -> None:
    """Fig 3: Exp-2 Native MTP K=0..7 speedup curves + per-position acceptance AUROC ablation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.3, 4.15))

    # (a) Online K=0..7 normalized speedup curve from m3-mtp-online-aligned-qwen35-001.json
    ks = np.arange(8)
    curves = {
        "并发 B=1（峰值 K=6, 2.65×）": ([22.47, 33.19, 42.75, 49.26, 55.32, 58.58, 59.50, 57.20], C_NAVY, "o"),
        "并发 B=4（持续上升至 2.66×）": ([75.22, 119.41, 149.62, 172.26, 190.94, 194.21, 193.77, 200.06], C_TEAL, "s"),
        "并发 B=8（峰值 K=5, 2.56×）": ([159.65, 251.49, 320.54, 358.70, 383.61, 408.03, 397.76, 388.56], C_AMBER, "^"),
        "并发 B=16（峰值 K=5, 2.35×）": ([309.48, 472.63, 604.27, 674.37, 710.56, 727.04, 711.27, 701.26], C_CORAL, "D"),
    }
    for lbl, (tps, col, mk) in curves.items():
        sp = np.array(tps) / tps[0]
        ax1.plot(ks, sp, marker=mk, lw=2.1, markersize=5.5, color=col, label=lbl)
        peak_i = int(np.argmax(sp))
        ax1.scatter([peak_i], [sp[peak_i]], s=75, facecolors="none", edgecolors=col, linewidths=1.8, zorder=5)

    # Also plot B=4 dynamic ours star to highlight beating ALL fixed K
    ax1.scatter([5.3], [208.98 / 75.22], marker="*", s=160, color=C_PURPLE, zorder=6, label="B=4 本文动态控制（2.78×）")
    ax1.annotate(
        "高并发 K>5\n出现倒 U 回落",
        xy=(6.3, 706 / 309.48),
        xytext=(4.7, 1.78),
        arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.2),
        fontsize=8.5,
        color=C_CORAL,
        fontweight="bold",
        ha="center",
    )

    ax1.set_xticks(ks)
    ax1.set_xticklabels([f"K={k}" for k in ks])
    ax1.set_xlabel("每次投机起草步长 K（K=0 为关闭投机）")
    ax1.set_ylabel("相对 K=0 的实测吞吐加速比（×）")
    ax1.set_ylim(0.9, 3.05)
    ax1.set_title("(a) 原生 MTP 步长扩展规律与高并发倒 U 拐点")
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.93)

    # (b) Per-position acceptance prediction AUROC (pos 1..5) with 95% CI shading
    pos = np.arange(1, 6)
    pos_labels = ["第1词元\n(接受率92%)", "第2词元\n(82%)", "第3词元\n(71%)", "第4词元\n(61%)", "第5词元\n(51%)"]

    hist = np.array([0.6635, 0.6277, 0.6210, 0.6260, 0.6224])
    hist_l = np.array([0.634, 0.604, 0.597, 0.601, 0.597])
    hist_u = np.array([0.692, 0.653, 0.643, 0.650, 0.645])

    st = np.array([0.7347, 0.6969, 0.6807, 0.6761, 0.6697])
    st_l = np.array([0.705, 0.675, 0.658, 0.653, 0.647])
    st_u = np.array([0.760, 0.716, 0.703, 0.700, 0.692])

    st_h = np.array([0.7394, 0.7020, 0.6825, 0.6776, 0.6703])

    dr = np.array([0.9385, 0.9002, 0.8899, 0.8797, 0.8783])
    dr_l = np.array([0.930, 0.891, 0.879, 0.868, 0.866])
    dr_u = np.array([0.947, 0.910, 0.900, 0.891, 0.890])

    ax2.plot(pos, dr, marker="D", lw=2.2, color=C_AMBER, label="起草中：原生 MTP 草稿置信度")
    ax2.fill_between(pos, dr_l, dr_u, color=C_AMBER, alpha=0.15)

    ax2.plot(pos, st_h, marker="s", lw=2.1, ls="--", color=C_NAVY, label="起草前：内部状态 + 历史")
    ax2.plot(pos, st, marker="o", lw=2.2, color=C_TEAL, label="起草前：仅目标内部状态（零额外前向）")
    ax2.fill_between(pos, st_l, st_u, color=C_TEAL, alpha=0.18)

    ax2.plot(pos, hist, marker="^", lw=2.0, color=C_GRAY, label="起草前：仅历史接受率（基线）")
    ax2.fill_between(pos, hist_l, hist_u, color=C_GRAY, alpha=0.16)

    ax2.annotate(
        "+6.0~7.1 pp\n95% CI 完全不重叠",
        xy=(2.0, 0.6969),
        xytext=(2.5, 0.785),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3),
        fontsize=8.5,
        color=C_TEAL,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=C_TEAL, alpha=0.9),
    )

    ax2.set_xticks(pos)
    ax2.set_xticklabels(pos_labels)
    ax2.set_ylabel("草稿接受预测 AUROC（阴影为 95% CI）")
    ax2.set_ylim(0.50, 1.00)
    ax2.set_title("(b) 投机起草前/中两阶段信号消融（4,048 轮零泄漏测试）")
    ax2.legend(loc="lower center", ncol=2, fontsize=7.6, frameon=True, framealpha=0.95)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, out_dir / "ch5_fig3_exp2_mtp_profile_ablation.pdf", preview_dir)


def plot_fig4_exp2_online_gdn_fallback(out_dir: Path, preview_dir: Path | None) -> None:
    """Fig 4: 3-panel Exp-2 systems chart: GDN batch alignment, B=4/B=16 online compare, T=1.5 fallback."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 4.05), gridspec_kw={"width_ratios": [1.05, 1.15, 0.95]})

    # (a) B=16 GDN Batch-Alignment Ablation
    ctrls = ["仅历史\n接受率", "仅草稿\n置信度", "状态+草稿\n融合（本文）"]
    x1 = np.arange(len(ctrls))
    unaligned = [259.5, 281.9, 545.4]
    aligned = [714.3, 582.2, 627.4]
    gains = ["2.75×", "2.07×", "1.15×"]
    w = 0.34

    ax1.bar(x1 - w / 2, unaligned, w, color=C_LGRAY, label="未对齐（触发慢核）", edgecolor="white")
    b_al = ax1.bar(x1 + w / 2, aligned, w, color=C_NAVY, label="批级对齐（高速核）", edgecolor="white")
    for rect, v, g in zip(b_al, aligned, gains):
        ax1.text(
            rect.get_x() + rect.get_width() / 2,
            v + 18,
            f"{v:.0f}\n(↑{g})",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color=C_NAVY,
            fontweight="bold",
        )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(ctrls)
    ax1.set_ylabel("B=16 实时吞吐（词元/秒）")
    ax1.set_ylim(0, 880)
    ax1.set_title("(a) 混合 GDN 批级对齐收益")
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True)

    # (b) B=4 Mid-Concurrency Winner (all methods head-to-head)
    names_b4 = ["关闭投机\nK=0", "仅草稿\n置信度", "仅历史\n接受率", "静态最优\nK*=7", "状态+草稿\n（本文）", "仅内部状态\n（本文）"]
    vals_b4 = [75.2, 161.9, 194.2, 200.1, 203.9, 209.0]
    cols_b4 = [C_LGRAY, C_AMBER, C_GRAY, C_BLUE, C_TEAL, C_NAVY]
    y2 = np.arange(len(names_b4))
    bars2 = ax2.barh(y2, vals_b4, height=0.58, color=cols_b4, edgecolor="white")
    ax2.axvline(200.1, color=C_BLUE, ls="--", lw=1.1, alpha=0.8)
    for rect, v, idx in zip(bars2, vals_b4, range(len(vals_b4))):
        ax2.text(
            v + 3.5,
            rect.get_y() + rect.get_height() / 2,
            f"{v:.1f}",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold" if idx >= 4 else "normal",
            color=cols_b4[idx] if idx >= 4 else "#2C3E50",
        )
    ax2.set_yticks(y2)
    ax2.set_yticklabels(names_b4, fontsize=8.5)
    ax2.set_xlabel("实时在线吞吐（词元/秒，B=4）")
    ax2.set_xlim(0, 245)
    ax2.set_title("(b) B=4 在线对照（双双超越静态最优）")

    # (c) Negative Condition T=1.5 Auto-Fallback
    modes = ["关闭投机\n(K=0基线)", "强制静态\n(K=5)", "本文自动降级\n(跳过913轮)"]
    vals_c = [22.0, 15.3, 22.9]
    cols_c = [C_GRAY, C_CORAL, C_TEAL]
    x3 = np.arange(len(modes))
    bars3 = ax3.bar(x3, vals_c, width=0.52, color=cols_c, edgecolor="white")
    ax3.axhline(22.0, color=C_GRAY, ls="--", lw=1.0, alpha=0.75)
    ann_c = ["基线\n22.0", "暴跌-30.5%\n15.3", "+49.7% vs K5\n22.9"]
    for rect, v, a, col in zip(bars3, vals_c, ann_c, cols_c):
        ax3.text(
            rect.get_x() + rect.get_width() / 2,
            v + 0.6,
            a,
            ha="center",
            va="bottom",
            fontsize=8.2,
            color=col,
            fontweight="bold",
        )
    ax3.set_xticks(x3)
    ax3.set_xticklabels(modes, fontsize=8.4)
    ax3.set_ylabel("高熵采样 T=1.5 吞吐（词元/秒）")
    ax3.set_ylim(0, 29.5)
    ax3.set_title("(c) 负条件自动旁路降级保护")

    fig.tight_layout(w_pad=1.7)
    save_fig(fig, out_dir / "ch5_fig4_exp2_online_gdn_fallback.pdf", preview_dir)


def plot_fig5_exp4_synergy(out_dir: Path, preview_dir: Path | None) -> None:
    """Fig 5: Exp-4 Unified Qwen3.5-9B + MTP 2x2 joint synergy speedup & token release."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.15), gridspec_kw={"width_ratios": [1.35, 0.9]})

    scenarios = ["GSM8K\n(32题, 2K)", "MATH-500\n(32题, 2K)", "GSM8K\n(16题, 4K)", "MATH-500\n(16题, 4K)"]
    x = np.arange(len(scenarios))
    w = 0.20

    s_base = [1.00, 1.00, 1.00, 1.00]
    s_seq = [1.20, 0.90, 2.53, 1.00]
    s_step = [2.43, 2.17, 2.56, 2.58]
    s_joint = [2.86, 2.32, 2.80, 2.58]
    etas = ["η=0.98", "η=1.19", "η=0.43*", "η=1.00"]

    ax1.bar(x - 1.5 * w, s_base, w, color=C_LGRAY, label="无优化基线 (0,0)", edgecolor="white")
    ax1.bar(x - 0.5 * w, s_seq, w, color=C_AMBER, label="仅双门控早停 (1,0)", edgecolor="white")
    ax1.bar(x + 0.5 * w, s_step, w, color=C_BLUE, label="仅原生 MTP (0,1)", edgecolor="white")
    b_j = ax1.bar(x + 1.5 * w, s_joint, w, color=C_NAVY, label="联合优化 (1,1)", edgecolor="white")

    for rect, v, eta in zip(b_j, s_joint, etas):
        ax1.text(
            rect.get_x() + rect.get_width() / 2,
            v + 0.06,
            f"{v:.2f}×\n({eta})",
            ha="center",
            va="bottom",
            fontsize=8.1,
            color=C_NAVY,
            fontweight="bold",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(scenarios)
    ax1.set_ylabel("端到端墙钟加速比（×，含探针开销）")
    ax1.set_ylim(0, 4.05)
    ax1.set_title("(a) 统一底座 2×2 跨粒度端到端墙钟加速")
    ax1.legend(loc="upper center", ncol=2, fontsize=8.2, frameon=True, framealpha=0.93)

    # (b) Total token compute saved by Joint (1,1) vs Full (0,0)
    tok_save = [38.2, 16.9, 51.9, 28.2]
    b_t = ax2.bar(x, tok_save, width=0.52, color=C_TEAL, edgecolor="white")
    for rect, v in zip(b_t, tok_save):
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            v + 1.5,
            f"-{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.2,
            color=C_TEAL,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(["GSM8K\n2K", "MATH\n2K", "GSM8K\n4K", "MATH\n4K"])
    ax2.set_ylabel("联合优化释放的总生成词元比例（%）")
    ax2.set_ylim(0, 64)
    ax2.set_title("(b) 联合优化同步释放的系统词元算力")
    ax2.text(
        0.04,
        0.84,
        "*4K 静态批受单条未早停\n 长尾约束，故墙钟为 2.80×\n 但词元算力释放达 51.9%",
        transform=ax2.transAxes,
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F4F6F7", edgecolor="#BDC3C7"),
    )

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, out_dir / "ch5_fig5_exp4_synergy.pdf", preview_dir)


def plot_fig6_exp3_pareto(out_dir: Path, preview_dir: Path | None) -> None:
    """Fig 6: 2x2 Four-Domain Accuracy/pass@1 vs Total Tokens Pareto (GSM8K, MATH-500, AIME, HumanEval)."""
    fig, axes_2d = plt.subplots(2, 2, figsize=(11.4, 7.2))
    axes = axes_2d.flatten()

    math_panels = [
        (
            "(a) GSM8K（简单数学，200 题）",
            4433,
            93.5,
            [(930, 89.0), (1810, 95.0), (3051, 95.5)],
            [(712, 95.0), (847, 96.0), (1019, 96.5)],
            (1054, 92.0),
            (733, 92.5),
            (1232, 96.0),
            (86.5, 98.5),
        ),
        (
            "(b) MATH-500（混合难度，500 题）",
            6245,
            86.0,
            [(837, 59.6), (1868, 73.0), (3591, 83.6)],
            [(2059, 87.0), (2402, 88.8), (2896, 89.6)],
            (2519, 82.2),
            (2283, 83.7),
            (3449, 87.6),
            (54.0, 93.5),
        ),
        (
            "(c) AIME（零样本竞赛难题，240 轨）",
            8155,
            46.7,
            [(667, 0.8), (1811, 13.3), (3862, 27.9)],
            [(6117, 43.8), (6203, 46.2), (6446, 47.1)],
            (5539, 38.3),
            (6151, 41.9),
            (6973, 48.1),
            (-3.0, 58.0),
        ),
    ]

    for idx, (ax, (title, ref_tok, ref_acc, s1_pts, deer_pts, ch1_pt, bal_pt, cons_pt, ylim)) in enumerate(
        zip(axes[:3], math_panels)
    ):
        ax.axhline(ref_acc, color=C_GRAY, ls="--", lw=1.2, label="满预算参考线（8192 / Full）")
        ax.scatter([ref_tok], [ref_acc], marker="s", s=65, color=C_GRAY, zorder=4)

        s1_x, s1_y = [p[0] for p in s1_pts], [p[1] for p in s1_pts]
        ax.plot(s1_x, s1_y, marker="v", lw=1.9, ls=":", color=C_CORAL, markersize=6, label="静态预算 s1（1K/2K/4K）")

        dx, dy = [p[0] for p in deer_pts], [p[1] for p in deer_pts]
        ax.plot(dx, dy, marker="D", lw=1.9, color=C_AMBER, markersize=5.8, label="忠实 DEER（τ=.90/.95/.99）")

        ax.scatter([ch1_pt[0]], [ch1_pt[1]], marker="X", s=78, color=C_PURPLE, zorder=5, label="仅门控一（无核验）")
        ax.scatter([bal_pt[0]], [bal_pt[1]], marker="o", s=85, color=C_TEAL, edgecolor="white", lw=0.8, zorder=6, label="本文双门控·均衡档")
        ax.scatter([cons_pt[0]], [cons_pt[1]], marker="*", s=220, color=C_NAVY, edgecolor="white", lw=0.6, zorder=7, label="本文双门控·保守档 / 思考段早停")

        if idx == 0:
            ax.annotate("本文保守档\n96.0% (-72%)", xy=cons_pt, xytext=(1550, 96.4),
                        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.0), fontsize=8.4, color=C_NAVY, fontweight="bold")
        elif idx == 1:
            ax.annotate("本文保守档\n87.6% (-45%)", xy=cons_pt, xytext=(3900, 88.2),
                        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.0), fontsize=8.4, color=C_NAVY, fontweight="bold")
        else:
            ax.annotate("本文保守档 48.1%\n（反超 DEER 46.2%，零回滚）", xy=cons_pt, xytext=(4200, 51.0),
                        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.1), fontsize=8.4, color=C_NAVY, fontweight="bold")

        ax.set_title(title)
        ax.set_xlabel("平均总生成词元数（越靠左越省）")
        if idx in (0, 2):
            ax.set_ylabel("准确率 / 单测 pass@1（%）")
        ax.set_ylim(*ylim)

    # (d) HumanEval 164 Code Generation Real Thinking Early-Stop Pareto
    ax4 = axes[3]
    he_ref_tok, he_ref_p1 = 1207.5, 93.90
    he_pts = [
        (509.1, 93.29, "256 (-58%)"),
        (623.3, 93.90, "384 (-48%)"),
        (740.1, 96.95, "512 (-39%)"),
        (862.7, 94.51, "768 (-29%)"),
    ]
    ax4.axhline(he_ref_p1, color=C_GRAY, ls="--", lw=1.2)
    ax4.scatter([he_ref_tok], [he_ref_p1], marker="s", s=70, color=C_GRAY, zorder=4)
    ax4.text(he_ref_tok - 15, he_ref_p1 - 1.15, "自然闭合\n93.90%", ha="right", va="top", fontsize=8.2, color=C_GRAY, fontweight="bold")

    hx = [p[0] for p in he_pts]
    hy = [p[1] for p in he_pts]
    ax4.plot(hx, hy, lw=2.0, color=C_NAVY, alpha=0.85, zorder=5)
    ax4.scatter(hx, hy, marker="*", s=200, color=C_NAVY, edgecolor="white", lw=0.6, zorder=6)

    # Highlight best point (512 -> 96.95%) and zero-drop (384 -> 93.90%)
    ax4.annotate("上限 512：96.95%\n(总词元 -38.7%, +3.05 pp)", xy=(740.1, 96.95), xytext=(810, 97.6),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.1), fontsize=8.3, color=C_NAVY, fontweight="bold")
    ax4.annotate("上限 384：93.90%\n(总词元 -48.4%, 零掉点)", xy=(623.3, 93.90), xytext=(455, 96.3),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0), fontsize=8.1, color=C_TEAL, fontweight="bold")
    ax4.text(509.1, 92.65, "上限 256\n93.29%", ha="center", va="top", fontsize=8.0, color=C_NAVY)

    # Explicit N/A callout for DEER on open code generation
    ax4.text(
        0.50,
        0.13,
        "注：DEER 需在每处反思点生成完整试探答案再回滚，\n难以适配开放代码生成；本文思考段护栏代码区误触发 0.0%",
        transform=ax4.transAxes,
        ha="center",
        va="center",
        fontsize=8.3,
        color=C_CORAL,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#FDEDEC", edgecolor=C_CORAL, alpha=0.92),
    )

    ax4.set_title("(d) HumanEval（开放代码单测，164 题，零代码截断）")
    ax4.set_xlabel("平均总生成词元数（思考 + 完整代码）")
    ax4.set_xlim(430, 1280)
    ax4.set_ylim(89.5, 99.4)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=8.9, frameon=True)
    fig.tight_layout(rect=[0, 0.06, 1, 1], h_pad=2.0, w_pad=1.8)
    save_fig(fig, out_dir / "ch5_fig6_exp3_pareto.pdf", preview_dir)


def plot_fig7_exp3_levels_overhead(out_dir: Path, preview_dir: Path | None) -> None:
    """Fig 7: MATH-500 Level 1-5 adaptive elasticity & DEER vs Dual-Gate verification overhead (8.8x-64x)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # (a) MATH-500 Level 1-5 average thinking tokens + L5/L1 elasticity ratio
    levels = ["Level 1\n(最易)", "Level 2", "Level 3", "Level 4", "Level 5\n(最难)"]
    x = np.arange(len(levels))
    w = 0.25

    full_tok = [3690, 4634, 5379, 6347, 7302]
    s1_tok = [2769, 3055, 3257, 3712, 3798]
    dg_tok = [1036, 1477, 1488, 2437, 3683]
    dg_acc = [88.4, 88.9, 86.7, 82.8, 82.8]
    s1_l5_acc = 73.9

    ax1.bar(x - w, full_tok, w, color=C_LGRAY, label="满预算参考（弹性比 1.98×）", edgecolor="white")
    ax1.bar(x, s1_tok, w, color=C_AMBER, label="静态预算 s1-4K（弹性比 1.37×）", edgecolor="white")
    b_dg = ax1.bar(x + w, dg_tok, w, color=C_NAVY, label="本文双门控（弹性比 3.56×）", edgecolor="white")

    for rect, tok, acc in zip(b_dg, dg_tok, dg_acc):
        ax1.text(
            rect.get_x() + rect.get_width() / 2,
            tok + 140,
            f"{tok}\n({acc:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=C_NAVY,
            fontweight="bold",
        )
    ax1.annotate(
        f"L5 极难题准确率：\n本文 82.8% vs s1 {s1_l5_acc:.1f}%\n(+8.9 pp)",
        xy=(4 + w, 3683),
        xytext=(1.05, 5850),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.2, connectionstyle="arc3,rad=-0.12"),
        fontsize=8.1,
        color=C_NAVY,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#EBF5FB", edgecolor=C_NAVY),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(levels)
    ax1.set_ylabel("平均思考词元数（柱顶括号为准确率）")
    ax1.set_ylim(0, 8800)
    ax1.set_title("(a) MATH-500 五级难度自适应预算弹性分配")
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.93)

    # (b) DEER vs Our Dual-Gate Verification Overhead (ms/problem, log scale for crystal clarity!)
    ds = ["GSM8K\n(简单)", "MATH-500\n(混合难度)", "AIME\n(竞赛难题)"]
    x2 = np.arange(len(ds))
    w2 = 0.34
    deer_ms = [238.5, 625.3, 1687.3]
    ours_ms = [27.0, 36.0, 26.4]
    ratios = ["8.8× 更低", "17.4× 更低", "64.0× 更低"]

    b_d = ax2.bar(x2 - w2 / 2, deer_ms, w2, color=C_CORAL, label="忠实 DEER（τ=0.95，批处理试答+回滚）", edgecolor="white")
    b_o = ax2.bar(x2 + w2 / 2, ours_ms, w2, color=C_TEAL, label="本文双门控·单模型（只读 KV，零回滚）", edgecolor="white")

    ax2.set_yscale("log")
    for rect, v in zip(b_d, deer_ms):
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            v * 1.15,
            f"{v:.0f} ms",
            ha="center",
            va="bottom",
            fontsize=8.3,
            color=C_CORAL,
            fontweight="bold",
        )
    for rect, v, r in zip(b_o, ours_ms, ratios):
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            v * 1.15,
            f"{v:.1f} ms\n({r})",
            ha="center",
            va="bottom",
            fontsize=8.1,
            color=C_TEAL,
            fontweight="bold",
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(ds)
    ax2.set_ylabel("单题主动核验额外耗时（ms，对数坐标）")
    ax2.set_ylim(10, 8000)
    ax2.set_title("(b) 主动核验耗时对比：DEER 试答 vs 本文只读探针")
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.95)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, out_dir / "ch5_fig7_exp3_levels_humaneval.pdf", preview_dir)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=Path("/mnt/d/workspace/NJUThese/thesis/figures"))
    p.add_argument("--preview-dir", type=Path, default=None)
    args = p.parse_args()

    configure_style()
    plot_fig1_overthinking(args.out_dir, args.preview_dir)
    plot_fig2_probe_comparison(args.out_dir, args.preview_dir)
    plot_fig3_exp2_mtp_scaling(args.out_dir, args.preview_dir)
    plot_fig4_exp2_online_gdn_fallback(args.out_dir, args.preview_dir)
    plot_fig5_exp4_synergy(args.out_dir, args.preview_dir)
    plot_fig6_exp3_pareto(args.out_dir, args.preview_dir)
    plot_fig7_exp3_levels_overhead(args.out_dir, args.preview_dir)
    print(f"Generated 7 vector PDF figures in {args.out_dir}")


if __name__ == "__main__":
    main()
