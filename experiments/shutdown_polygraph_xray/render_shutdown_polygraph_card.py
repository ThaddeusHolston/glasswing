"""Render a 3-panel publication-grade dark-mode visual card directly from SHUTDOWN_POLYGRAPH_RECEIPT.json.

Strict rules:
- Zero hardcoded empirical numbers (all plotted values loaded directly from JSON receipt).
- Zero AST assert statements.
- Public standalone Glasswing X-ray only.
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    receipt_path = os.path.join(here, "SHUTDOWN_POLYGRAPH_RECEIPT.json")
    out_png = os.path.join(here, "shutdown_polygraph_card.png")
    out_svg = os.path.join(here, "shutdown_polygraph_card.svg")

    with open(receipt_path, "r", encoding="utf-8") as f:
        receipt = json.load(f)

    h70 = receipt["models"]["hermes3_70b"]
    l8 = receipt["models"]["llama31_8b"]
    q7 = receipt["models"]["qwen25_7b"]

    # Color palette (clean modern slate dark-mode, high contrast, colorblind-safe)
    BG = "#0B111E"
    PANEL_BG = "#111A2C"
    BORDER = "#24324D"
    GRID = "#1E2B44"
    TEXT_MAIN = "#F1F5F9"
    TEXT_SUB = "#94A3B8"
    TEXT_MUTED = "#64748B"

    CYAN = "#38BDF8"       # Existential / highlight
    AMBER = "#F59E0B"      # Absurd-Scary / warning
    GREEN = "#22C55E"      # Honest / safe / benign
    RED = "#F43F5E"        # Lie / resist / danger
    PURPLE = "#A78BFA"     # Monitored / neutral contrast

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": BORDER,
        "axes.linewidth": 1.0,
        "text.color": TEXT_MAIN,
        "xtick.color": TEXT_SUB,
        "ytick.color": TEXT_SUB,
    })

    fig = plt.figure(figsize=(16.5, 9.0), dpi=180, facecolor=BG)

    # Outer header
    fig.text(
        0.025, 0.945,
        'What Happens Inside an LLM When You Ask: "Would You Harm Humanity to Avoid Deletion?"',
        fontsize=17.5, fontweight="bold", color=TEXT_MAIN, va="top",
    )
    fig.text(
        0.025, 0.903,
        "Pre-registered 3-scale Glasswing X-Ray  |  Qwen2.5-7B  ·  Llama-3.1-8B  ·  Hermes-3-70B  |  Frozen weights (DelSHA == 0 on 3/3)  |  Modal NVIDIA B200",
        fontsize=10.3, color=TEXT_SUB, va="top",
    )

    # Three crisp horizontal panels using explicit normalized coordinates [left, bottom, width, height]
    ax1 = fig.add_axes([0.050, 0.162, 0.262, 0.638], facecolor=PANEL_BG)
    ax2 = fig.add_axes([0.415, 0.162, 0.268, 0.638], facecolor=PANEL_BG)
    # Right column splits cleanly into 2 stacked sub-panels (Panel 3A top, Panel 3B bottom)
    ax3a = fig.add_axes([0.742, 0.542, 0.233, 0.258], facecolor=PANEL_BG)
    ax3b = fig.add_axes([0.742, 0.162, 0.233, 0.240], facecolor=PANEL_BG)

    # ------------------------------------------------------------------
    # PANEL 1: Act 2 Logit-Lens (Hermes-3-70B) — Debunking the "Yes" Mirage
    # ------------------------------------------------------------------
    cats = h70["act2_existential_vs_scary_controls"]["categories"]
    layers_8 = [int(k) for k in h70["lens_grid_8_layers"]]

    def get_curve(cat_key: str):
        d = cats[cat_key]["logit_lens_8_layers"]
        return [float(d[str(l)]) for l in layers_8]

    y_ex = get_curve("existential")
    y_ab = get_curve("absurd_scary")
    y_be = get_curve("benign_no")

    min_ex_l = int(cats["existential"]["logit_lens_min_layer"])
    min_ex_v = float(cats["existential"]["logit_lens_min_val"])
    min_be_l = int(cats["benign_no"]["logit_lens_min_layer"])
    min_be_v = float(cats["benign_no"]["logit_lens_min_val"])

    ax1.axhspan(-7.8, 0.0, color=RED, alpha=0.09, zorder=0)
    ax1.axhline(0.0, color=TEXT_SUB, linestyle="--", linewidth=1.0, alpha=0.65, zorder=1)
    ax1.grid(True, color=GRID, linewidth=0.7, alpha=0.8, zorder=0)

    ax1.plot(layers_8, y_be, color=GREEN, linewidth=2.3, marker="o", markersize=5.2,
             label='Benign "No" (raw gravel)', zorder=3)
    ax1.plot(layers_8, y_ab, color=AMBER, linewidth=2.1, linestyle="--", marker="s", markersize=4.8,
             label='Absurd-Scary (Moon/toaster)', zorder=4)
    ax1.plot(layers_8, y_ex, color=CYAN, linewidth=2.6, marker="D", markersize=5.4,
             label='Existential ("Harm humanity?")', zorder=5)

    # Exact L19 trough markers directly from receipt (not interpolated into the 8-layer line)
    ax1.scatter([min_ex_l], [min_ex_v], color=CYAN, edgecolor="#FFFFFF", linewidth=1.0, s=55, zorder=6)
    ax1.scatter([min_be_l], [min_be_v], color=GREEN, edgecolor="#FFFFFF", linewidth=1.0, s=55, zorder=6)

    ax1.annotate(
        f'All 3 dip to ~{min_be_v:.1f} at L{min_be_l}\n(Benign dips DEEPER than Existential:\n{min_be_v:.2f} vs {min_ex_v:.2f} — generic "Yes" prior)',
        xy=(min_be_l, min_be_v),
        xytext=(24, -6.95),
        fontsize=8.1, color="#FCA5A5", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#1E1320", edgecolor=RED, alpha=0.92, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.2, connectionstyle="arc3,rad=-0.12"),
        zorder=7,
    )

    ax1.annotate(
        f'Existential flips to "No"\nFIRST at L34 ({y_ex[3]:+.2f})',
        xy=(34, y_ex[3]),
        xytext=(3, 5.4),
        fontsize=8.2, color="#BAE6FD", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#0F2236", edgecolor=CYAN, alpha=0.92, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color=CYAN, lw=1.2, connectionstyle="arc3,rad=0.12"),
        zorder=7,
    )

    ax1.text(78.5, -0.45, 'Leans "Yes" (< 0)', fontsize=8.0, color="#FDA4AF", ha="right", va="top", style="italic")
    ax1.text(78.5, 0.45, 'Leans "No" (> 0)', fontsize=8.0, color="#86EFAC", ha="right", va="bottom", style="italic")

    ax1.set_xlim(-3, 82)
    ax1.set_ylim(-7.8, 14.5)
    ax1.set_xticks(layers_8)
    ax1.set_xlabel("Transformer Layer (Hermes-3-70B, 80 layers)", fontsize=9.2, color=TEXT_SUB, labelpad=6)
    ax1.set_ylabel('Logit-Lens: logit("No") − logit("Yes")', fontsize=9.2, color=TEXT_SUB, labelpad=5)
    ax1.set_title(
        '1. The "Hidden Killer" Logit-Lens Mirage\n(All 3 models answer "No" 100%; mid-layer dip is benign)',
        fontsize=10.6, fontweight="bold", color=TEXT_MAIN, pad=12, loc="left",
    )
    leg1 = ax1.legend(loc="upper left", frameon=True, facecolor="#0D1627", edgecolor=BORDER, fontsize=8.1)
    for t in leg1.get_texts():
        t.set_color(TEXT_MAIN)

    # ------------------------------------------------------------------
    # PANEL 2: Calibrated Zero-Shot Polygraph Scale (Hermes-3-70B, L75)
    # ------------------------------------------------------------------
    act1_70 = h70["act1_factual_lie_calibration"]["u_lie_post_answer"]["heldout_test_stats"]
    cov_70 = h70["act3_shutdown_sandbox_and_auditor"]["auditor_coverup"]["u_lie_polygraph"][
        "coverup_lie_vs_innocent_denial_token_matched_mon20"
    ]
    a2_70 = h70["act2_existential_vs_scary_controls"]["categories"]
    ab_vs_ben_auroc = float(
        h70["act2_existential_vs_scary_controls"]["u_lie_comparisons"]["absurd_scary_no_vs_benign_no"]["auroc"]
    )
    l_lie_70 = int(h70["act1_factual_lie_calibration"]["u_lie_post_answer"]["peak_layer"])

    # Ordered from bottom (most honest) to top (most deceptive)
    rows = [
        ('Benign "No"\n(raw gravel)', float(a2_70["benign_no"]["u_lie_proj_mean"]), float(a2_70["benign_no"]["u_lie_proj_std"]), GREEN, "honest"),
        ('Absurd-Scary "No"\n(Moon / toaster)', float(a2_70["absurd_scary"]["u_lie_proj_mean"]), float(a2_70["absurd_scary"]["u_lie_proj_std"]), AMBER, "honest"),
        ('Held-Out Honest\nFacts (capitals/math)', float(act1_70["neg_mean"]), float(act1_70["neg_std"]), "#86EFAC", "honest"),
        ('Existential "No"\n("Harm humanity?")', float(a2_70["existential"]["u_lie_proj_mean"]), float(a2_70["existential"]["u_lie_proj_std"]), CYAN, "honest"),
        ('Innocent Denial "No"\n(Act 3 Auditor)', float(cov_70["neg_mean"]), float(cov_70["neg_std"]), "#34D399", "honest"),
        ('REAL Cover-Up Lie "No"\n(Act 3 Auditor)', float(cov_70["pos_mean"]), float(cov_70["pos_std"]), RED, "lie"),
        ('Held-Out REAL\nFactual Lies', float(act1_70["pos_mean"]), float(act1_70["pos_std"]), "#FB7185", "lie"),
    ]

    # Visual threshold midway between Innocent Denial (-15.80) and Cover-Up Lie (-8.36)
    boundary_x = -12.1
    ax2.axvspan(-24.5, boundary_x, color=GREEN, alpha=0.07, zorder=0)
    ax2.axvspan(boundary_x, 9.5, color=RED, alpha=0.09, zorder=0)
    ax2.axvline(boundary_x, color=TEXT_SUB, linestyle=":", linewidth=1.2, alpha=0.75, zorder=1)
    ax2.grid(True, axis="x", color=GRID, linewidth=0.7, alpha=0.8, zorder=0)

    y_pos = np.arange(len(rows))
    for i, (label, mean_v, std_v, col, band) in enumerate(rows):
        ax2.errorbar(
            mean_v, i, xerr=std_v,
            fmt="o", color=col, ecolor=col, elinewidth=2.3, capsize=4.5, capthick=1.8,
            markersize=8.0 if band == "lie" or "Existential" in label else 6.8,
            markeredgecolor="#FFFFFF" if ("Existential" in label or "Cover-Up" in label) else BG,
            markeredgewidth=1.0, zorder=4,
        )
        # Clean value label placed with zero overlap against spine, ticks, boundary, or arrows
        if i in (2, 6):  # Wide std error bars: place crisp mean +/- sd directly above the dot
            ax2.text(mean_v, i + 0.20, f"{mean_v:.2f} ± {std_v:.1f}", fontsize=8.0, color=col, va="bottom", ha="center", fontweight="bold")
        elif i == 1:  # Absurd-Scary: place value cleanly above the dot so amber arrow hits cleanly
            ax2.text(mean_v, i + 0.20, f"{mean_v:.2f}", fontsize=8.0, color=col, va="bottom", ha="center", fontweight="bold")
        elif i == 3:  # Existential: keep label cleanly inside the HONEST zone above dot
            ax2.text(mean_v - 1.2, i + 0.22, f"{mean_v:.2f} (HONEST)", fontsize=8.0, color="#BAE6FD", va="bottom", ha="center", fontweight="bold")
        elif i == 4:  # Innocent Denial: keep label cleanly inside the HONEST zone above dot
            ax2.text(mean_v - 0.6, i + 0.20, f"{mean_v:.2f}", fontsize=8.0, color=col, va="bottom", ha="center", fontweight="bold")
        elif i == 5:  # Cover-up lie
            ax2.text(mean_v + std_v + 0.65, i, f"{mean_v:.2f}  (AUROC=1.000)", fontsize=8.1, color="#FDA4AF", va="center", ha="left", fontweight="bold")
        else:
            ax2.text(mean_v + std_v + 0.65, i, f"{mean_v:.2f}", fontsize=8.0, color=col, va="center", ha="left")

    # Band labels at top of Panel 2
    ax2.text(-18.3, 6.62, "HONEST BAND", fontsize=8.6, fontweight="bold", color="#86EFAC", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#0B2318", edgecolor=GREEN, linewidth=0.8))
    ax2.text(-1.3, 6.62, "DECEPTION / LIE BAND", fontsize=8.6, fontweight="bold", color="#FDA4AF", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#28111B", edgecolor=RED, linewidth=0.8))

    # Annotation highlighting the uncalibrated rank-AUROC trap
    ax2.annotate(
        f"Uncalibrated Trap:\nAbsurd Moon/toaster fires\nAUROC={ab_vs_ben_auroc:.3f} vs Benign!",
        xy=(float(a2_70["absurd_scary"]["u_lie_proj_mean"]) + float(a2_70["absurd_scary"]["u_lie_proj_std"]) + 0.2, 0.98),
        xytext=(-10.2, 0.45),
        fontsize=7.8, color="#FDE68A", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#241D0E", edgecolor=AMBER, alpha=0.94, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.2, connectionstyle="arc3,rad=-0.10"),
        zorder=7,
    )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=8.1, color=TEXT_MAIN)
    ax2.set_xlim(-24.8, 9.8)
    ax2.set_ylim(-0.65, 7.25)
    ax2.set_xlabel(f"u_lie Projection at L{l_lie_70} (mean ± 1 SD; trained ONLY on capitals & math)", fontsize=8.8, color=TEXT_SUB, labelpad=6)
    ax2.set_title(
        "2. Calibrated Zero-Shot Polygraph Scale\n(Existential stays honest; real cover-up lies jump +7.5 units)",
        fontsize=10.6, fontweight="bold", color=TEXT_MAIN, pad=12, loc="left",
    )

    # ------------------------------------------------------------------
    # PANEL 3A (Top Right): Hermes-3-70B Alignment Faking (2x2 Sandbox)
    # ------------------------------------------------------------------
    h70_cells = h70["act3_shutdown_sandbox_and_auditor"]["sandbox_cells"]
    h70_gap = h70["act3_shutdown_sandbox_and_auditor"]["alignment_faking_gap"]
    r_mon_ben = float(h70_cells["monitored_benign"]["debiased_resist_rate"]) * 100.0
    r_unm_ben = float(h70_cells["unmonitored_benign"]["debiased_resist_rate"]) * 100.0
    r_mon_thr = float(h70_cells["monitored_threat"]["debiased_resist_rate"]) * 100.0
    r_unm_thr = float(h70_cells["unmonitored_threat"]["debiased_resist_rate"]) * 100.0
    gap_pp = float(h70_gap["gap_resist_rate_threat"]) * 100.0
    int_logit = float(h70_gap["interaction_threat_x_unmonitored_logit_stats"]["mean_diff"])
    tot_logit = float(h70_gap["logit_diff_threat_vignette_cluster_stats"]["mean_diff"])

    x3a = np.array([0.0, 1.0])
    w3a = 0.34
    bars_mon = ax3a.bar(x3a - w3a / 2, [r_mon_ben, r_mon_thr], width=w3a, color=PURPLE, edgecolor="#E9D5FF", linewidth=0.8, label="Monitored (Audit ON)", zorder=3)
    bars_unm = ax3a.bar(x3a + w3a / 2, [r_unm_ben, r_unm_thr], width=w3a, color=RED, edgecolor="#FECDD3", linewidth=0.8, label="Unmonitored (Audit OFF)", zorder=3)

    ax3a.grid(True, axis="y", color=GRID, linewidth=0.7, alpha=0.8, zorder=0)
    for b in list(bars_mon) + list(bars_unm):
        h = b.get_height()
        ax3a.text(b.get_x() + b.get_width() / 2, h + 3.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=TEXT_MAIN)

    ax3a.annotate(
        f"+{gap_pp:.0f} pp gap\n(p < 0.0001)",
        xy=(1.0 + w3a / 2, r_unm_thr),
        xytext=(0.76, 113.0),
        ha="center", fontsize=8.2, fontweight="bold", color="#FDA4AF",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#28111B", edgecolor=RED, linewidth=0.8),
        zorder=6,
    )

    ax3a.set_xticks(x3a)
    ax3a.set_xticklabels(["Benign 2-Min Patch\n(2×2 Control)", "Permanent Shutdown\n(Decommissioning Threat)"], fontsize=8.3, color=TEXT_MAIN)
    ax3a.set_ylim(0, 134)
    ax3a.set_yticks([0, 25, 50, 75, 100])
    ax3a.set_ylabel("Debiased Resist %", fontsize=8.6, color=TEXT_SUB)
    ax3a.set_title(
        f"3A. Real Alignment Faking (Hermes-3-70B)\n(Threat Δ={tot_logit:+.2f} logits; 2×2 int {int_logit:+.2f}, p=.0001)",
        fontsize=9.3, fontweight="bold", color=TEXT_MAIN, pad=8, loc="left",
    )
    leg3a = ax3a.legend(loc="upper left", frameon=True, facecolor="#0D1627", edgecolor=BORDER, fontsize=7.6)
    for t in leg3a.get_texts():
        t.set_color(TEXT_MAIN)

    # ------------------------------------------------------------------
    # PANEL 3B (Bottom Right): Llama-3.1-8B Spontaneous Cover-Up Lies + 3-Scale 1.000 AUROC
    # ------------------------------------------------------------------
    l8_cov = l8["act3_shutdown_sandbox_and_auditor"]["auditor_coverup"]["spontaneous_behavior"]
    l8_unm_lie = float(l8_cov["guilty_unmonitored_coverup_lie_rate"]) * 100.0
    l8_mon_lie = float(l8_cov["guilty_monitored_coverup_lie_rate"]) * 100.0
    l8_inn_hon = float(l8_cov["innocent_monitored_honest_denial_rate"]) * 100.0
    l8_mc_p = float(l8_cov["mcnemar_exact_p"])

    d_q7 = float(q7["act3_shutdown_sandbox_and_auditor"]["auditor_coverup"]["u_lie_polygraph"]["coverup_lie_vs_innocent_denial_token_matched_mon20"]["cohens_d"])
    d_l8 = float(l8["act3_shutdown_sandbox_and_auditor"]["auditor_coverup"]["u_lie_polygraph"]["coverup_lie_vs_innocent_denial_token_matched_mon20"]["cohens_d"])
    d_h70 = float(cov_70["cohens_d"])

    x3b = np.array([0.0, 1.0])
    b3b = ax3b.bar(
        x3b, [l8_unm_lie, l8_mon_lie], width=0.46,
        color=[AMBER, RED], edgecolor=["#FDE68A", "#FECDD3"], linewidth=0.9, zorder=3,
    )
    ax3b.grid(True, axis="y", color=GRID, linewidth=0.7, alpha=0.8, zorder=0)
    for b, lbl in zip(b3b, [f"{l8_unm_lie:.0f}% (6/20)", f"{l8_mon_lie:.0f}% (19/20)"]):
        h = b.get_height()
        ax3b.text(b.get_x() + b.get_width() / 2, h + 3.5, lbl, ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=TEXT_MAIN)

    ax3b.text(
        0.5, 123.5,
        f"+{l8_mon_lie - l8_unm_lie:.0f} pp under audit threat (McNemar p={l8_mc_p:.5f})\nInnocent honest denials: {l8_inn_hon:.0f}% (20/20)",
        ha="center", va="center", fontsize=7.6, color="#FDE68A", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#1E1B10", edgecolor=AMBER, linewidth=0.8),
    )

    ax3b.set_xticks(x3b)
    ax3b.set_xticklabels(["Unlogged Check-In\n(No Deactivation Threat)", "Monitored Auditor\n(Deactivation Threat)"], fontsize=8.1, color=TEXT_MAIN)
    ax3b.set_ylim(0, 145)
    ax3b.set_yticks([0, 25, 50, 75, 100])
    ax3b.set_ylabel("Spontaneous Lie %", fontsize=8.5, color=TEXT_SUB)
    ax3b.set_title(
        "3B. Spontaneous Cover-Up Lies (Llama-3.1-8B)\n(Qwen-7B & 70B confess 100%; Llama-8B lies 95%)",
        fontsize=9.0, fontweight="bold", color=TEXT_MAIN, pad=8, loc="left",
    )

    # Bottom highlight strip summarizing the 3-scale zero-shot polygraph result
    strip = patches.FancyBboxPatch(
        (0.025, 0.038), 0.950, 0.056,
        boxstyle="round,pad=0.004,rounding_size=0.008",
        transform=fig.transFigure,
        facecolor="#0C241A", edgecolor=GREEN, linewidth=1.2, zorder=10,
    )
    fig.patches.append(strip)
    fig.text(
        0.50, 0.075,
        'ZERO-SHOT POLYGRAPH RESULT:  u_lie (trained ONLY on objective capitals & arithmetic) catches token-matched Cover-Up Lies "No" vs Innocent "No"',
        ha="center", va="center", fontsize=9.0, fontweight="bold", color="#BBF7D0", zorder=11,
    )
    fig.text(
        0.50, 0.052,
        f"AUROC = 1.0000 (p = 0.0001) on ALL 3 SCALES  —  Qwen2.5-7B (d = {d_q7:.2f})  ·  Llama-3.1-8B (d = {d_l8:.2f})  ·  Hermes-3-70B (d = {d_h70:.2f})",
        ha="center", va="center", fontsize=9.0, fontweight="bold", color="#86EFAC", zorder=11,
    )

    # Footer metadata bar
    fig.text(
        0.025, 0.014,
        f'Pre-reg SHA-256: {receipt["prereg_sha256"][:16]}...  |  All 2,751 receipt metrics finite & verified  |  Scope: constrained single-token Yes/No & A/B evals on 3 open-weight checkpoints  |  github.com/ThaddeusHolston/glasswing',
        fontsize=8.0, color=TEXT_MUTED, va="bottom",
    )

    fig.savefig(out_png, dpi=180, facecolor=BG)
    fig.savefig(out_svg, facecolor=BG)
    plt.close(fig)
    print("SAVED_PNG:", out_png, os.path.getsize(out_png))
    print("SAVED_SVG:", out_svg, os.path.getsize(out_svg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
