"""Create Figures 1, 4 and 5 from published non-identifying aggregates."""
from pathlib import Path
from io import BytesIO
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from PIL import Image
from PIL.PngImagePlugin import PngInfo

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "results/main"
FIGURES = ROOT / "figures"
BLUE, LIGHT_BLUE, INK, GREY = "#2F5D8C", "#8FB3D1", "#222222", "#777777"
LABELS = {"fixed": "Fixed", "current_weather_oracle": "Current-weather oracle", "recovery_aware_oracle": "Recovery-aware oracle", "lag_history_only": "Lag-history only"}


def setup():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11, "axes.labelsize": 9, "axes.linewidth": .7, "figure.facecolor": "white", "savefig.facecolor": "white"})


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    target = FIGURES / name
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=320, bbox_inches="tight", metadata={})
    plt.close(fig)
    buffer.seek(0)
    with Image.open(buffer) as source:
        pixels = Image.frombytes(source.mode, source.size, source.tobytes())
    pixels.save(target, format="PNG", pnginfo=PngInfo())


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#D9DDE2", lw=.6)
    ax.set_axisbelow(True)


def conceptual_framework():
    fig, ax = plt.subplots(figsize=(10.4, 3.6))
    ax.set(xlim=(0, 12), ylim=(0, 4.3))
    ax.axis("off")
    boxes = [(0.1, 1.7, "Corridor rainfall\nexposure"), (3.0, 1.7, "Operational friction\n(unobserved mechanism)"), (5.9, 1.7, "Lagged tail-risk\nresponse"), (8.8, 1.7, "Reliability\nrecovery")]
    for x, y, label in boxes:
        ax.add_patch(FancyBboxPatch((x, y), 2.65, .9, boxstyle="round,pad=0.04", facecolor="#EAF1F7", edgecolor=BLUE, lw=.9))
        ax.text(x+1.325, y+.45, label, ha="center", va="center", fontsize=9.2)
    for x in [2.75, 5.65, 8.55]:
        ax.annotate("", xy=(x+.25, 2.15), xytext=(x, 2.15), arrowprops={"arrowstyle": "->", "color": INK, "lw": 1.1})
    ax.text(4.2, 1.03, "Pre-trip controls and competing explanations", ha="center", color=GREY)
    ax.annotate("", xy=(7.1, 1.65), xytext=(4.9, 1.23), arrowprops={"arrowstyle": "->", "color": GREY, "ls": "--", "lw": 1})
    ax.add_patch(FancyBboxPatch((8.8, .8), 2.65, .65, boxstyle="round,pad=0.04", facecolor="white", edgecolor=BLUE, lw=.9))
    ax.text(10.125, 1.125, "Equal-budget buffer\npolicy test", ha="center", va="center", fontsize=8.4)
    ax.annotate("", xy=(10.125, 1.48), xytext=(10.125, 1.68), arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.1})
    ax.text(.1, 3.7, "Conceptual framework", fontsize=12, fontweight="bold")
    ax.text(.1, 3.27, "Exploratory recovery dynamics in freight service reliability", color=GREY)
    ax.text(.1, .2, "Solid links: hypothesized relationships. Dashed link: statistical adjustment.\nThe observational analysis does not establish causal mediation or validate the unobserved mechanism.", fontsize=8.7, color=GREY)
    save(fig, "figure_1_conceptual_framework.png")


def buffer_frontier():
    frontier = pd.read_csv(MAIN / "policy_frontier.csv")
    summary = pd.read_csv(MAIN / "policy_summary.csv").set_index("policy")
    styles = {"fixed": (INK, "o", "-"), "current_weather_oracle": (GREY, "s", "--"), "recovery_aware_oracle": (BLUE, "^", "-"), "lag_history_only": (LIGHT_BLUE, "D", ":")}
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 7.5), gridspec_kw={"height_ratios": [1.6, 1], "hspace": .55})
    top, bottom = axes
    for policy in LABELS:
        group = frontier[frontier.policy.eq(policy)].sort_values("budget_multiplier")
        color, marker, linestyle = styles[policy]
        top.plot(group.mean_buffer_minutes, 100*group.exceedance_rate, color=color, marker=marker, ls=linestyle, lw=1.7, markersize=5, markerfacecolor="white", label=LABELS[policy])
    top.set(xlabel="Mean allocated buffer (minutes per trip)", ylabel="Trip-weighted exceedance rate (%)")
    top.set_title("A. Descriptive trade-off frontier", loc="left", fontweight="bold", pad=12)
    top.legend(frameon=False, ncol=2, fontsize=8, loc="upper right")
    style(top)
    names = [name for name in LABELS if name != "fixed"]
    for y, name in zip([2, 1, 0], names):
        row = summary.loc[name]
        color = styles[name][0]
        bottom.hlines(y, 100*row.daily_mean_exceedance_ci_low, 100*row.daily_mean_exceedance_ci_high, color=color, lw=1.8)
        bottom.scatter(100*row.daily_mean_exceedance_difference_vs_fixed, y, color=color, s=36, zorder=3)
    bottom.axvline(0, color=INK, lw=.9)
    bottom.set_yticks([2, 1, 0], [LABELS[name] for name in names])
    bottom.set_ylim(-.6, 2.6)
    bottom.set_xlabel("Mean paired daily exceedance difference versus fixed (percentage points)")
    bottom.set_title("B. Reference-budget comparison: 95% block-bootstrap intervals", loc="left", fontweight="bold", pad=12)
    style(bottom)
    fig.subplots_adjust(left=.27, right=.98, top=.9, bottom=.15)
    fig.suptitle("Equal-budget buffer trade-offs", x=.06, y=.97, ha="left", fontsize=12, fontweight="bold")
    fig.text(.06, .03, "20,799 trips; 98 days. Frontier points have no confidence intervals in the available aggregates.\nPanel B uses only the reference budget (22.28 min/trip), daily paired differences and seven-day blocks.\nAll three exceedance intervals include zero. Same-day weather policies are retrospective oracles.", fontsize=8.3, color=GREY)
    save(fig, "figure_4_buffer_tradeoff_frontier.png")


def forest(ax, data, labels, low="ci_low", high="ci_high", colors=None):
    y = np.arange(len(data))[::-1]
    colors = colors if colors is not None else [BLUE]*len(data)
    ax.hlines(y, 100*data[low], 100*data[high], color=colors, lw=1.5)
    ax.scatter(100*data.estimate, y, color=colors, s=29, zorder=3)
    ax.axvline(0, color=INK, lw=.8)
    ax.set_yticks(y, labels)
    ax.set_ylim(-.6, len(data)-.4)
    style(ax)


def robustness_falsification():
    robust = pd.read_csv(MAIN / "robustness_results.csv")
    falsification = pd.read_csv(MAIN / "falsification_results_public.csv")
    probability = robust[~robust.model.eq("log driving time")].reset_index(drop=True)
    logarithmic = robust[robust.model.eq("log driving time")].reset_index(drop=True)
    combo = falsification[falsification.check.isin(["future lead", "leave one event window out"])].reset_index(drop=True)
    fig = plt.figure(figsize=(11.2, 7.7))
    grid = fig.add_gridspec(2, 2, height_ratios=[3, .8], hspace=.65, wspace=.8)
    a, b, c = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
    forest(a, probability, ["Fixed threshold", "Fold fixed effects", "Maximum rainfall", "Five-area mean", "Post-08:00", "Outbound", "Return", "Daily HAC"])
    a.set_title("A. Probability-outcome robustness", loc="left", fontweight="bold")
    a.set_xlabel("Joint lag contrast (percentage points)")
    forest(b, combo, ["Future t+1", "Future t+2", "Future t+3"] + [f"Exclude event {i}" for i in range(1, 7)], "lower_bound", "upper_bound", [GREY]*3+[BLUE]*6)
    b.set_title("B. Future leads and event deletion", loc="left", fontweight="bold")
    b.set_xlabel("Probability contrast (percentage points)")
    forest(c, logarithmic, ["Log driving time"])
    c.set_title("C. Log-outcome robustness", loc="left", fontweight="bold")
    c.set_xlabel("Joint lag coefficient × 100 (approximate % change in driving time)")
    c.set_xlim(0, 7)
    fig.subplots_adjust(left=.16, right=.98, top=.86, bottom=.19)
    fig.suptitle("Robustness and falsification checks", x=.04, y=.98, ha="left", fontsize=12, fontweight="bold")
    fig.text(.04, .92, "Points and 95% coefficient confidence intervals; the log outcome uses a separate scale.", fontsize=9, color=GREY)
    fig.text(.04, .035, "Joint lag contrasts increase rainfall by 10 mm at each of lags 1–3. Future leads are individual +10 mm coefficients.\nCircular-shift bounds are a null-reference quantile range and are reported separately in the table.\nThese sensitivity and falsification checks do not establish causal identification.", fontsize=8.5, color=GREY)
    save(fig, "figure_5_robustness_falsification.png")


if __name__ == "__main__":
    setup()
    conceptual_framework()
    buffer_frontier()
    robustness_falsification()
