"""Shared look for every figure and animation (light surface, fixed categorical order, thin marks)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OTHER = "#b5b4ae"

# 10 KU types -> the 7 slots the paper uses (tasks.py maps Problem = context + question, etc.)
GROUP = {"context": "Problem", "question": "Problem", "method": "Method", "procedure": "Method",
         "result": "Result", "interpretation": "Result", "claim": "Claim", "evidence": "Evidence",
         "implication": "Implication", "limitation": "Limitation"}
GROUPS = ["Problem", "Method", "Result", "Claim", "Evidence", "Implication", "Limitation"]
GROUP_COLOR = dict(zip(GROUPS, SERIES))
EDIT_COLOR = {"direction": SERIES[0], "negation": SERIES[1], "number": SERIES[2], "substitution": SERIES[3]}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2, "font.family": "DejaVu Sans",
})


def field_colors(fields, k=7):
    """Top-k fields keep a slot in fixed order (by size); the rest fold into Other."""
    import pandas as pd
    top = list(pd.Series(fields).value_counts().index[:k])
    return {f: SERIES[i] for i, f in enumerate(top)}, top
