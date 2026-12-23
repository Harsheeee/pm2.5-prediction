"""Combine the per-lead refits and render a comparison for the README."""
import matplotlib.pyplot as plt
import pandas as pd

from neural import OUT, ROOT


def report(table):
    original = pd.read_csv(OUT / "part3_lead_time_metrics.csv")
    original["Method"] = original.Method.str.split(" (", regex=False).str[0].replace({
        "Persistence Baseline": "Persistence", "Part 1 Ridge Baseline": "Ridge",
        "Part 2 Winning Ensemble": "Ensemble"})
    new = table[table.removed == "none"].rename(columns={
        "lead": "Lead (hours)", **{f"{m.lower() if m=='Overall' else m}_{k.lower()}": f"{m} {k}"
        for m in ["Overall", "Sep", "Oct", "Nov"] for k in ["RMSE", "MAE"]}})
    scores = pd.concat([original, new.assign(Method="Neural")[original.columns]])
    scores = scores.sort_values("Lead (hours)", kind="stable")
    scores.to_csv(OUT / "comparison.csv", index=False)
    pivot = scores.pivot(index="Lead (hours)", columns="Method", values="Overall RMSE")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for name, color in zip(["Persistence", "Ridge", "Ensemble", "Neural"],
                           ["#85929e", "#8647ab", "#19578c", "#008474"]):
        axes[0].plot(pivot.index, pivot[name], "o-", label=name, color=color, lw=2)
    axes[0].set(xticks=pivot.index, xlabel="Hours before noon IST",
                ylabel="Station RMSE (µg/m³)", title="Noon forecasts across 468 stations")
    axes[0].legend(frameon=False, ncol=2, fontsize=9)
    diff = pivot.Neural - pivot.Ensemble
    bars = axes[1].barh(diff.index.astype(str), diff,
                        color=["#008474" if v < 0 else "#bd5837" for v in diff])
    axes[1].bar_label(bars, fmt="%+.2f", padding=4)
    axes[1].axvline(0, lw=1, color="#303030")
    axes[1].set(xlim=(-.8, 1.6), xlabel="RMSE change (µg/m³)  ·  lower is better",
                ylabel="Lead (hours)", title="Neural model minus original ensemble")
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle("Bihar PM2.5   /   September–November 2024 validation", fontweight="bold")
    fig.savefig(ROOT / "figures/comparison.png", dpi=160)
    plt.show()
    return scores
