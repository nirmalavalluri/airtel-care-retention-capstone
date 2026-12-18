"""Part C, Task 5: three chart functions. Each returns a matplotlib Figure; nothing is ever saved to disk.
Every title states the finding with its number."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _closed(tickets):
    return tickets[tickets["resolution_hours"].notna()]


def chart_city_bar(tickets):
    """Mean resolution hours of the four metro cities. Bars start at 0 and need no legend."""
    t = _closed(tickets)
    means = t[t["city"].isin(METROS)].groupby("city")["resolution_hours"].mean().reindex(METROS)
    worst = means.idxmax()
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#c0392b" if c == worst else "#95a5a6" for c in means.index]
    ax.bar(means.index, means.values, color=colors)
    for i, v in enumerate(means.values):
        ax.text(i, v + 0.3, "%.1f" % v, ha="center")
    ax.set_ylim(0, means.max() * 1.15)
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_title("%s is slowest: %.1f h mean vs %.1f h in %s"
                 % (worst, means.max(), means.min(), means.idxmin()))
    return fig


def chart_resolution_hist(tickets):
    """Distribution of resolution_hours: right-skewed, so the median sits below the mean."""
    h = _closed(tickets)["resolution_hours"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(h, bins=40, color="#2e86c1")
    ax.axvline(h.median(), color="black", linestyle="--")
    ax.axvline(h.mean(), color="#c0392b", linestyle="-")
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Closed tickets")
    ax.set_title("Right-skewed: median %.1f h, mean %.1f h (skew %.2f)" % (h.median(), h.mean(), h.skew()))
    return fig


def chart_corr_heatmap(features):
    """Correlation matrix of the numeric columns of outputs/subscriber_features.csv."""
    num = features.select_dtypes(include="number")
    corr = num.corr()
    target = corr["churned"].drop("churned")
    top = target.abs().idxmax()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(np.arange(len(corr)), corr.columns)
    fig.colorbar(im, ax=ax)
    ax.set_title("Leak warning: %s has r = %.2f with churn" % (top, target[top]))
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    for fig in (chart_city_bar(pd.read_csv("data/clean/tickets.csv")),
                chart_resolution_hist(pd.read_csv("data/clean/tickets.csv")),
                chart_corr_heatmap(pd.read_csv("outputs/subscriber_features.csv"))):
        print(fig.axes[0].get_title())
        plt.close(fig)
