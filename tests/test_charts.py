import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist  # noqa: E402


def tickets():
    return pd.read_csv("data/clean/tickets.csv")


def features():
    return pd.read_csv("outputs/subscriber_features.csv")


def has_digit(text):
    return any(ch.isdigit() for ch in text)


def test_city_bar_title_has_a_digit():
    fig = chart_city_bar(tickets())
    ax = fig.axes[0]
    assert has_digit(ax.get_title())
    plt.close(fig)


def test_city_bar_starts_at_zero():
    fig = chart_city_bar(tickets())
    ax = fig.axes[0]
    assert ax.get_ylim()[0] == 0
    plt.close(fig)


def test_city_bar_has_no_legend():
    fig = chart_city_bar(tickets())
    ax = fig.axes[0]
    assert ax.get_legend() is None
    plt.close(fig)


def test_hist_title_has_a_digit():
    fig = chart_resolution_hist(tickets())
    ax = fig.axes[0]
    assert has_digit(ax.get_title())
    plt.close(fig)


def test_hist_has_more_than_five_bars():
    fig = chart_resolution_hist(tickets())
    ax = fig.axes[0]
    assert len(ax.patches) > 5
    plt.close(fig)


def test_heatmap_title_has_a_digit():
    fig = chart_corr_heatmap(features())
    ax = fig.axes[0]
    assert has_digit(ax.get_title())
    plt.close(fig)
