"""Reusable plot functions for single-run and multi-run visualizations.

All functions follow the `plot_X(data, ax=None) -> Figure` pattern:
- If `ax` is None, creates a new figure and axes.
- Returns the Figure for further customization or saving.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from energy_community_game_theory.strategies import StrategyType

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from energy_community_game_theory.analysis import ConvergenceResult
    from energy_community_game_theory.experiments import RunSummary, SweepResult


# ── Consistent strategy colors ──────────────────────────────────────────

STRATEGY_COLORS: dict[str, str] = {
    "GREEDY": "#d62728",       # red
    "COOPERATIVE": "#2ca02c",  # green
    "ADAPTIVE": "#ff7f0e",     # orange
    "ARBITRAGEUR": "#1f77b4",  # blue
    "AUTARKIC": "#9467bd",     # purple
}

STRATEGY_ORDER = [s.value for s in StrategyType]


def _get_ax(ax: Axes | None, figsize: tuple[float, float] = (12, 5)) -> tuple[Figure, Axes]:
    """Return (fig, ax), creating new ones if ax is None."""
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
    return fig, ax


# ── Single-run plots (extracted from notebook 02) ───────────────────────


def plot_strategy_evolution(
    agent_df: pd.DataFrame,
    common_index: pd.DatetimeIndex,
    ax: Axes | None = None,
) -> Figure:
    """Stacked area chart of strategy distribution over time.

    Parameters
    ----------
    agent_df : pd.DataFrame
        Agent-level datacollector output (multi-indexed by Step, AgentID).
    common_index : pd.DatetimeIndex
        Hourly time axis (Step 1 → common_index[0]).
    """
    fig, ax = _get_ax(ax)

    df = agent_df.reset_index()
    df["Step"] = df["Step"].astype(int)
    df["date"] = common_index[(df["Step"] - 1).clip(0).values]
    df["day"] = df["date"].dt.date

    last_step_per_day = df.groupby("day")["Step"].transform("max")
    snapshot = df[df["Step"] == last_step_per_day]
    counts = snapshot.groupby(["day", "strategy"]).size().unstack(fill_value=0)

    col_order = [s for s in STRATEGY_ORDER if s in counts.columns]
    counts = counts[col_order]
    colors = [STRATEGY_COLORS[s] for s in col_order]

    counts.plot.area(ax=ax, alpha=0.8, color=colors)
    ax.set_ylabel("Number of households")
    ax.set_xlabel("")
    ax.set_title("Strategy distribution over time")
    ax.legend(title="Strategy", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    return fig


def plot_price_comparison(
    model_df: pd.DataFrame,
    spot_prices: np.ndarray,
    common_index: pd.DatetimeIndex,
    retail_price: float = 0.75,
    ax: Axes | None = None,
) -> Figure:
    """Daily-mean community clearing price vs spot and retail.

    Parameters
    ----------
    model_df : pd.DataFrame
        Model-level datacollector output.
    spot_prices : np.ndarray
        Hourly spot prices.
    common_index : pd.DatetimeIndex
        Hourly time axis.
    retail_price : float
        Grid retail price for reference line.
    """
    fig, ax = _get_ax(ax, figsize=(12, 4))

    df = model_df.copy()
    df["date"] = common_index
    df["spot_pln"] = spot_prices

    daily = df.set_index("date").resample("D").agg(
        clearing_price_pln=("clearing_price_pln", "mean"),
        spot_pln=("spot_pln", "mean"),
    )

    ax.plot(daily.index, daily["spot_pln"], label="Spot (TGE)", alpha=0.7)
    ax.plot(daily.index, daily["clearing_price_pln"], label="Community clearing", alpha=0.7)
    ax.axhline(retail_price, color="red", ls="--", alpha=0.5,
               label=f"Retail ({retail_price} PLN/kWh)")
    ax.set_ylabel("PLN/kWh (daily mean)")
    ax.set_title("Community clearing price vs wholesale spot and retail")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_trading_volume(
    model_df: pd.DataFrame,
    common_index: pd.DatetimeIndex,
    ax: Axes | None = None,
) -> Figure:
    """Daily community trading volume as a bar chart."""
    fig, ax = _get_ax(ax, figsize=(12, 4))

    df = model_df.copy()
    df["date"] = common_index
    daily_vol = df.set_index("date")["community_volume_kwh"].resample("D").sum()

    ax.bar(daily_vol.index, daily_vol.values, width=0.8, alpha=0.7)
    ax.set_ylabel("kWh traded")
    ax.set_title("Daily community trading volume")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.tight_layout()
    return fig


def plot_cost_comparison(
    community_costs: np.ndarray,
    baseline_costs: np.ndarray,
    labels: list[str] | None = None,
    ax: Axes | None = None,
) -> Figure:
    """Side-by-side bar chart of community vs grid-only baseline costs.

    Parameters
    ----------
    community_costs : np.ndarray
        Per-agent total cost in the community scenario (PLN).
    baseline_costs : np.ndarray
        Per-agent total cost under grid-only operation (PLN).
    labels : list[str] or None
        Agent labels (default: H0, H1, ...).
    """
    fig, ax = _get_ax(ax)

    n = len(community_costs)
    if labels is None:
        labels = [f"H{i}" for i in range(n)]

    x = np.arange(n)
    w = 0.35
    ax.bar(x - w / 2, baseline_costs, w, label="Grid-only baseline", alpha=0.8)
    ax.bar(x + w / 2, community_costs, w, label="Community", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45)
    ax.set_ylabel("Total cost (PLN)")
    ax.set_title("Household costs: community trading vs grid-only")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_battery_soc(
    agent_df: pd.DataFrame,
    common_index: pd.DatetimeIndex,
    agent_ids: list[int],
    agent_info: list[str] | None = None,
    ax: Axes | None = None,
) -> Figure:
    """Battery SoC time series for selected agents.

    Parameters
    ----------
    agent_df : pd.DataFrame
        Agent-level datacollector output.
    common_index : pd.DatetimeIndex
        Hourly time axis.
    agent_ids : list[int]
        Which agents to plot.
    agent_info : list[str] or None
        Subplot titles (e.g. battery size + strategy). Default: "Agent {id}".
    """
    n = len(agent_ids)
    if ax is not None:
        fig = ax.get_figure()
        axes = [ax]
    else:
        fig, axes = plt.subplots(n, 1, figsize=(12, 3 * n), sharex=True)
        if n == 1:
            axes = [axes]

    for i, (ax_i, aid) in enumerate(zip(axes, agent_ids)):
        soc = agent_df.xs(aid, level="AgentID")["battery_soc_frac"]
        ax_i.plot(common_index, soc.values, linewidth=0.5)
        ax_i.set_ylabel("SoC")
        ax_i.set_ylim(-0.05, 1.05)
        title = agent_info[i] if agent_info else f"Agent {aid}"
        ax_i.set_title(title)

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.suptitle("Battery state of charge", y=1.01, fontsize=14)
    fig.tight_layout()
    return fig


# ── Multi-run / experiment plots ─────────────────────────────────────────


def plot_payoff_heatmap(
    payoff_matrix: pd.DataFrame,
    ax: Axes | None = None,
) -> Figure:
    """Annotated 5×5 heatmap of the invasion payoff matrix.

    Parameters
    ----------
    payoff_matrix : pd.DataFrame
        Rows = invader strategy, columns = resident strategy.
        Values = mean cost of invader (lower = better for invader).
    """
    fig, ax = _get_ax(ax, figsize=(8, 6))

    sns.heatmap(
        payoff_matrix,
        annot=True,
        fmt=".1f",
        cmap="RdYlGn_r",  # green=low cost (good), red=high cost (bad)
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Invasion payoff matrix (invader cost, PLN)")
    ax.set_xlabel("Resident strategy")
    ax.set_ylabel("Invader strategy")
    fig.tight_layout()
    return fig


def plot_sweep_costs(
    sweep_result: SweepResult,
    ax: Axes | None = None,
) -> Figure:
    """Mean cost vs parameter value with error bands (±1 std).

    Parameters
    ----------
    sweep_result : SweepResult
        Output from run_sweep().
    """
    fig, ax = _get_ax(ax, figsize=(10, 5))

    from energy_community_game_theory.analysis import compute_sweep_metrics
    metrics = compute_sweep_metrics(
        sweep_result.summaries,
        sweep_result.parameter_values_per_run,
    )

    x = metrics["parameter_value"].astype(str)
    y = metrics["mean_cost"]
    yerr = metrics["std_cost"]

    ax.bar(x, y, yerr=yerr, capsize=5, alpha=0.7, color="#1f77b4")
    ax.set_xlabel(sweep_result.sweep_config.parameter_name)
    ax.set_ylabel("Mean household cost (PLN)")
    ax.set_title(f"Cost vs {sweep_result.sweep_config.name}")
    fig.tight_layout()
    return fig


def plot_sweep_strategies(
    sweep_result: SweepResult,
    ax: Axes | None = None,
) -> Figure:
    """Stacked bar of mean final strategy distribution per parameter value.

    Parameters
    ----------
    sweep_result : SweepResult
        Output from run_sweep().
    """
    fig, ax = _get_ax(ax, figsize=(10, 5))

    # Group runs by parameter value
    param_vals = sweep_result.parameter_values_per_run
    summaries = sweep_result.summaries

    groups: dict[str, list[dict[str, int]]] = {}
    for pval, s in zip(param_vals, summaries):
        key = str(pval)
        groups.setdefault(key, []).append(s.final_strategy_counts)

    # Average strategy counts per parameter value
    labels = list(dict.fromkeys(str(pv) for pv in param_vals))  # preserve order
    data = {s: [] for s in STRATEGY_ORDER}

    for label in labels:
        counts_list = groups[label]
        for strat in STRATEGY_ORDER:
            vals = [c.get(strat, 0) for c in counts_list]
            data[strat].append(np.mean(vals))

    # Stacked bar
    x = np.arange(len(labels))
    bottom = np.zeros(len(labels))
    for strat in STRATEGY_ORDER:
        vals = np.array(data[strat])
        ax.bar(x, vals, bottom=bottom, label=strat,
               color=STRATEGY_COLORS[strat], alpha=0.8)
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel(sweep_result.sweep_config.parameter_name)
    ax.set_ylabel("Mean agent count")
    ax.set_title(f"Strategy distribution vs {sweep_result.sweep_config.name}")
    ax.legend(title="Strategy", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    return fig


def plot_convergence_diagnostics(
    strategy_history: pd.DataFrame,
    convergence_result: ConvergenceResult,
    ax: Axes | None = None,
) -> Figure:
    """Strategy fractions over time with convergence point marked.

    Parameters
    ----------
    strategy_history : pd.DataFrame
        Columns = strategy names, index = step, values = counts.
    convergence_result : ConvergenceResult
        From detect_convergence().
    """
    fig, ax = _get_ax(ax)

    totals = strategy_history.sum(axis=1)
    fractions = strategy_history.div(totals, axis=0)

    for col in STRATEGY_ORDER:
        if col in fractions.columns:
            ax.plot(
                fractions.index, fractions[col],
                label=col, color=STRATEGY_COLORS[col], alpha=0.8,
            )

    if convergence_result.converged and convergence_result.converged_at_step is not None:
        ax.axvline(
            convergence_result.converged_at_step,
            color="gray", ls="--", alpha=0.7,
            label=f"Converged (step {convergence_result.converged_at_step})",
        )

    ax.set_xlabel("Step")
    ax.set_ylabel("Fraction of agents")
    ax.set_title("Strategy evolution — convergence diagnostics")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(title="Strategy", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    return fig


def plot_multi_run_evolution(
    summaries: list[RunSummary],
    ax: Axes | None = None,
) -> Figure:
    """Overlay strategy evolution from multiple runs: thin lines + bold mean.

    Each run shows the fraction of the dominant strategy over time.
    The mean across runs is drawn as a bold line.

    Parameters
    ----------
    summaries : list[RunSummary]
        Multiple replications of the same experiment.
    """
    fig, ax = _get_ax(ax)

    # For each strategy, collect fractions across all runs
    all_fracs: dict[str, list[pd.Series]] = {s: [] for s in STRATEGY_ORDER}

    for summary in summaries:
        hist = summary.strategy_history
        totals = hist.sum(axis=1)
        fracs = hist.div(totals, axis=0)
        for strat in STRATEGY_ORDER:
            if strat in fracs.columns:
                all_fracs[strat].append(fracs[strat])

    # Plot thin lines + bold mean for each strategy
    for strat in STRATEGY_ORDER:
        series_list = all_fracs[strat]
        if not series_list:
            continue

        # Thin individual runs
        for s in series_list:
            ax.plot(s.index, s.values, color=STRATEGY_COLORS[strat],
                    alpha=0.1, linewidth=0.5)

        # Bold mean
        combined = pd.DataFrame({i: s for i, s in enumerate(series_list)})
        mean = combined.mean(axis=1)
        ax.plot(mean.index, mean.values, color=STRATEGY_COLORS[strat],
                linewidth=2.5, label=strat)

    ax.set_xlabel("Step (sampled daily)")
    ax.set_ylabel("Fraction of agents")
    ax.set_title(f"Strategy evolution — {len(summaries)} replications")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(title="Strategy", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    return fig


def plot_savings_distribution(
    summaries: list[RunSummary],
    baseline_costs: np.ndarray | None = None,
    ax: Axes | None = None,
) -> Figure:
    """Violin/histogram of per-agent savings across multiple runs.

    Parameters
    ----------
    summaries : list[RunSummary]
        Multiple run results.
    baseline_costs : np.ndarray or None
        If provided, savings = baseline - community cost.
        If None, plots raw costs.
    """
    fig, ax = _get_ax(ax, figsize=(10, 5))

    if baseline_costs is not None:
        # Per-run mean savings
        savings = []
        for s in summaries:
            community_mean = s.mean_cost
            baseline_mean = float(np.mean(baseline_costs))
            savings.append(baseline_mean - community_mean)

        ax.hist(savings, bins=20, alpha=0.7, color="#2ca02c", edgecolor="white")
        ax.axvline(np.mean(savings), color="red", ls="--",
                   label=f"Mean: {np.mean(savings):.1f} PLN")
        ax.set_xlabel("Mean savings per household (PLN)")
        ax.set_title("Distribution of savings across runs")
    else:
        costs = [s.mean_cost for s in summaries]
        ax.hist(costs, bins=20, alpha=0.7, color="#1f77b4", edgecolor="white")
        ax.axvline(np.mean(costs), color="red", ls="--",
                   label=f"Mean: {np.mean(costs):.1f} PLN")
        ax.set_xlabel("Mean cost per household (PLN)")
        ax.set_title("Distribution of costs across runs")

    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    return fig
