"""Mesa SolaraViz dashboard for interactive energy community simulation.

Launch with:  make dashboard
  (or:  solara run energy_community_game_theory/app.py)

The dashboard wraps CommunityModel in a DashboardModel subclass that
accepts only scalar __init__ parameters — required by SolaraViz's reset
mechanism.  Data is loaded once with @lru_cache and sliced to the chosen
n_households slider value.
"""

from __future__ import annotations

import functools
from collections import Counter

import numpy as np
import solara
from matplotlib.figure import Figure
from mesa import DataCollector
from mesa.visualization import SolaraViz
from mesa.visualization.components import make_plot_component
from mesa.visualization.utils import update_counter

from energy_community_game_theory.config import SimConfig
from energy_community_game_theory.data_loader import HouseholdProfile
from energy_community_game_theory.model import CommunityModel, HouseholdAgent
from energy_community_game_theory.runner import load_aligned_data
from energy_community_game_theory.strategies import StrategyType

# Maximum households the slider allows.  Data for all 50 is loaded once
# and sliced to the slider value on each reset.
_MAX_HOUSEHOLDS = 50


@functools.lru_cache(maxsize=1)
def _load_data() -> tuple[list[HouseholdProfile], np.ndarray]:
    """Load profiles and spot prices once, cache for dashboard lifetime."""
    config = SimConfig(n_households=_MAX_HOUSEHOLDS)
    rng = np.random.default_rng(0)
    profiles, spot_prices, _ = load_aligned_data(config, rng=rng)
    return profiles, spot_prices


# ── Strategy initial-mix presets ─────────────────────────────────────────

_INITIAL_MIX_OPTIONS = [
    "Mixed",
    "All Cooperative",
    "All Greedy",
    "All Adaptive",
    "All Autarkic",
    "All Arbitrageur",
]


def _strategies_for_mix(mix: str, n: int) -> list[StrategyType]:
    """Convert a preset name to a list of initial strategies."""
    if mix == "All Cooperative":
        return [StrategyType.COOPERATIVE] * n
    if mix == "All Greedy":
        return [StrategyType.GREEDY] * n
    if mix == "All Adaptive":
        return [StrategyType.ADAPTIVE] * n
    if mix == "All Autarkic":
        return [StrategyType.AUTARKIC] * n
    if mix == "All Arbitrageur":
        return [StrategyType.ARBITRAGEUR] * n
    # Mixed: cycle through all 5 strategies
    all_strats = list(StrategyType)
    return [all_strats[i % len(all_strats)] for i in range(n)]


# ── DashboardModel ──────────────────────────────────────────────────────


class DashboardModel(CommunityModel):
    """CommunityModel subclass with scalar-only __init__ for SolaraViz.

    SolaraViz's do_reset() calls ``type(model)(**scalar_params)`` to
    rebuild the model, so __init__ must not require complex objects
    like profiles or numpy arrays.
    """

    def __init__(
        self,
        n_households: int = 20,
        community_distribution_discount: float = 0.0,
        mutation_rate: float = 0.01,
        selection_strength: float = 10.0,
        initial_mix: str = "Mixed",
        seed: int = 42,
        **kwargs,
    ) -> None:
        all_profiles, all_spot = _load_data()

        # Slice to requested number of households
        n = min(n_households, len(all_profiles))
        profiles = all_profiles[:n]
        spot_prices = all_spot.copy()

        config = SimConfig(
            community_distribution_discount=community_distribution_discount,
            n_households=n,
        )
        strategies = _strategies_for_mix(initial_mix, n)

        super().__init__(
            profiles=profiles,
            spot_prices=spot_prices,
            config=config,
            initial_strategies=strategies,
            mutation_rate=mutation_rate,
            selection_strength=selection_strength,
            seed=seed,
        )


# ── Custom visualization components ─────────────────────────────────────


@solara.component
def strategy_pie(model):
    """Pie chart of current strategy distribution."""
    update_counter.get()

    agents = list(model.agents_by_type[HouseholdAgent])
    counts = Counter(a.strategy.value for a in agents)

    # Consistent ordering and colors
    labels = [s.value for s in StrategyType]
    colors = ["#e74c3c", "#2ecc71", "#3498db", "#f39c12", "#95a5a6"]
    sizes = [counts.get(label, 0) for label in labels]

    # Filter out zero entries
    filtered = [(l, s, c) for l, s, c in zip(labels, sizes, colors) if s > 0]
    if not filtered:
        solara.Text("No agents")
        return

    f_labels, f_sizes, f_colors = zip(*filtered)

    fig = Figure(figsize=(5, 4))
    ax = fig.subplots()
    ax.pie(f_sizes, labels=f_labels, colors=f_colors, autopct="%1.0f%%",
           startangle=90)
    ax.set_title("Strategy Distribution")
    solara.FigureMatplotlib(fig)


@solara.component
def strategy_evolution_chart(model):
    """Stacked area chart of strategy fractions over time."""
    update_counter.get()

    df = model.datacollector.get_agent_vars_dataframe()
    if df.empty:
        solara.Text("No data yet")
        return

    # Count strategies per step
    step_counts = (
        df.reset_index()
        .groupby(["Step", "strategy"])
        .size()
        .unstack(fill_value=0)
    )

    labels = [s.value for s in StrategyType]
    colors = ["#e74c3c", "#2ecc71", "#3498db", "#f39c12", "#95a5a6"]

    fig = Figure(figsize=(7, 4))
    ax = fig.subplots()

    # Build arrays for stackplot
    x = step_counts.index.values
    ys = [step_counts[label].values if label in step_counts.columns
          else np.zeros(len(x)) for label in labels]

    ax.stackplot(x, *ys, labels=labels, colors=colors, alpha=0.8)
    ax.set_xlabel("Step (hour)")
    ax.set_ylabel("Number of agents")
    ax.set_title("Strategy Evolution")
    ax.legend(loc="upper right", fontsize="small")
    fig.tight_layout()
    solara.FigureMatplotlib(fig)


@solara.component
def summary_stats(model):
    """Text card with key simulation metrics."""
    update_counter.get()

    agents = list(model.agents_by_type[HouseholdAgent])
    n = len(agents)
    step = model.current_hour

    total_cost = sum(a.total_cost for a in agents)
    mean_cost = total_cost / n if n > 0 else 0

    # Strategy counts
    counts = Counter(a.strategy.value for a in agents)
    dominant = max(counts, key=counts.get) if counts else "—"

    # Trading volume
    mdf = model.datacollector.get_model_vars_dataframe()
    total_vol = mdf["community_volume_kwh"].sum() if not mdf.empty else 0
    total_trades = int(mdf["n_trades"].sum()) if not mdf.empty else 0

    text = f"""**Step {step}** of {model.n_hours}

| Metric | Value |
|--------|-------|
| Agents | {n} |
| Mean cost | {mean_cost:.2f} PLN |
| Total volume | {total_vol:.1f} kWh |
| Total trades | {total_trades} |
| Dominant strategy | {dominant} |
"""
    solara.Markdown(text)


# ── Model parameters (sliders / dropdowns) ──────────────────────────────

model_params = {
    "n_households": {
        "type": "SliderInt",
        "value": 20,
        "label": "Number of households",
        "min": 5,
        "max": _MAX_HOUSEHOLDS,
        "step": 1,
    },
    "community_distribution_discount": {
        "type": "SliderFloat",
        "value": 0.0,
        "label": "Distribution discount",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
    },
    "mutation_rate": {
        "type": "SliderFloat",
        "value": 0.01,
        "label": "Mutation rate",
        "min": 0.0,
        "max": 0.10,
        "step": 0.005,
    },
    "selection_strength": {
        "type": "SliderFloat",
        "value": 10.0,
        "label": "Selection strength (β)",
        "min": 0.0,
        "max": 50.0,
        "step": 1.0,
    },
    "initial_mix": {
        "type": "Select",
        "value": "Mixed",
        "label": "Initial strategy mix",
        "values": _INITIAL_MIX_OPTIONS,
    },
    "seed": {
        "type": "InputText",
        "value": "42",
        "label": "Random seed",
    },
}

# ── Page assembly ────────────────────────────────────────────────────────

model = DashboardModel()

page = SolaraViz(
    model,
    components=[
        summary_stats,
        strategy_pie,
        make_plot_component("community_volume_kwh"),
        make_plot_component("clearing_price_pln"),
        make_plot_component("n_trades"),
        strategy_evolution_chart,
    ],
    model_params=model_params,
    name="Energy Community Game Theory",
    play_interval=50,
)
