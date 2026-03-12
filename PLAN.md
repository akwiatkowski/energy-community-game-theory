# Energy Community Game Theory - Implementation Plan

## Overview

Agent-based simulation of 20-50 prosumer households in Poznan, Poland. Each household has PV, battery storage, and a consumption profile. Agents trade energy via a local double auction market and evolve strategies over repeated rounds using evolutionary game theory. The goal: find Nash equilibria and explore whether cooperation emerges naturally or requires incentive design.

## Data Available

### From energy_simulator/input/
| Data | File | Resolution | Coverage |
|------|------|-----------|----------|
| **Household load** | `grid_power.csv` | Hourly | Nov 2024 - Feb 2026 |
| **PV generation** | `pv_power.csv` | Hourly | Jul 2024 - Feb 2026 |
| **Spot prices** | `recent/historic_spot_prices.csv` | Hourly | Jan 2018 - Feb 2026 |
| **Heat pump load** | `pump_total_consumption.csv` | Hourly | Sep 2024 - Feb 2026 |
| **Outside temperature** | `pump_ext_temp.csv` | Hourly | Sep 2024 - Feb 2026 |
| **Weather (Poznan)** | `weather/poznan-*.csv` | Hourly | Jul 2024 - Feb 2026 |

Format: CSV, Home Assistant sensor exports (`entity_id, state, last_changed` or `sensor_id, start_time, avg, min_val, max_val`).

### From julia_grid_research/data/weather/
| Data | Files | Resolution | Coverage |
|------|-------|-----------|----------|
| **Solar capacity factors** | `weather_2015.csv` - `weather_2023.csv` | Hourly | 2015-2023 |

Renewables.ninja data. Cluster 2 (Central North, includes Poznan) is the relevant solar column (`solar_c2`). Capacity factors 0.0-0.4, 35 deg tilt, south-facing.

### Data Strategy
- Use real load profile from `grid_power.csv` as the **base household** profile
- Generate 20-50 varied profiles by scaling and time-shifting the base (e.g., +/-30% amplitude, +/-2h shift for different lifestyles)
- Heat pump load (`pump_total_consumption.csv`) can be added to some households as optional high-consumption feature
- Use `historic_spot_prices.csv` for grid buy/sell reference prices
- PV generation from `pv_power.csv` scaled per household's installed capacity
- Weather data for solar irradiance validation

## Polish Energy Market Context

### Retail vs. Spot Pricing (as of 2025-2026)
- **Retail electricity**: ~0.70-0.90 PLN/kWh (incl. distribution, capacity fees, taxes)
  - Source: URE (Energy Regulatory Office) tariff approvals for Enea (Poznan distributor)
- **Spot price (TGE Day-Ahead)**: ~0.20-0.50 PLN/kWh (volatile, sometimes negative)
  - Source: historic_spot_prices.csv from project data
- **Net-billing** (since April 2022): prosumers sell surplus at spot price, buy at retail
  - This creates a large spread (~0.30-0.60 PLN/kWh) making community trading attractive
  - Source: Ustawa o odnawialnych zrodlach energii, Art. 4 (amended 2022)

### Distribution Charges
- Fixed component: ~15-25 PLN/month
- Variable component: ~0.20-0.25 PLN/kWh
- For intra-community trading: Polish law (energy clusters - "klastry energii") allows reduced distribution charges for local trading within the same MV/LV transformer area
  - Source: Ustawa o OZE, Art. 2 pkt 15a (energy cluster definition)

### Implications for the Model
- Community price should settle between spot (~0.30 PLN/kWh) and retail (~0.75 PLN/kWh)
- Both buyer and seller benefit compared to grid-only scenario
- Distribution charge reduction is a key policy lever to test

## Architecture

```
energy_community_game_theory/
    __init__.py
    model.py              # CommunityModel (Mesa Model subclass)
    agents.py             # HouseholdAgent (Mesa Agent subclass)
    battery.py            # SimpleBattery (SoC, charge/discharge, efficiency)
    market.py             # DoubleAuctionMarket (order book, clearing)
    strategies.py         # Strategy definitions + evolutionary dynamics
    data_loader.py        # Load real data, generate varied profiles
    config.py             # Simulation parameters, tariff structures
    analysis.py           # Nash equilibrium detection, payoff matrices
    visualization.py      # Plots, results export (Mesa dashboard later)
data/                     # Symlinks or copies of input data
tests/
    test_battery.py
    test_market.py
    test_strategies.py
    test_model.py
notebooks/
    01_data_exploration.ipynb
    02_single_run.ipynb
    03_strategy_evolution.ipynb
    04_policy_experiments.ipynb
pyproject.toml
```

## Phase 1: Foundation (Core Components)

### 1.1 Project Setup
- [ ] Initialize pyproject.toml with uv (most popular modern Python package manager)
- [ ] Dependencies: mesa, numpy, pandas, matplotlib, scipy
- [ ] Set up .mise.toml for Python version management
- [ ] Create package structure

### 1.2 Data Loader (`data_loader.py`)
- [ ] Parse grid_power.csv -> hourly load profile (W -> kWh)
- [ ] Parse pv_power.csv -> hourly PV generation profile
- [ ] Parse historic_spot_prices.csv -> hourly spot prices (PLN/kWh)
- [ ] Parse weather data for temperature (affects heat pump load)
- [ ] Profile variation generator:
  - Scale amplitude (0.7x - 1.3x base load)
  - Time-shift (+/-1-2 hours for lifestyle variation)
  - Add/remove heat pump load (some households have one, some don't)
  - Add random noise (+/-10%)
- [ ] PV scaling: each household gets a PV size (2-10 kWp), generation = capacity_factor * size
- [ ] Select a representative year of data (or full available range)

### 1.3 Battery Model (`battery.py`)
- [ ] SimpleBattery class:
  - `capacity_kwh`: total capacity (varies per household, 0-15 kWh)
  - `soc`: state of charge (kWh)
  - `max_charge_rate_kw`: max charge power (typically capacity_kwh / 2)
  - `max_discharge_rate_kw`: max discharge power
  - `efficiency`: round-trip efficiency, default 0.90 (lithium-ion typical)
    - Source: Lazard LCOS v8.0 (2023), residential Li-ion round-trip 85-95%
  - `min_soc`: minimum SoC fraction, default 0.10 (protect battery longevity)
  - `max_soc`: maximum SoC fraction, default 0.95
- [ ] Methods: `charge(kw, hours)`, `discharge(kw, hours)`, `available_capacity()`, `available_energy()`
- [ ] No degradation in v1 (noted as simplification - valid for 1-year simulation horizon)

### 1.4 Tests for Phase 1
- [ ] test_battery.py: charge/discharge within limits, efficiency losses, SoC bounds
- [ ] test_data_loader.py: data loads correctly, profiles have expected shape

## Phase 2: Market Mechanism

### 2.1 Double Auction Market (`market.py`)

A double auction clears the local energy market each hour:

1. **Order submission**: Each agent submits either:
   - A **sell order**: (quantity_kwh, min_price_pln) - "I have X kWh, won't sell below Y"
   - A **buy order**: (quantity_kwh, max_price_pln) - "I need X kWh, won't pay above Y"

2. **Order book sorting**:
   - Sell orders sorted ascending by price (cheapest first)
   - Buy orders sorted descending by price (highest willingness to pay first)

3. **Market clearing**:
   - Match orders where buy_price >= sell_price
   - Clearing price = midpoint of marginal matched pair
   - Partial fills allowed (agent wanted 3 kWh but only 1.5 matched)

4. **Unmatched energy**:
   - Unsold surplus -> sold to grid at spot price (net-billing)
   - Unmet demand -> bought from grid at retail price

- [ ] Implement Order dataclass (agent_id, side, quantity, price)
- [ ] Implement OrderBook with sorting and matching
- [ ] Implement clearing algorithm (uniform price or pay-as-bid - start with uniform)
- [ ] Handle partial fills and grid fallback
- [ ] Price bounds: community price in [spot_price, retail_price] range

### 2.2 Tests for Phase 2
- [ ] test_market.py: simple 2-agent trade, multi-agent clearing, partial fills, no-match -> grid fallback

## Phase 3: Agent Strategies

### 3.1 Strategy Definitions (`strategies.py`)

Five discrete strategies, each determining how an agent sets buy/sell prices:

| Strategy | Sell Price | Buy Price | Battery Use | Personality |
|----------|-----------|-----------|-------------|-------------|
| **Greedy** | 0.95 * retail | spot + 0.02 | Maximize self-consumption | "I want the best deal for myself" |
| **Cooperative** | spot + 0.05 | 0.90 * retail | Share surplus freely | "Community benefit matters" |
| **Adaptive** | Tracks recent clearing prices | Tracks recent clearing prices | Responds to market | "I'll match what works" |
| **Arbitrageur** | Sell when price > threshold | Buy when price < threshold | Buy low, sell high | "I'll profit from volatility" |
| **Autarkic** | No sell orders | No buy orders | Full self-consumption | "I don't trust the market" |

Each strategy is a function: `(agent_state, market_history) -> (sell_orders, buy_orders, battery_action)`

- [ ] Define Strategy base class / protocol
- [ ] Implement 5 concrete strategies
- [ ] Strategy parameters (thresholds, markups) tunable per-agent

### 3.2 Evolutionary Dynamics

After each simulated period (e.g., 1 month), agents may switch strategies:

- **Imitation dynamics**: Agent observes neighbors' payoffs, probabilistically copies the most successful neighbor's strategy
  - Switch probability: `p = max(0, (neighbor_payoff - my_payoff) / max_possible_payoff)`
  - Source: Weibull (1995), "Evolutionary Game Theory", ch. 4
- **Mutation**: Small probability (e.g., 2%) of random strategy switch (exploration)
- **Payoff = total energy cost savings** vs. a no-community baseline (grid-only)

- [ ] Implement imitation dynamics
- [ ] Implement mutation operator
- [ ] Track strategy population over time

### 3.3 Tests for Phase 3
- [ ] test_strategies.py: each strategy produces valid orders, imitation converges in toy scenario

## Phase 4: Mesa Model Integration

### 4.1 Household Agent (`agents.py`)
- [ ] HouseholdAgent(Mesa Agent):
  - Properties: pv_capacity, battery, load_profile, strategy, location
  - State: current_soc, cumulative_cost, cumulative_savings, strategy_history
  - Step logic per hour:
    1. Get current load and PV generation
    2. Calculate net energy (PV - load)
    3. Apply battery logic (charge surplus / discharge deficit)
    4. Submit market orders based on strategy
    5. Settle trades + grid fallback
    6. Update cumulative payoff

### 4.2 Community Model (`model.py`)
- [ ] CommunityModel(Mesa Model):
  - Parameters: n_agents, simulation_hours, tariff_structure
  - Contains: DoubleAuctionMarket, list of HouseholdAgents
  - Schedule: simultaneous activation (all agents act, then market clears)
  - Data collection: Mesa DataCollector for time series
  - Step logic:
    1. All agents calculate net energy and submit orders
    2. Market clears
    3. Agents settle and update state
    4. Every N steps: evolutionary strategy update

### 4.3 Configuration (`config.py`)
- [ ] SimulationConfig dataclass:
  - n_households: 20-50
  - simulation_days: 365
  - grid_retail_price: 0.75 PLN/kWh (Enea G11 tariff, 2025)
  - grid_spot_prices: from data
  - distribution_charge: 0.22 PLN/kWh
  - community_distribution_discount: 0.0 - 1.0 (policy lever)
  - evolution_period_hours: 720 (monthly)
  - mutation_rate: 0.02
  - Household parameter distributions (PV size, battery size, etc.)

### 4.4 Tests for Phase 4
- [ ] test_model.py: model runs for 24h without errors, conservation of energy holds, costs are reasonable

## Phase 5: Analysis & Experiments

### 5.1 Nash Equilibrium Detection (`analysis.py`)
- [ ] Track strategy distribution over evolutionary rounds
- [ ] Detect convergence: strategy distribution stable for N consecutive periods
- [ ] Compute payoff matrix: average payoff for each strategy against the current population mix
- [ ] Check Nash condition: no agent can improve payoff by unilateral strategy switch
- [ ] Multiple runs with different initial conditions to check robustness

### 5.2 Policy Experiments
Run the model under different tariff structures and compare outcomes:

| Experiment | Variable | Range | Question |
|-----------|----------|-------|----------|
| **Baseline** | No community trading | - | What do households pay with grid only? |
| **Free market** | No policy intervention | - | Does cooperation emerge naturally? |
| **Distribution discount** | community_distribution_discount | 0%, 25%, 50%, 75% | How much discount is needed to make trading attractive? |
| **Feed-in tariff** | Additional payment for community sellers | 0-0.10 PLN/kWh | Does subsidizing sellers help? |
| **Dynamic pricing** | Time-of-use retail rates | Peak/off-peak ratios | Does price volatility encourage battery arbitrage? |
| **Battery penetration** | Fraction of households with batteries | 0%, 25%, 50%, 100% | Are batteries necessary for community benefit? |
| **PV heterogeneity** | Variance in PV sizes | Low/medium/high | Does inequality help or hurt? |

- [ ] Implement experiment runner (parameter sweep)
- [ ] Collect metrics per experiment: total community cost, Gini coefficient of savings, strategy distribution, self-sufficiency ratio

### 5.3 Visualization (`visualization.py`)
- [ ] Strategy population evolution over time (stacked area chart)
- [ ] Community price vs. spot vs. retail over time
- [ ] Individual agent payoff distributions
- [ ] Energy flow Sankey diagram (PV -> self / battery / community / grid)
- [ ] Payoff matrix heatmap
- [ ] Policy experiment comparison bar charts

### 5.4 Notebooks
- [ ] `01_data_exploration.ipynb`: Load and visualize input data, validate profiles
- [ ] `02_single_run.ipynb`: Run one simulation, inspect agent behavior hour-by-hour
- [ ] `03_strategy_evolution.ipynb`: Multi-round evolutionary runs, Nash equilibrium analysis
- [ ] `04_policy_experiments.ipynb`: Sweep experiments, compare outcomes, draw conclusions

## Phase 6: Polish & Iterate

- [ ] Mesa web dashboard (SolaraViz or Panel-based) for interactive exploration
- [ ] Sensitivity analysis on key parameters
- [ ] Write-up: methodology, results, conclusions (paper-style)
- [ ] Performance optimization if needed (numba/vectorization for inner loops)

## Phase 7: Long-Term Offline Simulation

Run 1-year or multi-year simulations offline (outside notebooks) and export structured JSON results that can be post-processed into a `RESULTS_LONG_TERM.md` report.

### 7.1 Offline Simulation Runner (`long_run.py`)
- [ ] CLI entry point: `mise exec -- uv run python -m energy_community_game_theory.long_run`
- [ ] Configurable via command-line args or YAML: n_households, n_years, seed, strategy mix, discount, battery penetration
- [ ] Full-year simulation (8760h) or multi-year (repeat annual data with different seeds per year)
- [ ] Multiple scenario runs: baseline (grid-only), community with each strategy mix, policy variants
- [ ] Progress reporting to stderr (tqdm)

### 7.2 JSON Output Schema (`results/`)
- [ ] One JSON file per scenario run, e.g. `results/run_2023_mixed_s42.json`
- [ ] Contents:
  - Run metadata: config, seed, n_hours, elapsed_seconds, timestamp
  - Per-agent final state: strategy, total_cost, cost decomposition, equipment
  - Aggregate metrics: mean_cost, total_volume, hours_with_trades, strategy_distribution
  - Welfare analysis: savings vs baseline, strategy Shapley values
  - Time series (sampled monthly): strategy counts, clearing prices, trading volume
- [ ] Summary index file `results/index.json` listing all runs with key metrics

### 7.3 Report Generator (`generate_report.py`)
- [ ] Reads `results/*.json`, computes cross-run statistics
- [ ] Generates `RESULTS_LONG_TERM.md` with:
  - Multi-year cost trends and convergence
  - Strategy evolution over 12+ months (do strategies stabilise?)
  - Seasonal patterns (summer surplus vs winter deficit)
  - Welfare decomposition across full year (not just 720h sample)
  - Comparison across scenarios (discount levels, battery penetration)
  - Tables and inline statistics (no images — pure markdown)

### 7.4 Makefile Targets
- [ ] `make long-run`: execute all scenarios (~10-30 min)
- [ ] `make report`: generate RESULTS_LONG_TERM.md from JSON
- [ ] `make long-run report`: both in sequence

### 7.5 Tests
- [ ] test_long_run.py: JSON schema validation, report generation from fixture data

## Key Design Decisions

1. **Hourly resolution** - Matches data granularity, sufficient for strategic analysis. 15-min possible later.
2. **Uniform clearing price** in double auction - Simpler than pay-as-bid, closer to how real power exchanges work (TGE, Nord Pool).
3. **5 discrete strategies** - Small enough to analyze payoff matrices, large enough to capture meaningful behavioral diversity. Can expand later.
4. **Imitation dynamics** (not replicator dynamics) - More realistic for bounded-rationality agents who observe neighbors, not global fitness.
5. **Monthly evolution periods** - Agents don't switch strategies hourly (unrealistic). Monthly gives enough data to evaluate payoffs.
6. **Simple battery** - No degradation. Valid simplification for 1-year horizon where cycle count is moderate (~300-500 cycles).

## Dependencies

```
mesa >= 3.0
numpy
pandas
matplotlib
scipy
seaborn
```

## Estimated Component Sizes

| Component | Lines of Code (approx) |
|-----------|----------------------|
| data_loader.py | 150-200 |
| battery.py | 60-80 |
| market.py | 150-200 |
| strategies.py | 200-250 |
| agents.py | 100-150 |
| model.py | 100-150 |
| config.py | 50-80 |
| analysis.py | 150-200 |
| visualization.py | 200-250 |
| tests (total) | 200-300 |
| **Total** | **~1400-1800** |
