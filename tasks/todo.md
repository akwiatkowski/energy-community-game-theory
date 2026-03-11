# Energy Community Game Theory - Task Tracker

## Phase 1: Foundation ✓
- [x] Project setup (pyproject.toml, uv, .mise.toml, package structure)
- [x] data_loader.py (parse all CSV sources, profile variation generator)
- [x] battery.py (SimpleBattery with per-household sizing)
- [x] test_battery.py
- [x] test_data_loader.py
- [ ] 01_data_exploration.ipynb (skipped — data explored ad hoc)

## Phase 2: Market ✓
- [x] market.py (double auction: orders, order book, clearing, grid fallback)
- [x] test_market.py

## Phase 3: Strategies ✓
- [x] strategies.py (5 strategies: Greedy, Cooperative, Adaptive, Arbitrageur, Autarkic)
- [x] Evolutionary dynamics (imitation + mutation)
- [x] test_strategies.py

## Phase 4: Mesa Integration ✓
- [x] agents.py (HouseholdAgent)
- [x] model.py (CommunityModel)
- [x] config.py (SimulationConfig with Polish market parameters)
- [x] test_model.py (24h smoke test, energy conservation check)
- [x] runner.py (SimulationResult, load_aligned_data, run_simulation)
- [x] compute_common_index() in data_loader.py
- [x] test_runner.py (156 total tests passing)
- [ ] 02_single_run.ipynb (scaffold created, needs remaining 10 cells)

## Phase 5: Analysis & Experiments
- [ ] analysis.py (Nash equilibrium detection, payoff matrices)
- [ ] visualization.py (strategy evolution, price charts, Sankey, heatmaps)
- [ ] Policy experiment runner (parameter sweeps)
- [ ] 03_strategy_evolution.ipynb
- [ ] 04_policy_experiments.ipynb

## Phase 6: Polish
- [ ] Mesa web dashboard (SolaraViz)
- [ ] Sensitivity analysis
- [ ] Paper-style write-up
- [ ] Performance optimization if needed
