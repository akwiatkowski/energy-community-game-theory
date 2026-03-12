# Welfare Analysis — Interpretation of Results

## Experiment Setup

- **20 households** in Poznan, Poland with heterogeneous PV (2-10 kWp), batteries (0-15 kWh), and load profiles
- **10,726 hours** of simulation using real sensor data (grid power, PV generation, TGE spot prices)
- **5 trading strategies**: Greedy, Cooperative, Adaptive, Arbitrageur, Autarkic
- **Monthly imitation dynamics**: households copy more successful neighbors' strategies
- **Grid-only baseline**: what each household would pay without any community trading or batteries

## Key Finding 1: The Community Saves 15.4% vs. Grid-Only

| Scenario | Total cost (20 households) |
|----------|--------------------------|
| Grid-only baseline | 55,140 PLN |
| Community trading | 46,662 PLN |
| **Savings** | **8,478 PLN (+15.4%)** |

This is a substantial saving. It comes from two sources:
1. **Battery self-consumption** — households with batteries shift their own solar surplus to evening hours, avoiding grid purchases at 0.75 PLN/kWh
2. **Community trading** — surplus PV is sold to neighbors at a price between spot (~0.40) and retail (~0.75), benefiting both buyer and seller

The savings are unevenly distributed (std = 1,342 PLN across households), meaning some households benefit much more than others depending on their equipment and load profile.

## Key Finding 2: Cooperative Strategy is the Only Positive Contributor

Strategy Shapley values measure "how much does adding this strategy type improve total community welfare?"

| Strategy | Shapley value | Interpretation |
|----------|--------------|----------------|
| COOPERATIVE | +0.28 PLN | Slightly beneficial — truth-telling prices maximize trade matches |
| AUTARKIC | 0.00 PLN | Neutral — effectively opts out of community trading |
| GREEDY | -1.94 PLN | Slightly harmful — midpoint pricing reduces trade volume |
| ADAPTIVE | -26.69 PLN | Harmful — EMA-based pricing adds noise, destabilizes clearing |
| ARBITRAGEUR | -53.89 PLN | Most harmful — aggressive battery speculation disrupts market |

**Interpretation**: In this sparse-trading regime (distribution discount = 0%), the community benefits most from simple, predictable behavior. Cooperative agents bid at the ceiling and ask at the floor, maximizing the probability of trade matches. Sophisticated strategies (Adaptive, Arbitrageur) actually *destroy* value by introducing pricing noise that prevents matches.

This is consistent with the Phase 5 finding that distribution discount has weak effect (0.3%) — without subsidy, the trading band is narrow, so any pricing sophistication just causes mismatches.

The sum of Shapley values is -82.24 PLN. This is the difference between the grand coalition value (all 5 strategies present) and the empty coalition (all AUTARKIC). The negative value means: the *mix* of strategies (as assigned by the random seed) performs worse than all-AUTARKIC. This makes sense — the AUTARKIC-only outcome already captures battery self-consumption savings, and the chaotic strategy mix on top of that hurts more than it helps.

## Key Finding 3: PV Capacity Predicts Household Value More Than Batteries

Equipment-to-Shapley-value correlations:

| Equipment | Correlation with Shapley value | Direction |
|-----------|-------------------------------|-----------|
| PV capacity | r = +0.398 | Larger PV = more valuable to community |
| Battery capacity | r = -0.325 | Larger battery = *less* valuable to community |

**PV positive correlation** makes intuitive sense: households with more solar generate more surplus that can be shared with the community.

**Battery negative correlation** is surprising but explicable: in the current model, batteries primarily enable *self-consumption* (keeping surplus for yourself), which reduces the amount of energy available for community trading. A household with a large battery and large PV absorbs its own surplus rather than sharing it — making it *less* valuable as a community member.

This suggests a policy insight: **battery subsidies help individual households but may reduce community trading benefits**. This aligns with the Phase 5 finding that battery penetration is the strongest policy lever (12.2% cost range) — but the mechanism works through self-consumption, not through improved trading.

## Key Finding 4: Household Value Varies Widely

- Most valuable household (HH 15): -173.72 PLN Shapley value
- Least valuable household (HH 8): -500.94 PLN Shapley value

All household Shapley values are negative, meaning each household's participation *increases* total community cost compared to the empty set. This is expected — each household brings its own load that must be served. The *relative* differences matter: HH 15 adds the least cost (most valuable), HH 8 adds the most cost (least valuable).

The spread (327 PLN difference) suggests that community benefit allocation is unequal. A fair cost-sharing mechanism should account for each household's marginal contribution — which is exactly what Shapley values provide.

## Limitations

1. **Strategy Shapley uses a fixed random assignment** — agents are randomly assigned strategies, then non-coalition strategies are overridden to AUTARKIC. The specific random seed affects which agents get which strategy, so results are seed-dependent.

2. **MC Shapley uses 50 permutations** — enough for rough ordering but not for precise confidence intervals. Production analysis should use 500+ permutations.

3. **720-hour evaluation window** — Shapley coalitions are evaluated over 1 month, not the full year. This captures typical behavior but misses seasonal effects.

4. **No distribution discount** — all results are at 0% discount. With higher discounts (the main policy lever), the trading band widens and strategy contributions would shift — Cooperative would likely contribute even more value.
