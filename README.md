# Energy Community Game Theory

Agent-based simulation of prosumer households deciding how to share or trade energy.

## Goal

Model a neighborhood of 20-50 houses, each with different PV sizes, battery capacities, and consumption patterns. Each household is a self-interested agent choosing a strategy: share surplus PV with neighbors (and at what price), buy from neighbors or grid, or hoard for self-consumption. Find Nash equilibria — stable strategies where no one benefits from switching. Explore whether cooperation emerges naturally or requires incentive design.

## Key aspects

- Agent-based modeling with Mesa framework
- Each agent has: PV capacity, battery, load profile, strategy
- Strategies evolve over repeated rounds (evolutionary game theory)
- Local energy market with bilateral trading or auction
- Grid as fallback buyer/seller at spot prices
- Payoff = energy cost savings over a simulated year
- Policy experiments: what tariff structures encourage sharing?

## Data

- Real load profiles from HA sensors (scaled/varied per household)
- Real spot prices from existing input/
- PV generation from existing forecast models
