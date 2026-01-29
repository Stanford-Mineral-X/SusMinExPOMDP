# Sustainable Mineral Exploration POMDP (SusMinExPOMDP)


This repository contains the code for the Sustainable Mineral Exploration POMDP (SusMinExPOMDP) project, which aims to create a POMDP framework for sequential decision-making for multiple assets in mineral exploration and mining development that consideres sustainability scores of the potential sites.

![Actions Over Time](images/experiment_1/00/actions_despot.png)

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/Stanford-Mineral-X/SusMinExPOMDP.git")
```

## Model Overview

The `SusMinExPOMDP` framework models mineral exploration as a sequential decision-making problem under uncertainty, integrating geological uncertainty, economic market fluctuations, and sustainability constraints.

### Key Components
- **State Space**: 
  - **Geological**: Ore grade, tonnage, and depth for multiple targets.
  - **Financial**: Dynamic ore price (GBM model) and CAPEX budget.
  - **Sustainability**: Social/Environmental scores that degrade with mining and improve with restoration.
- **Action Space**:
  - **Explore**: Drill to reduce geological uncertainty.
  - **Invest**: Open Surface or Underground mines.
  - **Restore**: Rehabilitate sites to recover sustainability scores.
- **Policies**:
  - **DESPOT**: Online planning algorithm (POMCT) maximizing expected discounted reward.
  - **Hierarchical MCDM**: Expert heuristic prioritizing NPV then Information Gain (VoI).

## Experiments

This repository includes several experiment scripts to validate the model and analyze policy behavior.

### Experiment 1: Single Realization Analysis
Runs a detailed single simulation to visualize the agent's step-by-step decision making.
- **Purpose**: Debugging and behavior verification.
- **Output**: Timeline of actions (Explore vs. Invest) and resulting mine status.

### Experiment 2: Policy Comparison (MC Simulation)
Runs Monte Carlo simulations (e.g., N=100) to statistically compare policies.
- **Goal**: Benchmark **DESPOT** against **MCDM** and **Random** baselines.
- **Metrics**: Cumulative Cash Flow, Total Discounted Reward, Risk of Ruin.

![Multi-Assets - Brazil](images/sustainability_layer/brazil_targets.png)
*Figure: Cumulative cash flow comparison between policies averaged over multiple runs.*

![Policy Comparison - Cumulative Cash Flow](images/experiment_2/00/cumulative_cash_flow.png)
*Figure: Cumulative cash flow comparison between policies averaged over multiple runs.*

### Experiment 3: Ore Price Dynamics
Investigates the impact of market volatility on mining decisions.
- **Goal**: Analyze how price uncertainty affects the timing of investment and exploration.

![Ore Price Evolution](images/prices/price_simulation.gif)
*Figure: Evolution of ore prices and decision thresholds.*

### Experiment 4: The Sustainability Trap (State of Information)
Demonstrates the **Value of Information (VoI)** by comparing an **Informed Agent** (Precise Sensors) against an **Uninformed Agent** (Noisy Sensors).
- **Scenario**: Agents must navigate "Sustainability Traps"—deposits that are profitable but socially risky.
- **Result**: The Informed agent avoids costly mistakes (investing in unsustainable sites) that bankrupt the Uninformed agent.

| Informed Agent (High Precision) | Uninformed Agent (Low Precision) |
|---------------------------------|----------------------------------|
| ![Informed Actions](images/experiment_4/00/actions_informed.png) | ![Uninformed Actions](images/experiment_4/00/actions_uninformed.png) |

![Cash Flow Comparison](images/experiment_4/00/cash_flow_comparison.png)
*Figure: Cash flow divergence showing the economic value of better sustainability monitoring.*


## Sustainability data sets (sustainsim.jl)

- [brazil_biomes -> vetores/Biomas_250mil.zip/lm_bioma_250.shp](https://www.ibge.gov.br/geociencias/informacoes-ambientais/vegetacao/15842-biomas.html?=&t=downloads)


- [indigenous_people_land_recognised](https://geoserver.funai.gov.br/geoserver/Funai/ows?service=WFS&version=1.0.0&request=GetFeature&typeName=Funai%3Atis_poligonais&maxFeatures=10000&outputFormat=application%2Fvnd.google-earth.kml%2Bxml)

- [indigenous_people_land_in_process](https://geoserver.funai.gov.br/geoserver/Funai/ows?service=WFS&version=1.0.0&request=GetFeature&typeName=Funai:tis_pontos&outputFormat=application%2Fvnd.google-earth.kml%2Bxml)


## Authors

- [JonasKloeckner](https://github.com/JonasKloeckner)
- [mansurarief](https://github.com/mansurarief)

## Acknowledgements

We thank the Stanford Institute of Human-Centered Artificial Intelligence for their financial support and all colleagues from Stanford Mineral-X.


## References
Kloeckner, J., Arief, M., Mantilla Salas, S., Caers, J. Beyond Grade and Tonnage: AI-based Planning considering on resource economics and sustainability, 2026