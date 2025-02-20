# Sustainable Mineral Exploration POMDP (SusMinExPOMDP)

[![Build Status](https://github.com/Stanford-Mineral-X/SusMinExPOMDP/actions/workflows/CI.yml/badge.svg)](https://github.com/Stanford-Mineral-X/SusMinExPOMDP/actions/workflows/CI.yml)

This repository contains the code for the Sustainable Mineral Exploration POMDP (SusMinExPOMDP) project, which aims to create a POMDP for mineral exploration that consideres sustainability scores of the potential sites.

![Price Simulation](images/prices/price_simulation.gif)

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/Stanford-Mineral-X/SusMinExPOMDP.git")
```

## Dev Logs

- [x] Met 02/14/2025
  - [x] Discussed sustainable LCA paper and SDG goals.
  - [x] Added a new `stepthrough` function to `pomdp.jl` to allow policies call `action(policy, belief, state)` where `state` is used to determine the valid action spaces.
  - [ ] TODOs for the next meeting:
    - [ ] Check depth logic.
    - [ ] Change volume to tonnage
    - [ ] Fix overlapping plot
    - [ ] Add POMDP policy

## Authors

- [JonasKloeckner](https://github.com/JonasKloeckner)
- [mansurarief](https://github.com/mansurarief)

## Acknowledgements

We thank the members of the Stanford Mineral-X industrial affiliates program for their financial support.


## References

- [Brownian Motion](https://en.wikipedia.org/wiki/Geometric_Brownian_motion)

- [Copper price history 10 years average growth rate](https://ycharts.com/indicators/copper_price)
    > According to data from YCharts, the average growth rate of the copper price over the last 10 years is approximately 6.60%.
    
- [Mineral exploration cost for copper](https://www.spglobal.com/market-intelligence/en/news-insights/research/copper-exploration-budget-trends-2023)
    > The 2023 Corporate Exploration Strategies series on Capital IQ Pro identified 743 companies exploring for copper — the most in more than a decade — with average spending per company of $4.2 million, a 12% increase from 2022. Copper exploration hit a decade-high of $3.12 billion in 2023, outperforming global non-ferrous exploration, which dipped 3%. The $327 million jump in 2023 is the third consecutive year-over-year increase and pushed copper budgets to the highest since 2013, due to larger allocations by juniors and majors. Late-stage and feasibility work became the preferred stage of development in 2023, outpacing both minesite and early-stage exploration.

- [CAPEX for copper 1](https://www.mining.com/capex-of-top-30-miners-to-grow-6-2-in-2023-but-decline-in-next-two-years-report/)

- [CAPEX for copper 2](https://aheadoftheherd.com/copper-mines-becoming-more-capital-intensive-and-costly-to-run/#:~:text=The%20initial%20capital%20expense%20)

    > The average initial capital expenditure (capex) for building a copper mine has increased significantly over time, from around $4,000–5,000 per tonne of copper in 2000 to over $12,000 per tonne today. The capital intensity of new copper projects has also been increasing, with recent projects requiring over $25,000 per tonne of annual production capacity.


- [OPEX for copper](https://www.mining.com/copper-supply-deficit-worse-think/)

    > In 2007 the average operating cost per tonne of copper ore was $14. In 2017 it was $21.

