# Sustainable Mineral Exploration POMDP (SusMinExPOMDP)

[![Build Status](https://github.com/Stanford-Mineral-X/SusMinExPOMDP/actions/workflows/CI.yml/badge.svg)](https://github.com/Stanford-Mineral-X/SusMinExPOMDP/actions/workflows/CI.yml)

This repository contains the code for the Sustainable Mineral Exploration POMDP (SusMinExPOMDP) project, which aims to create a POMDP for mineral exploration that consideres sustainability scores of the potential sites.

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
