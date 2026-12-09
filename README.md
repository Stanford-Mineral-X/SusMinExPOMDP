# Sustainable Mineral Exploration POMDP (SusMinExPOMDP)

Code for the paper "Beyond Grade and Tonnage: AI-Based Planning Considering Resource Economics and
Sustainability". It models exploration and mine development across several mineral targets as a
partially observable Markov decision process (POMDP) in which every site has a sustainability
score, and compares planners and decision rules on scenarios drawn from stated priors.

This README describes the revised version of the paper. The scripts of the submitted version
(`scripts/experiment_0.jl` to `experiment_4.jl`) are kept for reference and are not used by the
revised paper.

![Targets and socio-environmental context](images/sustainability_layer/brazil_targets.png)

## Model in brief

- **State**: grade, tonnage, depth and sustainability score of each target; metal price; budget;
  the status of each mine.
- **Actions** (one per year): explore a target, invest in a surface or an underground mine,
  restore a mine, or wait.
- **Observations**: noisy exploration readings that get more precise with each exploration,
  precise yearly production readings, and the price, budget and mine status, which are known.
- **Reward**: cash flow minus sustainability costs and threshold penalties. A mine whose score
  reaches -10 is shut down and must be restored.

The model is in `src/pomdp.jl`, the policies in `src/policies.jl`, the scenario and summary tools
in `src/experiments.jl`, and the plotting functions in `src/viz.jl`.

## Policies: names in the paper and in the code

| Paper | Code (`src/policies.jl`) | What it does |
|---|---|---|
| Myopic NPV | `HierarchicalMCDMPolicy` | Invests in the best positive NPV on the belief's means; ignores sustainability penalties. The submitted paper called it "MCDM". |
| MCDM | `SustainableMCDMPolicy` | The same rule with sustainability costs, penalties and a closure criterion. |
| POMCPOW | `pomcpow_policy` | Tree search for continuous observations (POMCPOW.jl). |
| Rollout | `RolloutPolicy` | One-step lookahead: tries every action on the same sampled futures and lets MCDM decide afterwards. |

`DespotPolicy` is the planner of the submitted paper. It is kept only so that the submitted results
can be reproduced: it searches each sampled state as if it were known and does not update beliefs
inside its search, so the revised paper does not use it.

In result files the policies are labelled `MCDM (myopic NPV)`, `MCDM + sustainability`, `POMCPOW`
(`POMCPOW informed` and `POMCPOW uninformed` in the sustainability trap) and
`Rollout (MCDM + sust.)`.

## Installation

Julia 1.10 or later (the paper used 1.13.2). From the repository folder:

```
julia --project=. -e "using Pkg; Pkg.instantiate()"
```

## Reproducing the paper

Every number in the paper comes from a campaign of `scripts/run_campaign.jl`: 100 scenarios per
condition, every policy on the same scenarios, price shocks and reading noise. Run a campaign by
name:

```
julia --threads=auto --project=. scripts/run_campaign.jl portfolio_sust
```

Results go to `results/<campaign>_<date>_<time>/` (`runs.csv`, `steps.csv`, `summary.csv`,
`paired.csv`, `settings.txt`). The header of the script explains every file and setting.

| Campaign | Paper | Result folder used in the paper | Minutes (24 threads) |
|---|---|---|---|
| `grade_trap` | Section 3.1, Table 2, Figs. 3-11 | `grade_trap_20261108_185022` | 13 |
| `grade_trap_rollout` | Table 2, Rollout columns | `grade_trap_rollout_20261122_173455` | 4 |
| `sustainability_trap` | Section 3.2, Table 3, Figs. 12-16 | `sustainability_trap_20261108_190332` | 70 |
| `sustainability_trap_rollout` | Table 3, Rollout column | `sustainability_trap_rollout_20261122_173913` | |
| `portfolio_sust` | Section 3.3.5, Tables 4 and 5, Figs. 20-30 | `portfolio_sust_20261108_172007` | 58 |
| `portfolio_sust_precise` | Table 5, precise score readings | `portfolio_sust_precise_20261108_201358` | |
| `portfolio` | Table 5, known scores and the 6.6% drift | `portfolio_20261108_211148` | |
| `portfolio_search` | Table 6, POMCPOW's search budget and depth | `portfolio_search_20261108_225200` | |
| `portfolio_rule_rollout` | Section 3.3.6, four-scenario trial | `portfolio_rule_rollout_20261109_115655` | 4 |
| `portfolio_sust_depth5` | Section 3.3.6, POMCPOW at depth 5 | `portfolio_sust_depth5_20261122_174657` | 21 |
| `portfolio_sust_rollout_10` | Section 3.3.6, Rollout with 10 futures | `portfolio_sust_rollout_10_20261122_180801` | |
| `portfolio_sust_rollout_40` | Section 3.3.6, Rollout with 40 futures | `portfolio_sust_rollout_40_20261122_181547` | |
| `portfolio_sust_rollout_no_margin` | Section 3.3.6, Rollout without its margin | `portfolio_sust_rollout_no_margin_20261122_184558` | 18 |

Section 4.2 also cites `portfolio_sust_20261107_183014`, the main portfolio run without the two
closure rules (`MIN_PRODUCTION_YEARS = 0` and `SHUTDOWN_AT_CATASTROPHE = false` in the SETTINGS
block of `run_campaign.jl`).

Two rules of the paper are set by the campaign runner, not by the model's defaults: the five-year
minimum mine life (`min_production_years = 5`) and the shutdown at a score of -10 at any age
(`shutdown_at_catastrophe = true`). A model built with the defaults of `src/pomdp.jl` uses the
earlier rules. The portfolio's penalties (400 and 800 million US$) are also set by the runner.

The repository holds each result folder without `steps.csv`, the year-by-year table of every run,
which is too large (up to 80 MB per campaign). The numbers of the tables come from the files that
are here. The figures and the sensitivity analysis also read `steps.csv`: run the campaign again
to write it, then put the name of the new folder in the SETTINGS block of the script that reads it.

### Figures

```
julia --threads=auto --project=. scripts/plot_campaigns.jl
```

redraws the figures from the campaign folders named in its SETTINGS block (each needs its
`steps.csv`, see above), into `images/pomcpow_experiments/`, and writes `figure_sources.txt` with the folder, condition and
scenario behind each figure. Single-scenario figures re-run the scenario with the campaign's seeds
and check the re-run against `steps.csv`.

| Figures | Folder in `images/pomcpow_experiments/` |
|---|---|
| Fig. 1 (example of the action set) | `experiment_0/` |
| Figs. 3-11 (grade trap) | `experiment_3/` |
| Figs. 12-16 (sustainability trap) | `experiment_4/` (top panels) and `experiment_6/` (bottom panels) |
| Figs. 20 and 27-30 (portfolio, one scenario) | `experiment_1/` |
| Figs. 21-26 (portfolio, all scenarios) | `experiment_2/` |

Figs. 2 and 17-19 are unchanged from the submitted version (Fig. 2 comes from
`scripts/pricesim.jl`; Figs. 17-19 are the maps of the socio-environmental layers). The figures called "reward" show the yearly cash flow minus the sustainability
cost, undiscounted; their file names still say `cash_flow`.

### Tables and the sensitivity analysis

Two Python scripts (Python 3.10 or later; each lists its packages in its header):

```
python scripts/campaign_means.py
python scripts/campaign_dgsa.py
```

- `campaign_means.py` writes `results/campaign_means.csv` and `results/campaign_cross_run.csv`,
  which hold what `summary.csv` does not: the undiscounted cash flow of
  Table 4, the explorations and investments per run, the results by deposit class in the
  single-target cases, and the comparison between campaigns run on the same scenarios.
- `campaign_dgsa.py` draws Fig. 26, the sensitivity matrix, and counts its significant cells
  against reruns with shuffled cluster labels. It needs the `steps.csv` of the main portfolio
  campaign and the DGSA Python package (J. Ding, MIT
  licence) and expects its folder `dgsa_python` next to this repository; the path is a setting at
  the top of the script.

### Shortcuts

`make install`, `make campaign CAMPAIGN=grade_trap`, `make figures`, `make check` and `make price`
run the commands above (see the `Makefile`).

### Checks

`scripts/check_belief_updates.jl`, `check_minimum_life.jl`, `check_pomcpow_trap.jl` and
`check_price.jl` are small diagnostics of the belief update, the closure rules, POMCPOW and the
price process.

## Sustainability data sets (`src/sustainsim.jl`)

- [Biomes of Brazil (IBGE)](https://www.ibge.gov.br/geociencias/informacoes-ambientais/vegetacao/15842-biomas.html?=&t=downloads)
- [Indigenous lands, recognised (FUNAI)](https://geoserver.funai.gov.br/geoserver/Funai/ows?service=WFS&version=1.0.0&request=GetFeature&typeName=Funai%3Atis_poligonais&maxFeatures=10000&outputFormat=application%2Fvnd.google-earth.kml%2Bxml)
- [Indigenous lands, in the process of recognition (FUNAI)](https://geoserver.funai.gov.br/geoserver/Funai/ows?service=WFS&version=1.0.0&request=GetFeature&typeName=Funai:tis_pontos&outputFormat=application%2Fvnd.google-earth.kml%2Bxml)

## Authors

- [JonasKloeckner](https://github.com/JonasKloeckner)
- [mansurarief](https://github.com/mansurarief)

## Acknowledgements

We thank the Stanford Institute of Human-Centered Artificial Intelligence for their financial
support and all colleagues from Stanford Mineral-X.

## Licence

MIT; see `LICENSE`.

## Reference

Kloeckner, J., Arief, M., Mantilla Salas, S., Caers, J. Beyond Grade and Tonnage: AI-Based Planning
Considering Resource Economics and Sustainability, 2026.
