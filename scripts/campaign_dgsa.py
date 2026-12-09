"""
DGSA SENSITIVITY MATRIX OF A CAMPAIGN (Fig. 26 of the submitted paper)

Problem it solves:
    Fig. 26 of the submitted paper is the conditional parameter sensitivity matrix of a
    distance-based generalized sensitivity analysis (DGSA; Fenwick, Scheidt and Caers, 2014): how
    strongly each deposit parameter, alone or once another parameter is known, separates runs with
    different outcomes. It was computed with the notebooks of the DGSA Python package from a separate
    sweep of 50 Latin-hypercube samples. This script computes the same matrix, with the same DGSA
    settings, from a campaign of scripts/run_campaign.jl. The parameters are each scenario's true deposit values (drawn from the
    prior), and the responses are five outcomes of one policy's run, as in the submitted sweep:
        total_reward       sum of the yearly rewards (cash flow minus sustainability cost), undiscounted
        final_capex        budget at the end of the run
        n_sust_penalties   years in which a built, unrestored mine starts at or below the warning score
        n_sites_mined      sites with a mining investment
        n_restorations     restorations
    Parameters with the same value in every scenario carry no information and are left out. In the
    portfolio with known sustainability scores (run_campaign.jl's :portfolio family) all five scores
    are left out; in the portfolio with uncertain scores (:portfolio_sust) they vary and are kept,
    which gives 20 parameters as in the submitted figure.
    The conditional sensitivity splits the runs into N_BINS bins of the conditioning parameter, cut at
    its quantiles. A parameter with fewer distinct values than bins cannot be cut that way: the
    sustainability scores of the portfolio with uncertain scores take two values each (the mapped
    score, or the worse one), so both quantile cuts fall on the same value, the first bin holds every
    run and the package returns zero for the whole column. For such a parameter the script recomputes
    the column with one bin per distinct value (two bins: mapped score and worse score), with the
    package's own functions.
    The package scores every cell of the matrix by the largest of up to nine tests (3 clusters x
    3 bins; six where the conditioning parameter has two values), and every parameter by the largest
    of three, so cells reach the significance threshold
    fairly often even when nothing links them to the outcomes. To show this chance level, the script
    reruns the analysis N_SHUFFLES times with the runs' cluster labels shuffled between scenarios,
    which keeps the cluster sizes but breaks any link between deposit parameters and outcomes, and
    counts the significant parameters and cells of every analysis.

Requirements:
    Python 3.10 or later with numpy, pandas, scipy, scikit-learn, matplotlib and cmcrameri, e.g.
        pip install numpy pandas scipy scikit-learn matplotlib cmcrameri
    The DGSA Python package (J. Ding, MIT licence), which is a separate repository: by default the
    script looks for its src/ folder in a folder dgsa_python next to this repository
    (DGSA_PACKAGE_DIR in SETTINGS). A campaign folder in results/
    with at least MIN_SCENARIOS scenarios.

How to use (from the repository folder; on Windows the command may be py instead of python):
    python scripts/campaign_dgsa.py
    Choose the campaign folder, condition and policy in SETTINGS. One analysis takes several
    minutes, most of it in the bootstrap of the conditional sensitivity, and every shuffle repeats
    it, so the script takes about 1 + N_SHUFFLES times as long.

What the output means:
    Printed: the runs used, the parameters kept and left out, the range of each response, and the
    DGSA progress ("Less than 3 points in bin ..." means that a cluster has too few runs in that bin
    of the conditioning parameter, so the bin is skipped). At the end, a summary with one line per
    analysis (the campaign, then each shuffle): the parameters significant on their own and the
    interaction cells at or above the threshold. The campaign's matrix shows real interactions only
    to the extent that it has clearly more significant cells than the shuffles.
    Files in images/pomcpow_experiments/experiment_2/:
        dgsa_conditional_sensitivity.png   sensitivity of each parameter (row, Y) once another one
            (column, X) is known, as the achieved significance level in percent: 95 is the
            significance threshold ("Important"), values near 100 are "Critical", lower values
            insensitive. The diagonal holds each parameter's own sensitivity, and the parameters are
            sorted from most to least sensitive. [Fig. 26]
        dgsa/parameters.csv, dgsa/responses.csv   the DGSA inputs, one row per scenario, in the
            format the DGSA package's notebooks read
        dgsa/DGSA_results.pkl   all results, for the other plots of the DGSA package's visualization notebook
        dgsa/significance_counts.csv   the counts of the summary, one row per analysis
"""

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # Save figures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import MinMaxScaler

# --- SETTINGS ---
HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE.parent / "results"    # Campaign folders written by run_campaign.jl
OUTPUT_DIR = HERE.parent / "images" / "pomcpow_experiments" / "experiment_2"   # Fig. 26 goes here
DGSA_PACKAGE_DIR = HERE.parent.parent / "dgsa_python" / "src"   # src/ folder of the DGSA Python package (a separate repository; by default next to this one)
CAMPAIGN_RUN = "portfolio_sust_20261108_172007"   # Campaign folder in RESULTS_DIR (the portfolio with uncertain sustainability scores read with noise 3, 1.5 and 0.75, real prices, 5-year minimum mine life and shutdown at score -10)
CONDITION = "baseline, penalties x1"         # Condition (regime column of runs.csv) whose scenarios are analysed
POLICY = "Rollout (MCDM + sust.)"            # Policy whose runs are analysed: the planner of the revision (the submitted figure analysed DESPOT)
NUM_TARGETS = 5                              # Targets in the portfolio
WARNING_SCORE = -8.0                         # Score at or below which a built, unrestored mine is penalized (the model's threshold_sust_warning)
MIN_SCENARIOS = 30                           # With fewer runs, most clusters and bins hold too few runs to test
# DGSA settings of the submitted analysis (the DGSA package's computation notebook)
N_CLUSTERS = 3          # Clusters of runs with similar responses (k-medoids)
N_REPEATS = 5           # k-medoids restarts
MAX_ITERATIONS = 50     # Iterations per k-medoids restart
ALPHA = 0.95            # Significance level
N_BINS = 3              # Bins of the conditioning parameter
N_DRAWS = 3000          # Bootstrap draws
RANDOM_SEED = 100       # Seed of the bootstrap
CLUSTER_SEED = 100      # Seed of the k-medoids starting medoids, so that reruns give the same clusters
N_SHUFFLES = 3          # Reruns with the cluster labels shuffled between scenarios, to measure the chance level (0 to skip)
SHUFFLE_SEED = 1        # Seed of the shuffles
METHOD = "ASL"          # Matrix drawn: "ASL" as in the submitted Fig. 26, or "l1norm"
DPI = 400               # PNG resolution, as the notebooks saved their figures

# The DGSA package: stop with a clear message if it is not where SETTINGS says
if not (DGSA_PACKAGE_DIR / "computation").is_dir():
    sys.exit(f"The DGSA package was not found in {DGSA_PACKAGE_DIR}. Set DGSA_PACKAGE_DIR in SETTINGS "
             "to the src/ folder of the DGSA Python package.")
sys.path.insert(0, str(DGSA_PACKAGE_DIR))
from computation.kmedoids import kmedoids
from computation.single_parameter_sensitivity import single_parameter_sensitivity, compute_ASL
from computation.conditional_parameter_sensitivity import (
    conditional_parameter_sensitivity, compute_conditional_l1norm_distance_observed_and_bootstrapped)
from visualization.conditional_heatmap import conditional_heatmap_standardized
from utils.DGSA_save_load import DGSA_save

# Deposit fields of runs.csv, under the names of the submitted analysis (target_1_grade, ...)
PARAMETER_FIELDS = {"grade": "grade", "ton": "tonnage", "depth": "d_top", "sust_score": "sust"}


def load_runs(run_name):
    """Runs (runs.csv) and yearly steps (steps.csv) of POLICY under CONDITION, in scenario order."""
    folder = RESULTS_DIR / run_name
    if not folder.is_dir():
        sys.exit(f"No campaign folder {folder}")
    runs = pd.read_csv(folder / "runs.csv")
    steps = pd.read_csv(folder / "steps.csv")
    chosen = runs[(runs["regime"] == CONDITION) & (runs["policy"] == POLICY)]
    if chosen.empty:
        sys.exit(f'No runs of "{POLICY}" under "{CONDITION}" in {run_name}. Conditions: '
                 f'{sorted(runs["regime"].unique())}; policies: {sorted(runs["policy"].unique())}')
    if len(chosen) < MIN_SCENARIOS:
        sys.exit(f'{run_name} has {len(chosen)} scenarios under "{CONDITION}"; the DGSA needs at least {MIN_SCENARIOS}')
    chosen_steps = steps[(steps["regime"] == CONDITION) & (steps["policy"] == POLICY)]
    return chosen.sort_values("scenario").reset_index(drop=True), chosen_steps


def dgsa_parameters(runs):
    """True deposit values of each scenario, one column per target and field; columns with the
    same value in every scenario are left out."""
    table = pd.DataFrame({f"target_{i}_{name}": runs[f"{field}_{i}"].to_numpy()
                          for i in range(1, NUM_TARGETS + 1) for name, field in PARAMETER_FIELDS.items()})
    constant = [column for column in table.columns if table[column].nunique() == 1]
    if constant:
        print("Left out (the same in every scenario):", ", ".join(constant))
    return table.drop(columns=constant)


def penalty_years(ep):
    """Years of one run in which a built, unrestored mine (status 1 surface, 2 underground or
    3 closed) starts at or below the warning score."""
    penalized = np.zeros(len(ep), dtype=bool)
    for i in range(1, NUM_TARGETS + 1):
        built = ep[f"status_{i}"].isin([1, 2, 3]).to_numpy()
        penalized |= built & (ep[f"sust_{i}"].to_numpy() <= WARNING_SCORE)
    return int(penalized.sum())


def dgsa_responses(runs, steps):
    """Five outcomes of each scenario's run, as in the submitted sweep (see the header)."""
    rows = []
    for _, run in runs.iterrows():
        ep = steps[steps["scenario"] == run["scenario"]].sort_values("year")
        invested_sites = ep["action"].str.extract(r"^INVEST_(?:SURFACE|UNDERGROUND)(\d)$")[0].dropna()
        rows.append({"total_reward": run["total"],
                     "final_capex": ep["budget"].iloc[-1],
                     "n_sust_penalties": penalty_years(ep),
                     "n_sites_mined": invested_sites.nunique(),
                     "n_restorations": int(ep["action"].str.startswith("RESTORE").sum())})
    return pd.DataFrame(rows)


def cluster_runs(responses):
    """k-medoids clusters of the runs, by the Euclidean distance between their min-max scaled
    responses (Option 1 of the computation notebook)."""
    scaled = MinMaxScaler().fit_transform(responses.to_numpy(dtype=float))
    distances = euclidean_distances(scaled)
    np.random.seed(CLUSTER_SEED)   # kmedoids draws its starting medoids from NumPy's global generator
    clustering = kmedoids(distance_matrix=distances, n_clusters=N_CLUSTERS, n_rep=N_REPEATS,
                          max_iterations=MAX_ITERATIONS)
    return distances, clustering


def store_column(result, column, by_cluster_and_bin, standardized, significant):
    """Writes one conditioning parameter's column into a conditional result of the package. Bins
    beyond those the column uses are left empty (NaN)."""
    used_bins = by_cluster_and_bin.shape[2]
    result["by_cluster_and_bin"][:, column, :, :] = np.nan
    result["by_cluster_and_bin"][:, column, :, :used_bins] = by_cluster_and_bin
    result["standardized"][:, column] = standardized
    result["hypothesis_test"][:, column] = significant


def rebin_few_valued_columns(values, names, clustering, conditional):
    """Recomputes, in place, the columns of the conditional results whose conditioning parameter has
    fewer distinct values than N_BINS, with one bin per distinct value (see the header). It uses the
    package's own functions, so each cell is computed and standardized as in every other column:
    the largest value over clusters and bins."""
    n_parameters = values.shape[1]
    n_clusters = len(clustering["medoid_indices"])
    for column in range(n_parameters):
        n_values = np.unique(values[:, column]).size
        if n_values >= N_BINS:
            continue
        print(f"Recomputing the cells conditioned on {names[column]} with {n_values} bins, one per value...")
        # With as many bins as distinct values, the package bins by value instead of by quantile
        observed, boot, boot_alpha = compute_conditional_l1norm_distance_observed_and_bootstrapped(
            values, column, clustering, n_bins=n_values, n_draws=N_DRAWS, alpha=ALPHA, random_seed=RANDOM_SEED)

        # L1-norm sensitivity: observed distance over the bootstrap quantile (skipped bins give NaN)
        with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            l1norm = observed / boot_alpha
            l1norm_standardized = np.nanmax(l1norm, axis=(1, 2))
        store_column(conditional["conditional_l1norm"], column, l1norm, l1norm_standardized, l1norm_standardized >= 1)

        # ASL sensitivity of every parameter, cluster and bin, in percent as the package stores it
        asl = np.array([[[compute_ASL(observed[p, c, b], boot[p, c, b, :]) for b in range(n_values)]
                         for c in range(n_clusters)] for p in range(n_parameters)], dtype=float)
        asl_standardized = np.nanmax(asl, axis=(1, 2))
        store_column(conditional["conditional_ASL"], column, asl * 100, asl_standardized * 100,
                     asl_standardized >= ALPHA)


def sensitivities(parameters, clustering):
    """Single and conditional (two-way) parameter sensitivity, by L1-norm and by ASL. Columns
    conditioned on a parameter with fewer distinct values than N_BINS are binned by value."""
    values = parameters.to_numpy(dtype=float)
    names = list(parameters.columns)
    single = single_parameter_sensitivity(parameter_values=values, clustering=clustering, alpha=ALPHA,
                                          n_draws=N_DRAWS, random_seed=RANDOM_SEED, method="l1norm_and_ASL")
    conditional = conditional_parameter_sensitivity(parameter_values=values, parameter_names=names,
                                                    clustering=clustering, alpha=ALPHA, n_bins=N_BINS,
                                                    n_draws=N_DRAWS, random_seed=RANDOM_SEED,
                                                    method="l1norm_and_ASL")
    rebin_few_valued_columns(values, names, clustering, conditional)
    return single, conditional


def save_matrix(single, conditional, names, path):
    """Conditional sensitivity matrix with the notebook's heatmap, as in the submitted Fig. 26."""
    label = "ASL" if METHOD == "ASL" else "L1-norm"
    fig = conditional_heatmap_standardized(single_sensitivity_results=single[f"single_{METHOD}"],
                                           conditional_sensitivity_results=conditional[f"conditional_{METHOD}"],
                                           parameter_names=names,
                                           title=f"Conditional Parameter Sensitivity by {label} (Y|X)",
                                           fig_size=(10, 10), font="DejaVu Sans", font_size=10, show_values=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"Saved {path}")


def significant_counts(single, conditional):
    """Parameters significant on their own (the diagonal) and interaction cells (off the diagonal)
    at or above the significance threshold of METHOD: ALPHA in percent for the ASL, 1 for the L1-norm."""
    threshold = ALPHA * 100 if METHOD == "ASL" else 1.0
    own = np.asarray(single[f"single_{METHOD}"]["standardized"], dtype=float)
    matrix = np.asarray(conditional[f"conditional_{METHOD}"]["standardized"], dtype=float)
    cells = matrix[~np.eye(len(matrix), dtype=bool)]
    cells = cells[~np.isnan(cells)]
    return {"significant_parameters": int((own >= threshold).sum()), "parameters": int(own.size),
            "significant_cells": int((cells >= threshold).sum()), "cells": int(cells.size)}


def print_counts(label, counts):
    """One line with the significant parameters and interaction cells of one analysis."""
    share = counts["significant_cells"] / counts["cells"] if counts["cells"] else float("nan")
    print(f"{label}: {counts['significant_parameters']} of {counts['parameters']} parameters significant on "
          f"their own, {counts['significant_cells']} of {counts['cells']} interaction cells ({share:.0%}) "
          f"at or above the threshold")


def chance_level(parameters, clustering):
    """Counts of one analysis per shuffle of the runs' cluster labels between scenarios, which keeps
    the cluster sizes but breaks any link between deposit parameters and outcomes."""
    rng = np.random.default_rng(SHUFFLE_SEED)
    rows = []
    for k in range(1, N_SHUFFLES + 1):
        print(f"Shuffle {k} of {N_SHUFFLES}:")
        shuffled = dict(clustering, cluster_assignments=rng.permutation(clustering["cluster_assignments"]))
        single, conditional = sensitivities(parameters, shuffled)
        rows.append({"analysis": f"shuffle {k}", **significant_counts(single, conditional)})
    return rows


def main():
    """Builds the DGSA inputs from the campaign, runs the DGSA, saves the matrix and the results, and
    compares the significant parameters and cells with their chance level."""
    runs, steps = load_runs(CAMPAIGN_RUN)
    print(f'{len(runs)} runs of {POLICY} under "{CONDITION}" in {CAMPAIGN_RUN}')
    parameters = dgsa_parameters(runs)
    responses = dgsa_responses(runs, steps)
    print("Parameters:", ", ".join(parameters.columns))
    print("Responses (minimum to maximum):")
    for column in responses.columns:
        print(f"  {column}: {responses[column].min():.1f} to {responses[column].max():.1f}")

    # The inputs, in the notebooks' format
    data_dir = OUTPUT_DIR / "dgsa"
    data_dir.mkdir(parents=True, exist_ok=True)
    parameters.to_csv(data_dir / "parameters.csv", index=False)
    responses.to_csv(data_dir / "responses.csv", index=False)

    # Clusters, sensitivities and the matrix
    distances, clustering = cluster_runs(responses)
    single, conditional = sensitivities(parameters, clustering)
    save_matrix(single, conditional, list(parameters.columns), OUTPUT_DIR / "dgsa_conditional_sensitivity.png")

    # All results, under the keys the visualization notebook reads
    DGSA_save({"single_l1norm": single["single_l1norm"], "single_ASL": single["single_ASL"],
               "conditional_l1norm": conditional["conditional_l1norm"],
               "conditional_ASL": conditional["conditional_ASL"],
               "distance_matrix": distances, "clustering": clustering,
               "parameter_names": list(parameters.columns)},
              data_dir / "DGSA_results.pkl")
    print(f"Saved {data_dir / 'DGSA_results.pkl'}")

    # Significant parameters and cells, in the campaign and with shuffled cluster labels
    counts = [{"analysis": "campaign", **significant_counts(single, conditional)}]
    if N_SHUFFLES > 0:
        counts += chance_level(parameters, clustering)
    pd.DataFrame(counts).to_csv(data_dir / "significance_counts.csv", index=False)
    print("Summary:")
    for row in counts:
        print_counts(f"  {row['analysis']}", row)


if __name__ == "__main__":
    main()
