"""
MEANS OF THE CAMPAIGN RUNS FOR THE REVISED MANUSCRIPT

Problem it solves:
    run_campaign.jl writes a summary.csv per campaign with each policy's mean, median, percentiles,
    economic value and sustainability cost, but the revised manuscript also reports quantities that
    summary.csv lacks: the mean undiscounted cash flow (Table 4), how often each policy explores and
    invests (Sections 3.1.3, 3.3.5 and 3.3.6), and these by deposit type in the single-target cases.
    The manuscript also compares Rollout's advantage over MCDM between portfolio campaigns that were
    run on the same scenarios. This script computes all of these from the campaigns' runs.csv files,
    so that no number in the text has to be computed by hand.

Requirements:
    Python 3.10 or later with numpy and pandas (pip install numpy pandas), and the campaign folders
    named in SETTINGS inside results/.

How to use (from the repository folder; on Windows the command may be py instead of python):
    python scripts/campaign_means.py
    It takes a few seconds. Campaign folders that are missing are skipped with a message.

What the output means:
    results/campaign_means.csv: one row per campaign, condition (the regime column of runs.csv),
    deposit class and policy. The deposit class is the true grade of target 1 in the grade trap
    ("rich" or "poor"), the true score of target 1 in the sustainability trap ("good score" or
    "bad score"), and "all" for every run of the condition. Columns: the number of runs; the means
    of the undiscounted cash flow, the economic value (discounted cash flow), the undiscounted and
    discounted sustainability cost and the undiscounted and discounted total; the mean numbers of
    years, explorations and investments per run; the share of runs with at least one investment;
    the mean year of the first investment over the runs that invest; and the share of runs whose
    first investment comes in year LATE_INVESTMENT_YEAR or later (in the grade trap these are poor
    deposits developed at the end of the horizon, once prices have risen). Amounts are in millions
    of US$.
    results/campaign_cross_run.csv: for each entry of CROSS_RUN_PAIRS and each condition that both
    campaigns ran, a paired difference between two policies in each campaign (e.g. Rollout minus
    MCDM), and its change from the second campaign to the first, computed scenario by scenario, with
    the mean change, a bootstrap 95% interval and the share of scenarios in which it is positive.
    An interval that excludes zero means that the difference between the policies really changed
    between the two settings, not only by sampling noise.
    Both tables are also printed.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# --- SETTINGS ---
HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE.parent / "results"                       # Campaign folders written by run_campaign.jl
MEANS_FILE = RESULTS_DIR / "campaign_means.csv"             # Output: means by campaign, condition, deposit class and policy
CROSS_RUN_FILE = RESULTS_DIR / "campaign_cross_run.csv"     # Output: changes of paired differences between campaigns
CAMPAIGNS = [
    "portfolio_sust_20261108_172007",          # Main portfolio: uncertain scores read with noise 3, 1.5 and 0.75
    "portfolio_sust_precise_20261108_201358",  # Portfolio with score readings of noise 1, 0.5 and 0.25
    "portfolio_20261108_211148",               # Portfolio with known scores, including the 6.6% drift
    "portfolio_search_20261108_225200",        # POMCPOW's search budget and depth
    "grade_trap_20261108_185022",              # Grade trap (Section 3.1)
    "sustainability_trap_20261108_190332",     # Sustainability trap (Section 3.2)
    "grade_trap_rollout_20261122_173455",                # Grade trap: Rollout and MCDM on the same scenarios
    "sustainability_trap_rollout_20261122_173913",       # Sustainability trap: Rollout and MCDM
    "portfolio_sust_depth5_20261122_174657",             # Main portfolio: POMCPOW with a search depth of 5 years
    "portfolio_sust_rollout_10_20261122_180801",         # Main portfolio, baseline: Rollout with 10 futures
    "portfolio_sust_rollout_40_20261122_181547",         # Main portfolio, baseline: Rollout with 40 futures
    "portfolio_sust_rollout_no_margin_20261122_184558",  # Main portfolio, baseline: Rollout without its margin
]
# Changes of a paired difference between two campaigns run on the same scenarios:
# (campaign A, campaign B, policy 1, policy 2) gives (policy 1 - policy 2 in A) - (policy 1 - policy 2 in B)
CROSS_RUN_PAIRS = [
    ("portfolio_sust_20261108_172007", "portfolio_sust_precise_20261108_201358",
     "Rollout (MCDM + sust.)", "MCDM + sustainability"),
    ("portfolio_sust_20261108_172007", "portfolio_20261108_211148",
     "Rollout (MCDM + sust.)", "MCDM + sustainability"),
    ("portfolio_sust_precise_20261108_201358", "portfolio_20261108_211148",
     "Rollout (MCDM + sust.)", "MCDM + sustainability"),
]
OUTCOMES = ["cash_flow", "economic_value", "sustainability_cost", "sustainability_cost_discounted",
            "total", "total_discounted", "years", "explorations", "investments"]   # Per-run columns of runs.csv that are averaged
RICH_GRADE = 0.015    # Grade trap: a target-1 grade at or above this is the rich deposit
GOOD_SCORE = -1.0     # Sustainability trap: a target-1 score at or above this is the good score
LATE_INVESTMENT_YEAR = 10   # A first investment in this year or later counts as late
N_BOOTSTRAP = 2000    # Bootstrap resamples, as in run_campaign.jl's paired comparisons
SEED = 2026           # Seed of the bootstrap, so that reruns give the same intervals


# --- FUNCTIONS ---

def load_runs(name):
    """runs.csv of one campaign, with the campaign's name and each run's deposit class."""
    runs = pd.read_csv(RESULTS_DIR / name / "runs.csv")
    runs.insert(0, "campaign", name)
    family = runs["family"].iloc[0]
    if family == "grade_trap":
        runs["deposit"] = np.where(runs["grade_1"] >= RICH_GRADE, "rich", "poor")
    elif family == "sustainability_trap":
        runs["deposit"] = np.where(runs["sust_1"] >= GOOD_SCORE, "good score", "bad score")
    else:
        runs["deposit"] = "all"
    return runs


def with_overall(runs):
    """The runs of a single-target campaign once more under the deposit class "all"."""
    if (runs["deposit"] == "all").all():
        return runs
    return pd.concat([runs, runs.assign(deposit="all")], ignore_index=True)


def run_means(runs):
    """Means of every outcome by campaign, condition, deposit class and policy."""
    keys = ["campaign", "regime", "deposit", "policy"]
    groups = runs.groupby(keys, sort=False)
    table = groups[OUTCOMES].mean()
    table.insert(0, "runs", groups.size())
    table["share_investing"] = groups["investments"].apply(lambda counts: (counts > 0).mean())
    # Year of the first investment, over the runs that invest at all
    investing = runs[runs["investments"] > 0]
    table["first_investment_year"] = investing.groupby(keys, sort=False)["first_investment_year"].mean()
    # Share of all runs whose first investment comes late; runs that never invest count as not late
    table["share_investing_late"] = groups["first_investment_year"].apply(
        lambda years: (years >= LATE_INVESTMENT_YEAR).mean())
    return table.reset_index()


def paired_totals(runs, policy_1, policy_2):
    """Per condition and scenario, policy_1's discounted total minus policy_2's."""
    def totals(policy):
        return runs[runs["policy"] == policy].set_index(["regime", "scenario"])["total_discounted"]
    return (totals(policy_1) - totals(policy_2)).dropna()


def bootstrap_interval(values, rng):
    """Bootstrap 95% interval of the mean of `values`."""
    draws = rng.choice(values, size=(N_BOOTSTRAP, len(values)), replace=True).mean(axis=1)
    return np.percentile(draws, [2.5, 97.5])


def cross_run_changes(all_runs):
    """For each entry of CROSS_RUN_PAIRS and each condition both campaigns ran, the paired
    difference in each campaign and its change between them, scenario by scenario."""
    rng = np.random.default_rng(SEED)
    rows = []
    for campaign_a, campaign_b, policy_1, policy_2 in CROSS_RUN_PAIRS:
        if campaign_a not in all_runs or campaign_b not in all_runs:
            continue
        difference_a = paired_totals(all_runs[campaign_a], policy_1, policy_2)
        difference_b = paired_totals(all_runs[campaign_b], policy_1, policy_2)
        change = (difference_a - difference_b).dropna()   # Only scenarios that both campaigns ran
        for regime, values in change.groupby(level="regime", sort=False):
            low, high = bootstrap_interval(values.to_numpy(), rng)
            rows.append({"campaign_a": campaign_a, "campaign_b": campaign_b, "regime": regime,
                         "difference": f"{policy_1} - {policy_2}", "scenarios": len(values),
                         "difference_in_a": difference_a.loc[regime].mean(),
                         "difference_in_b": difference_b.loc[regime].mean(),
                         "mean_change": values.mean(), "ci_low": low, "ci_high": high,
                         "share_positive": (values > 0).mean()})
    return pd.DataFrame(rows)


def main():
    """Reads every campaign in CAMPAIGNS, writes both tables and prints them."""
    all_runs = {}
    for name in CAMPAIGNS:
        if (RESULTS_DIR / name / "runs.csv").is_file():
            all_runs[name] = load_runs(name)
        else:
            print(f"Skipping {name}: no runs.csv in {RESULTS_DIR / name}")
    means = pd.concat([run_means(with_overall(runs)) for runs in all_runs.values()], ignore_index=True)
    means.to_csv(MEANS_FILE, index=False, float_format="%.3f")
    cross = cross_run_changes(all_runs)
    cross.to_csv(CROSS_RUN_FILE, index=False, float_format="%.3f")
    # Print both tables in full
    with pd.option_context("display.max_rows", None, "display.max_columns", None, "display.width", 250):
        print(means.round(1).to_string(index=False))
        print()
        print(cross.round(1).to_string(index=False))
    print(f"\nWritten: {MEANS_FILE} and {CROSS_RUN_FILE}")


if __name__ == "__main__":
    main()
