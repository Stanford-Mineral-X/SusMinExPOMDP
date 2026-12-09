# Printed before loading the packages, which is the slow part of a first run
println("Loading packages (the first run after a package change can take several minutes)...")
using POMDPs
using Random
using Statistics
using Printf
using Dates
using DataFrames
using CSV
using ParticleFilters
using SusMinEx

# ==================================================================================================
# CAMPAIGN: POLICIES ON SCENARIOS DRAWN FROM THE PRIORS
# ==================================================================================================
#
# PROBLEM IT SOLVES:
#   Reviewer 1 asked to test the policies on many scenarios whose true values are drawn from the
#   stated priors instead of hand-picked trap cases. Reviewer 2 asked for price regimes other than
#   one geometric Brownian motion, for sensitivity to the penalty structure, for cash flow,
#   sustainability costs and the total objective reported separately, for paired comparisons
#   (share of runs won, median and downside differences), and for runtimes and the sensitivity to
#   the planner's search budget and depth (comment 8). This script runs every policy on the same
#   sampled scenarios under every condition (price regime, penalty scale, POMCPOW search setting
#   and, for the sustainability trap, bad-case score), with the same price shocks and reading
#   noise, and scores each mine over its whole life, closure included (runs continue past the
#   horizon until all mines close). A rollout policy (one-step lookahead over MCDM + sustainability)
#   tests whether lookahead improves on the best rule. Portfolio prices are in real terms, like its
#   costs: with a price drift above the discount rate (the :high_drift regime), delaying investment
#   pays whatever the decisions, because mines are valued over their whole life. The :portfolio_sust
#   family is the same portfolio with uncertain sustainability scores, which exploration reads with
#   noise and production reveals, so that sustainability risk is worth learning about before building.
#   Every new mine must produce for at least MIN_PRODUCTION_YEARS years before it can be closed by
#   choice; it closes earlier only if its ore runs out or its sustainability score reaches the
#   catastrophe threshold (-10). A score at -10 shuts a mine down at any age (SHUTDOWN_AT_CATASTROPHE),
#   and restoring it is then mandatory.
#
# REQUIREMENTS:
#   Julia 1.10 or later and this repository's environment with POMCPOW. Start Julia with several
#   threads (--threads=auto) so that scenarios run in parallel.
#
# HOW TO USE (from the repository folder; the script finds its folders by itself, so it can also be
# started from elsewhere with the paths adjusted):
#     julia --threads=auto --project=. scripts/run_campaign.jl
#   Choose the scenario family, policies, conditions and number of scenarios in SETTINGS. Every
#   combination of the listed price regimes, penalty scales, POMCPOW search settings and
#   (sustainability trap only) bad-case scores is a condition, and every scenario is run under
#   every condition. Run a few scenarios first to see the time per scenario, then scale up.
#   To run one of the revised paper's campaigns with its settings, add its name (a key of CAMPAIGNS
#   below) at the end of the command, e.g.
#     julia --threads=auto --project=. scripts/run_campaign.jl grade_trap
#   The names are grade_trap, sustainability_trap, portfolio_sust, portfolio_sust_precise, portfolio,
#   portfolio_search and portfolio_rule_rollout (a four-scenario trial), and for the additional checks
#   grade_trap_rollout, sustainability_trap_rollout, portfolio_sust_depth5, portfolio_sust_rollout_10,
#   portfolio_sust_rollout_40 and portfolio_sust_rollout_no_margin. Without a name, the SETTINGS block
#   is used as it is.
#
# WHAT THE OUTPUT MEANS:
#   While running: one line per finished scenario and condition with each policy's discounted
#   total and an estimate of the time left (the first lines include compilation, so they run slow).
#   Files in results/<campaign name, or family>_<date-time>/, written as scenarios finish:
#     runs.csv      one row per condition, policy and scenario: the condition (price regime,
#                   penalty scale, bad-case score, POMCPOW's queries and depth), the true values;
#                   cash flow, economic value
#                   (discounted cash flow), sustainability cost and total objective, undiscounted
#                   and discounted; years, explorations, investments, first investment year and
#                   planning time
#     steps.csv     one row per year of every run: action, cash, sustainability cost, price, budget
#                   at the end of the year, planning time and, for each reported target (target 1
#                   in the traps, all five in the portfolio), the mine status (0 untouched,
#                   1 surface, 2 underground, 3 closed, 4 restored), the true grade, tonnage and
#                   sustainability score at the start of the year and the belief's mean and
#                   standard deviation of each (e.g. sust_1, belief_sust_mean_1, belief_sust_sd_1)
#     summary.csv   per condition and policy: mean, median, 5th and 95th percentile of the
#                   discounted total, mean economic value and sustainability cost, seconds per
#                   decision
#     paired.csv    per condition, the first policy minus each other policy on the same scenarios:
#                   mean difference with a bootstrap 95% interval, median difference, share of
#                   scenarios won and tied, 5th percentile of the difference (downside)
#     settings.txt  all settings, the Julia, operating-system and package versions and the hardware,
#                   and at the end the start and finish times and the wall-clock duration
#                   (Reviewer 2, comment 8)
#   The summary and the paired comparison are also printed at the end. Amounts are in millions
#   of US$.
#
# ==================================================================================================

# --- SETTINGS ---
FAMILY = :portfolio_sust            # :grade_trap (Section 3.1), :sustainability_trap (3.2), :portfolio (3.3) or :portfolio_sust (the portfolio with uncertain sustainability scores)
NUM_SCENARIOS = 100                 # Scenarios per condition (test with a few, then e.g. 100)
BASE_SEED = 2026                    # Scenario k uses seed BASE_SEED + k under every condition and for every policy
POLICIES = [:rollout, :mcdm_sust, :pomcpow, :mcdm]   # Any of :pomcpow, :pomcpow_rule (POMCPOW whose rollouts follow :mcdm_sust), :mcdm, :mcdm_sust (MCDM with sustainability costs), :rollout (one-step lookahead over :mcdm_sust), :lookahead (the submitted "DESPOT"); the first is compared with the others
REGIMES = [:baseline, :high_volatility, :mean_reverting]   # Price regimes built from the family's baseline GBM: any of :baseline, :zero_drift, :high_volatility, :mean_reverting, :high_drift
PENALTY_SCALES = [1.0]              # Multipliers of the family's warning and catastrophe penalties
MIN_PRODUCTION_YEARS = 5            # Minimum mine life: a new mine produces this many years before it can be closed by choice, unless its ore runs out or its score reaches -10 first; 0 gives the earlier rule, closure at any time
SHUTDOWN_AT_CATASTROPHE = true      # true: a score reaching -10 shuts a mine down at any age, and it must then be restored; false: only within the minimum mine life (false with MIN_PRODUCTION_YEARS = 0 is the earlier rule)
SUST_TRAP_BAD_SCORES = [-6.0, -8.0] # Sustainability trap only: scores of the bad case (the good case is -1)
PORTFOLIO_SUST_BAD_PROBABILITY = 0.3   # :portfolio_sust only: chance that a site's true score is worse than its mapped score
PORTFOLIO_SUST_BAD_SHIFT = -5.0        # :portfolio_sust only: how much worse, in score points (-1 becomes -6)
# :portfolio_sust only: noise of the 1st, 2nd and 3rd exploration's score reading. [3.0, 1.5, 0.75] gives the
# score readings the grade readings' ratio of noise to prior spread (first grade reading 1% against a spread of
# about 0.7%; score spread 2.3), so one reading leaves the score in doubt about 58% of the time and two about 8%.
# With [1.0, 0.5, 0.25] one reading settles it about 98% of the time.
PORTFOLIO_SUST_READING_NOISE = [3.0, 1.5, 0.75]
HIGH_VOLATILITY_FACTOR = 2.0        # :high_volatility multiplies the baseline volatility by this
MEAN_REVERSION_SPEED = 0.3          # :mean_reverting reversion speed per year (log price reverts to the initial price)
HIGH_DRIFT = 0.066                  # :high_drift price drift per year: the submitted portfolio's, above the 5% discount rate, so delaying investment pays
# POMCPOW simulations per decision and search and rollout depth (years). With several settings, each
# is a condition, for the sensitivity to the search budget and depth (Reviewer 2, comment 8).
SEARCH_SETTINGS = [(tree_queries = 10_000, max_depth = 30)]
ROLLOUT_FUTURES = 20                # Rollout policy: sampled futures on which every candidate action is tried
ROLLOUT_PARTICLES = 50              # Rollout policy: particles of the MCDM + sustainability belief inside its simulations
ROLLOUT_MIN_ADVANTAGE_SE = 2.0      # Rollout policy: standard errors by which an action must beat the MCDM + sustainability choice
UCB_C = Dict(:grade_trap => 2000.0, :sustainability_trap => 2000.0, :portfolio => 5000.0, :portfolio_sust => 5000.0)   # POMCPOW exploration constant (near the spread of returns)
NUM_PARTICLES = Dict(:grade_trap => 1000, :sustainability_trap => 1000, :portfolio => 200, :portfolio_sust => 200)      # Particles in the belief
LOOKAHEAD_SCENARIOS = 30            # Submitted lookahead planner: sampled states per decision
LOOKAHEAD_DEPTH = 5                 # Submitted lookahead planner: search depth (years); slow for the portfolio

# --- THE PAPER'S CAMPAIGNS ---
# Give one of these names at the end of the command to run that campaign of the revised paper. Its
# entries replace the matching SETTINGS above; the others stay as set there (NUM_SCENARIOS too,
# unless the entry sets it, as the trial does).
ONE_SEARCH = [(tree_queries = 10_000, max_depth = 30)]
CAMPAIGNS = Dict(
    # Section 3.1: the grade trap under four price regimes
    "grade_trap" => (FAMILY = :grade_trap, POLICIES = [:pomcpow, :mcdm, :mcdm_sust],
                     REGIMES = [:baseline, :zero_drift, :high_volatility, :mean_reverting],
                     PENALTY_SCALES = [1.0], SEARCH_SETTINGS = ONE_SEARCH),
    # Section 3.2: the sustainability trap, bad scores -6 and -8, penalties x1 and x2
    "sustainability_trap" => (FAMILY = :sustainability_trap, POLICIES = [:pomcpow, :mcdm, :mcdm_sust],
                              REGIMES = [:baseline], PENALTY_SCALES = [1.0, 2.0],
                              SUST_TRAP_BAD_SCORES = [-6.0, -8.0], SEARCH_SETTINGS = ONE_SEARCH),
    # Section 3.3, main results: the portfolio with uncertain scores read with noise 3, 1.5 and 0.75
    "portfolio_sust" => (FAMILY = :portfolio_sust, POLICIES = [:rollout, :mcdm_sust, :pomcpow, :mcdm],
                         REGIMES = [:baseline, :high_volatility, :mean_reverting], PENALTY_SCALES = [1.0],
                         PORTFOLIO_SUST_READING_NOISE = [3.0, 1.5, 0.75], SEARCH_SETTINGS = ONE_SEARCH),
    # Section 3.3 sensitivity: the same with precise score readings (noise 1, 0.5 and 0.25)
    "portfolio_sust_precise" => (FAMILY = :portfolio_sust, POLICIES = [:rollout, :mcdm_sust, :pomcpow, :mcdm],
                                 REGIMES = [:baseline, :high_volatility, :mean_reverting], PENALTY_SCALES = [1.0],
                                 PORTFOLIO_SUST_READING_NOISE = [1.0, 0.5, 0.25], SEARCH_SETTINGS = ONE_SEARCH),
    # Section 3.3 sensitivity: the portfolio with known scores, including the high-drift regime
    "portfolio" => (FAMILY = :portfolio, POLICIES = [:rollout, :mcdm_sust, :pomcpow, :mcdm],
                    REGIMES = [:baseline, :high_volatility, :mean_reverting, :high_drift], PENALTY_SCALES = [1.0],
                    SEARCH_SETTINGS = ONE_SEARCH),
    # Section 3.3 sensitivity: POMCPOW's search budget and depth, known scores, zero and 6.6% drift
    "portfolio_search" => (FAMILY = :portfolio, POLICIES = [:pomcpow, :mcdm, :mcdm_sust],
                           REGIMES = [:baseline, :high_drift], PENALTY_SCALES = [1.0],
                           SEARCH_SETTINGS = [(tree_queries = 2_500, max_depth = 30), (tree_queries = 10_000, max_depth = 30),
                                              (tree_queries = 40_000, max_depth = 30), (tree_queries = 10_000, max_depth = 5),
                                              (tree_queries = 10_000, max_depth = 15)]),
    # Section 3.3.6: POMCPOW whose leaf rollouts follow the MCDM rule, a four-scenario trial with known
    # scores; its POMCPOW and MCDM runs must reproduce scenarios 1-4 of the "portfolio" campaign
    "portfolio_rule_rollout" => (FAMILY = :portfolio, POLICIES = [:pomcpow_rule, :mcdm_sust, :pomcpow],
                                 REGIMES = [:baseline, :high_volatility, :mean_reverting], PENALTY_SCALES = [1.0],
                                 SEARCH_SETTINGS = ONE_SEARCH, NUM_SCENARIOS = 4),
    # Sections 3.1.3 and 3.2.1: Rollout in the single-target cases, with MCDM for pairing; the MCDM
    # runs must reproduce those of "grade_trap" and "sustainability_trap"
    "grade_trap_rollout" => (FAMILY = :grade_trap, POLICIES = [:rollout, :mcdm_sust],
                             REGIMES = [:baseline, :zero_drift, :high_volatility, :mean_reverting],
                             PENALTY_SCALES = [1.0], SEARCH_SETTINGS = ONE_SEARCH),
    "sustainability_trap_rollout" => (FAMILY = :sustainability_trap, POLICIES = [:rollout, :mcdm_sust],
                                      REGIMES = [:baseline], PENALTY_SCALES = [1.0, 2.0],
                                      SUST_TRAP_BAD_SCORES = [-6.0, -8.0], SEARCH_SETTINGS = ONE_SEARCH),
    # Section 3.3.6: POMCPOW at a search depth of 5 years in the main portfolio, with MCDM for
    # pairing; the MCDM runs must reproduce those of "portfolio_sust"
    "portfolio_sust_depth5" => (FAMILY = :portfolio_sust, POLICIES = [:pomcpow, :mcdm_sust],
                                REGIMES = [:baseline, :high_volatility, :mean_reverting], PENALTY_SCALES = [1.0],
                                PORTFOLIO_SUST_READING_NOISE = [3.0, 1.5, 0.75],
                                SEARCH_SETTINGS = [(tree_queries = 10_000, max_depth = 5)]),
    # Section 3.3.6: Rollout's own settings in the main portfolio at baseline prices (the main
    # campaign uses 20 futures and a margin of 2 standard errors), with MCDM for pairing
    "portfolio_sust_rollout_10" => (FAMILY = :portfolio_sust, POLICIES = [:rollout, :mcdm_sust], REGIMES = [:baseline],
                                    PENALTY_SCALES = [1.0], PORTFOLIO_SUST_READING_NOISE = [3.0, 1.5, 0.75],
                                    SEARCH_SETTINGS = ONE_SEARCH, ROLLOUT_FUTURES = 10),
    "portfolio_sust_rollout_40" => (FAMILY = :portfolio_sust, POLICIES = [:rollout, :mcdm_sust], REGIMES = [:baseline],
                                    PENALTY_SCALES = [1.0], PORTFOLIO_SUST_READING_NOISE = [3.0, 1.5, 0.75],
                                    SEARCH_SETTINGS = ONE_SEARCH, ROLLOUT_FUTURES = 40),
    "portfolio_sust_rollout_no_margin" => (FAMILY = :portfolio_sust, POLICIES = [:rollout, :mcdm_sust], REGIMES = [:baseline],
                                           PENALTY_SCALES = [1.0], PORTFOLIO_SUST_READING_NOISE = [3.0, 1.5, 0.75],
                                           SEARCH_SETTINGS = ONE_SEARCH, ROLLOUT_MIN_ADVANTAGE_SE = 0.0),
)

# The campaign named on the command line, if any, replaces the matching settings
CAMPAIGN = isempty(ARGS) ? "" : ARGS[1]
if !isempty(CAMPAIGN)
    haskey(CAMPAIGNS, CAMPAIGN) ||
        error("Unknown campaign \"$CAMPAIGN\"; choose one of: $(join(sort(collect(keys(CAMPAIGNS))), ", "))")
    chosen = CAMPAIGNS[CAMPAIGN]
    FAMILY = chosen.FAMILY
    POLICIES = chosen.POLICIES
    REGIMES = chosen.REGIMES
    PENALTY_SCALES = chosen.PENALTY_SCALES
    SEARCH_SETTINGS = chosen.SEARCH_SETTINGS
    SUST_TRAP_BAD_SCORES = get(chosen, :SUST_TRAP_BAD_SCORES, SUST_TRAP_BAD_SCORES)
    PORTFOLIO_SUST_READING_NOISE = get(chosen, :PORTFOLIO_SUST_READING_NOISE, PORTFOLIO_SUST_READING_NOISE)
    NUM_SCENARIOS = get(chosen, :NUM_SCENARIOS, NUM_SCENARIOS)   # Only trials set their own number of scenarios
    ROLLOUT_FUTURES = get(chosen, :ROLLOUT_FUTURES, ROLLOUT_FUTURES)   # Only the Rollout sensitivity runs set these two
    ROLLOUT_MIN_ADVANTAGE_SE = get(chosen, :ROLLOUT_MIN_ADVANTAGE_SE, ROLLOUT_MIN_ADVANTAGE_SE)
end

# --- FUNCTIONS ---

# Model parameters of each scenario family, as in the submitted experiments, with the warning and
# catastrophe penalties scaled by penalty_scale, and the minimum mine life and the shutdown at -10 of
# SETTINGS (all other parameters keep the model defaults)
function family_parameters(family::Symbol, penalty_scale::Float64)
    if family == :grade_trap
        return (T = 15, initial_ore_price_per_ton = 0.012, ore_price_mean_growth = 0.033,
                ore_price_volatility = 0.05, cost_explore = 1.0,
                σ_grade_schedule = [0.010, 0.005, 0.0025],
                cost_sust_warning_penalty = 200.0 * penalty_scale,
                cost_sust_catastrophe_penalty = 500.0 * penalty_scale,
                min_production_years = MIN_PRODUCTION_YEARS,
                shutdown_at_catastrophe = SHUTDOWN_AT_CATASTROPHE)
    elseif family == :sustainability_trap
        return (T = 30, initial_ore_price_per_ton = 0.012, ore_price_mean_growth = 0.0066,
                ore_price_volatility = 0.10, cost_explore = 1.0,
                σ_grade_schedule = [0.010, 0.005, 0.0025],
                σ_sustainability_score_schedule = [1.0, 0.5, 0.25],
                cost_sust_warning_penalty = 200.0 * penalty_scale,
                cost_sust_catastrophe_penalty = 500.0 * penalty_scale,
                min_production_years = MIN_PRODUCTION_YEARS,
                shutdown_at_catastrophe = SHUTDOWN_AT_CATASTROPHE)
    elseif family == :portfolio
        # Prices in real terms, like the costs, which stay constant: no drift (the submitted 6.6%,
        # above the discount rate, is the :high_drift regime)
        return (T = 30, initial_ore_price_per_ton = 0.009, ore_price_mean_growth = 0.0,
                ore_price_volatility = 0.10, cost_explore = 5.0,
                σ_grade_schedule = [0.010, 0.005, 0.0025],
                cost_sust_warning_penalty = 400.0 * penalty_scale,
                cost_sust_catastrophe_penalty = 800.0 * penalty_scale,
                min_production_years = MIN_PRODUCTION_YEARS,
                shutdown_at_catastrophe = SHUTDOWN_AT_CATASTROPHE)
    elseif family == :portfolio_sust
        # The portfolio, with sustainability scores read with noise during exploration
        return merge(family_parameters(:portfolio, penalty_scale),
                     (σ_sustainability_score_schedule = PORTFOLIO_SUST_READING_NOISE,))
    end
    error("Unknown scenario family $family")
end

# Price parameters of a regime, derived from the family's baseline price process
function regime_parameters(base, regime::Symbol)
    if regime == :baseline
        return (ore_price_mean_growth = base.ore_price_mean_growth,
                ore_price_volatility = base.ore_price_volatility, ore_price_mean_reversion = 0.0)
    elseif regime == :zero_drift
        return (ore_price_mean_growth = 0.0,
                ore_price_volatility = base.ore_price_volatility, ore_price_mean_reversion = 0.0)
    elseif regime == :high_volatility
        return (ore_price_mean_growth = base.ore_price_mean_growth,
                ore_price_volatility = HIGH_VOLATILITY_FACTOR * base.ore_price_volatility,
                ore_price_mean_reversion = 0.0)
    elseif regime == :mean_reverting
        return (ore_price_mean_growth = 0.0, ore_price_volatility = base.ore_price_volatility,
                ore_price_mean_reversion = MEAN_REVERSION_SPEED,
                ore_price_long_run = base.initial_ore_price_per_ton)
    elseif regime == :high_drift
        return (ore_price_mean_growth = HIGH_DRIFT, ore_price_volatility = base.ore_price_volatility,
                ore_price_mean_reversion = 0.0)
    end
    error("Unknown price regime $regime")
end

# Conditions of the campaign: every price regime with every penalty scale, every POMCPOW search
# setting and, for the sustainability trap, every bad-case score (NaN where it does not apply)
function campaign_conditions()
    bad_scores = FAMILY == :sustainability_trap ? SUST_TRAP_BAD_SCORES : [NaN]
    return [(regime = r, penalty_scale = k, bad_score = b, search = s)
            for r in REGIMES for k in PENALTY_SCALES for b in bad_scores for s in SEARCH_SETTINGS]
end

# Label of a condition; the summaries group runs by it. The search setting is part of the label
# only when the campaign compares several.
function condition_label(c)
    label = @sprintf("%s, penalties x%g", c.regime, c.penalty_scale)
    isnan(c.bad_score) || (label *= @sprintf(", bad score %g", c.bad_score))
    length(SEARCH_SETTINGS) > 1 &&
        (label *= @sprintf(", %d queries, depth %d", c.search.tree_queries, c.search.max_depth))
    return label
end

# Display name of a policy
function policy_label(kind::Symbol)
    kind == :pomcpow && return "POMCPOW"
    kind == :mcdm && return "MCDM (myopic NPV)"
    kind == :mcdm_sust && return "MCDM + sustainability"
    kind == :rollout && return "Rollout (MCDM + sust.)"
    kind == :pomcpow_rule && return "POMCPOW (rule rollout)"
    return "Lookahead (submitted)"
end

# Policies of the campaign with the model changes each needs. In the sustainability trap,
# POMCPOW runs twice: with informative and with uninformative sustainability readings during
# exploration (Section 3.2); production reveals the score to both.
function policy_specs(family::Symbol)
    specs = NamedTuple[]
    for kind in POLICIES
        if family == :sustainability_trap && kind == :pomcpow
            push!(specs, (name = "POMCPOW informed", kind = kind, overrides = NamedTuple()))
            push!(specs, (name = "POMCPOW uninformed", kind = kind,
                          overrides = (σ_sustainability_score_schedule = [100.0, 100.0, 100.0],)))
        else
            push!(specs, (name = policy_label(kind), kind = kind, overrides = NamedTuple()))
        end
    end
    return specs
end

# Build one policy for a scenario; planners draw from the scenario's planner stream, and POMCPOW
# searches with the condition's search setting
function make_policy(kind::Symbol, p::SusMinExPOMDP, seed::Integer, search)
    if kind == :pomcpow
        return pomcpow_policy(p; tree_queries=search.tree_queries, max_depth=search.max_depth, ucb_c=UCB_C[FAMILY],
                              rng=scenario_rng(seed, 4))
    elseif kind == :pomcpow_rule
        return pomcpow_policy(p; tree_queries=search.tree_queries, max_depth=search.max_depth, ucb_c=UCB_C[FAMILY],
                              rollout=:rule, rng=scenario_rng(seed, 4))
    elseif kind == :mcdm
        return HierarchicalMCDMPolicy(p)
    elseif kind == :mcdm_sust
        return SustainableMCDMPolicy(p)
    elseif kind == :rollout
        return RolloutPolicy(p; num_futures=ROLLOUT_FUTURES, num_particles=ROLLOUT_PARTICLES,
                             min_advantage_se=ROLLOUT_MIN_ADVANTAGE_SE, rng=scenario_rng(seed, 4))
    elseif kind == :lookahead
        return DespotPolicy(p; num_scenarios=LOOKAHEAD_SCENARIOS, max_depth=LOOKAHEAD_DEPTH,
                            rng=scenario_rng(seed, 4))
    end
    error("Unknown policy $kind")
end

# One state drawn from the family's prior. The grade trap: target 1 rich (1.5% Cu) or poor
# (0.2% Cu) with equal probability. The sustainability trap: target 1 rich, with a good (-1) or
# bad (bad_score) sustainability score with equal probability. The portfolio: the model's prior.
# The portfolio with uncertain scores: the model's prior, with each site's score its mapped value
# or, with probability PORTFOLIO_SUST_BAD_PROBABILITY, PORTFOLIO_SUST_BAD_SHIFT points worse.
function prior_state(family::Symbol, p::SusMinExPOMDP, rng::AbstractRNG, bad_score::Float64)
    if family == :grade_trap
        return single_target_state(p; grade = rand(rng) < 0.5 ? 0.015 : 0.002)
    elseif family == :sustainability_trap
        return single_target_state(p; grade = 0.015, sustainability_score = rand(rng) < 0.5 ? -1.0 : bad_score)
    elseif family == :portfolio_sust
        return sample_prior_state_uncertain_sust(p, rng; bad_probability = PORTFOLIO_SUST_BAD_PROBABILITY,
                                                 bad_shift = PORTFOLIO_SUST_BAD_SHIFT)
    end
    return sample_prior_state(p, rng)
end

# Prior belief: particles drawn from the same prior as the true state, from a separate stream
prior_belief(family::Symbol, p::SusMinExPOMDP, n::Int, rng::AbstractRNG, bad_score::Float64) =
    ParticleCollection([prior_state(family, p, rng, bad_score) for _ in 1:n])

# True values of a scenario as columns for runs.csv
function true_value_columns(s::State)
    columns = Pair{Symbol, Float64}[]
    for i in eachindex(s.grade)
        push!(columns, Symbol("grade_$i") => s.grade[i], Symbol("tonnage_$i") => s.tonnage[i],
              Symbol("d_top_$i") => s.d_top[i], Symbol("sust_$i") => s.sustainability_score[i])
    end
    return (; columns...)
end

# Targets reported each year in steps.csv: target 1 in the single-target traps, all in the portfolios
logged_targets(family::Symbol, p::SusMinExPOMDP) = family in (:portfolio, :portfolio_sust) ? (1:p.num_targets) : (1:1)

# Columns of one step row for the reported targets: mine status, true values and belief, numbered
# by target (e.g. status_1, sust_1, belief_sust_mean_1)
function site_columns(sites, targets)
    columns = Pair{Symbol, Any}[]
    for i in targets, (name, value) in pairs(sites[i])
        push!(columns, Symbol("$(name)_$i") => value)
    end
    return (; columns...)
end

# Run every policy on one scenario under one condition, with the same true state, prior belief,
# price shocks and reading noise. Returns the run rows and the yearly step rows.
function run_job(scenario::Int, c)
    seed = BASE_SEED + scenario
    base = family_parameters(FAMILY, c.penalty_scale)
    run_rows, step_rows = NamedTuple[], NamedTuple[]
    for spec in policy_specs(FAMILY)
        p = SusMinExPOMDP(; merge(base, regime_parameters(base, c.regime), spec.overrides)...)
        s0 = prior_state(FAMILY, p, scenario_rng(seed, 5), c.bad_score)
        b0 = prior_belief(FAMILY, p, NUM_PARTICLES[FAMILY], scenario_rng(seed, 6), c.bad_score)
        policy = make_policy(spec.kind, p, seed, c.search)
        steps = run_episode(p, policy, s0, b0; seed=seed, num_particles=NUM_PARTICLES[FAMILY])
        ids = (family = String(FAMILY), regime = condition_label(c), price_regime = String(c.regime),
               penalty_scale = c.penalty_scale, bad_score = c.bad_score,
               pomcpow_queries = c.search.tree_queries, pomcpow_depth = c.search.max_depth,
               policy = spec.name, scenario = scenario, seed = seed)
        push!(run_rows, merge(ids, true_value_columns(s0), episode_metrics(p, steps)))
        for st in steps
            push!(step_rows, merge(ids, (year = st.year, action = string(st.action), cash = st.cash,
                                         sustainability = st.sustainability, price = st.price,
                                         budget = st.budget, planning_time = st.planning_time),
                                   site_columns(st.sites, logged_targets(FAMILY, p))))
        end
    end
    return run_rows, step_rows
end

# Append rows to a CSV file (the header is written when the file is created)
append_csv(path, rows) = CSV.write(path, DataFrame(rows); append = isfile(path))

# Seconds as a short readable duration
format_duration(seconds) = seconds < 120 ? @sprintf("%.0f s", seconds) :
                           seconds < 7200 ? @sprintf("%.1f min", seconds / 60) :
                           @sprintf("%.1f h", seconds / 3600)

# One progress line per finished job: each policy's discounted total and the time left
function report_progress(done, total, job, run_rows, start_time)
    elapsed = time() - start_time
    left = elapsed / done * (total - done)
    totals = join([@sprintf("%s %.0f", r.policy, r.total_discounted) for r in run_rows], ", ")
    @printf("[%d/%d] %s, scenario %d: %s | %s elapsed, about %s left\n", done, total,
            condition_label(job.condition), job.scenario, totals, format_duration(elapsed), format_duration(left))
    flush(stdout)
end

# Name of the results folder: the campaign's name (or, without one, the family) and the start time
run_name() = string(isempty(CAMPAIGN) ? FAMILY : CAMPAIGN, "_", Dates.format(now(), "yyyymmdd_HHMMSS"))

# Settings, Julia version and hardware, for reproducibility (Reviewer 2, comment 8)
function write_settings(path)
    open(path, "w") do io
        println(io, "family = ", FAMILY)
        println(io, "campaign = ", isempty(CAMPAIGN) ? "(the SETTINGS block)" : CAMPAIGN)
        println(io, "family_parameters (penalties at scale 1) = ", family_parameters(FAMILY, 1.0))
        println(io, "num_scenarios = ", NUM_SCENARIOS, ", base_seed = ", BASE_SEED)
        println(io, "policies = ", POLICIES)
        println(io, "regimes = ", REGIMES, ", high_volatility_factor = ", HIGH_VOLATILITY_FACTOR,
                ", mean_reversion_speed = ", MEAN_REVERSION_SPEED, ", high_drift = ", HIGH_DRIFT)
        println(io, "penalty_scales = ", PENALTY_SCALES)
        FAMILY == :sustainability_trap && println(io, "sust_trap_bad_scores = ", SUST_TRAP_BAD_SCORES)
        FAMILY == :portfolio_sust && println(io, "portfolio_sust: bad_probability = ", PORTFOLIO_SUST_BAD_PROBABILITY,
                                             ", bad_shift = ", PORTFOLIO_SUST_BAD_SHIFT)
        println(io, "conditions = ", join(condition_label.(campaign_conditions()), "; "))
        # One search setting in the form plot_campaigns.jl reads; several are listed instead
        if length(SEARCH_SETTINGS) == 1
            s = only(SEARCH_SETTINGS)
            println(io, "pomcpow: tree_queries = ", s.tree_queries, ", max_depth = ", s.max_depth, ", ucb_c = ", UCB_C[FAMILY])
        else
            println(io, "pomcpow: search_settings = ", SEARCH_SETTINGS, ", ucb_c = ", UCB_C[FAMILY])
        end
        println(io, "lookahead: scenarios = ", LOOKAHEAD_SCENARIOS, ", depth = ", LOOKAHEAD_DEPTH)
        println(io, "rollout: futures = ", ROLLOUT_FUTURES, ", particles = ", ROLLOUT_PARTICLES,
                ", min_advantage_se = ", ROLLOUT_MIN_ADVANTAGE_SE)
        println(io, "num_particles = ", NUM_PARTICLES[FAMILY])
        println(io, "julia = ", VERSION, ", threads = ", Threads.nthreads())
        println(io, "cpu = ", Sys.cpu_info()[1].model, " (", Sys.CPU_THREADS, " logical cores)")
        println(io, "memory = ", round(Sys.total_memory() / 2^30, digits=1), " GB")
        println(io, "os = ", Sys.iswindows() ? "Windows $(Sys.windows_version())" : "$(Sys.KERNEL) $(Sys.MACHINE)")
        println(io, "packages: POMCPOW = ", pkgversion(SusMinEx.POMCPOW), ", POMDPs = ", pkgversion(POMDPs),
                ", ParticleFilters = ", pkgversion(ParticleFilters))
    end
end

# Per-policy summary, one block per condition in the campaign's order of conditions (millions of US$)
function print_summary(summary_table, labels)
    println("\nDiscounted total objective per policy (economic value and sustainability cost: discounted means)")
    for condition in filter(in(summary_table.regime), labels)
        println("\n", condition)
        @printf("  %-22s %7s %7s %7s %7s %9s %9s %7s\n", "policy", "mean", "median", "p05", "p95",
                "econ.val", "sust.cost", "s/dec")
        for r in eachrow(filter(row -> row.regime == condition, summary_table))
            @printf("  %-22s %7.0f %7.0f %7.0f %7.0f %9.0f %9.0f %7.2f\n", r.policy, r.mean, r.median,
                    r.p05, r.p95, r.mean_economic_value, r.mean_sustainability_cost, r.seconds_per_decision)
        end
    end
end

# Paired comparison, one block per condition (millions of US$)
function print_paired(paired)
    println("\nPaired comparison: $(first(paired.policy_a)) minus each other policy, same scenarios")
    for condition in unique(paired.regime)
        println("\n", condition)
        @printf("  %-22s %7s %17s %7s %5s %5s %7s\n", "versus", "mean", "95% interval", "median", "won", "tied", "p05")
        for r in eachrow(filter(row -> row.regime == condition, paired))
            @printf("  %-22s %7.0f   [%6.0f, %6.0f] %7.0f %5.2f %5.2f %7.0f\n", r.policy_b, r.mean_difference,
                    r.ci_low, r.ci_high, r.median_difference, r.share_a_better, r.share_tied, r.p05_difference)
        end
    end
end

# --- RUN ---
out_dir = joinpath(@__DIR__, "..", "results", run_name())
mkpath(out_dir)
write_settings(joinpath(out_dir, "settings.txt"))
conditions = campaign_conditions()
# The costliest jobs go first (larger searches, then the high-drift regime, whose rollout runs wait
# and last longest), so that the last jobs to finish are short ones
jobs = [(scenario = k, condition = c) for c in conditions for k in 1:NUM_SCENARIOS]
sort!(jobs; by = job -> (-job.condition.search.tree_queries * job.condition.search.max_depth,
                         job.condition.regime == :high_drift ? 0 : 1))
specs = policy_specs(FAMILY)
println("Campaign $(isempty(CAMPAIGN) ? FAMILY : CAMPAIGN): $(length(jobs)) jobs ($(length(conditions)) conditions x $NUM_SCENARIOS scenarios), ",
        "policies: $(join([s.name for s in specs], ", ")), threads: $(Threads.nthreads())")
println("Conditions: ", join(condition_label.(conditions), "; "))
println("Results go to $(normpath(out_dir))")

all_runs = NamedTuple[]
failed_jobs = []
output_lock = ReentrantLock()
finished = Ref(0)
start_time = time()
start_stamp = now()

# Jobs run in parallel; files and progress lines are written under a lock as each job finishes
Threads.@threads for j in eachindex(jobs)
    job = jobs[j]
    result = try
        run_job(job.scenario, job.condition)
    catch err
        lock(output_lock) do
            println("ERROR in $(condition_label(job.condition)), scenario $(job.scenario): ", sprint(showerror, err))
            push!(failed_jobs, job)
        end
        nothing
    end
    result === nothing && continue
    run_rows, step_rows = result
    lock(output_lock) do
        append!(all_runs, run_rows)
        append_csv(joinpath(out_dir, "runs.csv"), run_rows)
        append_csv(joinpath(out_dir, "steps.csv"), step_rows)
        finished[] += 1
        report_progress(finished[], length(jobs), job, run_rows, start_time)
    end
end

isempty(failed_jobs) || println("\n$(length(failed_jobs)) jobs failed; see the ERROR lines above")
if !isempty(all_runs)
    runs = DataFrame(all_runs)
    summary_table = policy_summary(runs)
    CSV.write(joinpath(out_dir, "summary.csv"), summary_table)
    print_summary(summary_table, condition_label.(conditions))

    # Paired comparisons of the first policy against each of the others, per condition
    comparisons = [paired_comparison(runs, condition_label(c), specs[1].name, spec.name)
                   for c in conditions for spec in specs[2:end]]
    comparisons = [x for x in comparisons if x !== nothing]
    if !isempty(comparisons)
        paired = DataFrame(comparisons)
        CSV.write(joinpath(out_dir, "paired.csv"), paired)
        print_paired(paired)
    end
end
# Start, finish and wall-clock time of the whole campaign, for the runtime report (Reviewer 2, comment 8)
open(joinpath(out_dir, "settings.txt"), "a") do io
    println(io, "started = ", Dates.format(start_stamp, "yyyy-mm-dd HH:MM"), ", finished = ",
            Dates.format(now(), "yyyy-mm-dd HH:MM"), ", wall_clock = ", format_duration(time() - start_time))
end
println("\nDone in $(format_duration(time() - start_time)). Files are in $(normpath(out_dir))")
