# Printed before loading the packages, which is the slow part of a first run
println("Loading packages...")
using Plots
using Measures
using CSV
using DataFrames
using Statistics
using Printf
using Random
using POMDPs
using ParticleFilters
using SusMinEx

# ==================================================================================================
# FIGURES OF THE REVISED EXPERIMENTS, IN THE LAYOUT OF THE SUBMITTED PAPER
# ==================================================================================================
#
# PROBLEM IT SOLVES:
#   The revised experiments are campaigns over many scenarios (scripts/run_campaign.jl). This script
#   redraws the submitted paper's figures from them, with the functions of src/viz.jl and the
#   plotting code of the submitted experiment scripts (same layouts, titles, labels and colours), so
#   that readers of the first version read them the same way. Folders are numbered like the
#   submitted scripts, and the experiments added for the reviewers continue from 5:
#     experiment_0   portfolio, one policy's run of one scenario (ACTIONS_EXAMPLE): Fig. 1, the
#                    example of the action set. The submitted Fig. 1 came from a run of the submitted
#                    model and showed a surface mine operating for 19 years, which the revised model
#                    rules out (a mine is shut down when its score reaches -10)
#     experiment_1   portfolio, one scenario: Figs. 20 and 27-30 of the submitted paper
#     experiment_2   portfolio, all scenarios: Figs. 21-25 (Fig. 26, the sensitivity matrix, is
#                    drawn into the same folder by code/dgsa_python/campaign_dgsa.py)
#     experiment_3   grade ("NPV") trap at baseline prices, one folder per example scenario:
#                    Figs. 3-11; plus Figs. 21-23 over all scenarios
#     experiment_4   sustainability trap at the submitted settings, one folder per example
#                    scenario: Figs. 12-16; plus Figs. 21-23 over all scenarios
#     experiment_5   new: the portfolio and the grade trap under each price regime, in the formats
#                    of Figs. 21-23 (subfolders portfolio/ and grade_trap/)
#     experiment_6   new: sustainability trap under each penalty setting, in the formats of
#                    Figs. 21-23, and an example scenario where sustainability information pays
#                    (Figs. 12-16)
#   The submitted experiment 0 (a random-policy system check) is not part of the campaigns. The portfolio
#   figures draw only the policies in PORTFOLIO_POLICIES, from the portfolio with uncertain
#   sustainability scores (run_campaign.jl's :portfolio_sust family). Its prices are in real terms:
#   the baseline has no drift, and the submitted 6.6% drift is the high_drift regime, which only the
#   portfolio with known scores ran. Experiment 1's example scenario is by default the one whose
#   difference between the two portfolio policies is closest to the median difference, so that it
#   shows a typical case rather than a favourable one.
#
#   Single-scenario figures need the belief particles and the planner's tree values, which the
#   campaign files don't keep. The script re-runs each example scenario with the campaign's own
#   settings (settings.txt) and random streams, which reproduces the campaign's run exactly, and
#   checks each re-run against steps.csv.
#
#   Changes from the submitted figures:
#     - colours are the colour-blind-safe Okabe-Ito set of viz.jl, in the submitted hues (Reviewer 1
#       could not tell the red from the green). The submitted comparator keeps its green under the
#       name Myopic NPV (Reviewer 2, comment 1); MCDM, whose criteria now include sustainability, is
#       added in orange
#     - action timelines and Fig. 30's bar panels are labelled with their policy (the submitted
#       Figs. 13 and 30 were mislabelled or unlabelled), side-by-side panels have margins wide
#       enough for every axis label, and side-by-side timelines have the same width
#     - fonts grow with each figure's width, so that every figure prints with the same text size
#       when it spans the text width (multi-panel figures had very small text); side-by-side
#       timelines therefore carry one legend in a strip below the panels, and larger markers
#     - one-sigma bands are lighter, so that three or four policies stay apart
#     - the ensemble timelines share a 0-1 colour scale, keep a minimum symbol size for rare actions
#       (Reviewer 1 could not see them in Fig. 24) and have their legend in a strip below the panel,
#       clear of the late restorations
#     - the cumulative cash-flow legends sit in the corner that the curves leave emptiest
#     - the policies' curves in the cash-flow and sustainability-cost figures differ in line style as
#       well as colour, so that they can be told apart without colour and coinciding curves stay visible
#     - time axes that run past the planning horizon mark it with a dashed line
#     - the true sustainability score is drawn year by year (it falls while a mine operates), and
#       tree search values include restoring once a mine is open
#     - PNGs are saved at DPI (the submitted ones at 100)
#
# REQUIREMENTS:
#   This repository's environment and the campaign folders named in SETTINGS, inside results/.
#   Start Julia with several threads (--threads=auto) so that the re-runs go in parallel.
#
# HOW TO USE (from the repository folder; the script finds its folders by itself, so it can also be
# started from elsewhere with the paths adjusted):
#     julia --threads=auto --project=. scripts/plot_campaigns.jl
#   Choose the campaign folders, conditions and example scenarios in SETTINGS. A campaign whose
#   folder is missing is skipped with a message.
#
# WHAT THE OUTPUT MEANS:
#   PNG files in images/pomcpow_experiments/experiment_<n>/ (the submitted figure in brackets):
#     actions_<policy>              actions and mine states over time [Figs. 28, 29]
#     actions_comparison...         the same for several policies side by side [Figs. 4, 8, 13]
#     cash_flow_comparison          experiment 1: yearly cash flow per policy [Fig. 30];
#                                   experiments 3, 4 and 6: cumulative cash flow [Figs. 7, 11, 15]
#     belief_evolution...           belief about target 1, mean with a one-sigma band, against the
#                                   true value [Figs. 5, 9, 14]
#     ore_price_evolution           price path of the scenario [Figs. 3, 12]
#     tree_search_values            POMCPOW's value estimate of each action [Figs. 6, 10, 16]
#     grade_distribution_targets    prior grade distributions and true grades [Fig. 20]
#     price_function...             price paths of the scenario or of every scenario [Figs. 21, 27]
#     cumulative_cash_flow...       mean cumulative cash flow over scenarios, one-sigma band [Fig. 22]
#     sustainability_cost...        mean yearly sustainability cost over scenarios, one-sigma band
#                                   [Fig. 23]
#     ensemble_actions_<policy>     share of scenarios in which each mine is active (shading) and
#                                   each action is taken (symbol size), year by year [Figs. 24, 25]
#   The figures that the submitted paper labelled "cash flow" show the yearly reward (cash flow minus
#   sustainability cost), undiscounted, in millions of US$. Their axes and titles now say "reward", so
#   that they are not mistaken for the cash flow reported in the paper's tables (the file names keep
#   "cash_flow"). Runs now continue past the planning horizon until every
#   mine is closed, so time axes can extend beyond it. figure_sources.txt lists the campaign folder,
#   condition and scenario of every figure.
#
# ==================================================================================================

# --- SETTINGS ---
RESULTS_DIR = joinpath(@__DIR__, "..", "results")                       # Campaign folders written by run_campaign.jl
OUTPUT_DIR = joinpath(@__DIR__, "..", "images", "pomcpow_experiments")  # Figures go to experiment_<n> subfolders here
PORTFOLIO_RUN = "portfolio_sust_20261108_172007"          # Experiments 1, 2 and 5 (uncertain scores read with noise 3, 1.5 and 0.75; real prices; 100 scenarios; three price regimes; 5-year minimum mine life and shutdown at score -10)
PORTFOLIO_POLICIES = ["Rollout (MCDM + sust.)", "MCDM + sustainability", "POMCPOW"]   # Policies drawn in the portfolio figures; the :median example compares the first two (summary.csv and paired.csv keep all four)
GRADE_TRAP_RUN = "grade_trap_20261108_185022"             # Experiments 3 and 5 (5-year minimum mine life and shutdown at score -10)
SUST_TRAP_RUN = "sustainability_trap_20261108_190332"     # Experiments 4 and 6 (5-year minimum mine life and shutdown at score -10)
PORTFOLIO_CONDITION = "baseline, penalties x1"            # Experiments 1 and 2
GRADE_TRAP_CONDITION = "baseline, penalties x1"           # Experiment 3
SUST_TRAP_PAPER_CONDITION = "baseline, penalties x1, bad score -6"   # Experiment 4: the submitted settings
SUST_TRAP_INFO_CONDITION = "baseline, penalties x2, bad score -8"    # Experiment 6 example: where sustainability information pays
PORTFOLIO_EXAMPLE = :median       # Experiment 1 scenario: a number, or :median for the scenario whose difference between the first two PORTFOLIO_POLICIES (discounted total) is closest to the median difference
ACTIONS_EXAMPLE = (policy = "MCDM + sustainability", scenario = 5)   # Fig. 1, the example of the action set in Section 2.2.1: one policy's run of one scenario of PORTFOLIO_RUN under PORTFOLIO_CONDITION (in scenario 5, MCDM explores every site, opens surface and underground mines and restores them, and leaves one explored site undeveloped)
GRADE_TRAP_EXAMPLES = [4, 17]      # Experiment 3 scenarios (4: poor deposit, 0.2% Cu, as Section 3.1.1; 17: rich deposit, 1.5% Cu, which POMCPOW develops a year later than the two rules)
SUST_TRAP_EXAMPLES = [69]         # Experiments 4 and 6 scenarios (69 has the bad sustainability score)
GRADE_TRAP_FALSE_HOPE = 0.015     # "False Hope" line of experiment 3: the rich grade of the prior
DPI = 300                         # PNG resolution (the submitted figures were saved at 100)
# Font sizes (points) of a figure 1000 px wide. Every figure's fonts are scaled with its width, so that
# all figures print with the same text size when each spans the text width; figures narrower than
# MIN_FONT_WIDTH are scaled as if they were that wide, so that they stay readable when printed smaller.
TITLE_FONT, GUIDE_FONT, TICK_FONT, LEGEND_FONT = 16, 15, 14, 13
MIN_FONT_WIDTH = 800

# Look of each policy: colour, name in titles and legends, legend text of its belief, and file-name
# part. Colours are viz.jl's colour-blind-safe set (CB) in the hues of the submitted figures: DESPOT's
# red (now vermillion) goes to POMCPOW, and the submitted MCDM, which ignores sustainability, keeps
# green under the name Myopic NPV (Reviewer 2, comment 1). "MCDM" in the figures is the campaigns'
# MCDM + sustainability, as in the revised paper, where sustainability is part of the MCDM criteria.
# It and the rollout planner (one-step lookahead over it) are new.
CB = SusMinEx.OKABE_ITO
POLICY_LOOK = Dict(
    "Rollout (MCDM + sust.)" => (color = CB.reddish_purple, name = "Rollout",              belief = "Rollout Belief",               file = "rollout"),
    "POMCPOW (rule rollout)" => (color = CB.sky_blue,       name = "POMCPOW (Rule Rollout)", belief = "POMCPOW (Rule Rollout) Belief", file = "pomcpow_rule"),
    "POMCPOW"               => (color = CB.vermillion,   name = "POMCPOW",               belief = "POMCPOW Belief",               file = "pomcpow"),
    "POMCPOW informed"      => (color = CB.blue,         name = "Informed POMCPOW",      belief = "Informed Belief",              file = "informed"),
    "POMCPOW uninformed"    => (color = CB.vermillion,   name = "Uninformed POMCPOW",    belief = "Uninformed Belief",            file = "uninformed"),
    "MCDM (myopic NPV)"     => (color = CB.bluish_green, name = "Myopic NPV",            belief = "Myopic NPV Belief",            file = "myopic_npv"),
    "MCDM + sustainability" => (color = CB.orange,       name = "MCDM",                  belief = "MCDM Belief",                  file = "mcdm"),
)
# Line style of each policy's curve in the cash-flow and sustainability-cost figures, so that the
# policies differ by more than colour (Reviewer 1) and curves that coincide all stay visible. A
# policy missing here is drawn solid.
POLICY_LINE_STYLE = Dict(
    "Rollout (MCDM + sust.)" => :solid, "POMCPOW" => :dashdot, "POMCPOW informed" => :solid,
    "POMCPOW uninformed" => :dashdot, "MCDM (myopic NPV)" => :dot, "MCDM + sustainability" => :dash,
)
policy_style(policy) = get(POLICY_LINE_STYLE, policy, :solid)
GRADE_TRAP_PANELS = ["MCDM (myopic NPV)", "MCDM + sustainability", "POMCPOW"]   # Left to right, as in Figs. 4 and 8
SUST_TRAP_PANELS = ["POMCPOW uninformed", "POMCPOW informed"]                    # Left to right, as in Figs. 13 and 16
SUST_TRAP_BASELINE_PANELS = ["MCDM (myopic NPV)", "MCDM + sustainability"]      # New companion to Fig. 13

default(dpi = DPI)
const FIGURE_LOG = String[]   # One line per saved figure, for figure_sources.txt

# --- FUNCTIONS: CAMPAIGN FILES ---

# Settings that a campaign recorded in settings.txt: family, model parameters at penalty scale 1,
# price-regime parameters, POMCPOW and rollout settings, particles and base seed. Campaigns run
# before the high-drift regime or the rollout policy existed get the submitted drift and no rollout.
function read_settings(path)
    text = read(path, String)
    capture(pattern) = match(pattern, text).captures
    optional(pattern) = (m = match(pattern, text); m === nothing ? nothing : m.captures)
    tree = capture(r"tree_queries = (\d+), max_depth = (\d+), ucb_c = ([\d.]+)")
    drift = optional(r"high_drift = ([\d.]+)")
    rollout = optional(r"rollout: futures = (\d+), particles = (\d+), min_advantage_se = ([\d.]+)")
    sust_prior = optional(r"portfolio_sust: bad_probability = ([\d.]+), bad_shift = (-?[\d.]+)")
    return (family = Symbol(capture(r"family = (\w+)")[1]),
            base = eval(Meta.parse(capture(r"family_parameters \(penalties at scale 1\) = (.+)")[1])),
            base_seed = parse(Int, capture(r"base_seed = (\d+)")[1]),
            high_volatility_factor = parse(Float64, capture(r"high_volatility_factor = ([\d.]+)")[1]),
            mean_reversion_speed = parse(Float64, capture(r"mean_reversion_speed = ([\d.]+)")[1]),
            high_drift = drift === nothing ? 0.066 : parse(Float64, drift[1]),
            tree_queries = parse(Int, tree[1]), max_depth = parse(Int, tree[2]), ucb_c = parse(Float64, tree[3]),
            rollout = rollout === nothing ? nothing :
                (futures = parse(Int, rollout[1]), particles = parse(Int, rollout[2]),
                 min_advantage_se = parse(Float64, rollout[3])),
            sust_prior = sust_prior === nothing ? nothing :
                (bad_probability = parse(Float64, sust_prior[1]), bad_shift = parse(Float64, sust_prior[2])),
            num_particles = parse(Int, capture(r"num_particles = (\d+)")[1]))
end

# Run table, step table and settings of one campaign folder, or nothing (with a message) if missing
function load_campaign(run_name)
    folder = joinpath(RESULTS_DIR, run_name)
    if !isdir(folder)
        println("Skipping $run_name: no such folder in $(normpath(RESULTS_DIR))")
        return nothing
    end
    read_table(file) = CSV.read(joinpath(folder, file), DataFrame; stringtype = String)
    return (name = run_name, runs = read_table("runs.csv"), steps = read_table("steps.csv"),
            settings = read_settings(joinpath(folder, "settings.txt")))
end

# Stop with a clear message if a condition or scenario chosen in SETTINGS is not in the campaign
function check_selection(campaign, condition, scenarios)
    runs = campaign.runs
    condition in runs.regime ||
        error("Condition \"$condition\" is not in $(campaign.name); it has: $(join(unique(runs.regime), "; "))")
    absent = setdiff(scenarios, runs.scenario[runs.regime .== condition])
    isempty(absent) || error("Scenarios $absent are not in $(campaign.name) under \"$condition\"")
end

# Conditions of a campaign in a fixed order: price regime, then penalty scale, then bad-case score
# from mild to severe
function ordered_conditions(runs)
    regimes = ["baseline", "zero_drift", "high_volatility", "mean_reverting", "high_drift"]
    combos = unique(runs[:, [:regime, :price_regime, :penalty_scale, :bad_score]])
    regime_rank(r) = something(findfirst(==(r), regimes), length(regimes) + 1)
    sort_key(c) = (regime_rank(c.price_regime), c.penalty_scale, isnan(c.bad_score) ? 0.0 : -c.bad_score)
    return combos.regime[sortperm([sort_key(c) for c in eachrow(combos)])]
end

# File-name tags of a condition: its price regime, or its penalty setting
regime_tag(condition) = first(split(condition, ", "))
penalty_tag(condition) = replace(lowercase(replace(condition, r"^[^,]+, " => "")), r"[^a-z0-9]+" => "_")

# Policies in the order the campaign ran them
campaign_policies(table) = unique(table.policy)

# Look of a policy; a policy missing from SETTINGS keeps its campaign name
policy_look(policy) = get(POLICY_LOOK, policy,
                          (color = :black, name = policy, belief = "$policy Belief", file = lowercase(policy)))

# One policy's run on one scenario under one condition, year by year, from steps.csv
function episode(steps, condition, policy, scenario)
    rows = steps[(steps.regime .== condition) .& (steps.policy .== policy) .& (steps.scenario .== scenario), :]
    return sort(rows, :year)
end

# Every scenario's run of one policy under one condition, each year by year
function scenario_episodes(steps, condition, policy)
    rows = steps[(steps.regime .== condition) .& (steps.policy .== policy), :]
    return [sort(DataFrame(group), :year) for group in groupby(rows, :scenario)]
end

# --- FUNCTIONS: RE-RUNNING ONE SCENARIO AS THE CAMPAIGN DID ---

# Price parameters of a regime, built from the family's baseline as in run_campaign.jl
function regime_parameters(settings, base, regime)
    if regime == "baseline"
        return (ore_price_mean_growth = base.ore_price_mean_growth, ore_price_volatility = base.ore_price_volatility,
                ore_price_mean_reversion = 0.0)
    elseif regime == "zero_drift"
        return (ore_price_mean_growth = 0.0, ore_price_volatility = base.ore_price_volatility,
                ore_price_mean_reversion = 0.0)
    elseif regime == "high_volatility"
        return (ore_price_mean_growth = base.ore_price_mean_growth,
                ore_price_volatility = settings.high_volatility_factor * base.ore_price_volatility,
                ore_price_mean_reversion = 0.0)
    elseif regime == "mean_reverting"
        return (ore_price_mean_growth = 0.0, ore_price_volatility = base.ore_price_volatility,
                ore_price_mean_reversion = settings.mean_reversion_speed,
                ore_price_long_run = base.initial_ore_price_per_ton)
    elseif regime == "high_drift"
        return (ore_price_mean_growth = settings.high_drift, ore_price_volatility = base.ore_price_volatility,
                ore_price_mean_reversion = 0.0)
    end
    error("Unknown price regime $regime")
end

# Model changes of a policy, as in run_campaign.jl: the uninformed POMCPOW gets uninformative
# sustainability readings during exploration
policy_overrides(policy) =
    policy == "POMCPOW uninformed" ? (σ_sustainability_score_schedule = [100.0, 100.0, 100.0],) : NamedTuple()

# Model of one policy under one condition (a row of runs.csv), as run_campaign.jl builds it
function condition_model(settings, row, policy)
    scaled = (cost_sust_warning_penalty = settings.base.cost_sust_warning_penalty * row.penalty_scale,
              cost_sust_catastrophe_penalty = settings.base.cost_sust_catastrophe_penalty * row.penalty_scale)
    base = merge(settings.base, scaled)
    return SusMinExPOMDP(; merge(base, regime_parameters(settings, base, row.price_regime), policy_overrides(policy))...)
end

# One state drawn from the campaign family's prior, as run_campaign.jl draws it
function prior_state(settings, p, rng, bad_score)
    family = settings.family
    family == :grade_trap && return single_target_state(p; grade = rand(rng) < 0.5 ? 0.015 : 0.002)
    family == :sustainability_trap &&
        return single_target_state(p; grade = 0.015, sustainability_score = rand(rng) < 0.5 ? -1.0 : bad_score)
    family == :portfolio_sust && return sample_prior_state_uncertain_sust(p, rng;
        bad_probability = settings.sust_prior.bad_probability, bad_shift = settings.sust_prior.bad_shift)
    return sample_prior_state(p, rng)
end

# Policy as run_campaign.jl builds it, drawing from the scenario's planner stream
function make_policy(policy, p, settings, seed)
    policy == "POMCPOW (rule rollout)" && return pomcpow_policy(p; tree_queries = settings.tree_queries,
        max_depth = settings.max_depth, ucb_c = settings.ucb_c, rollout = :rule, rng = scenario_rng(seed, 4))
    startswith(policy, "POMCPOW") && return pomcpow_policy(p; tree_queries = settings.tree_queries,
        max_depth = settings.max_depth, ucb_c = settings.ucb_c, rng = scenario_rng(seed, 4))
    policy == "MCDM (myopic NPV)" && return HierarchicalMCDMPolicy(p)
    policy == "MCDM + sustainability" && return SustainableMCDMPolicy(p)
    policy == "Rollout (MCDM + sust.)" && return RolloutPolicy(p; num_futures = settings.rollout.futures,
        num_particles = settings.rollout.particles, min_advantage_se = settings.rollout.min_advantage_se,
        rng = scenario_rng(seed, 4))
    error("Unknown policy $policy")
end

# Re-runs one policy on one scenario with the campaign's model, seeds and random streams (the same
# steps as run_episode) and records every year as the submitted scripts did: state s, action a,
# reward r, belief b and, for POMCPOW, the value estimate of each action at the root of its search
function replay_episode(campaign, condition, scenario, policy)
    settings = campaign.settings
    runs = campaign.runs
    row = first(eachrow(runs[(runs.regime .== condition) .& (runs.scenario .== scenario) .& (runs.policy .== policy), :]))
    seed = settings.base_seed + scenario
    p = condition_model(settings, row, policy)
    s = prior_state(settings, p, scenario_rng(seed, 5), row.bad_score)
    belief_rng = scenario_rng(seed, 6)
    b = ParticleCollection([prior_state(settings, p, belief_rng, row.bad_score) for _ in 1:settings.num_particles])
    planner = make_policy(policy, p, settings, seed)
    price_rng, reading_rng = scenario_rng(seed, 1), scenario_rng(seed, 2)
    updater = SusMinExUpdater(p, settings.num_particles, scenario_rng(seed, 3))
    hist = NamedTuple[]
    while !isterminal(p, s)
        if startswith(policy, "POMCPOW")
            a, values = SusMinEx.pomcpow_action_values(planner, b)[1:2]
        else
            a, values = action(planner, b), Dict{SusMinEx.Action, Float64}()
        end
        rc = SusMinEx.reward_components(p, s, a)
        sp = rand(price_rng, transition(p, s, a))
        o = rand(reading_rng, observation(p, s, a, sp))
        push!(hist, (t = length(hist) + 1, s = deepcopy(s), a = SusMinEx.effective_action(p, s, a),
                     r = rc.cash - rc.sustainability, b = deepcopy(b), action_values = values))
        b = update(updater, b, a, o)
        s = sp
    end
    return (p = p, hist = hist)
end

# Warn if a re-run does not reproduce the campaign's run (its figures would then show another run)
function check_replay(campaign, condition, scenario, policy, hist)
    ep = episode(campaign.steps, condition, policy, scenario)
    same = length(hist) == nrow(ep) && all(string(h.a) == a for (h, a) in zip(hist, ep.action)) &&
           all(isapprox(h.r, row.cash - row.sustainability; atol = 1e-6) for (h, row) in zip(hist, eachrow(ep)))
    same || println("WARNING: the re-run of $policy, scenario $scenario ($condition) differs from ",
                    "$(campaign.name)/steps.csv")
end

# Re-runs the given policies (by default every policy of the campaign) on one scenario under one
# condition, in parallel; returns the runs by policy name
function replay_scenario(campaign, condition, scenario; policies = campaign_policies(campaign.runs))
    println("  re-running scenario $scenario ($condition) for $(length(policies)) policies...")
    results = Vector{Any}(undef, length(policies))
    Threads.@threads for j in eachindex(policies)
        results[j] = replay_episode(campaign, condition, scenario, policies[j])
    end
    foreach((policy, result) -> check_replay(campaign, condition, scenario, policy, result.hist), policies, results)
    return Dict(zip(policies, results))
end

# Longest of the re-runs (policies' runs can end in different years)
longest_run(runs) = reduce((a, b) -> length(a.hist) >= length(b.hist) ? a : b, collect(values(runs)))

# --- FUNCTIONS: SINGLE-SCENARIO FIGURES ---

# Actions and mine states over time (plot_results of viz.jl) under the given title; the paper
# prints no "Actions and States Over Time" title [Figs. 28, 29]
function actions_panel(run, title)
    p = plot_results(run.p, parse_hist(run.p, run.hist); T = 5 * cld(length(run.hist), 5))
    plot!(p; title = title)
    return p
end

# Legend of the action timelines as a strip of its own: the series of plot_results (viz.jl) without
# data, in rows of three entries, with markers scaled like those of the panels
function actions_legend_strip(marker_scale)
    cols = SusMinEx.PLOT_COLORS
    strip = plot(; framestyle = :none, grid = false, ticks = nothing, xlims = (0, 1), ylims = (0, 1),
                 legend = :top, legendcolumns = 3, foreground_color_legend = nothing,
                 top_margin = 0mm, bottom_margin = 0mm)
    off = ([-1.0], [-1.0])   # Outside the axis limits, so that only the legend entries show
    scatter!(strip, off...; label = "MINE ACTIVE", markershape = :circle, markersize = 10 * marker_scale,
             markercolor = cols[1], markerstrokecolor = :black, markerstrokewidth = 1)
    scatter!(strip, off...; label = "NO ACTIVITY", markershape = :circle, markersize = 10 * marker_scale,
             markercolor = RGBA(1, 1, 1, 0), markerstrokecolor = :lightgrey, markerstrokewidth = 1)
    scatter!(strip, off...; label = "EXPLORE", markershape = :star5, markersize = 8 * marker_scale, markercolor = cols[2])
    scatter!(strip, off...; label = "INVEST SURFACE", markershape = :diamond, markersize = 8 * marker_scale, markercolor = cols[3])
    scatter!(strip, off...; label = "INVEST UG", markershape = :diamond, markersize = 8 * marker_scale, markercolor = cols[4])
    scatter!(strip, off...; label = "RESTORE", markershape = :utriangle, markersize = 8 * marker_scale, markercolor = cols[5])
    return strip
end

# Action timelines of several policies side by side, each titled with its policy [Figs. 4, 8, 13], with
# one legend in a strip below all of them, so that it covers no panel and every timeline gets the
# same width. The markers are enlarged to match the width-scaled fonts, up to three quarters of the
# spacing between years so that long timelines stay apart; only the left-most panel keeps the axis
# label, and the margins leave room for every panel's tick and axis labels.
function actions_comparison_figure(runs, policies)
    years = 5 * cld(maximum(length(runs[q].hist) for q in policies), 5)
    marker_scale = min(1.6, 0.75 * (700 / years) / 20)   # 700: plot width of a 900-wide panel; 20: diameter of a size-10 marker
    panels = map(enumerate(policies)) do (k, q)
        p = actions_panel(runs[q], policy_look(q).name)
        plot!(p; legend = false, left_margin = (k == 1 ? 25mm : 10mm), bottom_margin = 25mm)
        k > 1 && plot!(p; ylabel = "")
        foreach(s -> s[:markersize] = s[:markersize] * marker_scale, p.series_list)
        p
    end
    n = length(panels)
    layout = n == 3 ? @layout([a b c; d{0.18h}]) : n == 2 ? @layout([a b; c{0.18h}]) : @layout([a; b{0.18h}])
    return plot(panels..., actions_legend_strip(marker_scale); layout = layout, size = (900 * n, 1050))
end

# Yearly cash flow of each policy as bar charts side by side, one titled panel per policy [Fig. 30].
# The panels share one scale, padded beyond the tallest and the lowest bar.
function cash_flow_bars_figure(runs, policies)
    rewards = Dict(q => [h.r for h in runs[q].hist] for q in policies)
    low = min(0.0, minimum(minimum(r) for r in values(rewards)))
    high = max(0.0, maximum(maximum(r) for r in values(rewards)))
    pad = 0.05 * (high - low)
    panels = map(enumerate(policies)) do (k, q)
        bar(1:length(rewards[q]), rewards[q]; color = policy_look(q).color, alpha = 0.5, legend = false,
            title = policy_look(q).name, xlabel = "Time Step", ylabel = k == 1 ? "Reward (Millions of \$)" : "",
            ylims = (low - pad, high + pad))
    end
    return plot(panels...; layout = (1, length(panels)), size = (400 * length(panels) + 50, 640),
                left_margin = 15mm, bottom_margin = 12mm)
end

# Corner of a line plot where a legend covers the fewest points of the curves. Each corner holds a box
# of the legend's approximate size (shares of the data ranges; taller with more curves), and every
# segment is sampled between its points, so that a line crossing the box counts too. Ties keep the
# earlier corner, so the submitted :bottomleft stays wherever it is free.
function emptiest_corner(curves; width = 0.38, height = 0.06 + 0.045 * length(curves), samples = 10)
    xs = reduce(vcat, first.(curves))
    ys = reduce(vcat, last.(curves))
    (x0, x1), (y0, y1) = extrema(xs), extrema([ys; 0.0])   # The dashed zero line is part of the y range
    w, h = width * (x1 - x0), height * (y1 - y0)
    boxes = [:bottomleft => ((x0, x0 + w), (y0, y0 + h)), :bottomright => ((x1 - w, x1), (y0, y0 + h)),
             :topright => ((x1 - w, x1), (y1 - h, y1)), :topleft => ((x0, x0 + w), (y1 - h, y1))]
    # Points along every segment of every curve
    points = [(x[k] + f * (x[k + 1] - x[k]), y[k] + f * (y[k + 1] - y[k]))
              for (x, y) in curves for k in 1:length(x) - 1 for f in range(0, 1; length = samples + 1)]
    inside((px, py), ((bx0, bx1), (by0, by1))) = bx0 <= px <= bx1 && by0 <= py <= by1
    counts = [count(point -> inside(point, box), points) for (_, box) in boxes]
    return first(boxes[argmin(counts)])
end

# Cumulative cash flow of each policy over time [Figs. 7, 11, 15], with the legend in the corner that
# the curves leave emptiest (a fixed corner hid the investment years of some example scenarios)
function cumulative_cash_figure(runs, policies, title)
    curves = [(collect(1:length(runs[q].hist)), cumsum([h.r for h in runs[q].hist])) for q in policies]
    p = plot(title = title, ylabel = "Millions \$", xlabel = "Time Step", legend = emptiest_corner(curves),
             size = (800, 600))
    for (q, (x, y)) in zip(policies, curves)
        plot!(p, x, y; label = policy_look(q).name, color = policy_look(q).color, linestyle = policy_style(q), lw = 3)
    end
    hline!(p, [0]; color = :black, linestyle = :dash, label = "")
    return p
end

# Mean and standard deviation over the belief's particles of a field of target 1, at every step
function belief_stats(hist, field)
    values = [[getfield(s, field)[1] for s in particles(h.b)] for h in hist]
    return mean.(values), std.(values)
end

# Belief about target 1's grade of every policy, the true grade and, when it differs from the true
# grade, the "False Hope" grade [Figs. 5, 9]
function grade_belief_figure(runs, policies, false_hope)
    true_grade = runs[first(policies)].hist[1].s.grade[1]
    p = plot(title = "Belief Evolution (Target 1 Grade)", ylabel = "Grade", xlabel = "Time Step", legend = :topright,
             size = (800, 600))
    hline!(p, [true_grade]; label = "True Grade ($true_grade)", color = :black, linestyle = :dash, lw = 2)
    false_hope == true_grade ||
        hline!(p, [false_hope]; label = "False Hope ($false_hope)", color = :gray, linestyle = :dot, lw = 1)
    for q in policies
        means, sds = belief_stats(runs[q].hist, :grade)
        plot!(p, 1:length(means), means; ribbon = sds, label = policy_look(q).belief, color = policy_look(q).color,
              fillalpha = 0.2, lw = 2)
    end
    return p
end

# Belief about target 1's sustainability score of the informed and uninformed agents, with the true
# score [Fig. 14]. The true score falls while a mine operates, so it is drawn year by year; if the
# two runs operate differently, each run's true score gets its own line.
function sust_belief_figure(runs, policies)
    p = plot(title = "Belief Evolution Comparison", ylabel = "Sust Score", xlabel = "Time Step", legend = :topright,
             size = (800, 600))
    truths = [[h.s.sustainability_score[1] for h in runs[q].hist] for q in policies]
    if all(==(truths[1]), truths)
        plot!(p, 1:length(truths[1]), truths[1]; label = "True Score ($(truths[1][1]))", color = :black,
              linestyle = :dash, lw = 2)
    else
        for (k, (q, truth)) in enumerate(zip(policies, truths))
            plot!(p, 1:length(truth), truth; label = "True Score ($(policy_look(q).name) run)",
                  color = k == 1 ? :black : :gray, linestyle = :dash, lw = 2)
        end
    end
    for q in policies
        means, sds = belief_stats(runs[q].hist, :sustainability_score)
        plot!(p, 1:length(means), means; ribbon = sds, label = policy_look(q).belief, color = policy_look(q).color,
              fillalpha = 0.2, lw = 2)
    end
    return p
end

# Price path of a run [Figs. 3, 12]
function price_evolution_figure(hist)
    prices = [h.s.ore_price_per_ton for h in hist]
    return plot(1:length(prices), prices; title = "Ore Price Evolution", ylabel = "Price (M\$/ton)",
                xlabel = "Time Step", color = CB.blue, lw = 2, legend = false, size = (800, 600))
end

# POMCPOW's value estimate of exploring, investing (surface) and waiting on target 1 at every decision,
# plus restoring once a mine is open [Figs. 6, 10]. A year without an estimate has no point. The
# legend sits at the top right, which the estimates leave empty as the ore is depleted.
function tree_values_figure(hist, title)
    value(h, a) = get(h.action_values, a, NaN)
    steps = 1:length(hist)
    p = plot(title = title, ylabel = "Expected Value (M\$)", xlabel = "Time Step", legend = :topright,
             size = (800, 600))
    plot!(p, steps, [value(h, SusMinEx.EXPLORE1) for h in hist]; label = "Explore", color = CB.blue, lw = 2,
          marker = :square)
    plot!(p, steps, [value(h, SusMinEx.INVEST_SURFACE1) for h in hist]; label = "Invest (Surface)",
          color = CB.vermillion, lw = 2, marker = :star5)
    plot!(p, steps, [value(h, SusMinEx.NoAction) for h in hist]; label = "Wait / Continue", color = :gray, lw = 2,
          linestyle = :dash)
    restore = [value(h, SusMinEx.RESTORE1) for h in hist]
    any(!isnan, restore) &&
        plot!(p, steps, restore; label = "Restore", color = CB.bluish_green, lw = 2, marker = :utriangle)
    return p
end

# Tree search values of the uninformed and informed agents side by side, each with its own scale
# [Fig. 16]. The margins leave room for every panel's axis labels.
function tree_values_comparison_figure(runs, policies)
    titles = Dict("POMCPOW uninformed" => "Uninformed Agent",   # Short, so that the width-scaled titles fit their panels
                  "POMCPOW informed" => "Informed Agent")
    panels = [tree_values_figure(runs[q].hist, get(titles, q, "Tree Search Values ($(policy_look(q).name))")) for q in policies]
    return plot(panels...; layout = (1, length(panels)), size = (1620, 600), left_margin = 15mm, bottom_margin = 12mm)
end

# Price path of one scenario [Fig. 27]
function single_price_function_figure(hist)
    prices = [h.s.ore_price_per_ton for h in hist]
    p = plot_all_price_functions([prices]; T = length(prices))
    plot!(p; ylabel = "Price (Millions of US\$)")
    return p
end

# --- FUNCTIONS: FIGURES OVER ALL SCENARIOS ---

# A series extended to length n with a fill value (runs end in different years)
extend(x, n, fill_value) = [x; fill(fill_value, n - length(x))]

# Price paths of every scenario of a condition over the planning horizon [Fig. 21]
function price_functions_figure(campaign, condition)
    episodes = scenario_episodes(campaign.steps, condition, first(campaign_policies(campaign.runs)))
    T = min(campaign.settings.base.T, minimum(nrow.(episodes)))
    return plot_all_price_functions([ep.price[1:T] for ep in episodes]; T = T)
end

# Mean over scenarios of a yearly series of the given policies with a one-sigma band, untitled as
# printed in the paper; cumulative series keep their final value after a run ends, yearly ones are
# zero. Bands are light and mean lines thick, so that overlapping policies stay apart; a dashed line
# marks the end of the planning horizon when runs continue past it.
function mean_band_figure(campaign, condition, series, cumulative, ylabel; policies = campaign_policies(campaign.runs))
    steps = campaign.steps
    n = maximum(steps.year[steps.regime .== condition])
    p = plot(xlabel = "Time Step", ylabel = ylabel, size = (800, 600))
    for q in policies
        curves = map(scenario_episodes(steps, condition, q)) do ep
            values = series(ep)
            extend(values, n, cumulative ? values[end] : 0.0)
        end
        table = reduce(hcat, curves)
        plot!(p, 1:n, vec(mean(table, dims = 2)); ribbon = vec(std(table, dims = 2)), label = policy_look(q).name,
              color = policy_look(q).color, linestyle = policy_style(q), fillalpha = 0.15, lw = 2)
    end
    horizon = campaign.settings.base.T
    n > horizon && vline!(p, [horizon]; color = :black, linestyle = :dash, label = "Planning Horizon")
    return p
end

# Mean cumulative cash flow over scenarios [Fig. 22]
cumulative_cash_flow_figure(campaign, condition; policies = campaign_policies(campaign.runs)) =
    mean_band_figure(campaign, condition, ep -> cumsum(ep.cash .- ep.sustainability), true,
                     "Cumulative Reward (Millions of \$)"; policies = policies)

# Mean yearly sustainability cost over scenarios [Fig. 23]
sustainability_cost_figure(campaign, condition; policies = campaign_policies(campaign.runs)) =
    mean_band_figure(campaign, condition, ep -> ep.sustainability, false, "Sustainability Cost (Millions of \$)";
                     policies = policies)

# Action of each name in steps.csv (e.g. "INVEST_SURFACE2")
const ACTION_BY_NAME = Dict(string(a) => a for a in instances(SusMinEx.Action))

# Every scenario's run of one policy under one condition in the form plot_ensemble_results reads:
# each year's action and the mines active at the start of the year (status 1 surface, 2 underground)
function ensemble_histories(steps, condition, policy, num_targets)
    return map(scenario_episodes(steps, condition, policy)) do ep
        map(eachrow(ep)) do row
            status = [row[Symbol("status_$i")] for i in 1:num_targets]
            (a = ACTION_BY_NAME[row.action],
             s = (surface_mine_active = status .== 1, underground_mine_active = status .== 2))
        end
    end
end

# Legend of the ensemble timelines as a strip of its own, in rows of three entries (five in one row
# are wider than the figure): the action symbols of plot_ensemble_results (viz.jl) without data,
# and the planning-horizon line when the panel has one
function ensemble_legend_strip(with_horizon)
    cols = SusMinEx.PLOT_COLORS
    strip = plot(; framestyle = :none, grid = false, ticks = nothing, xlims = (0, 1), ylims = (0, 1),
                 legend = :top, legendcolumns = 3, foreground_color_legend = nothing,
                 top_margin = 0mm, bottom_margin = 0mm)
    off = ([-1.0], [-1.0])   # Outside the axis limits, so that only the legend entries show
    symbol = (markersize = 8, markerstrokewidth = 0, alpha = 0.8)
    scatter!(strip, off...; label = "EXPLORE", markershape = :star5, markercolor = cols[2], symbol...)
    scatter!(strip, off...; label = "INVEST SURF", markershape = :diamond, markercolor = cols[3], symbol...)
    scatter!(strip, off...; label = "INVEST UG", markershape = :diamond, markercolor = cols[4], symbol...)
    scatter!(strip, off...; label = "RESTORE", markershape = :utriangle, markercolor = cols[5], symbol...)
    with_horizon && plot!(strip, off...; label = "PLANNING HORIZON", color = :black, linestyle = :dash, linewidth = 1.5)
    return strip
end

# Actions and mine states of one policy over all scenarios of a condition (plot_ensemble_results of
# viz.jl) [Figs. 24, 25]; every policy gets the same time axis, up to the last year of any run, with
# the end of the planning horizon marked when runs continue past it. The legend goes in a strip
# below the panel: inside it, any corner hid some late restorations.
function ensemble_figure(campaign, condition, policy)
    runs, steps = campaign.runs, campaign.steps
    row = first(eachrow(runs[(runs.regime .== condition) .& (runs.policy .== policy), :]))
    p = condition_model(campaign.settings, row, policy)
    T = maximum(steps.year[steps.regime .== condition])
    horizon = T > p.T ? p.T : nothing
    panel = plot_ensemble_results(p, ensemble_histories(steps, condition, policy, p.num_targets);
                                  policyname = "$(policy_look(policy).name) Policy", T = T, horizon = horizon)
    plot!(panel; legend = false, colorbar = true)   # The colorbar would otherwise follow the legend off
    return plot(panel, ensemble_legend_strip(horizon !== nothing); layout = @layout([a; b{0.13h}]),
                size = (1100, 780))
end

# --- FUNCTIONS: SAVING AND EXPERIMENTS ---

# Fonts of every panel of a figure, scaled with the figure's width (see TITLE_FONT in SETTINGS); a
# keyword given to plot! without a subplot index applies to every subplot
function scale_fonts!(figure)
    k = max(figure.attr[:size][1], MIN_FONT_WIDTH) / 1000
    pts(size) = round(Int, size * k)
    return plot!(figure; titlefontsize = pts(TITLE_FONT), guidefontsize = pts(GUIDE_FONT),
                 tickfontsize = pts(TICK_FONT), legendfontsize = pts(LEGEND_FONT),
                 colorbar_titlefontsize = pts(GUIDE_FONT), colorbar_tickfontsize = pts(TICK_FONT))
end

# Save a figure as PNG under experiment_<n> (name may include a subfolder), with its fonts scaled to
# its width, and log its source
function save_figure(figure, experiment, name, source)
    path = joinpath(OUTPUT_DIR, "experiment_$experiment", "$name.png")
    mkpath(dirname(path))
    scale_fonts!(figure)
    savefig(figure, path)
    push!(FIGURE_LOG, "experiment_$experiment/$name.png: $source")
    println("  experiment_$experiment/$name.png")
end

# Figures over all scenarios of one condition [Figs. 21-23] for the given policies; they go into the
# subfolder `folder` (e.g. "portfolio/") and `tag` goes into the file names
function scenario_set_figures(campaign, condition, experiment; folder = "", tag = "", prices = true,
                              policies = campaign_policies(campaign.runs))
    source = "$(campaign.name), $condition, all scenarios"
    prices && save_figure(price_functions_figure(campaign, condition), experiment, "$(folder)price_function$tag", source)
    save_figure(cumulative_cash_flow_figure(campaign, condition; policies = policies), experiment,
                "$(folder)cumulative_cash_flow$tag", source)
    save_figure(sustainability_cost_figure(campaign, condition; policies = policies), experiment,
                "$(folder)sustainability_cost$tag", source)
end

# Scenario of a condition whose difference between two policies' discounted totals is closest to the
# median difference over all its scenarios: a typical case, not a favourable one
function median_difference_scenario(runs, condition, policy_a, policy_b)
    totals(q, name) = select(filter(r -> r.regime == condition && r.policy == q, runs),
                             :scenario, :total_discounted => name)
    paired = sort(innerjoin(totals(policy_a, :a), totals(policy_b, :b), on = :scenario), :scenario)
    d = paired.a .- paired.b
    return paired.scenario[argmin(abs.(d .- median(d)))]
end

# Example scenario of experiment 1: PORTFOLIO_EXAMPLE itself, or with :median the scenario whose
# difference between the first two portfolio policies is closest to the median difference
function portfolio_example(campaign, policies)
    PORTFOLIO_EXAMPLE isa Integer && return PORTFOLIO_EXAMPLE
    PORTFOLIO_EXAMPLE == :median || error("PORTFOLIO_EXAMPLE must be a scenario number or :median")
    length(policies) >= 2 || error("PORTFOLIO_EXAMPLE = :median needs two policies in PORTFOLIO_POLICIES")
    k = median_difference_scenario(campaign.runs, PORTFOLIO_CONDITION, policies[1], policies[2])
    println("  example scenario $k: there, $(policies[1]) minus $(policies[2]) is closest to its median")
    return k
end

# Experiments 1, 2 and 5: the portfolio, one scenario [Figs. 20, 27-30] and all scenarios
# [Figs. 21-25], then all scenarios under every price regime, for the policies in PORTFOLIO_POLICIES
function portfolio_figures(campaign)
    check_selection(campaign, PORTFOLIO_CONDITION, Int[])
    policies = filter(in(campaign_policies(campaign.runs)), PORTFOLIO_POLICIES)
    isempty(policies) && error("None of PORTFOLIO_POLICIES is in $(campaign.name)")
    example = portfolio_example(campaign, policies)
    check_selection(campaign, PORTFOLIO_CONDITION, [example])
    runs = replay_scenario(campaign, PORTFOLIO_CONDITION, example; policies = policies)
    source = "$(campaign.name), $PORTFOLIO_CONDITION, scenario $example"
    longest = longest_run(runs)
    save_figure(plot_grade_distributions(longest.p.grade_distributions, longest.hist[1].s.grade), 1,
                "grade_distribution_targets", source)
    save_figure(single_price_function_figure(longest.hist), 1, "price_function", source)
    for q in policies
        save_figure(actions_panel(runs[q], ""), 1, "actions_$(policy_look(q).file)", source)
    end
    save_figure(cash_flow_bars_figure(runs, policies), 1, "cash_flow_comparison", source)

    # Fig. 1: one policy's run of one scenario as an example of the action set, drawn like Figs. 28 and 29
    check_selection(campaign, PORTFOLIO_CONDITION, [ACTIONS_EXAMPLE.scenario])
    illustration = replay_scenario(campaign, PORTFOLIO_CONDITION, ACTIONS_EXAMPLE.scenario;
                                   policies = [ACTIONS_EXAMPLE.policy])
    save_figure(actions_panel(illustration[ACTIONS_EXAMPLE.policy], ""), 0, "actions_and_states_in_time",
                "$(campaign.name), $PORTFOLIO_CONDITION, scenario $(ACTIONS_EXAMPLE.scenario), $(ACTIONS_EXAMPLE.policy)")

    scenario_set_figures(campaign, PORTFOLIO_CONDITION, 2; policies = policies)
    for q in policies
        save_figure(ensemble_figure(campaign, PORTFOLIO_CONDITION, q), 2, "ensemble_actions_$(policy_look(q).file)",
                    "$(campaign.name), $PORTFOLIO_CONDITION, all scenarios")
    end

    for condition in ordered_conditions(campaign.runs)
        scenario_set_figures(campaign, condition, 5; folder = "portfolio/", tag = "_" * regime_tag(condition),
                             policies = policies)
    end
end

# Experiments 3 and 5: the grade trap at baseline prices, each example scenario [Figs. 3-11] and all
# scenarios [Figs. 21-23], then all scenarios under every price regime
function grade_trap_figures(campaign)
    check_selection(campaign, GRADE_TRAP_CONDITION, GRADE_TRAP_EXAMPLES)
    policies = campaign_policies(campaign.runs)
    for k in GRADE_TRAP_EXAMPLES
        runs = replay_scenario(campaign, GRADE_TRAP_CONDITION, k)
        source = "$(campaign.name), $GRADE_TRAP_CONDITION, scenario $k"
        folder = "scenario_$k/"
        save_figure(price_evolution_figure(longest_run(runs).hist), 3, folder * "ore_price_evolution", source)
        save_figure(actions_comparison_figure(runs, filter(in(policies), GRADE_TRAP_PANELS)), 3,
                    folder * "actions_comparison", source)
        save_figure(grade_belief_figure(runs, policies, GRADE_TRAP_FALSE_HOPE), 3, folder * "belief_evolution", source)
        save_figure(tree_values_figure(runs[first(policies)].hist, "Tree Search Value Estimates (Target 1)"), 3,
                    folder * "tree_search_values", source)
        save_figure(cumulative_cash_figure(runs, policies, "Cumulative Reward (The Trap)"), 3,
                    folder * "cash_flow_comparison", source)
    end
    scenario_set_figures(campaign, GRADE_TRAP_CONDITION, 3)

    for condition in ordered_conditions(campaign.runs)
        scenario_set_figures(campaign, condition, 5; folder = "grade_trap/", tag = "_" * regime_tag(condition))
    end
end

# Figures of one example scenario of the sustainability trap under one condition [Figs. 12-16]
function sustainability_example_figures(campaign, condition, scenario, experiment)
    policies = campaign_policies(campaign.runs)
    runs = replay_scenario(campaign, condition, scenario)
    source = "$(campaign.name), $condition, scenario $scenario"
    folder = "scenario_$scenario/"
    save_figure(price_evolution_figure(longest_run(runs).hist), experiment, folder * "ore_price_evolution", source)
    save_figure(actions_comparison_figure(runs, filter(in(policies), SUST_TRAP_PANELS)), experiment,
                folder * "actions_comparison", source)
    save_figure(actions_comparison_figure(runs, filter(in(policies), SUST_TRAP_BASELINE_PANELS)), experiment,
                folder * "actions_comparison_mcdm", source)
    save_figure(sust_belief_figure(runs, ["POMCPOW informed", "POMCPOW uninformed"]), experiment,
                folder * "belief_evolution_comparison", source)
    save_figure(cumulative_cash_figure(runs, policies, "Cumulative Reward (Sustainability Trap)"), experiment,
                folder * "cash_flow_comparison", source)
    save_figure(tree_values_comparison_figure(runs, filter(in(policies), SUST_TRAP_PANELS)), experiment,
                folder * "tree_search_values", source)
end

# Experiments 4 and 6: the sustainability trap at the submitted settings, each example scenario
# [Figs. 12-16] and all scenarios [Figs. 21-23], then all scenarios under every penalty setting and
# the example scenarios where sustainability information pays
function sustainability_trap_figures(campaign)
    check_selection(campaign, SUST_TRAP_PAPER_CONDITION, SUST_TRAP_EXAMPLES)
    check_selection(campaign, SUST_TRAP_INFO_CONDITION, SUST_TRAP_EXAMPLES)
    for k in SUST_TRAP_EXAMPLES
        sustainability_example_figures(campaign, SUST_TRAP_PAPER_CONDITION, k, 4)
    end
    scenario_set_figures(campaign, SUST_TRAP_PAPER_CONDITION, 4)

    # Price paths do not depend on the penalty setting, so experiment 6 draws them once
    conditions = ordered_conditions(campaign.runs)
    save_figure(price_functions_figure(campaign, first(conditions)), 6, "price_function",
                "$(campaign.name), $(first(conditions)), all scenarios")
    for condition in conditions
        scenario_set_figures(campaign, condition, 6; tag = "_" * penalty_tag(condition), prices = false)
    end
    for k in SUST_TRAP_EXAMPLES
        sustainability_example_figures(campaign, SUST_TRAP_INFO_CONDITION, k, 6)
    end
end

# List of every figure with the campaign folder, condition and scenario it was drawn from
function write_figure_sources()
    mkpath(OUTPUT_DIR)
    open(joinpath(OUTPUT_DIR, "figure_sources.txt"), "w") do io
        println(io, "Figures drawn by scripts/plot_campaigns.jl from the campaign folders in results/")
        foreach(line -> println(io, line), FIGURE_LOG)
    end
end

# --- RUN ---
for (run_name, draw_figures) in [(PORTFOLIO_RUN, portfolio_figures), (GRADE_TRAP_RUN, grade_trap_figures),
                                 (SUST_TRAP_RUN, sustainability_trap_figures)]
    campaign = load_campaign(run_name)
    campaign === nothing && continue
    println("Figures from $run_name:")
    draw_figures(campaign)
end
write_figure_sources()
println("Done. Figures are in $(normpath(OUTPUT_DIR))")
