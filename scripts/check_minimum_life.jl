# ==================================================================================================
# CHECK: MINIMUM MINE LIFE AND SHUTDOWN AT -10
# ==================================================================================================
#
# PROBLEM IT SOLVES:
#   The model let a policy close a mine after a single year of production, which no real mine does.
#   The model now has a minimum mine life (min_production_years): once a
#   mine starts producing, it must produce for that many years before it can be closed by choice. It
#   closes earlier only if its ore runs out or its sustainability score reaches the catastrophe
#   threshold (-10). A score at -10 shuts a mine down at any age (shutdown_at_catastrophe), and
#   restoring it is then mandatory. This script checks both rules before the long campaigns are rerun:
#   first on hand-made states, then on whole runs of the two fast policies (MCDM and the myopic NPV
#   policy) in the portfolio with uncertain scores and in the grade trap. Rollout and POMCPOW take
#   their allowed actions and transitions from the same model, so the rules bind them in the same way.
#
# REQUIREMENTS:
#   Julia 1.10 or later and this repository's environment (the SusMinEx package). The first run after
#   a change to the package recompiles it, which can take several minutes; the checks themselves take
#   about a minute. No threads are needed.
#
# HOW TO USE (from the repository folder):
#     julia --project=. scripts/check_minimum_life.jl
#   Change the rules or the number of scenarios in SETTINGS.
#
# WHAT THE OUTPUT MEANS:
#   Part 1 prints one line per hand-made case, starting with "ok" or "FAILED".
#   Part 2 prints two lines for each family and policy: the number of mines built over all scenarios,
#   with their shortest, median and longest life in production years; then how they ended (closed by
#   choice, whose shortest life must be at least the minimum; ore depleted; shut down at -10; or still
#   open when the run stopped) and the number of years a mine kept producing with its score at -10 or
#   below, which must be 0 under the rules. "Violations" counts breaks of the rules and must be 0.
#   The same runs are then repeated under the earlier rule (closure at any time, no shutdown at -10),
#   for comparison: there, MCDM closes some mines after one year, and the myopic NPV policy can keep
#   mines producing at -10 or below.
#   The script ends with "All checks passed" or with the number of failed checks.
#
# ==================================================================================================

using POMDPs
using Random
using Statistics
using Printf
using ParticleFilters
using SusMinEx

# --- SETTINGS ---
MIN_PRODUCTION_YEARS = 5           # Rules under test (run_campaign.jl uses the same values)
SHUTDOWN_AT_CATASTROPHE = true
NUM_SCENARIOS = 20                 # Scenarios per family in part 2
BASE_SEED = 2026                   # Scenario k uses seed BASE_SEED + k, as in the campaigns
COMPARE_WITH_EARLIER_RULE = true   # Also repeat part 2 under the earlier rule, to show what the rules remove
NUM_PARTICLES = Dict(:portfolio_sust => 200, :grade_trap => 1000)   # Belief particles, as in the campaigns
BAD_PROBABILITY, BAD_SHIFT = 0.3, -5.0   # Portfolio with uncertain scores: chance and size of a worse score, as in run_campaign.jl
# Model parameters of the two families at the baseline price regime, as in run_campaign.jl
FAMILY_PARAMETERS = Dict(
    :portfolio_sust => (T = 30, initial_ore_price_per_ton = 0.009, ore_price_mean_growth = 0.0,
                        ore_price_volatility = 0.10, cost_explore = 5.0,
                        σ_grade_schedule = [0.010, 0.005, 0.0025],
                        σ_sustainability_score_schedule = [3.0, 1.5, 0.75],
                        cost_sust_warning_penalty = 400.0, cost_sust_catastrophe_penalty = 800.0),
    :grade_trap => (T = 15, initial_ore_price_per_ton = 0.012, ore_price_mean_growth = 0.033,
                    ore_price_volatility = 0.05, cost_explore = 1.0,
                    σ_grade_schedule = [0.010, 0.005, 0.0025],
                    cost_sust_warning_penalty = 200.0, cost_sust_catastrophe_penalty = 500.0),
)
FAMILY_NAMES = Dict(:portfolio_sust => "Portfolio, uncertain scores", :grade_trap => "Grade trap")

# --- FUNCTIONS: MODELS ---

# Model of a family under the rules being checked
rule_model(family::Symbol) =
    SusMinExPOMDP(; FAMILY_PARAMETERS[family]..., min_production_years = MIN_PRODUCTION_YEARS,
                  shutdown_at_catastrophe = SHUTDOWN_AT_CATASTROPHE)

# Model of a family under the earlier rule: closure at any time, no shutdown at -10
earlier_model(family::Symbol) =
    SusMinExPOMDP(; FAMILY_PARAMETERS[family]..., min_production_years = 0, shutdown_at_catastrophe = false)

# --- FUNCTIONS: PART 1, HAND-MADE CASES ---

# Restore action of target i
restore_action(i::Int) = SusMinEx.Action(Int(SusMinEx.RESTORE1) + i - 1)

# State whose target 1 is a surface mine that has produced for `years_run` years, with the given
# sustainability score and remaining tonnage (the other targets are empty)
function producing_state(p::SusMinExPOMDP; years_run::Int, score::Float64, tonnage::Float64 = 40_000_000.0)
    s = single_target_state(p; grade = 0.015, tonnage = tonnage, sustainability_score = score)
    s.explored[1] = true
    s.exploration_count[1] = 1
    s.investment_made_surface[1] = true
    s.surface_mine_active[1] = true
    s.time_operated[1] = years_run
    return s
end

# State after one year of action a (the price draw does not matter here)
next_state(p::SusMinExPOMDP, s, a) = rand(MersenneTwister(1), transition(p, s, a))

# Mine status of target 1: 1 producing (surface), 3 closed and awaiting restoration
status(s) = SusMinEx.mine_status_code(s, 1)

# Print one check's result and return whether it passed
function report(name::String, passed::Bool)
    println(passed ? "  ok      " : "  FAILED  ", name)
    return passed
end

# MCDM's value (M$) of building a surface mine on a site of the given grade and score, at today's
# price, with 40 Mt at 50 m
site_value(model, grade, score) =
    SusMinEx._site_value_with_sustainability(model, 0.009, grade, 40_000_000.0, 50.0, score; underground = false)

# The hand-made cases; returns the number of failed checks
function check_cases()
    println("Part 1: hand-made cases (minimum life $MIN_PRODUCTION_YEARS years; shutdown at -10 at any age: $SHUTDOWN_AT_CATASTROPHE)")
    p = rule_model(:portfolio_sust)
    old = earlier_model(:portfolio_sust)
    restore = restore_action(1)
    passed = Bool[]

    # Closing by choice is blocked during the minimum life and allowed once it is over
    push!(passed, report("no closure by choice after 2 years of production",
                         restore ∉ actions(p, producing_state(p; years_run = 2, score = -3.0))))
    push!(passed, report("closure by choice allowed after $MIN_PRODUCTION_YEARS years",
                         restore in actions(p, producing_state(p; years_run = MIN_PRODUCTION_YEARS, score = -3.0))))
    sp = next_state(p, producing_state(p; years_run = 2, score = -3.0), restore)
    push!(passed, report("a closure asked for in year 3 is not carried out", status(sp) == 1.0))

    # Within the minimum life, a score reaching -10 shuts the mine down and makes restoring it mandatory
    sp = next_state(p, producing_state(p; years_run = 3, score = -9.6), SusMinEx.NoAction)
    push!(passed, report("score -9.6 falling to -10.4 in year 4 shuts the mine down", status(sp) == 3.0))
    push!(passed, report("... and restoring it is then the only action", actions(p, sp) == [restore]))

    # After the minimum life, -10 shuts the mine down too, or, without the shutdown at any age, leaves
    # closing it to the policy
    sp = next_state(p, producing_state(p; years_run = MIN_PRODUCTION_YEARS + 3, score = -9.6), SusMinEx.NoAction)
    if SHUTDOWN_AT_CATASTROPHE
        push!(passed, report("in year $(MIN_PRODUCTION_YEARS + 4), a score falling to -10.4 also shuts the mine down",
                             status(sp) == 3.0 && actions(p, sp) == [restore]))
    else
        push!(passed, report("in year $(MIN_PRODUCTION_YEARS + 4), the mine stays open at -10.4, closable by choice",
                             status(sp) == 1.0 && restore in actions(p, sp)))
    end

    # Ore running out ends a mine early, whatever the minimum life
    sp = next_state(p, producing_state(p; years_run = 1, score = -3.0, tonnage = 3_000_000.0), SusMinEx.NoAction)
    push!(passed, report("ore running out in year 2 closes the mine and makes restoring it mandatory",
                         status(sp) == 3.0 && actions(p, sp) == [restore]))

    # Under the earlier rule, closure is possible at any time and -10 does not shut a mine down
    push!(passed, report("earlier rule: closure by choice already in the first year",
                         restore in actions(old, producing_state(old; years_run = 0, score = -3.0))))
    sp = next_state(old, producing_state(old; years_run = 3, score = -9.6), SusMinEx.NoAction)
    push!(passed, report("earlier rule: no shutdown at -10.4", status(sp) == 1.0))

    # MCDM's valuation follows the rules: a poor site is worth less when a bad first year can no longer
    # be followed by closure, and a rich site with a bad score is worth less when -10 shuts it down
    push!(passed, report(@sprintf("MCDM values a 0.3%% Cu site lower under the rules (%.0f against %.0f M\$)",
                                  site_value(p, 0.003, -1.0), site_value(old, 0.003, -1.0)),
                         site_value(p, 0.003, -1.0) < site_value(old, 0.003, -1.0)))
    if SHUTDOWN_AT_CATASTROPHE
        no_shutdown = SusMinExPOMDP(; FAMILY_PARAMETERS[:portfolio_sust]..., min_production_years = MIN_PRODUCTION_YEARS,
                                    shutdown_at_catastrophe = false)
        push!(passed, report(@sprintf("MCDM values a 3%% Cu site with score -6 lower when -10 shuts it down (%.0f against %.0f M\$)",
                                      site_value(p, 0.03, -6.0), site_value(no_shutdown, 0.03, -6.0)),
                             site_value(p, 0.03, -6.0) < site_value(no_shutdown, 0.03, -6.0)))
    end
    return count(!, passed)
end

# --- FUNCTIONS: PART 2, WHOLE RUNS OF THE TWO RULES ---

# One state drawn from a family's prior, as run_campaign.jl draws it
function prior_state(family::Symbol, p::SusMinExPOMDP, rng::AbstractRNG)
    family == :grade_trap && return single_target_state(p; grade = rand(rng) < 0.5 ? 0.015 : 0.002)
    return sample_prior_state_uncertain_sust(p, rng; bad_probability = BAD_PROBABILITY, bad_shift = BAD_SHIFT)
end

# One run of a policy on a scenario, with the campaigns' random streams (true state, prior belief,
# prices, readings, filter). Returns the true state, the action carried out and the next state of
# every year.
function run_scenario(p::SusMinExPOMDP, policy, family::Symbol, seed::Int)
    s = prior_state(family, p, scenario_rng(seed, 5))
    belief_rng = scenario_rng(seed, 6)
    b = ParticleCollection([prior_state(family, p, belief_rng) for _ in 1:NUM_PARTICLES[family]])
    price_rng, reading_rng = scenario_rng(seed, 1), scenario_rng(seed, 2)
    updater = SusMinExUpdater(p, NUM_PARTICLES[family], scenario_rng(seed, 3))
    years = NamedTuple[]
    while !isterminal(p, s)
        a = action(policy, b)
        done = a in actions(p, s) ? a : SusMinEx.NoAction   # The model ignores an action it does not allow
        sp = rand(price_rng, transition(p, s, a))
        o = rand(reading_rng, observation(p, s, a, sp))
        b = update(updater, b, a, o)
        push!(years, (s = s, a = done, sp = sp))
        s = sp
    end
    return years
end

# Whether target i has an active (producing) mine in state s
producing(s::State, i::Int) = s.surface_mine_active[i] || s.underground_mine_active[i]

# How each mine of a run ended, with its life in production years:
#   :choice     restored by the policy while still producing
#   :depleted   closed because its ore ran out
#   :threshold  shut down because its score reached the catastrophe threshold
#   :open       still producing when the run stopped
function mine_endings(p::SusMinExPOMDP, years)
    endings = NamedTuple[]
    for (k, y) in enumerate(years), i in 1:p.num_targets
        producing(y.s, i) || continue
        if y.a == restore_action(i)
            push!(endings, (ending = :choice, life = y.s.time_operated[i]))
        elseif !producing(y.sp, i)
            push!(endings, (ending = y.sp.tonnage[i] <= 0.0 ? :depleted : :threshold, life = y.sp.time_operated[i]))
        elseif k == length(years)
            push!(endings, (ending = :open, life = y.sp.time_operated[i]))
        end
    end
    return endings
end

# Years in which a mine started the year producing with its score at or below the catastrophe
# threshold (with the shutdown at any age there are none)
years_at_catastrophe(p::SusMinExPOMDP, years) =
    count(producing(y.s, i) && y.s.sustainability_score[i] <= p.threshold_sust_critical
          for y in years for i in 1:p.num_targets)

# Prints how the mines of one family and policy ended; returns the number of breaks of the model's
# rules: closures by choice before the minimum life, shutdowns at -10 after it when the shutdown
# applies only within it, and years produced at -10 or below when the shutdown applies at any age
function report_endings(label::String, endings, catastrophe_years::Int, p::SusMinExPOMDP)
    lives(kind) = [e.life for e in endings if kind == :all || e.ending == kind]
    shortest(kind) = isempty(lives(kind)) ? "-" : string(minimum(lives(kind)))
    number(kind) = length(lives(kind))
    spread = isempty(endings) ? "-" :
             @sprintf("%d / %.0f / %d", minimum(lives(:all)), median(lives(:all)), maximum(lives(:all)))
    violations = count(e -> e.ending == :choice && e.life < p.min_production_years, endings) +
                 (p.shutdown_at_catastrophe ? catastrophe_years :
                  count(e -> e.ending == :threshold && e.life >= p.min_production_years, endings))
    @printf("  %s: %d mines, life %s years (shortest / median / longest)\n", label, length(endings), spread)
    @printf("      closed by choice %d (shortest %s y), ore depleted %d, shut down at -10: %d (shortest %s y), still open %d, years produced at -10 or below %d | violations %d\n",
            number(:choice), shortest(:choice), number(:depleted), number(:threshold), shortest(:threshold),
            number(:open), catastrophe_years, violations)
    return violations
end

# Runs MCDM and the myopic NPV policy on NUM_SCENARIOS scenarios of each family, under the rules or
# under the earlier rule, and prints how their mines ended; returns the number of violations
function check_runs(with_rules::Bool)
    println(with_rules ? "\nPart 2: whole runs under the rules, $NUM_SCENARIOS scenarios per family" :
                         "\nFor comparison, the same runs under the earlier rule (closure at any time, no shutdown at -10)")
    violations = 0
    for family in (:portfolio_sust, :grade_trap)
        p = with_rules ? rule_model(family) : earlier_model(family)
        for (name, policy) in (("MCDM", SustainableMCDMPolicy(p)), ("Myopic NPV", HierarchicalMCDMPolicy(p)))
            endings, catastrophe_years = NamedTuple[], 0
            for k in 1:NUM_SCENARIOS
                years = run_scenario(p, policy, family, BASE_SEED + k)
                append!(endings, mine_endings(p, years))
                catastrophe_years += years_at_catastrophe(p, years)
            end
            violations += report_endings("$(FAMILY_NAMES[family]), $name", endings, catastrophe_years, p)
        end
    end
    return violations
end

# --- RUN ---
failures = check_cases()
failures += check_runs(true)
COMPARE_WITH_EARLIER_RULE && check_runs(false)   # For comparison only, not counted
println(failures == 0 ? "\nAll checks passed" : "\n$failures checks FAILED")
