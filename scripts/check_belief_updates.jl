using POMDPs
using Random
using Statistics
using Printf
using ParticleFilters
using SusMinEx

# ==================================================================================================
# CHECK: BELIEF UPDATES WITH THE REVISED OBSERVATION MODEL
# ==================================================================================================
#
# PROBLEM IT CHECKS:
#   In the submitted code the budget was observed with a standard deviation of 1e-9. As soon as a
#   mine produced, every particle got zero weight and the belief collapsed onto one arbitrary
#   particle. The revised model reports price, budget and mine status as fully observed, adds
#   precise yearly readings for producing targets, and updates each target variable with its own
#   particle set. This script runs one scripted episode and checks that:
#     1. a producing target's grade, tonnage and sustainability score become known,
#     2. the belief about another target is left untouched (and keeps its spread) while the
#        producing target is observed precisely,
#     3. exploring a target changes its grade belief (reported, not pass/fail).
#
# REQUIREMENTS:
#   Julia 1.10 or later and this repository's environment, instantiated once with
#     julia --project=. -e "using Pkg; Pkg.instantiate()"
#
# HOW TO USE (from the repository root):
#     julia --project=. scripts/check_belief_updates.jl
#
# WHAT THE OUTPUT MEANS:
#   One line per year: the action ("(skipped)" if it was not allowed in the true state, e.g. not
#   affordable), what was observed for each tracked target (explore, production or none), and
#   each tracked target's grade belief (mean ± std) next to the true grade. Then one PASS/FAIL
#   line for checks 1 and 2 (a failing check 1 names the variables that failed) and an INFO line
#   for check 3; a single noisy exploration reading can occasionally widen the belief, so check 3
#   is informational only. A warning "No particle explains the observation" means the filter had
#   to ignore a reading.
#
# ==================================================================================================

# --- SETTINGS ---
SEED = 2026                                     # Seed for the true state, the observations and the filter
NUM_PARTICLES = 20                              # Particles in the belief (as in the portfolio experiment)
SIGMA_GRADE_SCHEDULE = [0.010, 0.005, 0.0025]   # Grade noise of the 1st, 2nd, 3rd exploration (as in experiments 2-4)
TRACKED_TARGETS = [1, 2]                        # Targets shown in the yearly table
ACTION_PLAN = [                                 # Scripted action for each year
    SusMinEx.EXPLORE1,                          # Explore target 1 twice
    SusMinEx.EXPLORE1,
    SusMinEx.EXPLORE2,                          # Explore target 2 once
    SusMinEx.INVEST_SURFACE1,                   # Build a surface mine on target 1 (construction year)
    SusMinEx.NoAction,                          # Target 1 produces for four years
    SusMinEx.NoAction,
    SusMinEx.NoAction,
    SusMinEx.NoAction,
]

# --- FUNCTIONS ---

# Build the model, the true starting state, the prior belief and the belief updater
function setup(seed::Int, num_particles::Int, σ_grade_schedule::Vector{Float64})
    pomdp = SusMinExPOMDP(rng=MersenneTwister(seed), σ_grade_schedule=σ_grade_schedule)
    prior = initialstate(pomdp)
    s0 = deepcopy(rand(MersenneTwister(seed + 1), prior))
    b0 = ParticleCollection(support(prior))
    updater = SusMinExUpdater(pomdp, num_particles, MersenneTwister(seed + 2))
    return pomdp, s0, b0, updater
end

# Simulate the scripted episode, recording the belief after each yearly update
function run_episode(pomdp, s0, b0, updater, plan, rng)
    history = []
    s, b = s0, b0
    for (t, a) in enumerate(plan)
        applied = a in actions(pomdp, s)    # Actions not allowed in the true state become NoAction
        sp = rand(rng, transition(pomdp, s, a))
        o = rand(rng, observation(pomdp, s, a, sp))
        # The observation must follow the documented layout (4 slots per target, price, budget, statuses)
        @assert length(o) == 5 * pomdp.num_targets + 2
        b = update(updater, b, a, o)
        kinds = [SusMinEx.site_observation_kind(s, a, sp, i) for i in 1:pomdp.num_targets]
        push!(history, (t=t, a=a, applied=applied, s=sp, b=b, kinds=kinds))
        s = sp
    end
    return history
end

# Values of one target variable across the belief's particles
particle_values(b, field::Symbol, i::Int) = [getfield(s, field)[i] for s in particles(b)]

# Mean and standard deviation of one target variable across the belief's particles
function belief_stats(b, field::Symbol, i::Int)
    values = particle_values(b, field, i)
    return mean(values), std(values)
end

# Print one line per year with the action, what was observed and the grade beliefs
function print_table(history, targets)
    @printf("%-4s  %-26s", "year", "action")
    for i in targets
        @printf(" | T%d obs      T%d grade belief    true  ", i, i)
    end
    println()
    for entry in history
        action_label = entry.applied ? string(entry.a) : string(entry.a) * " (skipped)"
        @printf("%-4d  %-26s", entry.t, action_label)
        for i in targets
            μ, σ = belief_stats(entry.b, :grade, i)
            @printf(" | %-10s  %.4f ± %.4f  %.4f", string(entry.kinds[i]), μ, σ, entry.s.grade[i])
        end
        println()
    end
end

# Check 1: after target 1 has produced, all particles agree on its readings, close to the truth.
# Returns the variables that fail (empty if the check passes).
function production_knowledge_failures(history, pomdp)
    k = findlast(e -> e.kinds[1] == :production, history)
    k === nothing && return [:no_production_year]
    entry = history[k]
    failures = Symbol[]
    for (field, σ) in ((:grade, pomdp.σ_grade_production),
                       (:tonnage, pomdp.σ_tonnage_production),
                       (:sustainability_score, pomdp.σ_sustainability_score_production))
        values = particle_values(entry.b, field, 1)
        truth = getfield(entry.s, field)[1]
        if !(allequal(values) && abs(values[1] - truth) < 4σ)
            push!(failures, field)
        end
    end
    return failures
end

# Check 2: after target 2's exploration, its grade particles stay exactly the same (and spread out)
# for the rest of the run, while target 1 is observed precisely
function check_unobserved_untouched(history)
    k = findfirst(e -> e.kinds[2] == :explore, history)
    (k === nothing || k == length(history)) && return false
    after_exploring = sort(particle_values(history[k].b, :grade, 2))
    at_end = sort(particle_values(history[end].b, :grade, 2))
    return after_exploring == at_end && !allequal(at_end)
end

# Check 3 (informational): grade belief spread of target 2 before and after it is explored
function report_exploration_effect(history)
    k = findfirst(e -> e.kinds[2] == :explore, history)
    (k === nothing || k == 1) && return
    _, sd_before = belief_stats(history[k - 1].b, :grade, 2)
    _, sd_after = belief_stats(history[k].b, :grade, 2)
    @printf("INFO  target 2 grade belief std: %.4f before exploring, %.4f after\n", sd_before, sd_after)
end

# --- RUN ---
pomdp, s0, b0, updater = setup(SEED, NUM_PARTICLES, SIGMA_GRADE_SCHEDULE)
history = run_episode(pomdp, s0, b0, updater, ACTION_PLAN, MersenneTwister(SEED + 3))
print_table(history, TRACKED_TARGETS)
println()
failures = production_knowledge_failures(history, pomdp)
println(isempty(failures) ? "PASS" : "FAIL", "  target 1 grade, tonnage and score are known once it produces",
        isempty(failures) ? "" : " (failed: $(join(failures, ", ")))")
println(check_unobserved_untouched(history) ? "PASS" : "FAIL", "  target 2's belief is untouched while target 1 is observed")
report_exploration_effect(history)
