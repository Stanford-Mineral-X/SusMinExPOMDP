# Printed before loading the packages, which is the slow part of a first run
println("Loading packages (the first run after a package change can take several minutes)...")
using POMDPs
using Random
using Statistics
using Printf
using ParticleFilters
using SusMinEx

# ==================================================================================================
# CHECK: POMCPOW ON THE SINGLE-TARGET GRADE TRAP
# ==================================================================================================
#
# PROBLEM IT CHECKS:
#   The submitted planner evaluated each sampled state as if it were known, so it could not value
#   exploration. This script runs the new POMCPOW planner and the MCDM heuristic on the grade trap
#   of Section 3.1: one target is equally likely to be rich (1.5% Cu) or poor (0.2% Cu), and it is
#   in fact poor. A planner that values information should explore before committing the US$310M
#   CAPEX, and should not build the mine once the readings point to the poor case. The run also
#   reports planning time per decision (Reviewer 2, comment 8) and how converged the search is.
#
# REQUIREMENTS:
#   Julia 1.10 or later and this repository's environment with POMCPOW added (only POMCPOW:
#   adding POMDPTools directly upgrades it and breaks the deprecated POMDPModelTools):
#     julia --project=. -e "using Pkg; Pkg.add(string(:POMCPOW))"
#
# HOW TO USE (from the repository root):
#     julia --project=. scripts/check_pomcpow_trap.jl
#
# WHAT THE OUTPUT MEANS:
#   For each policy, a yearly table: the action, the belief's mean ± std of the target's grade
#   after that year's readings, the year's reward and the cumulative reward (millions of US$).
#   For POMCPOW a second table shows, for every year, the search's value estimate (V) and visit
#   count (N) of exploring, investing and waiting (blank when not available) and the planning
#   time in seconds. In a converged search the chosen action has the highest V and most visits,
#   and V changes smoothly from year to year. The run ends with each policy's undiscounted and
#   discounted total reward. Both policies see the same price path and reading noise.
#   Runs continue after the planning horizon until every mine is closed and restored (wind-down:
#   no new exploration or investment), so the totals cover each mine's whole life and closure.
#   A separator line marks where the wind-down starts.
#   While it runs, the script says what it is doing, counts simulations within each POMCPOW
#   decision on one updating line, and prints one line per year with that decision's planning
#   time and an estimate of the time left. The first year includes compilation, so the first
#   estimate runs high.
#
# ==================================================================================================

# --- SETTINGS ---
SEED = 2026                                     # Seed for the readings, the price path and the planner
HORIZON = 15                                    # Planning horizon in years (as in Section 3.1); runs then continue until every mine is closed
GRADE_HIGH = 0.015                              # Rich case (1.5% Cu)
GRADE_LOW = 0.002                               # Poor case (0.2% Cu), also the true grade
INITIAL_PRICE = 0.012                           # US$12k/t, in millions of US$ per tonne
PRICE_GROWTH = 0.033                            # GBM drift
PRICE_VOLATILITY = 0.05                         # GBM volatility
COST_EXPLORE = 1.0                              # Exploration cost (millions of US$)
SIGMA_GRADE_SCHEDULE = [0.010, 0.005, 0.0025]   # Grade noise of the 1st, 2nd, 3rd exploration
NUM_PARTICLES = 1000                            # Particles in the belief
TREE_QUERIES = 10_000                           # POMCPOW simulations per decision
MAX_DEPTH = 30                                  # POMCPOW search and rollout depth (years)
UCB_C = 2000.0                                  # POMCPOW exploration constant, near the spread of returns (millions of US$)
PROGRESS_EVERY = 100                            # Show search progress every this many simulations (0 = off)
SEARCH_ACTIONS = [SusMinEx.EXPLORE1, SusMinEx.INVEST_SURFACE1, SusMinEx.NoAction]   # Root actions shown in the search table

# --- FUNCTIONS ---

# Model with the grade-trap parameters (all other parameters keep their defaults)
function trap_model()
    return SusMinExPOMDP(rng=MersenneTwister(SEED),
                         T=HORIZON,
                         initial_ore_price_per_ton=INITIAL_PRICE,
                         ore_price_mean_growth=PRICE_GROWTH,
                         ore_price_volatility=PRICE_VOLATILITY,
                         cost_explore=COST_EXPLORE,
                         σ_grade_schedule=SIGMA_GRADE_SCHEDULE)
end

# State with a shallow 40 Mt deposit of the given grade at target 1. Targets 2-5 are empty and
# marked explored, so no action is offered for them.
function trap_state(p::SusMinExPOMDP, grade::Float64)
    n = p.num_targets
    return State(
        grade = [grade; zeros(n - 1)],
        tonnage = [40_000_000.0; zeros(n - 1)],
        d_top = fill(50.0, n),
        sustainability_score = fill(-1.0, n),
        surface_mine_active = fill(false, n),
        underground_mine_active = fill(false, n),
        time_operated = fill(0, n),
        investment_made_surface = fill(false, n),
        investment_made_underground = fill(false, n),
        explored = [false; fill(true, n - 1)],
        exploration_count = fill(0, n),
        ore_price_per_ton = p.initial_ore_price_per_ton,
        restored = fill(false, n),
        capex_bank = p.initial_budget,
    )
end

# Prior belief: target 1 is rich or poor with equal probability
function trap_belief(p::SusMinExPOMDP, rng::AbstractRNG)
    return ParticleCollection([trap_state(p, rand(rng) < 0.5 ? GRADE_HIGH : GRADE_LOW) for _ in 1:NUM_PARTICLES])
end

# Run one policy on the trap until the episode ends: the planning horizon, then wind-down until
# the mine is closed. POMCPOW steps also record the root search statistics and print one progress
# line per year with the planning time and, during the horizon, an estimate of the time left.
function run_trap(p, policy, s0, b0, rng; is_pomcpow::Bool)
    updater = SusMinExUpdater(p, NUM_PARTICLES, MersenneTwister(SEED + 1))
    history = []
    s, b = s0, b0
    planning_time = 0.0
    t = 0
    while !isterminal(p, s)
        t += 1
        values, visits, seconds = Dict{Action, Float64}(), Dict{Action, Int}(), NaN
        if is_pomcpow
            a, values, visits, seconds = pomcpow_action_values(policy, b)
            planning_time += seconds
            time_left = max(0.0, planning_time / t * (HORIZON - t))
            phase = t <= HORIZON ? @sprintf("%2d/%d", t, HORIZON) : @sprintf("%2d (wind-down)", t)
            # The leading \r overwrites the updating simulation count
            @printf("\r  year %s: %-16s planned in %5.1f s, about %4.0f s left\n",
                    phase, string(a), seconds, time_left)
        else
            a = action(policy, b)
        end
        sp = rand(rng, transition(p, s, a))
        o = rand(rng, observation(p, s, a, sp))
        r = reward(p, s, a)
        b = update(updater, b, a, o)
        push!(history, (t=t, a=a, r=r, b=b, values=values, visits=visits, seconds=seconds))
        s = sp
    end
    return history
end

# Print one policy's yearly table of actions, grade beliefs and rewards
function print_trap_table(name, history)
    println("\n", name)
    @printf("%-4s  %-16s  %-17s  %8s  %8s\n", "year", "action", "grade belief", "reward", "cumul.")
    cumulative = 0.0
    for e in history
        e.t == HORIZON + 1 && println("  -- horizon over: no new exploration or investment, open mines wind down --")
        cumulative += e.r
        grades = [s.grade[1] for s in particles(e.b)]
        @printf("%-4d  %-16s  %.4f ± %.4f   %8.1f  %8.1f\n", e.t, string(e.a), mean(grades), std(grades), e.r, cumulative)
    end
end

# Value estimate and visit count of one root action, blank if the action was not available
format_value(values, a) = haskey(values, a) ? @sprintf("%8.0f", values[a]) : " "^8
format_visits(visits, a) = haskey(visits, a) ? @sprintf("%6d", visits[a]) : " "^6

# Print POMCPOW's root search statistics for every year
function print_search_table(history)
    println("\nPOMCPOW search: value (V) and visits (N) of each root action")
    @printf("%-4s  %8s %6s  %8s %6s  %8s %6s  %7s\n", "year", "V(expl)", "N", "V(inv)", "N", "V(wait)", "N", "time s")
    for e in history
        e.t == HORIZON + 1 && println("  -- horizon over: no new exploration or investment, open mines wind down --")
        @printf("%-4d", e.t)
        for a in SEARCH_ACTIONS
            @printf("  %s %s", format_value(e.values, a), format_visits(e.visits, a))
        end
        @printf("  %7.2f\n", e.seconds)
    end
end

# Undiscounted and discounted total reward of one run
function totals(p, history)
    undiscounted = sum(e.r for e in history)
    discounted = sum(discount(p)^(e.t - 1) * e.r for e in history)
    return undiscounted, discounted
end

# --- RUN ---
println("Setting up the grade trap ($NUM_PARTICLES particles)...")
p = trap_model()
s0 = trap_state(p, GRADE_LOW)
b0 = trap_belief(p, MersenneTwister(SEED + 3))
planner = pomcpow_policy(p; tree_queries=TREE_QUERIES, max_depth=MAX_DEPTH, ucb_c=UCB_C,
                         progress_every=PROGRESS_EVERY, rng=MersenneTwister(SEED + 4))
mcdm = HierarchicalMCDMPolicy(p)

# Same seed for both runs, so both policies face the same price path and reading noise
println("Running POMCPOW: $HORIZON decisions, $TREE_QUERIES simulations each...")
history_pomcpow = run_trap(p, planner, s0, b0, MersenneTwister(SEED + 2); is_pomcpow=true)
println("Running MCDM...")
history_mcdm = run_trap(p, mcdm, s0, b0, MersenneTwister(SEED + 2); is_pomcpow=false)
println("Done.")

print_trap_table("POMCPOW", history_pomcpow)
print_search_table(history_pomcpow)
print_trap_table("MCDM", history_mcdm)
println()
for (name, history) in (("POMCPOW", history_pomcpow), ("MCDM", history_mcdm))
    u, d = totals(p, history)
    @printf("%-8s total reward %8.1f (undiscounted), %8.1f (discounted)\n", name, u, d)
end
