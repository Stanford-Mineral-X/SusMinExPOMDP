# NOTE: script of the submitted version of the paper, kept for reference. The revised paper uses
# scripts/run_campaign.jl and scripts/plot_campaigns.jl instead (see README.md). This script runs
# against the current model, so its output differs from the submitted figures; its "DESPOT" is the
# superseded planner (DespotPolicy in src/policies.jl) and its "MCDM" the paper's Myopic NPV policy.
using Plots
using Measures
using POMDPs
using Random
using ParticleFilters
using Printf
using SusMinEx

# ==================================================================================================
# EXPERIMENT 1: SINGLE REALIZATION ANALYSIS
# ==================================================================================================
#
# This experiment runs a single, detailed simulation trace for three different agents:
# 1. Random Policy (Baseline)
# 2. Hierarchical MCDM Policy (Heuristic)
# 3. DESPOT (Planning)
#
# The goal is to visualize the step-by-step decision making process of each agent in parallel,
# allowing for qualitative analysis of their behaviors in identical geological and economic conditions.
#
# ==================================================================================================

# --- CONFIGURATION ---

# Define the directory path for saving plots
print("Running Experiment 1: Single Realization Analysis... ")
save_dir = joinpath(@__DIR__, "..", "images", "experiment_1", "00")
mkpath(save_dir)  # ensure the directory exists

# Seed for reproducibility
# Selected seed produces a scenario with interesting price dynamics and competitive trade-offs.
seed = 731373 

# Helper to construct a fresh model per run (so each policy gets a reseeded internal RNG)
# This ensures all agents facing the exact same "True World" and "Initial Belief"
make_pomdp(seed::Int) = SusMinExPOMDP(rng=MersenneTwister(seed))

# Small helpers to keep the script DRY while preserving behavior
function simulate_policy(pomdp::SusMinExPOMDP, policy; seed::Int, num_particles::Int=100, max_steps::Int=30)
    rng = MersenneTwister(seed)
    p0 = initialstate(pomdp)
    s0 = rand(rng, p0)  # draw initial state with the run-local RNG for determinism
    b0 = ParticleCollection(support(p0))
    belief_updater = SusMinExUpdater(pomdp, num_particles, rng)

    hist = Any[]
    prices = Float64[]
    beliefs = Any[]
    for step in SusMinEx.stepthrough(pomdp, policy, belief_updater, b0, s0, max_steps, rng)
        push!(hist, step)
        push!(prices, step.s.ore_price_per_ton)
        if hasproperty(step, :b)
            push!(beliefs, step.b)
        end
    end
    return (; hist, beliefs, prices, s0, p0, b0)
end;

function print_initial_state(s::State)
    println("Initial state used in the simulation:")
    local nt = length(s.grade)
    for target in 1:nt
        println("  Target $(target):")
        println("    Grade: $(s.grade[target])")
        println("    Tonnage: $(s.tonnage[target])")
        println("    d_top: $(s.d_top[target])")
        println("    Sustainability Score: $(s.sustainability_score[target])")
        println("    Surface Mine Active: $(s.surface_mine_active[target])")
        println("    Underground Mine Active: $(s.underground_mine_active[target])")
        println("    Time Operated: $(s.time_operated[target])")
        println("    Investment Made Surface: $(s.investment_made_surface[target])")
        println("    Investment Made Underground: $(s.investment_made_underground[target])")
        println("    Explored: $(s.explored[target])")
    end
    println("  Ore Price per Ton: $(s.ore_price_per_ton)")
end;

# --- SETUP & INITIALIZATION ---

# Define per-run POMDPs and policies (each with its own seeded RNG)
println("Initializing Policies...")
pomdp_random = make_pomdp(seed)
random_policy = RandPolicy(pomdp_random; rng=MersenneTwister(seed))

pomdp_despot = make_pomdp(seed)
despot_policy = DespotPolicy(pomdp_despot, num_scenarios=50, max_depth=5, rng=MersenneTwister(seed))

pomdp_mcdm = make_pomdp(seed)
mcdm_policy = HierarchicalMCDMPolicy(pomdp_mcdm)

# --- SIMULATION ---

println("Starting Simulations...")
max_steps = 30
@time random_run = simulate_policy(pomdp_random, random_policy; seed=seed, max_steps=max_steps);
@time despot_run  = simulate_policy(pomdp_despot, despot_policy;  seed=seed, max_steps=max_steps);
@time mcdm_run    = simulate_policy(pomdp_mcdm, mcdm_policy;  seed=seed, max_steps=max_steps);

# Initial state from the random run (consistent with previous behavior)
initial_state = random_run.s0
print_initial_state(initial_state)

# --- VISUALIZATION ---

println("Generating Plots...")
# Parse and plot results for both policies
df_random = parse_hist(pomdp_random, random_run.hist)
df_despot = parse_hist(pomdp_despot, despot_run.hist)
df_mcdm   = parse_hist(pomdp_mcdm, mcdm_run.hist)

p_actions_random = plot_results(pomdp_random, df_random; policyname="Random Policy")
p_actions_despot = plot_results(pomdp_despot, df_despot; policyname="DESPOT Policy")
p_actions_mcdm   = plot_results(pomdp_mcdm, df_mcdm; policyname="MCDM Policy")

# Extract ore prices over time from both simulations
ore_prices_random = random_run.prices
ore_prices_despot = despot_run.prices
ore_prices_mcdm   = mcdm_run.prices
T = length(ore_prices_random)  # Total number of time steps

# Calculate incremental cash flows for both policies
incremental_cash_flows_random = calculate_incremental_cash_flow(pomdp_random, random_run.hist)
incremental_cash_flows_despot = calculate_incremental_cash_flow(pomdp_despot, despot_run.hist)
incremental_cash_flows_mcdm   = calculate_incremental_cash_flow(pomdp_mcdm, mcdm_run.hist)

# Plot incremental cash flow over time for both policies
p_cash_flow = plot(size=(800, 800),
    bar(1:T, incremental_cash_flows_random, label="Random Policy", alpha=0.5, color=:blue), 
    bar(1:T, incremental_cash_flows_despot, label="DESPOT Policy", alpha=0.5, color=:red),
    bar(1:T, incremental_cash_flows_mcdm, label="MCDM Policy", alpha=0.5, color=:green),
    #title="Cash Flow Comparison",
    xlabel="Time Step",
    ylabel="\$ Value (in Millions)",
    titlefont = 15,      # Font size for the title
    legendfont = 12,      # Font size for the legend
    legend=:outertopright
)

# Plot ore price over time
# p_ore_price = plot_ore_price(ore_prices_random; T=T)
# For now, reflect one scenario set (DESPOT) in the all-scenario plot input shape
p_all_prices = plot_all_price_functions([despot_run.prices]; T=max_steps)

# Plot Beta distribution of grade
initial_grade = [initial_state.grade[target] for target in 1:length(initial_state.grade)]

# Now you can call the modified plot function
p_grades = plot_grade_distributions(pomdp_random.grade_distributions, initial_grade)

# Display the plots
# display(p_cash_flow)
# display(p_actions_random)
# display(p_actions_despot)
# display(p_actions_mcdm)
# display(p_ore_price)
# display(p_all_prices)
# display(p_grades)

# Save plots to disk for later review
savefig(p_actions_random, joinpath(save_dir, "actions_random.png"))
savefig(p_actions_despot, joinpath(save_dir, "actions_despot.png"))
savefig(p_actions_mcdm, joinpath(save_dir, "actions_mcdm.png"))
savefig(p_cash_flow, joinpath(save_dir, "cash_flow_comparison.png"))
savefig(p_all_prices, joinpath(save_dir, "price_function.png"))
savefig(p_grades, joinpath(save_dir, "grade_distribution_targets.png"))

# Calculate and print total rewards for comparison
total_reward_random = sum(incremental_cash_flows_random)
total_reward_despot = sum(incremental_cash_flows_despot)
total_reward_mcdm   = sum(incremental_cash_flows_mcdm)
println("Total reward for Random Policy: $total_reward_random")
println("Total reward for DESPOT Policy: $total_reward_despot")
println("Total reward for MCDM Policy: $total_reward_mcdm")

# println("\n--- DESPOT Run Analysis ---")
# for (t, step) in enumerate(despot_run.hist)
#     println("Step $t: Action=$(step.a), Reward=$(step.r)")
#     println("  Active Surface: $(step.s.surface_mine_active)")
#     println("  Active Underground: $(step.s.underground_mine_active)")
#     println("  Tonnage: $(step.s.tonnage)")
# end

# random_hist[2].s


const EPS_ENT = 1e-12

get_particles(belief) = particles(belief);

function feature_values(particles, field::Symbol, site::Int)
    if isempty(particles)
        return Float64[]
    end
    return [getfield(s, field)[site] for s in particles]
end

function histogram_entropy(vals::Vector{Float64}; nbins::Int=20)
    n = length(vals)
    if n == 0
        return 0.0
    end
    lo = minimum(vals); hi = maximum(vals)
    if !(isfinite(lo) && isfinite(hi)) || hi - lo < 1e-12
        return 0.0
    end
    width = (hi - lo + EPS_ENT) / nbins
    counts = zeros(Float64, nbins)
    @inbounds for x in vals
        idx = Int(floor((x - lo) / width)) + 1
        idx = clamp(idx, 1, nbins)
        counts[idx] += 1
    end
    p = counts ./ sum(counts)
    return -sum(pi > 0 ? pi * log(pi + EPS_ENT) : 0.0 for pi in p)
end

function belief_entropy(belief; field::Symbol=:grade, site::Int=1, nbins::Int=20)
    parts = get_particles(belief)
    return histogram_entropy(feature_values(parts, field, site); nbins=nbins)
end

# Quick unit-style check: belief updates after an exploration observation
function quick_belief_update_check(; seed_base=0x1234, site::Int=1, field::Symbol=:grade)
    rng_local = MersenneTwister(UInt64(UInt128(seed_base) & UInt128(typemax(UInt64))))
    p = SusMinExPOMDP(rng=rng_local)
    updater = BootstrapFilter(p, 200; rng=rng_local)
    p0 = initialstate(p)
    s0 = rand(rng_local, p0)
    b0 = ParticleCollection(support(p0))
    a = SusMinEx.Action(Int(SusMinEx.EXPLORE1) + (site - 1))
    sp = rand(rng_local, transition(p, s0, a))
    o = rand(rng_local, observation(p, s0, a, sp))
    H0 = belief_entropy(b0; field=field, site=site)
    b1 = update(updater, b0, a, o)
    H1 = belief_entropy(b1; field=field, site=site)
    changed = abs(H1 - H0) > 1e-8
    @printf("Belief update check (site=%d, field=%s): H0=%.6f -> H1=%.6f | changed=%s\n", site, String(field), H0, H1, string(changed))
    return changed
end

# Entropy over time for first scenario of each policy (grade of site 1)
function entropy_over_time(hist; site::Int=1, field::Symbol=:grade, nbins::Int=20)
    ent = Float64[]
    for step in hist
        if hasproperty(step, :b)
            push!(ent, belief_entropy(step.b; field=field, site=site, nbins=nbins))
        else
            push!(ent, NaN)
        end
    end
    return ent
end

# Prefer captured beliefs when present; otherwise fall back to entropy from hist
function entropy_series_from_run(run; site::Int=1, field::Symbol=:grade, nbins::Int=20)
    if hasproperty(run, :beliefs) && !isempty(getfield(run, :beliefs))
        return [belief_entropy(b; field=field, site=site, nbins=nbins) for b in getfield(run, :beliefs)]
    else
        return entropy_over_time(getfield(run, :hist); site=site, field=field, nbins=nbins)
    end
end

# Run quick check and log
_ = quick_belief_update_check()

# Entropy over time for all targets and save plots
for target in 1:5
    # Avoid soft-scope warnings in global/REPL by declaring loop-local variables
    local check_site_number, ent_despot, ent_random, ent_mcdm, p_ent
    check_site_number = target
    ent_despot = entropy_series_from_run(despot_run; site=check_site_number, field=:grade)
    ent_random = entropy_series_from_run(random_run; site=check_site_number, field=:grade)
    ent_mcdm   = entropy_series_from_run(mcdm_run; site=check_site_number, field=:grade)
    p_ent = plot(1:length(ent_despot), ent_despot, label="DESPOT", lw=2, color=:red,
             title="Belief entropy over time (site $check_site_number grade)", xlabel="Time Step", ylabel="Entropy (hist-based)")
    plot!(p_ent, 1:length(ent_random), ent_random, label="Random", lw=2, color=:blue)
    plot!(p_ent, 1:length(ent_mcdm), ent_mcdm, label="MCDM Policy", lw=2, color=:green)
    savefig(p_ent, joinpath(save_dir, "belief_entropy_site_$check_site_number.png"))
end









