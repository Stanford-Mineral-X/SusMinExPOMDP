# NOTE: script of the submitted version of the paper, kept for reference. The revised paper uses
# scripts/run_campaign.jl and scripts/plot_campaigns.jl instead (see README.md). This script runs
# against the current model, so its output differs from the submitted figures; its "DESPOT" is the
# superseded planner (DespotPolicy in src/policies.jl) and its "MCDM" the paper's Myopic NPV policy.
using Plots
using Measures
using POMDPs
using DataFrames
using Random
using Statistics
using ParticleFilters
using SusMinEx
using Printf
using JLD2
using Dates

# ==================================================================================================
# EXPERIMENT 2: POLICY COMPARISON
# ==================================================================================================
#
# This experiment compares the performance of two different policies:
# 1. DESPOT (Online Planning): Uses a particle filter and tree search to maximize long-term value.
# 2. Hierarchical MCDM Policy: Calculates the immediate Net Present Value of actions and chooses the best one.
#
# The goal is to demonstrate that DESPOT outperforms the baselines in a complex environment 
# with geological uncertainty, price volatility, and sustainability constraints.
#
# ==================================================================================================

# --- CONFIGURATION ---

# 1. Simulation Settings
NUM_REALIZATIONS = 20       # Number of full simulation runs per policy
MAX_STEPS = 30              # Duration of each simulation in years
NUM_PARTICLES = 20          # Number of particles for belief state representation
SEED = 791179               # Random seed for reproducibility

# 2. Solver Settings
DESPOT_SCENARIOS = 30       # Number of scenarios for DESPOT
DESPOT_DEPTH = 5            # Search depth for DESPOT

# 3. Output Settings
SAVE_DIR_NAME = "experiment_2"
SUB_DIR_NAME = "00"

# 4. Scenario Parameters (From Experiment 3)
# GRADE_HIGH = 0.015          # 1.5% Copper (Bonanza)
# GRADE_LOW = 0.007           # 0.7% Copper (The Trap)
# TRUE_GRADE = GRADE_LOW      # The reality for this simulation 
INITIAL_PRICE = 0.009       # $9k/ton (High price fuels the temptation)
PRICE_GROWTH = 0.066        # 6.6% growth (Prevent market rescue)
PRICE_VOLATILITY = 0.10     # 10.0% volatility (Kill the "Option to Wait")

# 5. Costs & Physics
COST_EXPLORE = 5.0          # $5M per exploration
SIGMA_GRADE_SCHEDULE = [0.010, 0.005, 0.0025] # 1st: Noisy (1.0%), 2nd: Precise (0.5%), 3rd: Very Precise (0.25%)

# 6. Sustainability Parameters
COST_SUST_OPERATE_SURFACE = 0.5         # Base annual sust cost (Surface)
COST_SUST_PENALTY_SCALING = 0.5         # Penalty per unit of negative score
COST_SUST_WARNING = 400.0               # Penalty for hitting warning zone 
COST_SUST_CATASTROPHE = 800.0           # Penalty for hitting critical zone

# ---------------------

# Define the directory path for saving plots
save_dir = joinpath(@__DIR__, "..", "images", SAVE_DIR_NAME, SUB_DIR_NAME)
mkpath(save_dir)
println("Results will be saved to: $save_dir")

# Set random seed
rng = MersenneTwister(SEED)
Random.seed!(SEED)

# Initialize arrays for storing results
all_scenario_prices = []                    # price trajectories (collected for DESPOT model only)
despot_all_hist = []                        # histories for DESPOT policy
mcdm_all_hist = []                        # histories for MCDM Policy

# Define Common Parameters
common_params = (
    initial_ore_price_per_ton=INITIAL_PRICE, 
    ore_price_mean_growth=PRICE_GROWTH, 
    ore_price_volatility=PRICE_VOLATILITY,
    cost_explore=COST_EXPLORE, 
    σ_grade_schedule=SIGMA_GRADE_SCHEDULE,
    cost_sust_operate_surface=COST_SUST_OPERATE_SURFACE,
    cost_sust_penalty_scaling_surface=COST_SUST_PENALTY_SCALING,
    cost_sust_warning_penalty=COST_SUST_WARNING,
    cost_sust_catastrophe_penalty=COST_SUST_CATASTROPHE
)

# Define separate POMDP models per policy so internal RNG consumption (e.g. GBM draws) is isolated
pomdp_despot  = SusMinExPOMDP(; rng=MersenneTwister(SEED), common_params...)
pomdp_mcdm    = SusMinExPOMDP(; rng=MersenneTwister(SEED), common_params...)

# Define policies (each bound to its own model/RNG context)
println("Initializing Policies...")
despot_policy = DespotPolicy(pomdp_despot, num_scenarios=DESPOT_SCENARIOS, max_depth=DESPOT_DEPTH, rng=MersenneTwister(SEED))
mcdm_policy   = HierarchicalMCDMPolicy(pomdp_mcdm)

# Function to initialize the state and belief for each scenario
function initialize_scenario(pomdp::SusMinExPOMDP, num_particles, seed)
    rng = MersenneTwister(seed)
    # Reseed the POMDP model's internal RNG to ensure consistent geology generation
    # This is critical because initialstate(pomdp) uses pomdp.rng
    Random.seed!(pomdp.rng, seed)
    
    # Use SusMinExUpdater: per-target particle filter with fully observed price, budget and status
    belief_updater = SusMinExUpdater(pomdp, num_particles, rng)
    
    p0 = initialstate(pomdp)
    s0 = rand(rng, p0)
    b0 = ParticleCollection(support(p0))
    
    # Debug: Check initial belief variance
    grades = [s.grade[1] for s in particles(b0)]
    if std(grades) < 1e-6
        println("WARNING: Initial belief for grade[1] is degenerate! Std: $(std(grades))")
    end
    
    return s0, b0, belief_updater, rng
end;

# Helper: run many realizations for a policy (optionally collect prices)
function simulate_realizations(pomdp::SusMinExPOMDP, policy; num_realizations::Int, num_particles::Int, max_steps::Int, seed_base::Integer, collect_prices::Bool=false)
    all_hist = Vector{Any}()
    all_prices = collect_prices ? Vector{Vector{Float64}}() : nothing
    for scenario in 1:num_realizations
        println("  Running Realization $scenario / $num_realizations...")
        # Simple integer seed derivation
        local_seed = seed_base + scenario
        s0, b0, belief_updater, rng_scenario = initialize_scenario(pomdp, num_particles, local_seed)
        scenario_hist = collect(SusMinEx.stepthrough(pomdp, policy, belief_updater, b0, s0, max_steps, rng_scenario))
        push!(all_hist, scenario_hist)
        if collect_prices
            scenario_prices = [step.s.ore_price_per_ton for step in scenario_hist]
            push!(all_prices, scenario_prices)
        end
    end
    return all_hist, all_prices
end;

println("Starting Simulations...")

# Simulate DESPOT
println("\n--- Simulating DESPOT ---")
@time despot_all_hist, all_scenario_prices = simulate_realizations(pomdp_despot, despot_policy;
    num_realizations=NUM_REALIZATIONS, num_particles=NUM_PARTICLES, max_steps=MAX_STEPS, seed_base=SEED, collect_prices=true);

# Simulate Hierarchical MCDM Policy baseline
println("\n--- Simulating Hierarchical MCDM ---")
@time mcdm_all_hist, _ = simulate_realizations(pomdp_mcdm, mcdm_policy;
    num_realizations=NUM_REALIZATIONS, num_particles=NUM_PARTICLES, max_steps=MAX_STEPS, seed_base=SEED, collect_prices=false);

# Function to parse history and extract relevant data
total_rewards_despot = [sum(step.r for step in hist) for hist in despot_all_hist]
total_rewards_mcdm = [sum(step.r for step in hist) for hist in mcdm_all_hist]

# Plot ore price over time
p_all_prices = plot_all_price_functions(all_scenario_prices; T=MAX_STEPS)
savefig(p_all_prices, joinpath(save_dir, "price_function.png"))

# Plot cumulative cash flow
cum_cash_flow(policy_hist) = [cumsum(step.r for step in hist) for hist in policy_hist]

cum_cash_despot = cum_cash_flow(despot_all_hist)
cum_cash_mcdm   = cum_cash_flow(mcdm_all_hist)

mean_despot = mean(reduce(hcat, cum_cash_despot), dims=2)
mean_mcdm   = mean(reduce(hcat, cum_cash_mcdm), dims=2)

std_despot = std(reduce(hcat, cum_cash_despot), dims=2)
std_mcdm   = std(reduce(hcat, cum_cash_mcdm), dims=2)

# Combined cumulative cash flow plot
p_cum_cash = plot(1:MAX_STEPS, vec(mean_despot), ribbon=vec(std_despot), label="DESPOT", color=:red, 
    title="Average Cumulative Cash Flow ±1σ", xlabel="Time Step", ylabel="Cumulative Cash Flow (Millions of \$)"
)
plot!(p_cum_cash, 1:MAX_STEPS, vec(mean_mcdm), ribbon=vec(std_mcdm), label="MCDM", color=:green)
display(p_cum_cash)
savefig(p_cum_cash, joinpath(save_dir, "cumulative_cash_flow.png"))


## -- Sustainability Cost for each policy -- ##

function calculate_sustainability_cost(p::SusMinExPOMDP, s::State, a::Action)
    cost = 0.0
    
    # Action-based sustainability costs
    # Using integer values of Action enum to avoid scope issues with SusMinEx.EXPLORE1 etc.
    # EXPLORE: 1-5, INVEST_SURFACE: 6-10, INVEST_UNDERGROUND: 11-15, RESTORE: 16-20
    a_int = Int(a)
    
    if 1 <= a_int <= 5 # EXPLORE
        cost += p.cost_sust_explore
    elseif 6 <= a_int <= 10 # INVEST_SURFACE
        cost += p.cost_sust_invest_surface
    elseif 11 <= a_int <= 15 # INVEST_UNDERGROUND
        cost += p.cost_sust_invest_underground
    elseif 16 <= a_int <= 20 # RESTORE
        # Restoration gives a +10 benefit in the reward function.
        # We treat it as a negative cost (benefit) here to be consistent with "net impact".
        cost -= p.value_sust_restoration 
    end

    # Operational sustainability costs
    for i in 1:p.num_targets
        if s.surface_mine_active[i]
            current_score_penalty = abs(s.sustainability_score[i]) * p.cost_sust_penalty_scaling_surface
            cost += (p.cost_sust_operate_surface + current_score_penalty)
        elseif s.underground_mine_active[i]
            current_score_penalty = abs(s.sustainability_score[i]) * p.cost_sust_penalty_scaling_underground
            cost += (p.cost_sust_operate_underground + current_score_penalty)
        end
        
        # Catastrophe/Warning penalties
        if s.sustainability_score[i] <= p.threshold_sust_warning && s.sustainability_score[i] > p.threshold_sust_critical
             cost += p.cost_sust_warning_penalty # Warning penalty
        end

        if s.sustainability_score[i] <= p.threshold_sust_critical
            cost += p.cost_sust_catastrophe_penalty
            break 
        end
    end
    
    return cost
end

# Calculate sustainability costs for each policy
sus_cost_despot = [[calculate_sustainability_cost(pomdp_despot, step.s, step.a) for step in hist] for hist in despot_all_hist]
sus_cost_mcdm   = [[calculate_sustainability_cost(pomdp_mcdm, step.s, step.a) for step in hist] for hist in mcdm_all_hist]

# Compute mean and std
mean_sus_cost_despot = mean(reduce(hcat, sus_cost_despot), dims=2)
std_sus_cost_despot = std(reduce(hcat, sus_cost_despot), dims=2)

mean_sus_cost_mcdm = mean(reduce(hcat, sus_cost_mcdm), dims=2)
std_sus_cost_mcdm  = std(reduce(hcat, sus_cost_mcdm), dims=2)

# Plot
p_sus_cost = plot(1:MAX_STEPS, vec(mean_sus_cost_despot), ribbon=vec(std_sus_cost_despot), label="DESPOT", color=:red,
    title="Average Sustainability Cost ±1σ", xlabel="Time Step", ylabel="Sustainability Cost (Millions of \$)"
)
plot!(p_sus_cost, 1:MAX_STEPS, vec(mean_sus_cost_mcdm), ribbon=vec(std_sus_cost_mcdm), label="MCDM", color=:green)

display(p_sus_cost)
savefig(p_sus_cost, joinpath(save_dir, "sustainability_cost.png"))



# Function for action timing distribution
function action_timing(policy_hist, action_type::Vector{Action})
    timings = []
    for hist in policy_hist
        for step in hist
            if step.a in action_type
                push!(timings, step.t)
            end
        end
    end
    return timings
end

# Cumulative distribution function (CDF) for rewards
sorted_rewards_despot = sort(total_rewards_despot)
sorted_rewards_mcdm   = sort(total_rewards_mcdm)

cdf_despot = (1:length(sorted_rewards_despot)) ./ length(sorted_rewards_despot)
cdf_mcdm   = (1:length(sorted_rewards_mcdm)) ./ length(sorted_rewards_mcdm)

plot(sorted_rewards_despot, cdf_despot, label="DESPOT", lw=2, color=:red, xlabel="Total Reward", ylabel="CDF", title="CDF of Total Rewards", legend=:bottomright)
plot!(sorted_rewards_mcdm, cdf_mcdm, label="MCDM", lw=2, color=:green)
savefig(joinpath(save_dir, "total_rewards_cdf.png"))



# Statistical summary 
summary_df = DataFrame(
    Policy = ["DESPOT", "MCDM"],
    Mean_Total_Reward = [mean(total_rewards_despot), mean(total_rewards_mcdm)],
    Std_Total_Reward = [std(total_rewards_despot), std(total_rewards_mcdm)],
    Median_Total_Reward = [median(total_rewards_despot), median(total_rewards_mcdm)]
)

# ================= Belief/Observation verifications and logs =================
# Utilities to access particles and compute entropy on a scalar feature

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
        push!(ent, belief_entropy(step.b; field=field, site=site, nbins=nbins))
    end
    return ent
end

# Run quick check and log
_ = quick_belief_update_check()

if !isempty(despot_all_hist)
    ent_despot = entropy_over_time(despot_all_hist[1]; site=1, field=:grade)
    ent_mcdm   = isempty(mcdm_all_hist) ? Float64[] : entropy_over_time(mcdm_all_hist[1]; site=1, field=:grade)
    p_ent = plot(1:length(ent_despot), ent_despot, label="DESPOT", lw=2, color=:red,
                 title="Belief entropy over time (site 1 grade)", xlabel="Time Step", ylabel="Entropy (hist-based)")
    if !isempty(ent_mcdm)
        plot!(p_ent, 1:length(ent_mcdm), ent_mcdm, label="MCDM", lw=2, color=:green)
    end
    savefig(p_ent, joinpath(save_dir, "belief_entropy_site1_grade.png"))
end



# ... existing code ...

# Save all results to a single file
results_path = joinpath(save_dir, "simulation_results.jld2")
jldsave(results_path; 
    despot_all_hist, 
    mcdm_all_hist,
    all_scenario_prices,
    seed=SEED,
    num_realizations=NUM_REALIZATIONS
)
println("Simulation results saved to: $results_path")







