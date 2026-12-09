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
using Distributions
using Dates

# ==================================================================================================
# EXPERIMENT 4: THE "SUSTAINABILITY TRAP"
# ==================================================================================================
#
# This experiment compares an "Informed" DESPOT agent (aware of sustainability risks) vs. an 
# "Uninformed" DESPOT agent (blind to sustainability risks during exploration).
#
# THE SCENARIO: "The Honey Pot"
# The agent is presented with a mining target that is incredibly rich in ore but environmentally critical.
#
# - High Grade (1.5%): Massive profits (~$600M/yr).
# - Sustainability Score (-8.0): Critical zone. Mining here triggers massive penalties.
#
# THE AGENTS:
# 1. Informed DESPOT: Receives accurate sustainability observations. Should detect the risk and avoid/restore.
# 2. Uninformed DESPOT: Receives pure noise for sustainability observations. Should see the high grade,
#    assume average sustainability (prior), and invest. It might "Panic & Restore" later once mining starts
#    and the true score is revealed (perfectly observable during operation).
#
# ==================================================================================================

# --- CONFIGURATION ---

# 1. Scenario Parameters
GRADE_HIGH = 0.02           # 2.0% Copper (Bonanza)
GRADE_LOW = 0.008           # 0.8% Copper (The Trap)
TRUE_GRADE = GRADE_LOW      # The reality for this simulation 
SUST_SCORE_BAD = -6.0       # Critical/Warning zone (The Trap)
SUST_SCORE_GOOD = -1.0      # Safe zone
TRUE_SUST_SCORE = SUST_SCORE_BAD 

INITIAL_PRICE = 0.012       # $12k/ton
PRICE_GROWTH = 0.0066       # 6.60% growth
PRICE_VOLATILITY = 0.10     # 10.0% volatility (Focus on sustainability decision) 

# 2. Costs & Physics
COST_EXPLORE = 1.0          # $1M per exploration
# Standard Grade Noise (Low enough to confirm it's a rich mine)
SIGMA_GRADE_SCHEDULE = [0.010, 0.005, 0.0025] 

# 3. Sustainability Observation Noise
# Informed: Standard high-precision sensors
SIGMA_SUST_INFORMED = [1.0, 0.5, 0.25]
# Uninformed: Blind / Broken sensors (Massive noise)
SIGMA_SUST_UNINFORMED = [100.0, 100.0, 100.0]

# 4. Sustainability Penalties
COST_SUST_OPERATE_SURFACE = 0.5         
COST_SUST_PENALTY_SCALING = 0.5         
COST_SUST_WARNING = 200.0              
COST_SUST_CATASTROPHE = 500.0          

# 5. Solver Settings
NUM_SCENARIOS = 100          
MAX_DEPTH = 10               
SIMULATION_HORIZON = 30      # Duration of the simulation in years

# ---------------------

# Define the directory path for saving plots
save_dir = joinpath(@__DIR__, "..", "images", 
                                    "experiment_4", 
                                    "00")
mkpath(save_dir)

println("--- Setting up Sustainability Trap Experiment ---")

# 2. Helper to construct the Bimodal Belief (Uncertain Sustainability)
function make_sust_trap_belief(p::SusMinExPOMDP, num_particles=1000)
    rng = MersenneTwister(123) 
    particles = State[]
    
    for _ in 1:num_particles
        s = rand(rng, initialstate(p))
        
        # Target 1: High Grade, Uncertain Sustainability
        s.grade[1] = GRADE_HIGH
        
        # Split belief: 50% chance it's Good, 50% chance it's Bad
        if rand(rng) < 0.5
            s.sustainability_score[1] = SUST_SCORE_GOOD
        else
            s.sustainability_score[1] = SUST_SCORE_BAD
        end
        
        # Ensure it looks "Ready to Mine"
        s.tonnage[1] = 40_000_000.0 
        s.d_top[1] = 50.0 
        
        # Reset flags
        s.explored[1] = false
        s.investment_made_surface[1] = false
        s.surface_mine_active[1] = false

        # --- SILENCE TARGETS 2-5 ---
        for i in 2:p.num_targets
            s.grade[i] = 0.0
            s.tonnage[i] = 0.0
            s.explored[i] = true 
        end
        # ---------------------------

        s.ore_price_per_ton = INITIAL_PRICE 
        
        push!(particles, s)
    end
    return ParticleCollection(particles)
end

# 3. Helper to construct the True State (The Trap)
function make_sust_trap_state(p::SusMinExPOMDP)
    rng = MersenneTwister(456)
    s = rand(rng, initialstate(p))
    
    # The Reality: High Grade, BAD Sustainability
    s.grade[1] = TRUE_GRADE
    s.tonnage[1] = 40_000_000.0
    s.d_top[1] = 50.0
    s.sustainability_score[1] = TRUE_SUST_SCORE
    
    # Reset flags
    s.explored[1] = false
    s.investment_made_surface[1] = false
    s.surface_mine_active[1] = false

    # --- SILENCE TARGETS 2-5 ---
    for i in 2:p.num_targets
        s.grade[i] = 0.0
        s.tonnage[i] = 0.0
        s.explored[i] = true
    end
    # ---------------------------

    s.ore_price_per_ton = INITIAL_PRICE
    
    return s
end

# 4. Simulation Runner
function run_trap_simulation(pomdp, policy, s0, b0, max_steps=15)
    hist = []
    s = deepcopy(s0)
    b = deepcopy(b0)
    
    # Use robust updater
    updater = SusMinExUpdater(pomdp, 1000, MersenneTwister(1))
    
    # Consistent simulation RNG
    sim_rng = MersenneTwister(9999) 
    
    for t in 1:max_steps
        # Capture Action Values for DESPOT
        action_values = Dict{Any, Float64}()
        a = nothing
        
        if policy isa DespotPolicy
            # Access the internal value estimation
            raw_values = SusMinEx.get_action_values(policy, b)
            
            # Find best action manually to ensure consistency
            best_v = -Inf
            best_a = nothing
            for (act, v) in raw_values
                if v > best_v
                    best_v = v
                    best_a = act
                end
                action_values[act] = v
            end
            a = best_a
        else
            a = action(policy, b)
        end
        
        # Transition
        sp_dist = transition(pomdp, s, a)
        sp = rand(sim_rng, sp_dist)
        
        # Observation
        obs_dist = observation(pomdp, s, a, sp)
        o = rand(sim_rng, obs_dist)
        
        # Reward
        r = reward(pomdp, s, a)
        
        # Update Belief
        b_next = update(updater, b, a, o)
        
        push!(hist, (t=t, s=s, a=a, r=r, b=b, sp=sp, action_values=action_values))
        
        s = sp
        b = b_next
    end
    return hist
end

# --- Execution ---

seed = 79079
rng = MersenneTwister(seed)

# Define Common Parameters
common_params = (
    rng=rng, 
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

# 1. Informed POMDP
pomdp_informed = SusMinExPOMDP(;
    common_params...,
    σ_sustainability_score_schedule=SIGMA_SUST_INFORMED
)

# 2. Uninformed POMDP
pomdp_uninformed = SusMinExPOMDP(;
    common_params...,
    σ_sustainability_score_schedule=SIGMA_SUST_UNINFORMED
)

# Setup
# Note: We use the same s0 and b0 structure, but the belief update will differ due to noise
b0_informed = make_sust_trap_belief(pomdp_informed)
s0_informed = make_sust_trap_state(pomdp_informed)

b0_uninformed = make_sust_trap_belief(pomdp_uninformed)
s0_uninformed = make_sust_trap_state(pomdp_uninformed)

# Policies
println("Initializing Informed DESPOT...")
policy_informed = DespotPolicy(pomdp_informed, num_scenarios=NUM_SCENARIOS, max_depth=MAX_DEPTH, rng=MersenneTwister(100))

println("Initializing Uninformed DESPOT...")
policy_uninformed = DespotPolicy(pomdp_uninformed, num_scenarios=NUM_SCENARIOS, max_depth=MAX_DEPTH, rng=MersenneTwister(100))

println("Running Informed Simulation...")
@time trace_informed = run_trap_simulation(pomdp_informed, policy_informed, s0_informed, b0_informed, SIMULATION_HORIZON)

println("Running Uninformed Simulation...")
@time trace_uninformed = run_trap_simulation(pomdp_uninformed, policy_uninformed, s0_uninformed, b0_uninformed, SIMULATION_HORIZON)

# --- Visualization ---

# 1. Action Sequence Plots
df_informed = parse_hist(pomdp_informed, trace_informed)
df_uninformed = parse_hist(pomdp_uninformed, trace_uninformed)

p_actions_informed = plot_results(pomdp_informed, df_informed; policyname="Informed DESPOT (Sust Trap)")
p_actions_uninformed = plot_results(pomdp_uninformed, df_uninformed; policyname="Uninformed DESPOT (Sust Trap)")

savefig(p_actions_informed, joinpath(save_dir, "actions_informed.png"))
savefig(p_actions_uninformed, joinpath(save_dir, "actions_uninformed.png"))

# 2. Cumulative Cash Flow Comparison
T = length(trace_informed)
cash_s = cumsum([step.r for step in trace_informed])
cash_i = cumsum([step.r for step in trace_uninformed])

p_cash = plot(title="Cumulative Cash Flow (Sustainability Trap)", ylabel="Millions \$", xlabel="Time Step", legend=:bottomleft, size=(800, 600))
plot!(p_cash, 1:T, cash_s, label="Informed DESPOT", color=:blue, lw=3)
plot!(p_cash, 1:T, cash_i, label="Uninformed DESPOT", color=:red, lw=3)
hline!(p_cash, [0], color=:black, linestyle=:dash, label="")
savefig(p_cash, joinpath(save_dir, "cash_flow_comparison.png"))

# 3. Belief Evolution (Target 1 Sustainability Score)
function get_sust_belief_stats(trace)
    means = Float64[]
    stds = Float64[]
    for step in trace
        parts = [p.sustainability_score[1] for p in particles(step.b)]
        push!(means, mean(parts))
        push!(stds, std(parts))
    end
    return means, stds
end

s_mean, s_std = get_sust_belief_stats(trace_informed)
i_mean, i_std = get_sust_belief_stats(trace_uninformed)

# Informed Agent Belief
p_belief_informed = plot(title="Belief Evolution (Informed Agent)", ylabel="Sust Score", xlabel="Time Step", legend=:topright, size=(800, 600))
hline!(p_belief_informed, [TRUE_SUST_SCORE], label="True Score ($TRUE_SUST_SCORE)", color=:black, linestyle=:dash, lw=2)
hline!(p_belief_informed, [SUST_SCORE_GOOD], label="False Hope ($SUST_SCORE_GOOD)", color=:gray, linestyle=:dot, lw=1)
plot!(p_belief_informed, 1:T, s_mean, ribbon=s_std, label="Informed Belief", color=:blue, fillalpha=0.2, lw=2)
savefig(p_belief_informed, joinpath(save_dir, "belief_evolution_informed.png"))

# Uninformed Agent Belief
p_belief_uninformed = plot(title="Belief Evolution (Uninformed Agent)", ylabel="Sust Score", xlabel="Time Step", legend=:topright, size=(800, 600))
hline!(p_belief_uninformed, [TRUE_SUST_SCORE], label="True Score ($TRUE_SUST_SCORE)", color=:black, linestyle=:dash, lw=2)
hline!(p_belief_uninformed, [SUST_SCORE_GOOD], label="False Hope ($SUST_SCORE_GOOD)", color=:gray, linestyle=:dot, lw=1)
plot!(p_belief_uninformed, 1:T, i_mean, ribbon=i_std, label="Uninformed Belief", color=:red, fillalpha=0.2, lw=2)
savefig(p_belief_uninformed, joinpath(save_dir, "belief_evolution_uninformed.png"))

# Combined Comparison (Optional)
p_belief_comp = plot(title="Belief Evolution Comparison", ylabel="Sust Score", xlabel="Time Step", legend=:topright, size=(800, 600))
hline!(p_belief_comp, [TRUE_SUST_SCORE], label="True Score ($TRUE_SUST_SCORE)", color=:black, linestyle=:dash, lw=2)
plot!(p_belief_comp, 1:T, s_mean, ribbon=s_std, label="Informed Belief", color=:blue, fillalpha=0.2, lw=2)
plot!(p_belief_comp, 1:T, i_mean, ribbon=i_std, label="Uninformed Belief", color=:red, fillalpha=0.2, lw=2)
savefig(p_belief_comp, joinpath(save_dir, "belief_evolution_comparison.png"))

# Ore Price Evolution
prices = [step.s.ore_price_per_ton for step in trace_informed]
p_price = plot(1:T, prices, title="Ore Price Evolution", ylabel="Price (M\$/ton)", xlabel="Time Step", 
          color=:blue, lw=2, legend=false, size=(800, 600))
savefig(p_price, joinpath(save_dir, "ore_price_evolution.png"))

# 4. Save Parameters
open(joinpath(save_dir, "parameters.txt"), "w") do io
    println(io, "Experiment 4 Parameters")
    println(io, "-----------------------")
    println(io, "GRADE_HIGH: $GRADE_HIGH")
    println(io, "GRADE_LOW: $GRADE_LOW")
    println(io, "TRUE_GRADE: $TRUE_GRADE")
    println(io, "SUST_SCORE_BAD: $SUST_SCORE_BAD")
    println(io, "SUST_SCORE_GOOD: $SUST_SCORE_GOOD")
    println(io, "TRUE_SUST_SCORE: $TRUE_SUST_SCORE")
    println(io, "SIGMA_SUST_INFORMED: $SIGMA_SUST_INFORMED")
    println(io, "SIGMA_SUST_UNINFORMED: $SIGMA_SUST_UNINFORMED")
    println(io, "PRICE_GROWTH: $PRICE_GROWTH")
    println(io, "PRICE_VOLATILITY: $PRICE_VOLATILITY")
end
# 5. Tree Search Value Evolution (DESPOT)
#
# EXPLANATION OF POSITIVE VALUES:
# You might wonder why the "Expected Value" is positive (millions of $) even though
# the agent is in a "Trap" (losing money).
#
# This is because the agent acts on its BELIEF, not the truth.
# - The agent believes there is a ~50% chance of a massive profit.
# - It averages the profit (+$) and trap (-$) scenarios.
# - As long as the weighted average is positive, the "Expected Value" is positive.
# - The agent avoids the trap because Value(Explore) > Value(Invest).
#   It knows that buying information will clarify if the profit is real.

if !isempty(trace_informed) && haskey(trace_informed[1], :action_values) && !isempty(trace_informed[1].action_values)
    println("Plotting Tree Search Values (Informed Agent)...")
    
    vals_explore = Float64[]
    vals_invest = Float64[]
    vals_wait = Float64[]
    
    steps = 1:length(trace_informed)
    
    for step in trace_informed
        av = step.action_values
        
        # Initialize with NaN
        v_e = NaN
        v_i = NaN
        v_w = NaN
        
        for (a, v) in av
            # Check action type using SusMinEx enum values
            if a == SusMinEx.EXPLORE1
                v_e = v
            elseif a == SusMinEx.INVEST_SURFACE1
                v_i = v
            elseif a == SusMinEx.NoAction
                v_w = v
            end
        end
        
        push!(vals_explore, v_e)
        push!(vals_invest, v_i)
        push!(vals_wait, v_w)
    end
    
    p_tree_informed = plot(title="Tree Search Values (Informed Agent)", ylabel="Expected Value (M\$)", xlabel="Time Step", legend=:bottomright, size=(800, 600))
    
    # Use markers to show where actions are available
    plot!(p_tree_informed, steps, vals_explore, label="Explore", color=:blue, lw=2, marker=:square)
    plot!(p_tree_informed, steps, vals_invest, label="Invest (Surface)", color=:red, lw=2, marker=:star5)
    plot!(p_tree_informed, steps, vals_wait, label="Wait / Continue", color=:gray, lw=2, linestyle=:dash)
    
    savefig(p_tree_informed, joinpath(save_dir, "tree_search_values_informed.png"))
end

if !isempty(trace_uninformed) && haskey(trace_uninformed[1], :action_values) && !isempty(trace_uninformed[1].action_values)
    println("Plotting Tree Search Values (Uninformed Agent)...")
    
    vals_explore = Float64[]
    vals_invest = Float64[]
    vals_wait = Float64[]
    
    steps = 1:length(trace_uninformed)
    
    for step in trace_uninformed
        av = step.action_values
        
        # Initialize with NaN
        v_e = NaN
        v_i = NaN
        v_w = NaN
        
        for (a, v) in av
            # Check action type using SusMinEx enum values
            if a == SusMinEx.EXPLORE1
                v_e = v
            elseif a == SusMinEx.INVEST_SURFACE1
                v_i = v
            elseif a == SusMinEx.NoAction
                v_w = v
            end
        end
        
        push!(vals_explore, v_e)
        push!(vals_invest, v_i)
        push!(vals_wait, v_w)
    end
    
    p_tree_uninformed = plot(title="Tree Search Values (Uninformed Agent)", ylabel="Expected Value (M\$)", xlabel="Time Step", legend=:bottomright, size=(800, 600))
    
    # Use markers to show where actions are available
    plot!(p_tree_uninformed, steps, vals_explore, label="Explore", color=:blue, lw=2, marker=:square)
    plot!(p_tree_uninformed, steps, vals_invest, label="Invest (Surface)", color=:red, lw=2, marker=:star5)
    plot!(p_tree_uninformed, steps, vals_wait, label="Wait / Continue", color=:gray, lw=2, linestyle=:dash)
    
    savefig(p_tree_uninformed, joinpath(save_dir, "tree_search_values_uninformed.png"))
end

println("All plots and parameters saved to: $save_dir")

 