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
# EXPERIMENT 3: THE "NPV TRAP"
# ==================================================================================================
#
# This experiment demonstrates the Value of Information (VoI) in a high-stakes mining scenario.
#
# THE SCENARIO:
# The agent is presented with a mining target that looks incredibly promising ("Bonanza") but has
# a hidden risk of being a financial disaster ("Trap").
#
# - High Grade (1.5%): Massive profits (~$600M/yr).
# - Low Grade (0.2%): Massive losses (~$25M/yr).
# - Initial Price: High ($12k/ton), making the gamble very attractive.
# - Sensor Noise: The first exploration is noisy (2.0% std dev), making it hard to distinguish
#   between the High and Low grade cases.
#
# THE TRAP:
# A Hierarchical MCDM agent, seeing the high potential upside and ignoring the risk, will likely invest
# immediately after one noisy positive signal. If the true grade is low, it gets trapped in a
# losing mine.
#
# THE SOLUTION (DESPOT):
# A sophisticated agent (DESPOT) should recognize that the uncertainty is too high. It should
# choose to EXPLORE AGAIN (paying a small cost of $1M) to get a more precise measurement
# before committing to the massive capital investment ($300M+).
#
# ==================================================================================================

# --- CONFIGURATION ---

# 1. Scenario Parameters
GRADE_HIGH = 0.015          # 1.5% Copper (Bonanza)
GRADE_LOW = 0.004           # 0.4% Copper (The Trap)
TRUE_GRADE = GRADE_LOW      # The reality for this simulation 
INITIAL_PRICE = 0.012       # $12k/ton (High price fuels the temptation)
PRICE_GROWTH = 0.033          # 3.3% growth (Prevent market rescue)
PRICE_VOLATILITY = 0.05      # 5.0% volatility (Kill the "Option to Wait")

# 2. Costs & Physics
COST_EXPLORE = 1.0          # $1M per exploration (Cheap insurance)
SIGMA_GRADE_SCHEDULE = [0.010, 0.005, 0.0025] # 1st: Noisy (1.0%), 2nd: Precise (0.5%), 3rd: Very Precise (0.25%)

# 3. Sustainability Parameters (Experiment with these!)
COST_SUST_OPERATE_SURFACE = 0.5         # Base annual sust cost (Surface)
COST_SUST_PENALTY_SCALING = 0.5         # Penalty per unit of negative score
COST_SUST_WARNING = 200.0              # Penalty for hitting warning zone 
COST_SUST_CATASTROPHE = 500.0          # Penalty for hitting critical zone

# 4. Solver Settings
NUM_SCENARIOS = 100          # DESPOT scenarios (Lower = Faster, Higher = More Robust)
MAX_DEPTH = 10               # DESPOT lookahead depth

# ---------------------

# Define the directory path for saving plots
save_dir = joinpath(@__DIR__, "..", "images", 
                                    "experiment_3", 
                                    "01")
mkpath(save_dir)

println("--- Setting up Sustainability Trap Experiment ---")

# 2. Helper to construct the specific Bimodal Belief
function make_trap_belief(p::SusMinExPOMDP, num_particles=1000)
    rng = MersenneTwister(123) # Fixed seed for belief generation
    particles = State[]
    
    for _ in 1:num_particles
        s = rand(rng, initialstate(p))
        
        # Override Target 1 to be the Trap
        if rand(rng) < 0.5
            s.grade[1] = GRADE_HIGH
        else
            s.grade[1] = GRADE_LOW
        end
        
        # Ensure it looks "Ready to Mine" (Shallow, Good Tonnage)
        s.tonnage[1] = 40_000_000.0 # Plenty of ore (40Mt)
        s.d_top[1] = 50.0 # Shallow
        s.sustainability_score[1] = -1.0 # Good starting score
        
        # Reset flags for Target 1
        s.explored[1] = false
        s.investment_made_surface[1] = false
        s.surface_mine_active[1] = false

        # --- SILENCE TARGETS 2-5 ---
        for i in 2:p.num_targets
            s.grade[i] = 0.0
            s.tonnage[i] = 0.0
            s.explored[i] = true # Mark as explored so agent knows they are empty
        end
        # ---------------------------

        s.ore_price_per_ton = INITIAL_PRICE # Use Configured Price
        
        push!(particles, s)
    end
    return ParticleCollection(particles)
end

# 3. Helper to construct the True State (The Trap)
function make_trap_state(p::SusMinExPOMDP)
    rng = MersenneTwister(456)
    s = rand(rng, initialstate(p))
    
    # The Reality: Low Grade
    s.grade[1] = TRUE_GRADE
    s.tonnage[1] = 40_000_000.0
    s.d_top[1] = 50.0
    s.sustainability_score[1] = -1.0
    
    # Reset flags for Target 1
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
    # 9999 gives good spread of prices
    
    for t in 1:max_steps
        #println("Step $t...")
        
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
                # Store for plotting
                action_values[act] = v
            end
            a = best_a
        else
            a = action(policy, b)
        end

        #println("  Action: $a")
        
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
# Set price growth to 0.0 to prevent "lucky" rescues by the market
# Adjust Exploration Cost and Sensor Noise to encourage multi-stage exploration
pomdp = SusMinExPOMDP(
    rng=rng, 
    initial_ore_price_per_ton=INITIAL_PRICE, 
    ore_price_mean_growth=PRICE_GROWTH, 
    ore_price_volatility=PRICE_VOLATILITY,
    cost_explore=COST_EXPLORE, 
    σ_grade_schedule=SIGMA_GRADE_SCHEDULE,
    
    # Sustainability Parameters
    cost_sust_operate_surface=COST_SUST_OPERATE_SURFACE,
    cost_sust_penalty_scaling_surface=COST_SUST_PENALTY_SCALING,
    cost_sust_warning_penalty=COST_SUST_WARNING,
    cost_sust_catastrophe_penalty=COST_SUST_CATASTROPHE
)

# Setup
b0 = make_trap_belief(pomdp)
s0 = make_trap_state(pomdp)

# Policies
policy_mcdm   = HierarchicalMCDMPolicy(pomdp)
# Give DESPOT enough scenarios to see the split
# Reduced num_scenarios and max_depth to prevent exponential explosion with continuous observations
policy_despot = DespotPolicy(pomdp, num_scenarios=NUM_SCENARIOS, max_depth=MAX_DEPTH, rng=MersenneTwister(100))

println("Running Hierarchical MCDM Simulation...")
@time trace_mcdm = run_trap_simulation(pomdp, policy_mcdm, s0, b0)

println("Running DESPOT Simulation...")
@time trace_despot = run_trap_simulation(pomdp, policy_despot, s0, b0)

# --- Visualization ---

# Use standard visualization tools from viz.jl
# include(joinpath(@__DIR__, "..", "src", "viz.jl")) # Removed to avoid scope issues (EXPLORE1 undefined)

# 1. Action Sequence Plots
df_mcdm   = parse_hist(pomdp, trace_mcdm)
df_despot = parse_hist(pomdp, trace_despot)

p_actions_mcdm   = plot_results(pomdp, df_mcdm; policyname="MCDM (Trap Scenario)")
p_actions_despot = plot_results(pomdp, df_despot; policyname="DESPOT (Trap Scenario)")

savefig(p_actions_mcdm, joinpath(save_dir, "actions_mcdm.png"))
savefig(p_actions_despot, joinpath(save_dir, "actions_despot.png"))

# 2. Cumulative Cash Flow Comparison
T = length(trace_mcdm)
cash_m = cumsum([step.r for step in trace_mcdm])
cash_d = cumsum([step.r for step in trace_despot])

p_cash = plot(title="Cumulative Cash Flow (The Trap)", ylabel="Millions \$", xlabel="Time Step", legend=:bottomleft, size=(800, 600))
plot!(p_cash, 1:T, cash_m, label="MCDM", color=:green, lw=3)
plot!(p_cash, 1:T, cash_d, label="DESPOT", color=:red, lw=3)
hline!(p_cash, [0], color=:black, linestyle=:dash, label="")
savefig(p_cash, joinpath(save_dir, "cash_flow_comparison.png"))

# 3. Belief Evolution (Target 1 Grade)
function get_belief_stats(trace)
    means = Float64[]
    stds = Float64[]
    for step in trace
        parts = [p.grade[1] for p in particles(step.b)]
        push!(means, mean(parts))
        push!(stds, std(parts))
    end
    return means, stds
end

m_mean, m_std = get_belief_stats(trace_mcdm)
d_mean, d_std = get_belief_stats(trace_despot)

p_belief = plot(title="Belief Evolution (Target 1 Grade)", ylabel="Grade", xlabel="Time Step", legend=:topright, size=(800, 600))
hline!(p_belief, [TRUE_GRADE], label="True Grade ($TRUE_GRADE)", color=:black, linestyle=:dash, lw=2)
hline!(p_belief, [GRADE_HIGH], label="False Hope ($GRADE_HIGH)", color=:gray, linestyle=:dot, lw=1)
plot!(p_belief, 1:T, m_mean, ribbon=m_std, label="MCDM Belief", color=:green, fillalpha=0.2, lw=2)
plot!(p_belief, 1:T, d_mean, ribbon=d_std, label="DESPOT Belief", color=:red, fillalpha=0.2, lw=2)
savefig(p_belief, joinpath(save_dir, "belief_evolution.png"))

# 4. Ore Price Evolution
prices = [step.s.ore_price_per_ton for step in trace_mcdm]
p_price = plot(1:T, prices, title="Ore Price Evolution", ylabel="Price (M\$/ton)", xlabel="Time Step", 
          color=:blue, lw=2, legend=false, size=(800, 600))
savefig(p_price, joinpath(save_dir, "ore_price_evolution.png"))

# 5. Tree Search Value Evolution (DESPOT)
#
# EXPLANATION OF POSITIVE VALUES:
# Why the "Expected Value" is positive (millions of $) even though
# the agent is in a "Trap" (losing money).
#
# This is because the agent acts on its BELIEF, not the truth.
# - The agent believes there is a ~50% chance of a massive profit.
# - It averages the profit (+$) and trap (-$) scenarios.
# - As long as the weighted average is positive, the "Expected Value" is positive.
# - The agent avoids the trap because Value(Explore) > Value(Invest).
#   It knows that buying information will clarify if the profit is real.

if !isempty(trace_despot) && haskey(trace_despot[1], :action_values) && !isempty(trace_despot[1].action_values)
    println("Plotting Tree Search Values...")
    
    vals_explore = Float64[]
    vals_invest = Float64[]
    vals_wait = Float64[]
    
    steps = 1:length(trace_despot)
    
    for step in trace_despot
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
    
    p_tree = plot(title="Tree Search Value Estimates (Target 1)", ylabel="Expected Value (M\$)", xlabel="Time Step", legend=:bottomright, size=(800, 600))
    
    # Use markers to show where actions are available
    plot!(p_tree, steps, vals_explore, label="Explore", color=:blue, lw=2, marker=:square)
    plot!(p_tree, steps, vals_invest, label="Invest (Surface)", color=:red, lw=2, marker=:star5)
    plot!(p_tree, steps, vals_wait, label="Wait / Continue", color=:gray, lw=2, linestyle=:dash)
    
    # Add explanation annotation
    # Position it in the top-center area
    max_y = maximum(filter(!isnan, [vals_explore; vals_invest; vals_wait]))
    #annotate!(p_tree, length(steps)/2, max_y * 0.9, 
    #    text("Values are positive because the agent's belief\nstill considers the 'Bonanza' scenario possible.\nRealized value (Trap) would be negative.", :center, 8, :black))

    savefig(p_tree, joinpath(save_dir, "tree_search_values.png"))
end

# 6. Save Parameters
open(joinpath(save_dir, "parameters.txt"), "w") do io
    println(io, "Experiment 3 Configuration (NPV Trap)")
    println(io, "=====================================")
    println(io, "Date: $(Dates.now())")
    println(io, "")
    println(io, "[Scenario]")
    println(io, "GRADE_HIGH = $GRADE_HIGH")
    println(io, "GRADE_LOW = $GRADE_LOW")
    println(io, "TRUE_GRADE = $TRUE_GRADE")
    println(io, "INITIAL_PRICE = $INITIAL_PRICE")
    println(io, "PRICE_GROWTH = $PRICE_GROWTH")
    println(io, "PRICE_VOLATILITY = $PRICE_VOLATILITY")
    println(io, "")
    println(io, "[Costs & Physics]")
    println(io, "COST_EXPLORE = $COST_EXPLORE")
    println(io, "SIGMA_GRADE_SCHEDULE = $SIGMA_GRADE_SCHEDULE")
    println(io, "")
    println(io, "[Sustainability]")
    println(io, "COST_SUST_OPERATE_SURFACE = $COST_SUST_OPERATE_SURFACE")
    println(io, "COST_SUST_PENALTY_SCALING = $COST_SUST_PENALTY_SCALING")
    println(io, "COST_SUST_WARNING = $COST_SUST_WARNING")
    println(io, "COST_SUST_CATASTROPHE = $COST_SUST_CATASTROPHE")
    println(io, "")
    println(io, "[Solver]")
    println(io, "NUM_SCENARIOS = $NUM_SCENARIOS")
    println(io, "MAX_DEPTH = $MAX_DEPTH")
    println(io, "SEED = $seed")
end

println("All plots and parameters saved to: $save_dir")

 