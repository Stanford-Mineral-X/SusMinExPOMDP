using Plots
using Measures
using POMDPs
using POMDPTools
using Random
using ParticleFilters
using SusMinEx

# Define the directory path for saving plots
save_dir = joinpath(@__DIR__, "..", "images")

# Set a random number generator
rng = MersenneTwister()

# Define your POMDP model
pomdp = SusMinExPOMDP()

p0 = initialstate(pomdp)  # Get the initial state distribution
s0 = rand(p0)  # Sample the initial state from the distribution
initial_belief = p0

# Define policies
random_policy = RandPolicy(pomdp)
despot_policy = DespotPolicy(pomdp, num_scenarios=100, max_depth=5, rng=rng)

# Define a belief updater
num_particles = 100
belief_updater = BootstrapFilter(pomdp, num_particles, rng)

# Initialize belief
b0 = ParticleCollection(support(initial_belief))

# Maximum steps
max_steps = 30

# Simulate with random policy using stepthrough
@time begin
    random_hist = []
    sim_iterator = SusMinEx.stepthrough(pomdp, random_policy, belief_updater, b0, s0, max_steps, rng)
    for step in sim_iterator
        push!(random_hist, step)
    end
end

# Simulate with DESPOT policy using stepthrough
@time begin
    despot_hist = []
    sim_iterator = SusMinEx.stepthrough(pomdp, despot_policy, belief_updater, b0, s0, max_steps, rng)
    for step in sim_iterator
        push!(despot_hist, step)
    end
end

# Access the initial state used in the simulation
initial_state = random_hist[1].s  # The state at the first time step

# Print the initial state used in the simulation
println("Initial state used in the simulation:")
for target in 1:pomdp.num_targets
    println("  Target $(target):")
    println("    Grade: $(initial_state.grade[target])")
    println("    Volume: $(initial_state.volume[target])")
    println("    d_top: $(initial_state.d_top[target])")
    println("    d_bottom: $(initial_state.d_bottom[target])")
    println("    Sustainability Score: $(initial_state.sustainability_score[target])")
    println("    Surface Mine Active: $(initial_state.surface_mine_active[target])")
    println("    Underground Mine Active: $(initial_state.underground_mine_active[target])")
    println("    Time Operated: $(initial_state.time_operated[target])")
    println("    Investment Made Surface: $(initial_state.investment_made_surface[target])")
    println("    Investment Made Underground: $(initial_state.investment_made_underground[target])")
    println("    Explored: $(initial_state.explored[target])")
end
println("  Ore Price per Ton: $(initial_state.ore_price_per_ton)")
println()

# Parse and plot results for both policies
df_random = parse_hist(pomdp, random_hist)
df_despot = parse_hist(pomdp, despot_hist)

p_actions_random = plot_results(pomdp, df_random);
p_actions_despot = plot_results(pomdp, df_despot)

# Extract ore prices over time from both simulations
ore_prices_random = [step.s.ore_price_per_ton for step in random_hist]
ore_prices_despot = [step.s.ore_price_per_ton for step in despot_hist]
T = length(ore_prices_random)  # Total number of time steps

# Calculate incremental cash flows for both policies
incremental_cash_flows_random = calculate_incremental_cash_flow(pomdp, random_hist)
incremental_cash_flows_despot = calculate_incremental_cash_flow(pomdp, despot_hist)

# Plot ore price over time
p_ore_price = plot_ore_price(ore_prices_random; T=T)

# Plot incremental cash flow over time for both policies
p_cash_flow = plot(
    bar(1:T, incremental_cash_flows_random, label="Random Policy", alpha=0.5),
    bar(1:T, incremental_cash_flows_despot, label="DESPOT Policy", alpha=0.5),
    title="Cash Flow Comparison",
    xlabel="Time Step",
    ylabel="\$ Value (in Millions)",
    legend=:outertopright
)

# Display the plots
display(p_cash_flow)
display(p_actions_random)
display(p_actions_despot)
display(p_ore_price)

# Calculate and print total rewards for comparison
total_reward_random = sum(incremental_cash_flows_random)
total_reward_despot = sum(incremental_cash_flows_despot)
println("Total reward for Random Policy: $total_reward_random")
println("Total reward for DESPOT Policy: $total_reward_despot")

# random_hist[2].s 
