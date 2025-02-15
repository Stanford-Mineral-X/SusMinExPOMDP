using Plots
using Measures
using POMDPs
using POMDPTools
using POMDPSimulators
using Random
using ParticleFilters
#TODO: [Mansur] to add POMCPOW policy

include("../src/pomdp.jl")
include("../src/policies.jl")
include("../src/viz.jl")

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
    sim_iterator = sim_iterator = stepthrough(pomdp, random_policy, belief_updater, b0, s0, max_steps, rng)
    for step in sim_iterator
        push!(random_hist, step)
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

# Parse and plot results for random policy
df_random = parse_hist(pomdp, random_hist)
p_actions = plot_results(pomdp, df_random)

# Extract ore prices over time from random simulation
ore_prices = [step.s.ore_price_per_ton for step in random_hist]
T = length(ore_prices)  # Total number of time steps

# Calculate incremental cash flows
incremental_cash_flows = calculate_incremental_cash_flow(pomdp, random_hist)

# Plot ore price over time
p_ore_price = plot_ore_price(ore_prices; T=T)

# Plot incremental cash flow over time
p_cash_flow = plot_incremental_cash_flow(incremental_cash_flows; T=max_steps)

# Save the plots
# savefig(p_cash_flow, joinpath(save_dir, "cash_flow_plot.png"))
# savefig(p_actions, joinpath(save_dir, "p_actions.png"))
# savefig(p_ore_price, joinpath(save_dir, "p_ore_price.png"))

# Display the plot
display(p_cash_flow)
display(p_actions)
display(p_ore_price)

# Optionally, combine the plots
# p_combined = plot(p_actions, p_ore_price, layout=(2, 1))
# display(p_combined)


random_hist[2].s 
