using Plots
using Measures
using POMDPs
using POMDPTools
using POMDPSimulators
using Random
using BasicPOMCP
using POMDPPolicies
using ParticleFilters

include("../src/pomdp.jl")
include("../src/policies.jl")
include("../src/viz.jl")

# Set a random number generator
rng = MersenneTwister()

# Define your POMDP model
pomdp = SusMinExPOMDP()



# Define policies
random_policy = RandPolicy(pomdp)

# Define a belief updater
num_particles = 100
belief_updater = BootstrapFilter(pomdp, num_particles, rng)

# Initialize belief
initial_belief = initialize_belief(pomdp)
b0 = ParticleCollection(support(initial_belief))

# Maximum steps
max_steps = 30
s0 = rand(rng, initialstate(pomdp))

# Simulate with random policy using stepthrough
# @time begin
random_hist = []
# for t in 1:max_steps
A_t = actions(pomdp, s0)


a = action(random_policy, b0, actions(pomdp))
o, r, b = generate_sor(pomdp, b0, a, rng)
push!(random_hist, SOR(o, r, a, b))
# end
# sim_iterator = stepthrough(pomdp, random_policy, belief_updater, b0; rng=rng, max_steps=max_steps)
# for step in sim_iterator
#     push!(random_hist, step)
# end
# end

# # Simulate with POMCP policy using stepthrough
# @time begin
#     pomcp_hist = []
#     sim_iterator = stepthrough(pomdp, pomcp_policy, belief_updater, b0; rng=rng, max_steps=max_steps)
#     for step in sim_iterator
#         push!(pomcp_hist, step)
#     end
# end

# # Parse and plot results for POMCP policy
# df_pomcp = parse_hist(pomdp, pomcp_hist)
# p_actions = plot_results(pomdp, df_pomcp)

# # Extract ore prices over time from POMCP simulation
# ore_prices = [step.s.ore_price_per_ton for step in pomcp_hist]
# T = length(ore_prices)  # Total number of time steps

# # Plot ore price over time
# p_ore_price = plot_ore_price(ore_prices; T=T)

# # Display the plots
# # display(p_actions)
# # display(p_ore_price)

# # Optionally, combine the plots
# p_combined = plot(p_actions, p_ore_price, layout=(2, 1))
# display(p_combined)
