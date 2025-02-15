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
random_policy = RandomPolicy(pomdp)
pomcp_solver = POMCPSolver(tree_queries=1000)
pomcp_policy = solve(pomcp_solver, pomdp)

# Define a belief updater
num_particles = 100
belief_updater = BootstrapFilter(pomdp, num_particles, rng)

# Initialize belief
initial_belief = initialize_belief(pomdp)
b0 = ParticleCollection(support(initial_belief))

#simulator
hr = HistoryRecorder(max_steps=30, rng=rng)
@time rhist = simulate(hr, p, random_policy, up, b0)
@time phist = simulate(hr, p, pomcp_policy, up, b0, rand(b0))

#visualize the tree
a, info = action_info(pomcp_policy, initialstate(p), tree_in_info=true)
# inchrome(D3Tree(info[:tree], init_expand=3))

df = parse_hist(phist)
plt = plot_results(p, df)