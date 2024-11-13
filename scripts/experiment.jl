using Plots
using POMDPs
using D3Trees
using BasicPOMCP
using POMDPPolicies
using POMDPSimulators
using ParticleFilters


include("../src/pomdp.jl")
include("../src/policies.jl")
include("../src/viz.jl")

p = SusMinExPOMDP()
rng = MersenneTwister(2)   # Set a random number generator

#policies
random_policy = RandPolicy(p)
pomcp_policy = solve(POMCPSolver(), p)

#initialize experiment
num_particles = 100
up = BootstrapFilter(p, num_particles, rng)
b0 = ParticleCollection(support(initialize_belief(p)))

#simulator
hr = HistoryRecorder(max_steps=30, rng=rng)
@time rhist = simulate(hr, p, random_policy, up, b0)
@time phist = simulate(hr, p, pomcp_policy, up, b0, rand(b0))

#visualize the tree
a, info = action_info(pomcp_policy, initialstate(p), tree_in_info=true)
# inchrome(D3Tree(info[:tree], init_expand=3))

df = parse_hist(phist)
plt = plot_results(p, df)