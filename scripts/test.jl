using POMDPs
using POMDPPolicies
using POMDPSimulators
using ParticleFilters

include("../src/pomdp.jl")
##############################
## Testing the Reward Function
p = SusMinExPOMDP()
s0 = State(
    grade=[0.3, 0.5, 0.1, 0.1, 0.1], 
    volume=[5000.0, 5000.0, 1000.0, 5000.0, 1000.0],
    d_top=[100.0, 150.0, 50.0, 100.0, 50.0],
    d_bottom=[300.0, 200.0, 300.0, 300.0, 300.0],
    sustainability_score=[-1.0, -3.0, -1.0, -5.0, -3.0],
    surface_mine_opened=[false, false, false, false, false],
    underground_mine_opened=[false, false, false, false, false],
    time_operated=[0, 0, 0, 0, 0]
)

actions_to_test = [EXPLORE1, SURFACE_MINE1, UNDERGROUND_MINE1, RESTORE1]
for action in actions_to_test
    r = POMDPs.reward(p, s0, action)
    println("Reward for action $action: $r")
end

################################################################################
#create a base fcuntion - or + for action1 action2 = Int(action1) + Int(action2)
Base.:+(a::Action, b::Action) = Int(a) + Int(b)
Base.:-(a::Action, b::Action) = Int(a) - Int(b)

####################
## Testing the Model
# We can now test the model by creating an instance of the SusMinExPOMDP struct and using the functions we defined.
rng = MersenneTwister(2)   # Set a random number generator
p = SusMinExPOMDP()        # Create an instance of the POMDP
p_0 = initialstate(p)      # Get the initial state
s0 = rand(rng, p_0)        # Sample the initial state
a = rand(rng, actions(p))  # Select a random action
p_sp = transition(p, s0, a) # Get the next state distribution based on the transition
sp = rand(rng, p_sp)        # Sample the next state

#####################
# Get the observation
obs_dist = observation(p, s0, a, sp)
# Sample from the observation distribution
obs = rand(p.rng, obs_dist)
# Print the observation
println("Observation: ", obs)
println("action: ", a)


struct RandPolicy <: Policy
    p::SusMinExPOMDP
end

function POMDPs.action(p::RandPolicy, b)
    return rand(actions(p.p))
end

# using ParticleFilters
# using POMCPOW
using MCTS

rpolicy = RandPolicy(p)

num_particles = 100
up = BootstrapFilter(p, num_particles, rng)

POMDPs.initialize_belief(pomdp::SusMinExPOMDP) = initialstate(pomdp)


b0 = ParticleCollection(support(initialize_belief(p)))

POMDPs.discount(p::SusMinExPOMDP) = p.discount

# rpolicy = RandomPolicy(p)

# a = action(rpolicy, b0)
# sp, r, o = gen(gs, s0, a, rng)
# b = update(up, b0, a, o)
# render(gs, (s=s0, sp=sp, o=o))    

# solver = POMCPOWSolver(tree_queries = 50, criterion = MaxUCB(100.0))
# policy = solve(solver, gs)

# mdp = GenerativeBeliefMDP(gs, up)
# msolver = DPWSolver(n_iterations = 50, depth = gs.size[1], estimate_value = RolloutEstimator(rpolicy, max_depth = gs.size[1]))
# mpolicy = solve(msolver, mdp)


hr = HistoryRecorder(max_steps = 30, rng = rng)

@time hist = simulate(hr, p, rpolicy, up, b0)
# @time mhist = simulate(hr, gs, mpolicy, up, b0)
# @time rhist = simulate(hr, gs, rpolicy, up, b0)


using BasicPOMCP
solver = POMCPSolver()
pomcp_planner = solve(solver, p)

@time phist = simulate(hr, p, pomcp_planner, up, b0)

using D3Trees

a, info = action_info(pomcp_planner, initialstate(p), tree_in_info=true)
inchrome(D3Tree(info[:tree], init_expand=3))

println("Done")




# ############
# #next steps:
# s = deepcopy(sp)
# a = rand(rng, actions(p))

# ###################################
# ## Testing the Observation Function
# # Create an instance of the POMDP
# p = SusMinExPOMDP()
# # Get an initial state
# p_0 = initialstate(p)
# s0 = rand(p.rng, p_0)
# # Select an exploration action
# a = EXPLORE2
# # Transition to a new state
# p_sp = transition(p, s0, a)
# sp = rand(p.rng, p_sp)
# # Get the observation
# obs_dist = POMDPs.observation(p, s0, a, sp)
# # Sample from the observation distribution
# obs = rand(p.rng, obs_dist)
# # Print the observation
# println("Observation: ", obs)
