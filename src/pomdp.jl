## 1. Importing Required Packages

using Parameters        # For easy struct initialization with default parameters
using POMDPs            # POMDPs.jl framework for defining POMDP models
using POMDPModelTools   # Utility tools for POMDP modeling
using Random            # Provides random number generation functions
using Distributions     # For working with probability distributions


## 2. Defining the State Structure
# This struct represents the state of the POMDP. 
# It contains information about each mining target.
# For now we have grade, volume, depth, sustainability score, and whether the mine is open (surface or underground).

@with_kw mutable struct State
    grade::Vector{Float64}                      # Vector representing the deposit average grade at each site
    volume::Vector{Float64}                     # Vector representing the deposit average volume at each site
    d_top::Vector{Float64}                      # Vector representing the depth distance from the surface to the top of each ore body
    d_bottom::Vector{Float64}                   # Vector representing the depth distance from the surface to the bottom of each ore body
    sustainability_score::Vector{Float64}       # Vector representing sustainability scores for each site
    surface_mine_active::Vector{Bool}           # Boolean vector indicating if surface mining is active at each site
    underground_mine_active::Vector{Bool}       # Boolean vector indicating if underground mining is active at each site
    time_operated::Vector{Int64}                # Vector tracking how long mining operations have been ongoing at each site
    investment_made_surface::Vector{Bool}       # Vector tracking if investment has been made in surface mining at each site
    investment_made_underground::Vector{Bool}   # Vector tracking if investment has been made in underground mining at each site
    explored::Vector{Bool}                      # Vector tracking if exploration has been done at each site
    ore_price_per_ton::Float64                  # Price per ton of ore mined, in Millions of dollars
    restored::Vector{Bool}                      # Boolean vector to track restoration status
end



## 3. Defining Actions Using @enum
# This enumeration defines different actions that can be taken at each site:
# - EXPLORE actions (1-5)
# - INVEST_SURFACE1 actions (6-10)
# - INVEST_UNDERGROUND1 actions (11-15)
# - SURFACE_MINE actions (16-20)
# - UNDERGROUND_MINE actions (21-25)
# - RESTORE actions (26-30)
# - NoAction (31)

@enum Action begin
    EXPLORE1 = 1
    EXPLORE2 = 2
    EXPLORE3 = 3
    EXPLORE4 = 4
    EXPLORE5 = 5
    INVEST_SURFACE1 = 6
    INVEST_SURFACE2 = 7
    INVEST_SURFACE3 = 8
    INVEST_SURFACE4 = 9
    INVEST_SURFACE5 = 10
    INVEST_UNDERGROUND1 = 11
    INVEST_UNDERGROUND2 = 12
    INVEST_UNDERGROUND3 = 13
    INVEST_UNDERGROUND4 = 14
    INVEST_UNDERGROUND5 = 15
    RESTORE1 = 16
    RESTORE2 = 17
    RESTORE3 = 18
    RESTORE4 = 19
    RESTORE5 = 20
    NoAction = 21
end

# Define custom addition for Action type by converting Actions to integers and adding them
# Base.:+(a::Action, b::Action) = Int(a) + Int(b)
# Define custom subtraction for Action type by converting Actions to integers and subtracting them
# Base.:-(a::Action, b::Action) = Int(a) - Int(b)


## 4. Defining the POMDP Model (SusMinExPOMDP)
# This struct defines the POMDP problem.
# It includes the cost, the state space discretization, transition parameters, and other model-specific parameters.

@with_kw mutable struct SusMinExPOMDP <: POMDP{State, Action, Any}
    # Model parameters
    num_targets::Int64 = 5                                      # Number of mining targets
    T::Int64 = 10                                               # Time horizon (years)
    discount::Float64 = 0.9                                     # Discount factor for future rewards

    # Ore price parameters
    initial_ore_price_per_ton::Float64 = 0.009                  # Initial price per ton in Millions of dollars
    ore_price_mean_growth::Float64 = 0.066                      # Average growth rate of copper prices over the last 10 years is 6.6%
    ore_price_volatility::Float64 = 0.1                         # Annual volatility (standard deviation)

    # Exploration costs
    cost_explore::Float64 = 100.0                               # Cost of exploration in Millions of dollars  
    sustainability_cost_explore::Float64 = 20.0                 # Small sustainability cost during exploration

    # Investment costs CAPEX
    cost_invest_surface::Float64 = 4000.0                       # Cost of investing in surface mining in Millions of dollars 
    sustainability_cost_invest_surface::Float64 = 100.0         # Sustainability cost of surface investment
    cost_invest_underground::Float64 = 2000.0                   # Cost of investing in underground mining in Millions of dollars 
    sustainability_cost_invest_underground::Float64 = 10.0      # Sustainability cost of underground investment
    
    # Mining costs (operational costs per time step) OPEX
    cost_operate_surface_mine::Float64 = 4.0                       # Operational cost in Millions of dollars 
    sustainability_cost_operate_surface_mine::Float64 = 0.1        # Sustainability cost in Millions of dollars 
    cost_operate_underground_mine::Float64 = 2.0                   # Operational cost in Millions of dollars 
    sustainability_cost_operate_underground_mine::Float64 = 0.01   # Sustainability cost in Millions of dollars 
    
    # Restoration costs
    cost_restore_mine::Float64 = 200.0                             # Cost of restoring a mine in Millions of dollars 
    sustainability_cost_restore_mine::Float64 = 100.0              # Sustainability cost of restoring a mine in Millions of dollars  

    # State space discretization
    grade_discretization = [0.1, 0.15, 0.2, 0.25, 0.3, 0.5]                      # In percentage
    volume_discretization = [10000000, 20000000, 30000000, 40000000, 50000000]   # In tonnes in cubic meters
    d_top_discretization = [25, 50, 100, 150, 200]                               # In meters
    d_bottom_discretization = [200, 250, 300, 350, 400]                          # In meters
    sustainability_score_discretization = [0, -1, -2, -3, -4, -5, -100]           # In percentage
    surface_mine_opened_discretization = [true, false]                           # Boolean
    underground_mine_opened_discretization = [true, false]                       # Boolean
    time_operated_discretization = 1:T                                           # In years
    
    # Transition parameters
    rng = MersenneTwister()                                # Random number generator seed
    Δgrade = 0.02                                              # Change in grade per time step
    Δvolume = 1000000                                          # Change in volume per time step
    Δd_top = 5                                                 # Change in distance from the top
    Δsustainability_score = -0.5                               # Change in sustainability score
    
    # New obse
    
    σ_grade::Float64 = 0.01                                     # Standard deviation of the grade observation noise
    σ_volume::Float64 = 10.0                                    # Standard deviation of the volume observation noise
    σ_d_top::Float64 = 3.0                                      # Standard deviation of the d_top observation noise   
    σ_d_bottom::Float64 = 10.0                                  # Standard deviation of the d_bottom observation noise
    σ_sustainability_score::Float64 = 0.1                       # Standard deviation of the sustainability score observation noise

end


## 5. Defining State Space (POMDPs.states)
# Generates all possible states based on the discretization of each state variable, creating a list of all combinations.

# function POMDPs.states(p::SusMinExPOMDP)
#     states = []
#     for grade in p.grade_discretization
#         for volume in p.volume_discretization
#             for d_top in p.d_top_discretization
#                 for d_bottom in p.d_bottom_discretization
#                     for sustainability_score in p.sustainability_score_discretization
#                         for surface_mine_opened in p.surface_mine_opened_discretization
#                             for underground_mine_opened in p.underground_mine_opened_discretization
#                                 for time_operated in p.time_operated_discretization
#                                     push!(states, State(grade, volume, d_top, d_bottom, sustainability_score, surface_mine_opened, underground_mine_opened, time_operated))
#                                 end
#                             end
#                         end
#                     end
#                 end
#             end
#         end
#     end
#     return states
# end


## 6. Defining Action Space (POMDPs.actions)
# Initial Phase (Exploration or No Action):
# - Start with exploration or no action, possibly adding a check for high sustainability risk.
# Transition to Mining (Surface or Underground):
# - Allow the transition to mining (either surface or underground) only after exploration.
# Surface Mining:
# - Allow surface mining actions while the  top depth is less than or equal to 200 meters.
# - Allow a transition to underground mining once the top depth exceeds 200 meters.
# Maximizing NPV:
# - Continue mining (surface or underground) until profitability is achieved, then transition to restoration.

# POMDPs.actions(p::SusMinExPOMDP) = [
#     EXPLORE1, EXPLORE2, EXPLORE3, EXPLORE4, EXPLORE5,
#     INVEST_SURFACE1, INVEST_SURFACE2, INVEST_SURFACE3, INVEST_SURFACE4, INVEST_SURFACE5,
#     INVEST_UNDERGROUND1, INVEST_UNDERGROUND2, INVEST_UNDERGROUND3, INVEST_UNDERGROUND4, INVEST_UNDERGROUND5,
#     SURFACE_MINE1, SURFACE_MINE2, SURFACE_MINE3, SURFACE_MINE4, SURFACE_MINE5,
#     UNDERGROUND_MINE1, UNDERGROUND_MINE2, UNDERGROUND_MINE3, UNDERGROUND_MINE4, UNDERGROUND_MINE5,
#     RESTORE1, RESTORE2, RESTORE3, RESTORE4, RESTORE5,
#     NoAction
# ]

# function filtered_actions(p::SusMinExPOMDP, s::State)
#     available_actions = [NoAction]

#     for i in 1:p.num_targets
#         # **Skip if the site has been restored**
#         if s.restored[i]
#             continue
#         end

#         # **Skip if the sustainability risk is high**
#         if s.sustainability_score[i] <= -10
#             continue
#         end

#         # **Phase 1: Exploration phase**
#         if !s.explored[i]
#             # Exploration must occur first
#             push!(available_actions, Action(Int(EXPLORE1) + i - 1))
#         end

#         # **Phase 2: Investment phase**
#         if s.explored[i] && !s.investment_made_surface[i] && !s.investment_made_underground[i]
#             # **Depth constraints for investment**
#             if s.d_top[i] < 200
#                 # Allow investment in surface mining
#                 push!(available_actions, Action(Int(INVEST_SURFACE1) + i - 1))
#             end
#             if s.d_top[i] >= 200
#                 # Allow investment in underground mining
#                 push!(available_actions, Action(Int(INVEST_UNDERGROUND1) + i - 1))
#             end
#         end

#         # **Phase 3: Mining phase (after investment)**
#         if s.investment_made_surface[i] || s.investment_made_underground[i]
#             # **Start surface mining if investment made and not yet opened**
#             if s.investment_made_surface[i] && !s.surface_mine_opened[i]
#                 push!(available_actions, Action(Int(SURFACE_MINE1) + i - 1))
#             end

#             # **Start underground mining if investment made, not yet opened, and depth >= 200**
#             if s.investment_made_underground[i] && !s.underground_mine_opened[i] && s.d_top[i] >= 200
#                 push!(available_actions, Action(Int(UNDERGROUND_MINE1) + i - 1))
#             end

#             # **Continue mining if already opened**
#             if s.surface_mine_opened[i]
#                 push!(available_actions, Action(Int(SURFACE_MINE1) + i - 1))

#                 # **Transition to underground mining if depth >= 200 and investment made**
#                 if s.d_top[i] >= 200 && s.investment_made_underground[i]
#                     push!(available_actions, Action(Int(UNDERGROUND_MINE1) + i - 1))
#                 end
#             end

#             if s.underground_mine_opened[i] && s.d_top[i] >= 200
#                 push!(available_actions, Action(Int(UNDERGROUND_MINE1) + i - 1))
#             end

#             # **Phase 4: Restoration phase**
#             if (s.surface_mine_opened[i] || s.underground_mine_opened[i]) && s.volume[i] <= 0
#                 # Allow restoration if volume is depleted
#                 push!(available_actions, Action(Int(RESTORE1) + i - 1))
#             end
#         end
#     end

#     return available_actions
# end

function filtered_actions(p::SusMinExPOMDP, s::State)
    available_actions = [NoAction]

    for i in 1:p.num_targets
        if s.restored[i] || s.sustainability_score[i] <= -10
            continue
        end

        if !s.explored[i]
            push!(available_actions, Action(Int(EXPLORE1) + i - 1))
        elseif !s.investment_made_surface[i] && s.d_top[i] < 200
            push!(available_actions, Action(Int(INVEST_SURFACE1) + i - 1))
        elseif !s.investment_made_underground[i] && s.d_top[i] >= 200
            push!(available_actions, Action(Int(INVEST_UNDERGROUND1) + i - 1)) #TODO: [Jonas] fix the top_d < bottom_d
        elseif s.volume[i] <= 0
            push!(available_actions, Action(Int(RESTORE1) + i - 1))
        end
    end

    return available_actions
end


# Returns a list of all possible actions.
function POMDPs.actions(p::SusMinExPOMDP, s::State)
    return filtered_actions(p, s)
end


## 7. Initial State Function (POMDPs.initialstate)
# Creates an initial state by randomly assigning values to each parameter based on the discretizations.
function POMDPs.initialstate(p::SusMinExPOMDP)
    # Create two possible initial states
    s0 = State(
        grade = [rand(p.rng, p.grade_discretization) for _ in 1:p.num_targets],
        volume = [rand(p.rng, p.volume_discretization) for _ in 1:p.num_targets],
        d_top = [rand(p.rng, p.d_top_discretization) for _ in 1:p.num_targets],
        d_bottom = [rand(p.rng, p.d_bottom_discretization) for _ in 1:p.num_targets],
        sustainability_score = [rand(p.rng, p.sustainability_score_discretization) for _ in 1:p.num_targets],
        surface_mine_active = [false for _ in 1:p.num_targets],
        underground_mine_active = [false for _ in 1:p.num_targets],
        time_operated = [0 for _ in 1:p.num_targets],
        investment_made_surface = [false for _ in 1:p.num_targets],
        investment_made_underground = [false for _ in 1:p.num_targets],
        explored = [false for _ in 1:p.num_targets],
        ore_price_per_ton = p.initial_ore_price_per_ton,
        restored = [false for _ in 1:p.num_targets]
    )

    s1 = State(
        grade = [rand(p.rng, p.grade_discretization) for _ in 1:p.num_targets],
        volume = [rand(p.rng, p.volume_discretization) for _ in 1:p.num_targets],
        d_top = [rand(p.rng, p.d_top_discretization) for _ in 1:p.num_targets],
        d_bottom = [rand(p.rng, p.d_bottom_discretization) for _ in 1:p.num_targets],
        sustainability_score = [rand(p.rng, p.sustainability_score_discretization) for _ in 1:p.num_targets],
        surface_mine_active = [false for _ in 1:p.num_targets],
        underground_mine_active = [false for _ in 1:p.num_targets],
        time_operated = [0 for _ in 1:p.num_targets],
        investment_made_surface = [false for _ in 1:p.num_targets],
        investment_made_underground = [false for _ in 1:p.num_targets],
        explored = [false for _ in 1:p.num_targets],
        ore_price_per_ton = p.initial_ore_price_per_ton,
        restored = [false for _ in 1:p.num_targets]
    )

    # Combine the states into a discrete distribution
    return SparseCat([s0, s1], [0.5, 0.5])  # Equal probability for both initial states
end

# function POMDPs.initialstate(p::SusMinExPOMDP)
#     s0 = State(
#         grade = [rand(p.rng, p.grade_discretization) for i in 1:p.num_targets],
#         volume = [rand(p.rng, p.volume_discretization) for i in 1:p.num_targets],
#         d_top = [rand(p.rng, p.d_top_discretization) for i in 1:p.num_targets],
#         d_bottom = [rand(p.rng, p.d_bottom_discretization) for i in 1:p.num_targets],
#         sustainability_score = [rand(p.rng, p.sustainability_score_discretization) for i in 1:p.num_targets],
#         surface_mine_opened = [false for i in 1:p.num_targets],
#         underground_mine_opened = [false for i in 1:p.num_targets],
#         time_operated = [0 for _ in 1:p.num_targets],
#         investment_made_surface = [false for _ in 1:p.num_targets],
#         investment_made_underground = [false for _ in 1:p.num_targets],
#         explored = [false for _ in 1:p.num_targets],
#         ore_price_per_ton = p.initial_ore_price_per_ton,  
#         restored = [false for _ in 1:p.num_targets]       
#     )

#     s1 = State(
#         grade = [rand(p.rng, p.grade_discretization) for i in 1:p.num_targets],
#         volume = [rand(p.rng, p.volume_discretization) for i in 1:p.num_targets],
#         d_top = [rand(p.rng, p.d_top_discretization) for i in 1:p.num_targets],
#         d_bottom = [rand(p.rng, p.d_bottom_discretization) for i in 1:p.num_targets],
#         sustainability_score = [rand(p.rng, p.sustainability_score_discretization) for i in 1:p.num_targets],
#         surface_mine_opened = [false for i in 1:p.num_targets],
#         underground_mine_opened = [false for i in 1:p.num_targets],
#         time_operated = [0 for _ in 1:p.num_targets],
#         investment_made_surface = [false for _ in 1:p.num_targets],
#         investment_made_underground = [false for _ in 1:p.num_targets],
#         explored = [false for _ in 1:p.num_targets],
#         ore_price_per_ton = p.initial_ore_price_per_ton,  # Initialize with a parameter from the model
#         restored = [false for _ in 1:p.num_targets]       # Initialize restored status
#     )

#     return SparseCat([s0, s1], [0.5, 0.5])
# end


## 8. Transition Function (POMDPs.transition)
# This function updates the state based on the chosen action, including opening or closing mines, advancing operation time, and degrading resources for active mines.
# To model the fluctuations in ore price with an average increase over time, we can use a 
# Geometric Brownian Motion (GBM), which is commonly used to simulate stock prices and commodity prices.
# The GBM model is given by:
# 𝑑𝑃𝑡 = 𝜇𝑃𝑡 𝑑𝑡 + 𝜎𝑃𝑡 𝑑𝑊𝑡
# Where:
# 𝑃: Price at time 𝑡
# 𝜇: Expected growth rate
# 𝜎: Volatility
# 𝑑𝑊𝑡: Wiener process (random normal variable)
# We can discretize this to simulate annual changes:
# 𝑃𝑡+1 = 𝑃𝑡×𝑒(𝜇−1/2𝜎^2)^Δ𝑡+𝜎sqr(Δ𝑡𝜖)
# Where 𝜖 is a standard normal random variable.

function POMDPs.transition(p::SusMinExPOMDP, s::State, a::Action)
    sp = deepcopy(s)  # Create a copy of the current state to update

    # Enforce action validity
    valid_actions = actions(p, s)
    if a ∉ valid_actions
        a = NoAction
    end

    # Handle actions
    if a in [EXPLORE1, EXPLORE2, EXPLORE3, EXPLORE4, EXPLORE5]
        site_index = Int(a) - Int(EXPLORE1) + 1
        sp.explored[site_index] = true

    elseif a in [INVEST_SURFACE1, INVEST_SURFACE2, INVEST_SURFACE3, INVEST_SURFACE4, INVEST_SURFACE5]
        site_index = Int(a) - Int(INVEST_SURFACE1) + 1
        sp.investment_made_surface[site_index] = true
        sp.surface_mine_active[site_index] = true

    elseif a in [INVEST_UNDERGROUND1, INVEST_UNDERGROUND2, INVEST_UNDERGROUND3, INVEST_UNDERGROUND4, INVEST_UNDERGROUND5]
        site_index = Int(a) - Int(INVEST_UNDERGROUND1) + 1
        sp.investment_made_underground[site_index] = true
        sp.underground_mine_active[site_index] = true

    elseif a in [RESTORE1, RESTORE2, RESTORE3, RESTORE4, RESTORE5]
        site_index = Int(a) - Int(RESTORE1) + 1
        sp.surface_mine_active[site_index] = false
        sp.underground_mine_active[site_index] = false
        sp.investment_made_surface[site_index] = false
        sp.investment_made_underground[site_index] = false
        sp.time_operated[site_index] = 0
        sp.restored[site_index] = true
    end

    # Update state for all active mining operations
    for i in 1:p.num_targets
        if sp.surface_mine_active[i] || sp.underground_mine_active[i]
            sp.time_operated[i] += 1
            sp.grade[i] = max(0.0, sp.grade[i] - p.Δgrade)
            sp.volume[i] = max(0.0, sp.volume[i] - p.Δvolume)
            sp.d_top[i] += p.Δd_top
            sp.sustainability_score[i] += p.Δsustainability_score
        end
    end

    # Update ore price per ton using GBM
    μ = p.ore_price_mean_growth
    σ = p.ore_price_volatility
    Δt = 1.0  # Assuming time step is one year
    ε = randn(p.rng)  # Standard normal random variable

    sp.ore_price_per_ton = s.ore_price_per_ton * exp((μ - 0.5 * σ^2) * Δt + σ * sqrt(Δt) * ε)

    return Deterministic(sp)
end


## 9. Observation Functions (POMDPs.observation)
# Observation function: model the information obtained from exploration actions.

function POMDPs.observation(p::SusMinExPOMDP, s::State, a::Action, sp::State)
    # If the action is an exploration action, generate noisy observations
    if a in [EXPLORE1, EXPLORE2, EXPLORE3, EXPLORE4, EXPLORE5]
        site_index = Int(a) - Int(EXPLORE1) + 1  # Determine which site is being explored
        
        # Generate normal distributions for the observations based on the true state values
        dist_grade = Normal(sp.grade[site_index], p.σ_grade)
        dist_volume = Normal(sp.volume[site_index], p.σ_volume)
        dist_d_top = Normal(sp.d_top[site_index], p.σ_d_top)
        dist_d_bottom = Normal(sp.d_bottom[site_index], p.σ_d_bottom)
        dist_sustainability_score = Normal(sp.sustainability_score[site_index], p.σ_sustainability_score)
        
        # Create a joint distribution for the observations
        joint_dist = product_distribution(dist_grade, dist_volume, dist_d_top, dist_d_bottom, dist_sustainability_score)
        
        # Return the joint distribution for the observations
        return joint_dist
    else
        # If the action is not an exploration action, return sentinel values
        # indicating no observation (e.g., -1 for each field)
        sentinel_dist = DiscreteNonParametric([-1.0], [1.0])
        return product_distribution(sentinel_dist, sentinel_dist, sentinel_dist, sentinel_dist, sentinel_dist)
    end
end


## 10. Reward Function (POMDPs.reward)
# The reward function now calculates profit based on ore volume and grade when mines are open.
# revenue = ore_price_per_ton × grade × volume

function POMDPs.reward(p::SusMinExPOMDP, s::State, a::Action)
    r = 0.0
    ore_price_per_ton = s.ore_price_per_ton

    if a in [EXPLORE1, EXPLORE2, EXPLORE3, EXPLORE4, EXPLORE5]
        r -= p.cost_explore
        r -= p.sustainability_cost_explore

    elseif a in [INVEST_SURFACE1, INVEST_SURFACE2, INVEST_SURFACE3, INVEST_SURFACE4, INVEST_SURFACE5]
        r -= p.cost_invest_surface
        r -= p.sustainability_cost_invest_surface

    elseif a in [INVEST_UNDERGROUND1, INVEST_UNDERGROUND2, INVEST_UNDERGROUND3, INVEST_UNDERGROUND4, INVEST_UNDERGROUND5]
        r -= p.cost_invest_underground
        r -= p.sustainability_cost_invest_underground

    elseif a in [RESTORE1, RESTORE2, RESTORE3, RESTORE4, RESTORE5]
        r -= p.cost_restore_mine
        r += p.sustainability_cost_restore_mine
    end

    for i in 1:p.num_targets
        if s.surface_mine_active[i]
            r -= p.cost_operate_surface_mine
            r -= p.sustainability_cost_operate_surface_mine
            r += ore_price_per_ton * s.grade[i] * p.Δvolume
        elseif s.underground_mine_active[i]
            r -= p.cost_operate_underground_mine
            r -= p.sustainability_cost_operate_underground_mine
            r += ore_price_per_ton * s.grade[i] * p.Δvolume
        end
    end

    return r
end


#belief
POMDPs.initialize_belief(pomdp::SusMinExPOMDP) = POMDPs.initialstate(pomdp)
POMDPs.discount(p::SusMinExPOMDP) = p.discount

function stepthrough(pomdp::SusMinExPOMDP, policy, belief_updater, b0, s0, max_steps, rng)
    hist = []
    s = s0
    b = b0
    for t in 1:max_steps
        a = action(policy, b, s)        
        sp = rand(rng, transition(pomdp, s, a))
        o = rand(rng, observation(pomdp, s, a, sp))
        r = reward(pomdp, s, a)
        b = update(belief_updater, b, a, o)
        push!(hist, (t=t, s=s, a=a, r=r, sp=sp, o=o, b=b))
        s = sp
    end
    return hist
end