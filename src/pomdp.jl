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

@with_kw struct State
    grade::Vector{Float64}                 # Vector representing the deposit average grade at each site
    volume::Vector{Float64}                # Vector representing the deposit average volume at each site
    d_top::Vector{Float64}                 # Vector representing the depth distance from the surface to the top of each ore body
    d_bottom::Vector{Float64}              # Vector representing the depth distance from the surface to the bottom of each ore body
    sustainability_score::Vector{Float64}  # Vector representing sustainability scores for each site
    surface_mine_opened::Vector{Bool}      # Boolean vector indicating if surface mining is open at each site
    underground_mine_opened::Vector{Bool}  # Boolean vector indicating if underground mining is open at each site
    time_operated::Vector{Int64}           # Vector tracking how long mining operations have been ongoing at each site
end


## 3. Defining Actions Using @enum
# This enumeration defines different actions that can be taken at each site:
# - EXPLORE actions (1-5)
# - SURFACE_MINE actions (6-10)
# - UNDERGROUND_MINE actions (11-15)
# - RESTORE actions (16-20)

@enum Action begin
    EXPLORE1 = 1
    EXPLORE2 = 2
    EXPLORE3 = 3
    EXPLORE4 = 4
    EXPLORE5 = 5
    SURFACE_MINE1 = 6
    SURFACE_MINE2 = 7
    SURFACE_MINE3 = 8
    SURFACE_MINE4 = 9
    SURFACE_MINE5 = 10
    UNDERGROUND_MINE1 = 11
    UNDERGROUND_MINE2 = 12
    UNDERGROUND_MINE3 = 13
    UNDERGROUND_MINE4 = 14
    UNDERGROUND_MINE5 = 15
    RESTORE1 = 16
    RESTORE2 = 17
    RESTORE3 = 18
    RESTORE4 = 19
    RESTORE5 = 20
    NoAction = 21  
end
# @enum Action EXPLORE1 = 1 EXPLORE2 = 2 EXPLORE3 = 3 EXPLORE4 = 4 EXPLORE5 = 5 SURFACE_MINE1 = 6 SURFACE_MINE2 = 7 SURFACE_MINE3 = 8 SURFACE_MINE4 = 9 SURFACE_MINE5 = 10 UNDERGROUND_MINE1 = 11 UNDERGROUND_MINE2 = 12 UNDERGROUND_MINE3 = 13 UNDERGROUND_MINE4 = 14 UNDERGROUND_MINE5 = 15 RESTORE1 = 16 RESTORE2 = 17 RESTORE3 = 18 RESTORE4 = 19 RESTORE5 = 20

Base.:+(a::Action, b::Action) = Int(a) + Int(b)
Base.:-(a::Action, b::Action) = Int(a) - Int(b)

## 4. Defining the POMDP Model (SusMinExPOMDP)
# This struct defines the POMDP problem.
# It includes the cost, the state space discretization, transition parameters, and other model-specific parameters.

@with_kw mutable struct SusMinExPOMDP <: POMDP{State, Action, Any}
    # Model parameters
    num_targets::Int64 = 5                                      # Number of mining targets
    T::Int64 = 10                                               # Time horizon (years)
    discount::Float64 = 0.9                                     # Discount factor for future rewards

    # Exploration costs
    cost_explore::Float64 = 200.0                               # Cost of exploration in thousands of dollars  
    sustainability_cost_explore::Float64 = 50.0                 # Small sustainability cost during exploration
    
    # Mining costs
    cost_open_underground_mine::Float64 = 2000.0                # Cost of opening an underground mine in thousands of dollars
    sustainability_cost_open_underground_mine::Float64 = 100.0  # Sustainability cost of opening an underground mine in thousands of dollars
    cost_open_surface_mine::Float64 = 4000.0                    # Cost of opening a surface mine in thousands of dollars
    sustainability_cost_open_surface_mine::Float64 = 300.0      # Sustainability cost of opening a surface mine in thousands of dollars
    
    # Restoration costs
    cost_restore_mine::Float64 = 2000.0                         # Cost of restoring a mine
    sustainability_cost_restore_mine::Float64 = 1000.0          # Sustainability cost of restoring a mine 

    # State space discretization
    grade_discretization = [0.1, 0.3, 0.5]                      # In percentage
    volume_discretization = [1000, 3000, 5000]                  # In tonnes in cubic meters
    d_top_discretization = [50, 100, 150]                       # In meters
    d_bottom_discretization = [100, 200, 300]                   # In meters
    sustainability_score_discretization = [0, -1, -3, -10]      # In percentage
    surface_mine_opened_discretization = [true, false]          # Boolean
    underground_mine_opened_discretization = [true, false]      # Boolean
    time_operated_discretization = 1:T                          # In years
    
    # Transition parameters
    rng = MersenneTwister(1)                                    # Random number generator seed
    Δgrade = 0.1                                                # Change in grade per time step
    Δvolume = 1000                                              # Change in volume per time step
    Δd_top = 5                                                  # Change in distance from the top
    Δsustainability_score = -0.5                                # Change in sustainability score
    
    # New observation noise parameters
    σ_grade::Float64 = 0.01                                     # Standard deviation of the grade observation noise
    σ_volume::Float64 = 100.0                                   # Standard deviation of the volume observation noise
    σ_d_top::Float64 = 5.0                                      # Standard deviation of the d_top observation noise   
    σ_d_bottom::Float64 = 10.0                                  # Standard deviation of the d_bottom observation noise
    σ_sustainability_score::Float64 = 0.1                       # Standard deviation of the sustainability score observation noise

end


## 5. Defining State Space (POMDPs.states)
# Generates all possible states based on the discretization of each state variable, creating a list of all combinations.

function POMDPs.states(p::SusMinExPOMDP)
    states = []
    for grade in p.grade_discretization
        for volume in p.volume_discretization
            for d_top in p.d_top_discretization
                for d_bottom in p.d_bottom_discretization
                    for sustainability_score in p.sustainability_score_discretization
                        for surface_mine_opened in p.surface_mine_opened_discretization
                            for underground_mine_opened in p.underground_mine_opened_discretization
                                for time_operated in p.time_operated_discretization
                                    push!(states, State(grade, volume, d_top, d_bottom, sustainability_score, surface_mine_opened, underground_mine_opened, time_operated))
                                end
                            end
                        end
                    end
                end
            end
        end
    end
    return states
end


## 6. Defining Action Space (POMDPs.actions)
# Initial Phase (Exploration or No Action):
# - Start with exploration or no action, possibly adding a check for high sustainability risk.
# Transition to Mining (Surface or Underground):
# - Allow the transition to mining (either surface or underground) only after exploration.
# Surface Mining:
# - Allow surface mining actions while the depth is less than or equal to 200 meters.
# - Allow a transition to underground mining once the depth exceeds 200 meters.
# Maximizing NPV:
# - Continue mining (surface or underground) until profitability is achieved, then allow the transition to restoration.

# Updated POMDPs.actions function with NoAction logic
function POMDPs.actions(p::SusMinExPOMDP, s::State)
    available_actions = []

    # High sustainability risk check: allow only NoAction if risk is high (e.g., score ≤ -10)
    if minimum(s.sustainability_score) <= -10
        return [NoAction]  # Only NoAction available due to high sustainability risk
    end

    # Phase 1: Exploration phase (if no mines are open yet)
    if all(!s.surface_mine_opened) && all(!s.underground_mine_opened)
        push!(available_actions, EXPLORE1, EXPLORE2, EXPLORE3, EXPLORE4, EXPLORE5, NoAction)
    
    # Phase 2: Mining phase - transitioning from exploration to mining
    elseif any(s.surface_mine_opened) || any(s.underground_mine_opened)
        # Check if surface mining is allowed based on depth
        for i in 1:p.num_targets
            if !s.surface_mine_opened[i] && !s.underground_mine_opened[i] && s.d_top[i] <= 200
                # Allow opening surface mines if depth condition is met
                push!(available_actions, Action(SURFACE_MINE1 + i - 1))
            elseif s.surface_mine_opened[i]
                # Allow continued surface mining or transitioning to underground if depth > 200
                push!(available_actions, Action(SURFACE_MINE1 + i - 1))
                if s.d_top[i] > 200
                    push!(available_actions, Action(UNDERGROUND_MINE1 + i - 1))
                end
            elseif s.underground_mine_opened[i]
                # Allow continued underground mining
                push!(available_actions, Action(UNDERGROUND_MINE1 + i - 1))
            end
        end
        # Include NoAction if mining is an option
        push!(available_actions, NoAction)
    end

    # Phase 3: Restoration phase - after maximizing NPV
    for i in 1:p.num_targets
        if (s.surface_mine_opened[i] || s.underground_mine_opened[i]) && s.volume[i] <= 0
            # Allow restoration if NPV maximized (indicated here by volume depleted)
            push!(available_actions, Action(RESTORE1 + i - 1))
        end
    end

    return available_actions
end

## Returns a list of all possible actions.
# function POMDPs.actions(p::SusMinExPOMDP)
#     return [EXPLORE1, EXPLORE2, EXPLORE3, EXPLORE4, EXPLORE5, 
#             SURFACE_MINE1, SURFACE_MINE2, SURFACE_MINE3, SURFACE_MINE4, SURFACE_MINE5, 
#             UNDERGROUND_MINE1, UNDERGROUND_MINE2, UNDERGROUND_MINE3, UNDERGROUND_MINE4, UNDERGROUND_MINE5, 
#             RESTORE1, RESTORE2, RESTORE3, RESTORE4, RESTORE5]
# end


## 7. Initial State Function (POMDPs.initialstate)
# Creates an initial state by randomly assigning values to each parameter based on the discretizations.

function POMDPs.initialstate(p::SusMinExPOMDP)
    s0 = State(
        grade = [rand(p.rng, p.grade_discretization) for i in 1:p.num_targets],
        volume = [rand(p.rng, p.volume_discretization) for i in 1:p.num_targets],
        d_top = [rand(p.rng, p.d_top_discretization) for i in 1:p.num_targets],
        d_bottom = [rand(p.rng, p.d_bottom_discretization) for i in 1:p.num_targets],
        sustainability_score = [rand(p.rng, p.sustainability_score_discretization) for i in 1:p.num_targets],
        surface_mine_opened = [false for i in 1:p.num_targets],
        underground_mine_opened = [false for i in 1:p.num_targets],
        time_operated = [0 for i in 1:p.num_targets]
    )

    s1 = State(
        grade = [rand(p.rng, p.grade_discretization) for i in 1:p.num_targets],
        volume = [rand(p.rng, p.volume_discretization) for i in 1:p.num_targets],
        d_top = [rand(p.rng, p.d_top_discretization) for i in 1:p.num_targets],
        d_bottom = [rand(p.rng, p.d_bottom_discretization) for i in 1:p.num_targets],
        sustainability_score = [rand(p.rng, p.sustainability_score_discretization) for i in 1:p.num_targets],
        surface_mine_opened = [false for i in 1:p.num_targets],
        underground_mine_opened = [false for i in 1:p.num_targets],
        time_operated = [0 for i in 1:p.num_targets]
    )


    return SparseCat([s0, s1], [0.5, 0.5])
end


## 8. Transition Function (POMDPs.transition)
# This function updates the state based on the chosen action, including opening or closing mines, advancing operation time, and degrading resources for active mines.

function POMDPs.transition(p::SusMinExPOMDP, s::State, a::Action)

    sp = deepcopy(s)  # Create a copy of the current state to update

    # Update mine status based on action
    if a in [SURFACE_MINE1, SURFACE_MINE2, SURFACE_MINE3, SURFACE_MINE4, SURFACE_MINE5]
        sp.surface_mine_opened[a - SURFACE_MINE1 + 1] = true        
    elseif a in [UNDERGROUND_MINE1, UNDERGROUND_MINE2, UNDERGROUND_MINE3, UNDERGROUND_MINE4, UNDERGROUND_MINE5]
        sp.underground_mine_opened[a - UNDERGROUND_MINE1 + 1] = true
    elseif a in [RESTORE1, RESTORE2, RESTORE3, RESTORE4, RESTORE5]
        sp.surface_mine_opened[a - RESTORE1 + 1] = false
        sp.underground_mine_opened[a - RESTORE1 + 1] = false
    end

    # Update time operated for open mines
    for i in 1:p.num_targets
        if sp.surface_mine_opened[i] || sp.underground_mine_opened[i]
            sp.time_operated[i] += 1
        end
    end

    # Update state variables for open mines
    # For any opened mine: 
    # the grade of the ore decreases by Δgrade, 
    # the volume of the ore decreases by Δvolume, 
    # the distance from the top increases by Δd_top, 
    # the sustainability score increases by Δsustainability_score (in negative sense)
    for i in 1:p.num_targets
        if sp.surface_mine_opened[i] || sp.underground_mine_opened[i]
            sp.grade[i] -= p.Δgrade
            sp.volume[i] -= p.Δvolume
            sp.d_top[i] += p.Δd_top
            sp.sustainability_score[i] += p.Δsustainability_score
        end
    end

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
    r = 0.0  # Initialize reward
    
    # Parameters for mining profit
    ore_price_per_ton = 50.0  # Price per ton of ore mined, in thousands of dollars

    # Exploration cost
    if a in [EXPLORE1, EXPLORE2, EXPLORE3, EXPLORE4, EXPLORE5]      # Check if the action is an exploration action
        r -= p.cost_explore                                         # Exploration cost          
        r -= p.sustainability_cost_explore                          # Sustainability cost during exploration
    
    # Underground mining costs and profit
    elseif a in [UNDERGROUND_MINE1, UNDERGROUND_MINE2, UNDERGROUND_MINE3, UNDERGROUND_MINE4, UNDERGROUND_MINE5]
        site_index = a - UNDERGROUND_MINE1 + 1
        r -= p.cost_open_underground_mine                           # Cost of opening an underground mine
        r -= p.sustainability_cost_open_underground_mine            # Sustainability cost of opening an underground mine
        # Calculate revenue based on volume and grade
        revenue = ore_price_per_ton * s.grade[site_index] * s.volume[site_index]
        r += revenue                                                # Add profit from mining

    # Surface mining costs and profit
    elseif a in [SURFACE_MINE1, SURFACE_MINE2, SURFACE_MINE3, SURFACE_MINE4, SURFACE_MINE5]
        site_index = a - SURFACE_MINE1 + 1
        r -= p.cost_open_surface_mine                               # Cost of opening a surface mine
        r -= p.sustainability_cost_open_surface_mine                # Sustainability cost of opening a surface mine
        # Calculate revenue based on volume and grade
        revenue = ore_price_per_ton * s.grade[site_index] * s.volume[site_index]
        r += revenue                                                # Add profit from mining

    # Restoration costs and sustainability recovery
    elseif a in [RESTORE1, RESTORE2, RESTORE3, RESTORE4, RESTORE5]
        r -= p.cost_restore_mine                                    # Cost of restoring a mine  
        r += p.sustainability_cost_restore_mine                     # Sustainability recovery benefit
    end
    
    return r
end





# ## 10. Reward Function (POMDPs.reward)
# # The reward function calculates the reward based on the action taken and the resulting state.

# function POMDPs.reward(p::SusMinExPOMDP, s::State, a::Action)
#     r = 0.0  # Initialize reward
    
#     # Exploration cost
#     if a in [EXPLORE1, EXPLORE2, EXPLORE3, EXPLORE4, EXPLORE5]      # Check if the action is an exploration action
#         r -= p.cost_explore                                         # Exploration cost          
#         r -= p.sustainability_cost_explore                          # New sustainability cost during exploration
    
#     # Underground mining costs
#     elseif a in [UNDERGROUND_MINE1, UNDERGROUND_MINE2, UNDERGROUND_MINE3, UNDERGROUND_MINE4, UNDERGROUND_MINE5]     # Check if the action is an underground mining action
#         r -= p.cost_open_underground_mine                           # Cost of opening an underground mine
#         r -= p.sustainability_cost_open_underground_mine            # Sustainability cost of opening an underground mine
    
#     # Surface mining costs
#     elseif a in [SURFACE_MINE1, SURFACE_MINE2, SURFACE_MINE3, SURFACE_MINE4, SURFACE_MINE5]                         # Check if the action is a surface mining action
#         r -= p.cost_open_surface_mine                               # Cost of opening a surface mine
#         r -= p.sustainability_cost_open_surface_mine                # Sustainability cost of opening a surface mine
    
#     # Restoration costs and sustainability recovery
#     elseif a in [RESTORE1, RESTORE2, RESTORE3, RESTORE4, RESTORE5]  # Check if the action is a restoration action
#         r -= p.cost_restore_mine                                    # Cost of restoring a mine  
#         r += p.sustainability_cost_restore_mine                     # Sustainability recovery benefit
#     end
    
#     return r
# end


#belief
POMDPs.initialize_belief(pomdp::SusMinExPOMDP) = initialstate(pomdp)
POMDPs.discount(p::SusMinExPOMDP) = p.discount