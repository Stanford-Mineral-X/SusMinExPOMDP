## 1. Importing Required Packages

using Parameters        # For easy struct initialization with default parameters
using POMDPs            # POMDPs.jl framework for defining POMDP models
using POMDPModelTools   # Utility tools for POMDP modeling
using Random            # Provides random number generation functions
using Distributions     # For working with probability distributions


## 2. Defining the State Structure
# This struct represents the state of the POMDP. 
# Containing information about each mining target. 
# Grade, volume, distances, sustainability score. 
# Also whether the mine is open (surface or underground).

@with_kw struct State
    grade::Vector{Float64}                 # Vector representing the ore grade at each site
    volume::Vector{Float64}                # Vector representing the ore volume at each site
    d_top::Vector{Float64}                 # Vector representing the distance from the top of each ore deposit
    d_bottom::Vector{Float64}              # Vector representing the distance from the bottom of each ore deposit
    sustainability_score::Vector{Float64}  # Vector representing sustainability scores for each site
    surface_mine_opened::Vector{Bool}      # Boolean vector indicating if surface mining is open at each site
    underground_mine_opened::Vector{Bool}  # Boolean vector indicating if underground mining is open at each site
    time_operated::Vector{Int64}           # Vector tracking how long mining operations have been ongoing at each site
end


## 3. Defining Actions Using @enum
# This enumeration defines different actions that can be taken at each site:
# EXPLORE actions (1-5)
# SURFACE_MINE actions (6-10) 
# UNDERGROUND_MINE actions (11-15) 
# RESTORE actions (16-20)
# @enum Action EXPLORE1 = 1 EXPLORE2 = 2 EXPLORE3 = 3 EXPLORE4 = 4 EXPLORE5 = 5 SURFACE_MINE1 = 6 SURFACE_MINE2 = 7 SURFACE_MINE3 = 8 SURFACE_MINE4 = 9 SURFACE_MINE5 = 10 UNDERGROUND_MINE1 = 11 UNDERGROUND_MINE2 = 12 UNDERGROUND_MINE3 = 13 UNDERGROUND_MINE4 = 14 UNDERGROUND_MINE5 = 15 RESTORE1 = 16 RESTORE2 = 17 RESTORE3 = 18 RESTORE4 = 19 RESTORE5 = 20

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
end


## 4. Defining the POMDP Model (SusMinExPOMDP)
# This struct defines the POMDP problem.
# Include the state space discretization, transition parameters, and other model-specific parameters.

@with_kw mutable struct SusMinExPOMDP <: POMDP{State, Action, Any}
    # Model parameters
    num_targets::Int64 = 5                      # Number of mining targets
    T::Int64 = 10                               # Time horizon
    discount::Float64 = 0.9                     # Discount factor for future rewards
    # Discretization settings for various state variables
    grade_discretization = [0.1, 0.3, 0.5]      
    volume_discretization = [1000, 3000, 5000]  
    d_top_discretization = [50, 100, 150]       
    d_bottom_discretization = [100, 200, 300]   
    sustainability_score_discretization = [0, -1, -3, -5] 
    surface_mine_opened_discretization = [true, false]
    underground_mine_opened_discretization = [true, false]
    time_operated_discretization = 1:T          
    rng = MersenneTwister(1)                    # Random number generator seed
    Δgrade = 0.1                                # Change in grade per time step
    Δvolume = 1000                              # Change in volume per time step
    Δd_top = 5                                  # Change in distance from the top
    Δsustainability_score = -0.5                # Change in sustainability score
    # New observation noise parameters
    σ_grade::Float64 = 0.01
    σ_volume::Float64 = 100.0
    σ_d_top::Float64 = 5.0
    σ_d_bottom::Float64 = 10.0
    σ_sustainability_score::Float64 = 0.1
    # Additional parameters can be added for costs, etc.
end


## 5. Defining State Space (POMDPs.states)
# Generates all possible states based on the discretization of each state variable.
# It creates a list of all combinations.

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
#Returns a list of all possible actions.

function POMDPs.actions(p::SusMinExPOMDP)
    return [EXPLORE1, EXPLORE2, EXPLORE3, EXPLORE4, EXPLORE5, 
            SURFACE_MINE1, SURFACE_MINE2, SURFACE_MINE3, SURFACE_MINE4, SURFACE_MINE5, 
            UNDERGROUND_MINE1, UNDERGROUND_MINE2, UNDERGROUND_MINE3, UNDERGROUND_MINE4, UNDERGROUND_MINE5, 
            RESTORE1, RESTORE2, RESTORE3, RESTORE4, RESTORE5]
end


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
    return Deterministic(s0)
end


## 8. Transition Function (POMDPs.transition)
# This function updates the state based on the chosen action.
# It includes opening or closing mines, advancing operation time, and degrading resources for active mines.

function POMDPs.transition(p::SusMinExPOMDP, s::State, a::Action)

    sp = deepcopy(s)  # Create a copy of the current state to update

    # Update mine status based on action
    # to update s.surface_mine_opened and s.underground_mine_opened give the action open mines or restore mines
    if a in [SURFACE_MINE1, SURFACE_MINE2, SURFACE_MINE3, SURFACE_MINE4, SURFACE_MINE5]
        sp.surface_mine_opened[a - SURFACE_MINE1 + 1] = true        
    elseif a in [UNDERGROUND_MINE1, UNDERGROUND_MINE2, UNDERGROUND_MINE3, UNDERGROUND_MINE4, UNDERGROUND_MINE5]
        sp.underground_mine_opened[a - UNDERGROUND_MINE1 + 1] = true
    elseif a in [RESTORE1, RESTORE2, RESTORE3, RESTORE4, RESTORE5]
        sp.surface_mine_opened[a - RESTORE1 + 1] = false
        sp.underground_mine_opened[a - RESTORE1 + 1] = false
    end

    # Update time operated for open mines
    # to update s.time_operated for any opened mines
    for i in 1:p.num_targets
        if sp.surface_mine_opened[i] || sp.underground_mine_opened[i]
            sp.time_operated[i] += 1
        end
    end

    # Update state variables for open mines
    # For any opened mine: 
    # the grade of the ore decreases by Δgrade 
    # the volume of the ore decreases by Δvolume 
    # the distance from the top increases by Δd_top 
    # the sustainability score increases by Δsustainability_score (in negative sense)
    for i in 1:p.num_targets
        if sp.surface_mine_opened[i] || sp.underground_mine_opened[i]
            sp.grade[i] -= p.Δgrade
            sp.volume[i] -= p.Δvolume
            sp.d_top[i] += p.Δd_top
            sp.sustainability_score[i] += p.Δsustainability_score
        end
    end

    return Deterministic(sp)  # Return the updated state deterministically
end


## 9. Observation Function (POMDPs.observation)
# This function generates noisy observations based on the true state values.
# It returns a joint distribution for the observations.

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

# observation function
# if we take action explore at site i, we get
#1. the grade of the ore at site i = Normal(grade[i], σ_grade) #TODO: add σ_grade to the problem struct
#2. the volume of the ore at site i = Normal(volume[i], σ_volume) #TODO: add σ_volume to the problem struct
#3. the distance from the top at site i = Normal(d_top[i], σ_d_top) #TODO: add σ_d_top to the problem struct
#4. the distance from the bottom at site i = Normal(d_bottom[i], σ_d_bottom) #TODO: add σ_d_bottom to the problem struct
#5. the sustainability score at site i = Normal(sustainability_score[i], σ_sustainability_score) #TODO: add σ_sustainability_score to the problem struct
# dist_gi = Normal(0.1, 0.01)
# dist_vi = Normal(0.3, 0.01)
# dist_d_topi = Normal(50, 5)
# dist_d_bottomi = Normal(100, 10)
# dist_sustainability_scorei = Normal(0, 0.1)
# joint_dist = product_distribution(dist_gi, dist_vi, dist_d_topi, dist_d_bottomi, dist_sustainability_scorei)
# rand(joint_dist)
#define the function POMDPS.observation(....)
#if action  is explore:
    #identify the site number i
    #construct the product_distirbution above
    #return the product_distribution
#we will do together: adding sentinel distribution so that the observation will return -1 for unexplored site at time t, and the actual observation at time t for the explored site



#reward function POMDPs.reward(....)
#initiate r = 0
#if we explore, some cost is incurred TODO: add cost of exploration to the problem struct
# r += -p.cost_explore
#if we open an underground mine, some cost is incurred (more than surface mine): TODO: add cost of opening mines to the problem struct
# r += -p.cost_open_underground_mine 
#if we restore a mine, some cost is incurred: TODO: add cost of restoring mines to the problem struct
# r += -p.cost_restore_mine
#return r




## 10. Overloading Basic Arithmetic for Actions
#create a base fcuntion - or + for action1 action2 = Int(action1) + Int(action2)
Base.:+(a::Action, b::Action) = Int(a) + Int(b)
Base.:-(a::Action, b::Action) = Int(a) - Int(b)
# Defines addition and subtraction operations for Action enums, allowing arithmetic operations between them.


## 11. Testing the Model
rng = MersenneTwister(2)   # Set a random number generator
p = SusMinExPOMDP()        # Create an instance of the POMDP
p_0 = initialstate(p)      # Get the initial state
s0 = rand(rng, p_0)        # Sample the initial state
a = rand(rng, actions(p))  # Select a random action
p_sp = transition(p, s0, a) # Get the next state distribution based on the transition
sp = rand(rng, p_sp)        # Sample the next state


#next steps:
s = deepcopy(sp)
a = rand(rng, actions(p))
# reward function
# rand


## Testing the Observation Function
# Create an instance of the POMDP
p = SusMinExPOMDP()
# Get an initial state
p_0 = initialstate(p)
s0 = rand(p.rng, p_0)
# Select an exploration action
a = EXPLORE2
# Transition to a new state
p_sp = transition(p, s0, a)
sp = rand(p.rng, p_sp)
# Get the observation
obs_dist = POMDPs.observation(p, s0, a, sp)
# Sample from the observation distribution
obs = rand(p.rng, obs_dist)
# Print the observation
println("Observation: ", obs)
