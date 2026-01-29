# ========================================================================================
# DESCRIPTION:
#   This file defines the core Partially Observable Markov Decision Process (POMDP)
#   model for the Mineral Exploration problem. It specifies the State space, Action space,
#   Observations, Transition dynamics, and Reward function.
#
# KEY COMPONENTS:
#   1. System State (Resource geology, mine status, sustainability scores, financials).
#   2. Actions (Exploration, Surface/Underground Investment, Restoration).
#   3. Transition Dynamics (Mining depletion, price evolution, score degradation).
#   4. Observation Strategy (Noisy geological data, perfect status info).
#   5. Reward Function (Economic Profit minus Sustainability Penalties).
# ========================================================================================

# --- IMPORTS AND DEPENDENCIES ---
# using POMDPs            # POMDPs.jl framework for defining POMDP models
# using POMDPModelTools   # Utility tools for POMDP modeling
# using Random            # Provides random number generation functions
# using Distributions     # For working with probability distributions

# Required for @with_kw and distribution types used below
using Parameters
using Distributions
using POMDPModelTools: SparseCat, Deterministic


# --- 1. STATE DEFINITION ---
# The State struct captures the full latent state of the environment.
# Some variables are static (geology) and some are dynamic (mining status, prices).

@with_kw mutable struct State
    grade::Vector{Float64}                      # Vector representing the deposit average grade at each site
    tonnage::Vector{Float64}                    # Vector representing the deposit average tonnage at each site
    d_top::Vector{Float64}                      # Vector representing the depth distance from the surface to the top of each ore body
    sustainability_score::Vector{Float64}       # Vector representing sustainability scores for each site
    surface_mine_active::Vector{Bool}           # Boolean vector indicating if surface mining is active at each site
    underground_mine_active::Vector{Bool}       # Boolean vector indicating if underground mining is active at each site
    time_operated::Vector{Int64}                # Vector tracking how long mining operations have been ongoing at each site
    investment_made_surface::Vector{Bool}       # Vector tracking if investment has been made in surface mining at each site
    investment_made_underground::Vector{Bool}   # Vector tracking if investment has been made in underground mining at each site
    explored::Vector{Bool}                      # Vector tracking if exploration has been done at each site
    exploration_count::Vector{Int64}            # NEW: Tracks number of times each target has been explored
    ore_price_per_ton::Float64                  # Price per ton of ore mined, in Millions of dollars
    restored::Vector{Bool}                      # Boolean vector to track restoration status
    capex_bank::Float64                         # NEW: Accumulated CAPEX budget available (carries over year to year)
    
end


# --- 2. ACTION DEFINITION ---
# The Action enum enumerates all possible decisions the agent can make at each step.
# Indices:
#   1-5:   Explore Target i
#   6-10:  Invest Surface Target i
#   11-15: Invest Underground Target i
#   16-20: Restore Target i
#   21:    No Operation (Wait)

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

# --- 3. OBSERVATION DEFINITION ---
# The Observation struct defines the data packet received by the agent after an action.
# It includes noisy geological signals and precise financial/status updates.

@with_kw mutable struct Observation 
    grade::Float64
    tonnage::Float64
    d_top::Float64
    sustainability_score::Float64
    ore_price_per_ton::Float64
    capex_bank::Float64
end

# --- 4. POMDP DEFINITION ---
# The SusMinExPOMDP struct encapsulates the entire POMDP model, 
# including parameters for transitions and rewards.

@with_kw mutable struct SusMinExPOMDP <: POMDP{State, Action, Observation}
    # Initialize an RNG parameter
    rng::AbstractRNG = MersenneTwister()  # Default to a new RNG if not provided

    # Model parameters
    num_targets::Int64 = 5                                         # Number of mining targets
    T::Int64 = 30                                                  # Time horizon (years)
    discount::Float64 = 0.95                                       # Discount factor for future rewards (Was 0.9)

    # Ore price parameters
    initial_ore_price_per_ton::Float64 = 0.009                     # Initial price per ton in Millions of dollars ($9000/ton)
    ore_price_mean_growth::Float64 = 0.066                         # Average growth rate of copper prices over the last 10 years is 6.6%
    ore_price_volatility::Float64 = 0.1                            # Annual volatility (standard deviation)

    # Exploration costs
    cost_explore::Float64 = 5.0                                    # Cost of exploration in Millions of dollars (Was 100.0)
    
    # --- Financial Sustainability Parameters (Costs in Millions) ---
    cost_sust_explore::Float64 = 0.1                                # Small sustainability cost during exploration
    cost_sust_invest_surface::Float64 = 10.0                        # Sustainability cost of surface investment
    cost_sust_invest_underground::Float64 = 1.0                     # Sustainability cost of underground investment
    cost_sust_operate_surface::Float64 = 0.5                       # Base sustainability cost per year (Surface) - was 0.05
    cost_sust_operate_underground::Float64 = 0.1                   # Base sustainability cost per year (Underground) - was 0.01
    
    # Variable Sustainability Costs (Penalty per unit of negative score)
    cost_sust_penalty_scaling_surface::Float64 = 0.5                # Cost multiplier for surface mining score penalty
    cost_sust_penalty_scaling_underground::Float64 = 0.2            # Cost multiplier for underground mining score penalty

    # Event Penalties & Benefits
    cost_sust_warning_penalty::Float64 = 200.0                      # Penalty when score enters warning zone - was 200.0
    cost_sust_catastrophe_penalty::Float64 = 500.0                  # Penalty when score hits critical threshold - was 500.0
    value_sust_restoration::Float64 = 10.0                          # Benefit (Rebate/Reputation) for restoring a mine 

    # --- Physical Sustainability Parameters (Score Dynamics) ---
    impact_sust_surface::Float64 = -0.8                             # Score degradation per year (Surface)
    impact_sust_underground::Float64 = -0.4                         # Score degradation per year (Underground)
    
    threshold_sust_warning::Float64 = -8.0                          # Score threshold for warning penalty
    threshold_sust_critical::Float64 = -10.0                        # Score threshold for catastrophe (Game Over/Max Penalty)

    # Investment costs CAPEX   
    cost_invest_surface::Float64 = 310.0                           # Cost of investing in surface mining in Millions of dollars (Was 500.0)
    cost_invest_underground::Float64 = 600.0                       # Cost of investing in underground mining in Millions of dollars (Was 800.0)
    
    # Mining costs (operational costs per time step) OPEX
    cost_mining_surface_ore_per_ton::Float64 = 0.00003             # Cost per ton of ore mined (Surface) in Millions ($30/ton)
    cost_mining_underground_ore_per_ton::Float64 = 0.00005         # Cost per ton of ore mined (Underground) in Millions ($50/ton)
    
    # Restoration costs
    cost_restore_mine::Float64 = 50.0                              # Cost of restoring a mine in Millions of dollars (Was 200.0) 

    # Portfolio constraints (CAPEX budgeting)
    initial_budget::Float64 = 1000.0                               # Initial CAPEX budget (Millions)


    # State space discretization
    # Realistic Copper Grades: 0.4% (0.004) to 1.5% (0.015)
    # Using Beta distributions with positive skew (low alpha, high beta)
    grade_distributions::Vector{Distribution} = [
        Beta(2.0, 200.0),  # Mean ~1.0%
        Beta(3.0, 150.0),  # Mean ~2.0% (High Grade)
        Beta(2.0, 300.0),  # Mean ~0.66%
        Beta(2.5, 200.0),  # Mean ~1.2%
        Beta(1.5, 300.0)   # Mean ~0.5% (Low Grade)
    ] # In decimal fraction (e.g., 0.01 = 1%)

    tonnage_discretization::Vector{Distribution} = [
        Distributions.Uniform(30000000, 40000000),
        Distributions.Uniform(35000000, 45000000),
        Distributions.Uniform(40000000, 50000000),
        Distributions.Uniform(45000000, 55000000),
        Distributions.Uniform(30000000, 60000000)
    ] # In tonnes (Real world: ~43Mt)

    d_top_discretization = [50, 100, 150, 250, 300]                                              # In meters
    # d_bottom_discretization = [400, 500, 400, 600, 400]                                        # In meters
    # sustainability_score_discretization = [-10.0, -8.0, -1.0, -10.0, -7.8512670878695]         # 2 unsustainable targets in Northeast, 3 sustainable targets in Southeast
    sustainability_score_discretization = [-1.0, -1.0, -2.0, -1.0, -1.0]                         # All targets in Northeast
    surface_mine_opened_discretization = [true, false]                                           # Boolean
    underground_mine_opened_discretization = [true, false]                                       # Boolean
    time_operated_discretization = 1:T                                                           # In years

    
    # Transition parameters
    #rng = MersenneTwister()                                        # Random number generator seed
    Δgrade = -0.000                                                 # Change in grade per time step 
    # Δtonnage = 1000000                                            # Change in tonnage per time step
    Δtonnage_surface_mining::Float64 = 4000000.0                    # Change in tonnage per time step for surface mining (4Mt/yr throughput)
    Δtonnage_underground_mining::Float64 = 2000000.0                 # Change in tonnage per time step for underground mining
    Δd_top = 5                                                      # Change in distance from the top
    # Δsustainability_score removed (replaced by impact_sust_surface/underground)
    
    # # New observation
    # σ_grade::Float64 = 0.1                                          # Standard deviation of the grade observation noise
    # σ_tonnage::Float64 = 10000000.0                                 # Standard deviation of the tonnage observation noise
    # σ_d_top::Float64 = 10.0                                         # Standard deviation of the d_top observation noise   
    # σ_d_bottom::Float64 = 10.0                                      # Standard deviation of the d_bottom observation noise
    # σ_sustainability_score::Float64 = 0.1                           # Standard deviation of the sustainability score observation noise

    # Observation noise parameters (can be vectors or functions)
    # Option 1: Fixed noise levels for first, second, third+ observation
    σ_grade_schedule::Vector{Float64} = [0.1, 0.05, 0.025]
    σ_tonnage_schedule::Vector{Float64} = [10000000.0, 5000000.0, 2500000.0]
    σ_d_top_schedule::Vector{Float64} = [0.001, 0.001, 0.001] # Effectively certain after exploration
    # σ_d_bottom_schedule::Vector{Float64} = [10.0, 5.0, 2.5]
    σ_sustainability_score_schedule::Vector{Float64} = [0.1, 0.05, 0.025]


end

# --- 5. ACTION FILTERING LOGIC ---
# Determines which actions are legally permissible in a given state.
# Encodes constraints like budget, mine status, and restoration mandates.

function filtered_actions(p::SusMinExPOMDP, s::State)
    # 1. Check for Mandatory Restoration
    # If any mine has been invested in (surface or underground) but is no longer active (depleted/closed)
    # AND has not yet been restored, the agent MUST restore it.
    # This blocks all other actions until restoration is complete (or affordable).
    
    mandatory_restoration_actions = Action[]
    
    for i in 1:p.num_targets
        # Check if mine was opened (investment made) but is now closed (not active) and not yet restored
        was_opened = s.investment_made_surface[i] || s.investment_made_underground[i]
        is_closed = !s.surface_mine_active[i] && !s.underground_mine_active[i]
        
        if was_opened && is_closed && !s.restored[i]
            # We found a mine that needs restoration.
            # Check if we can afford it.
            if s.capex_bank >= p.cost_restore_mine
                push!(mandatory_restoration_actions, Action(Int(RESTORE1) + i - 1))
            end
        end
    end

    # If we found any mandatory restoration actions that we can afford, return ONLY those.
    # This forces the agent to prioritize restoration above all else.
    if !isempty(mandatory_restoration_actions)
        return mandatory_restoration_actions
    end

    # If we have pending restorations but NO money, we must wait (NoAction).
    # We check if there are pending restorations that we couldn't afford above.
    for i in 1:p.num_targets
        was_opened = s.investment_made_surface[i] || s.investment_made_underground[i]
        is_closed = !s.surface_mine_active[i] && !s.underground_mine_active[i]
        if was_opened && is_closed && !s.restored[i]
            # We have a pending restoration but couldn't afford it (otherwise it would be in the list).
            # We are blocked from doing anything else until we get money (next year's allowance).
            return [NoAction]
        end
    end

    # 2. Regular Actions
    # If no restoration is pending, proceed with normal logic.
    available_actions = Action[]
    for i in 1:p.num_targets
        if s.restored[i]
            continue
        end
        
        # Only filter based on observable state variables:
        # - explored
        # - investment_made_surface / investment_made_underground
        # - capex_bank
        
        # 1. Exploration Option (Allowed up to 3 times)
        # Constraint: Cannot explore if already invested (we know the grade from mining)
        # Constraint: Cannot explore if the target is known to be empty (tonnage <= 0)
        if s.exploration_count[i] < 3 && s.capex_bank >= p.cost_explore && !s.investment_made_surface[i] && !s.investment_made_underground[i] && s.tonnage[i] > 0.0
            push!(available_actions, Action(Int(EXPLORE1) + i - 1))
        end

        # 2. Investment Option (Only if explored at least once AND has ore)
        # We use the 'explored' flag to ensure we don't invest in completely unknown sites.
        # We check s.tonnage[i] > 0 to prevent investing in empty/dummy targets.
        if s.explored[i] && s.tonnage[i] > 0.0
            # Enforce mutual exclusion and depth constraints
            
            # Surface Investment
            # Constraint: Only if no mine in place (removed d_top < 200m constraint to allow deep surface mining with penalty)
            if !s.investment_made_surface[i] && !s.investment_made_underground[i]
                if s.capex_bank >= p.cost_invest_surface
                    push!(available_actions, Action(Int(INVEST_SURFACE1) + i - 1))
                end
            end

            # Underground Investment
            # Constraint: (No mine in place OR Surface mine in place) AND d_top >= 200m
            # We check if we can invest in underground:
            # 1. No investment made yet (New mine)
            # 2. Surface mine is active (Switching mode)
            # And we must not have already invested in underground (to avoid double charging/investing)
            
            can_invest_underground = (!s.investment_made_underground[i] && !s.investment_made_surface[i]) || 
                                     (!s.investment_made_underground[i] && s.surface_mine_active[i])

            # If explored, we enforce the hard constraint strictly.
            # We DO NOT allow gambling on unexplored sites for Underground mining.
            if can_invest_underground
                # Known state: Enforce hard constraint
                if s.d_top[i] >= 200.0 && s.capex_bank >= p.cost_invest_underground
                    push!(available_actions, Action(Int(INVEST_UNDERGROUND1) + i - 1))
                end
            end
        end

        # Allow restoration at any time if the mine has been invested in (active or not)
        # This allows the agent to "Emergency Stop" if sustainability is critical, even if ore remains.
        if (s.investment_made_surface[i] || s.investment_made_underground[i]) && s.capex_bank >= p.cost_restore_mine
             push!(available_actions, Action(Int(RESTORE1) + i - 1))
        end
    end
    push!(available_actions, NoAction)  # always allow deferral
    return available_actions
end

# Returns a list of all possible actions.
function POMDPs.actions(p::SusMinExPOMDP, s::State)
    return filtered_actions(p, s)
end

# Returns a list of all possible actions based on the belief state.
function POMDPs.actions(p::SusMinExPOMDP, b)
    # Select a representative state from the belief to check constraints.
    # We assume that for 'observable' constraints (budget, flags, explored depths),
    # the belief is consistent or the first particle is a valid proxy.
    
    s_rep = if hasproperty(b, :particles)
        # ParticleCollection (usually unweighted from BootstrapFilter)
        base_s = first(b.particles)
        s_copy = deepcopy(base_s)
        
        # Robustly determine explored status and d_top from the ensemble
        if length(b.particles) > 0
            for i in 1:p.num_targets
                # Check if ANY particle is explored (Exploration is irreversible)
                # This handles cases where the first particle might be an outlier or stale
                is_explored = any(s.explored[i] for s in b.particles)
                
                if is_explored
                    s_copy.explored[i] = true
                    # Calculate minimum d_top for this site across ALL particles
                    # This ensures we are robust: if ANY particle thinks it's shallow, we treat it as shallow.
                    # This prevents gambling on uncertain depths.
                    min_d_top = minimum(s.d_top[i] for s in b.particles)
                    s_copy.d_top[i] = min_d_top
                end
            end
        end
        s_copy
        
    elseif hasproperty(b, :vals) && hasproperty(b, :probs) # SparseCat
        base_s = first(b.vals)
        s_copy = deepcopy(base_s)
        if length(b.vals) > 0
             for i in 1:p.num_targets
                is_explored = any(s.explored[i] for s in b.vals)
                if is_explored
                    s_copy.explored[i] = true
                    # Robust check: use minimum depth to avoid gambling
                    min_d_top = minimum(s.d_top[i] for (s, w) in zip(b.vals, b.probs) if w > 0)
                    s_copy.d_top[i] = min_d_top
                end
            end
        end
        s_copy
        
    elseif hasmethod(support, Tuple{typeof(b)})
        first(support(b))
    else
        # Fallback: try to sample
        rand(p.rng, b)
    end

    return filtered_actions(p, s_rep)
end


# --- 6. INITIAL STATE DISTRIBUTION ---
# Defines the starting conditions of the simulation.
# Uses a SparseCat distribution created from a large sample of valid states.

function POMDPs.initialstate(p::SusMinExPOMDP)
    # Build a support of diverse initial states to avoid a degenerate belief.
    K = 1000
    states = Vector{State}(undef, K)
    for k in 1:K
        s = State(
            grade = [rand(p.rng, p.grade_distributions[i]) for i in 1:p.num_targets],
            tonnage = [rand(p.rng, p.tonnage_discretization[i]) for i in 1:p.num_targets],
            d_top = Vector{Float64}(undef, p.num_targets),
            sustainability_score = copy(p.sustainability_score_discretization),
            surface_mine_active = fill(false, p.num_targets),
            underground_mine_active = fill(false, p.num_targets),
            time_operated = fill(0, p.num_targets),
            investment_made_surface = fill(false, p.num_targets),
            investment_made_underground = fill(false, p.num_targets),
            explored = fill(false, p.num_targets),
            exploration_count = fill(0, p.num_targets),
            ore_price_per_ton = p.initial_ore_price_per_ton,
            restored = fill(false, p.num_targets),
            capex_bank = p.initial_budget
        )

        # Ensure d_top < d_bottom per target (Minimum thickness constraint)
        for i in 1:p.num_targets
            dtop_rand = rand(p.rng, p.d_top_discretization)
            s.d_top[i] = dtop_rand
        end
        states[k] = s
    end
    w = fill(1.0 / K, K)
    return SparseCat(states, w)
end

# --- 7. TRANSITION DYNAMICS ---
# Defines how the state evolves given an action.
# This includes:
#   - Deterministic physics (resource depletion, mine opening/closing)
#   - Stochastic processes (Ore price GBM, Sustainability score degradation)

# Define a custom distribution for transition that handles price noise in rand()
struct SusMinExDistribution
    sp_deterministic::State # State with deterministic updates applied (mining, etc), but old price
    μ::Float64
    σ::Float64
    Δt::Float64
end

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

function Base.rand(rng::AbstractRNG, d::SusMinExDistribution)
    sp = deepcopy(d.sp_deterministic)
    ε = randn(rng)
    sp.ore_price_per_ton = sp.ore_price_per_ton * exp((d.μ - 0.5 * d.σ^2)*d.Δt + d.σ*sqrt(d.Δt)*ε)
    return sp
end

function POMDPs.transition(p::SusMinExPOMDP, s::State, a::Action)
    sp = deepcopy(s)

    valid_actions = actions(p, s)
    if a ∉ valid_actions
        a = NoAction
    end

    capex_spend = 0.0
    if a in [EXPLORE1, EXPLORE2, EXPLORE3, EXPLORE4, EXPLORE5]
        site_index = Int(a) - Int(EXPLORE1) + 1
        sp.explored[site_index] = true
        sp.exploration_count[site_index] += 1                           # NEW: Increment exploration count for this site
        capex_spend += p.cost_explore

    elseif a in [INVEST_SURFACE1, INVEST_SURFACE2, INVEST_SURFACE3, INVEST_SURFACE4, INVEST_SURFACE5]
        site_index = Int(a) - Int(INVEST_SURFACE1) + 1
        
        # Only apply investment cost if not already invested
        if !sp.investment_made_surface[site_index]
            sp.investment_made_surface[site_index] = true
            capex_spend += p.cost_invest_surface
        end

        # Physics constraint: Surface mining is always possible, but will be penalized in reward if deep.
        # Also ensures we switch modes if we were previously underground.
        sp.surface_mine_active[site_index] = true
        sp.underground_mine_active[site_index] = false

    elseif a in [INVEST_UNDERGROUND1, INVEST_UNDERGROUND2, INVEST_UNDERGROUND3, INVEST_UNDERGROUND4, INVEST_UNDERGROUND5]
        site_index = Int(a) - Int(INVEST_UNDERGROUND1) + 1
        
        # Only apply investment cost if not already invested
        if !sp.investment_made_underground[site_index]
            sp.investment_made_underground[site_index] = true
            capex_spend += p.cost_invest_underground
        end

        # Physics constraint: Underground mining is always possible (but expensive)
        # We remove the hard depth constraint so the agent can make "bad" decisions and pay the OPEX penalty.
        # Wait, user requested HARD CONSTRAINT for Underground.
        # If d_top < 200, the mine CANNOT operate.
        if sp.d_top[site_index] >= 200.0
            sp.underground_mine_active[site_index] = true
            sp.surface_mine_active[site_index] = false # Switch mode
        else
            # Investment made (money spent), but mine CANNOT operate
            # This effectively punishes the agent for a bad decision
            sp.underground_mine_active[site_index] = false
            # Do not switch off surface if it was active? Or should we?
            # If we tried to switch and failed, maybe we stay in surface?
            # For now, let's assume the attempt to switch fails completely.
        end

    elseif a in [RESTORE1, RESTORE2, RESTORE3, RESTORE4, RESTORE5]
        site_index = Int(a) - Int(RESTORE1) + 1
        sp.surface_mine_active[site_index] = false
        sp.underground_mine_active[site_index] = false
        sp.investment_made_surface[site_index] = false
        sp.investment_made_underground[site_index] = false
        sp.time_operated[site_index] = 0
        sp.restored[site_index] = true
        sp.tonnage[site_index] = 0.0
        sp.sustainability_score[site_index] = -1.0 # Reset score after restoration
        capex_spend += p.cost_restore_mine
    end

    operational_profit = 0.0

    for i in 1:p.num_targets
        # Construction Delay Logic:
        # Production only happens if the mine was active at the START (s) AND END (sp) of the step.
        # - Invest (False -> True): Construction year, no production.
        # - Operate (True -> True): Production happens.
        # - Restore (True -> False): Closing year, no production.
        # - Switch (Surface -> Underground): Retooling year, no production.
        
        is_active_surface = sp.surface_mine_active[i] && s.surface_mine_active[i]
        is_active_underground = sp.underground_mine_active[i] && s.underground_mine_active[i]

        if is_active_surface || is_active_underground
            sp.time_operated[i] += 1
            # Apply grade change (Δgrade is negative for depletion, so we add it)
            sp.grade[i] = max(0.0, sp.grade[i] + p.Δgrade)

            if is_active_surface
                # Calculate Financials (Surface)
                # Variable OPEX based on tonnage mined
                mined_tonnage = min(s.tonnage[i], p.Δtonnage_surface_mining)
                
                # Base cost per ton
                unit_cost = p.cost_mining_surface_ore_per_ton
                
                # Penalty for Surface Mining on Deep Deposit (> 200m)
                if s.d_top[i] >= 200.0
                    # Dynamic Penalty: Increase multiplier by 0.5 for every 5m (Δd_top) beyond 200m
                    excess_depth = s.d_top[i] - 200.0
                    multiplier = 1.0 + (excess_depth / p.Δd_top) * 0.5
                    unit_cost *= multiplier
                end
                
                op_cost = mined_tonnage * unit_cost
                operational_profit -= op_cost
                
                if mined_tonnage > 0
                     operational_profit += s.ore_price_per_ton * s.grade[i] * mined_tonnage
                end

                sp.tonnage[i] = max(0.0, sp.tonnage[i] - mined_tonnage)

            elseif is_active_underground
                # Calculate Financials (Underground)
                # Variable OPEX based on tonnage mined
                mined_tonnage = min(s.tonnage[i], p.Δtonnage_underground_mining)
                
                unit_cost = p.cost_mining_underground_ore_per_ton
                op_cost = mined_tonnage * unit_cost
                operational_profit -= op_cost
                
                if mined_tonnage > 0
                     operational_profit += s.ore_price_per_ton * s.grade[i] * mined_tonnage
                end

                sp.tonnage[i] = max(0.0, sp.tonnage[i] - mined_tonnage)
            end

            sp.d_top[i] += p.Δd_top

            if sp.tonnage[i] <= 0.0
                sp.tonnage[i] = 0.0
                sp.surface_mine_active[i] = false
                sp.underground_mine_active[i] = false
                # Do not reset investment_made flags. Once invested, it's sunk.
                # This prevents re-investing in a depleted mine.
            end

            if is_active_surface
                sp.sustainability_score[i] += p.impact_sust_surface
            elseif is_active_underground
                sp.sustainability_score[i] += p.impact_sust_underground
            end
        end
    end

    # Deduct CAPEX and add Profit
    sp.capex_bank = sp.capex_bank - capex_spend + operational_profit

    # Return distribution that handles price noise in rand()
    return SusMinExDistribution(sp, p.ore_price_mean_growth, p.ore_price_volatility, 1.0)
end


# --- 8. OBSERVATION FUNCTION ---
# Defines the probabilistic relationship between latent State and observed Signals.
# Features:
#   - Noisy sensors for geology (grade, tonnage, depth).
#   - Perfect sensors for financial status and mine operational flags.

# Define a custom distribution that has tight sampling but loose likelihood
# This is used for variables like Ore Price where we want the simulation to be precise (tight rand)
# but we don't want the particle filter to kill particles just because their random walk differed (loose pdf).
struct LooseLikelihoodNormal <: ContinuousUnivariateDistribution
    μ::Float64
    σ_rand::Float64
    σ_pdf::Float64
end

Distributions.rand(rng::AbstractRNG, d::LooseLikelihoodNormal) = d.μ + d.σ_rand * randn(rng)
Distributions.pdf(d::LooseLikelihoodNormal, x::Real) = pdf(Normal(d.μ, d.σ_pdf), x)
Distributions.logpdf(d::LooseLikelihoodNormal, x::Real) = logpdf(Normal(d.μ, d.σ_pdf), x)
Distributions.minimum(d::LooseLikelihoodNormal) = -Inf
Distributions.maximum(d::LooseLikelihoodNormal) = Inf

function POMDPs.observation(p::SusMinExPOMDP, s::State, a::Action, sp::State) # s is pre-transition, sp is post-transition
    if a in [EXPLORE1, EXPLORE2, EXPLORE3, EXPLORE4, EXPLORE5]
        site_index = Int(a) - Int(EXPLORE1) + 1
        
        # Get the number of times this site has been explored (use sp for post-transition count)
        n_explores = sp.exploration_count[site_index]

        # Safety check: If exploration failed (e.g. due to lack of funds/invalid action), 
        # n_explores might not have incremented (could be 0). In this case, return no observation.
        if n_explores == 0
            # Use Normal with small variance as sentinel to match type
            sentinel_dist = Normal(-1.0, 1e-9)
            dist_ore_price = LooseLikelihoodNormal(sp.ore_price_per_ton, 1e-9, 1.0)
            dist_capex_bank = Normal(sp.capex_bank, 1e-9)
            
            # Status is ALWAYS observable
            status_dists = []
            for i in 1:p.num_targets
                val = 0.0
                if sp.restored[i]
                    val = 4.0
                elseif sp.surface_mine_active[i]
                    val = 1.0
                elseif sp.underground_mine_active[i]
                    val = 2.0
                elseif sp.investment_made_surface[i] || sp.investment_made_underground[i]
                    val = 3.0
                else
                    val = 0.0
                end
                push!(status_dists, DiscreteNonParametric([val], [1.0]))
            end
            
            return product_distribution(sentinel_dist, sentinel_dist, sentinel_dist, sentinel_dist, dist_ore_price, dist_capex_bank, status_dists...)
        end

        # Determine current sigma based on exploration count
        # Using Option 1 from SusMinExPOMDP struct:
        current_σ_grade = p.σ_grade_schedule[min(n_explores, length(p.σ_grade_schedule))]
        current_σ_tonnage = p.σ_tonnage_schedule[min(n_explores, length(p.σ_tonnage_schedule))]
        current_σ_d_top = p.σ_d_top_schedule[min(n_explores, length(p.σ_d_top_schedule))]
        current_σ_sustainability_score = p.σ_sustainability_score_schedule[min(n_explores, length(p.σ_sustainability_score_schedule))]

        # (If using Option 2:
        #  current_σ_grade = p.σ_grade_base * (p.σ_grade_decay_factor ^ max(0, n_explores - 1))
        #  and so on for other sigmas)

        dist_grade = Normal(sp.grade[site_index], current_σ_grade)
        dist_tonnage = Normal(sp.tonnage[site_index], current_σ_tonnage)
        dist_d_top = Normal(sp.d_top[site_index], current_σ_d_top)
        dist_sustainability_score = Normal(sp.sustainability_score[site_index], current_σ_sustainability_score)
        
        # Deterministic observation of global variables (using Normal with negligible noise)
        # Use LooseLikelihoodNormal for ore_price to prevent particle collapse due to process noise
        dist_ore_price = LooseLikelihoodNormal(sp.ore_price_per_ton, 1e-9, 1.0)
        dist_capex_bank = Normal(sp.capex_bank, 1e-9)

        # Deterministic observation of discrete mine status (Fully Observable)
        # 0.0: Virgin/Inactive (No Investment)
        # 1.0: Surface Active
        # 2.0: Underground Active
        # 3.0: Closed (Invested, Inactive, Not Restored) -> "Zombie"
        # 4.0: Restored
        status_dists = []
        for i in 1:p.num_targets
            val = 0.0
            if sp.restored[i]
                val = 4.0
            elseif sp.surface_mine_active[i]
                val = 1.0
            elseif sp.underground_mine_active[i]
                val = 2.0
            elseif sp.investment_made_surface[i] || sp.investment_made_underground[i]
                # Invested but not active and not restored => Closed
                val = 3.0
            else
                val = 0.0
            end
            push!(status_dists, DiscreteNonParametric([val], [1.0]))
        end

        # Order MUST match the vector construction in pdf(d, o)
        # 1-6: Continuous vars
        # 7-11: Discrete Status vars
        joint_dist = product_distribution(dist_grade, dist_tonnage, dist_d_top, dist_sustainability_score, dist_ore_price, dist_capex_bank, status_dists...)
        return joint_dist
    else
        # Use Normal with small variance as sentinel to match type
        sentinel_dist = Normal(-1.0, 1e-9)
        
        # Return sentinel for site-specific vars, but actual values for global vars
        dist_ore_price = LooseLikelihoodNormal(sp.ore_price_per_ton, 1e-9, 1.0)
        dist_capex_bank = Normal(sp.capex_bank, 1e-9)
        
        # Status is ALWAYS observable
        status_dists = []
        for i in 1:p.num_targets
            val = 0.0
            if sp.restored[i]
                val = 4.0
            elseif sp.surface_mine_active[i]
                val = 1.0
            elseif sp.underground_mine_active[i]
                val = 2.0
            elseif sp.investment_made_surface[i] || sp.investment_made_underground[i]
                val = 3.0
            else
                val = 0.0
            end
            push!(status_dists, DiscreteNonParametric([val], [1.0]))
        end
        
        # Order MUST match the vector construction in pdf(d, o)
        return product_distribution(sentinel_dist, sentinel_dist, sentinel_dist, sentinel_dist, dist_ore_price, dist_capex_bank, status_dists...)
    end
end

# --- 9. REWARD FUNCTION ---
# Computes the immediate reward (or cost) of taking action 'a' in state 's'.
# Components:
#   - Action costs (exploration, investment, restoration)
#   - Operational revenues and costs (mining, sustainability penalties)
#   - Catastrophic penalties for unsustainable states

function POMDPs.reward(p::SusMinExPOMDP, s::State, a::Action)
    # Check if action is valid in the current state (e.g. sufficient funds)
    # If not, treat as NoAction (no cost, no effect)
    valid_actions = actions(p, s)
    if a ∉ valid_actions
        a = NoAction
    end

    r = 0.0
    ore_price_per_ton = s.ore_price_per_ton

    # --- Action-based costs ---
    if a in [EXPLORE1, EXPLORE2, EXPLORE3, EXPLORE4, EXPLORE5]
        r -= p.cost_explore
        r -= p.cost_sust_explore
    elseif a in [INVEST_SURFACE1, INVEST_SURFACE2, INVEST_SURFACE3, INVEST_SURFACE4, INVEST_SURFACE5]
        r -= p.cost_invest_surface
        r -= p.cost_sust_invest_surface
    elseif a in [INVEST_UNDERGROUND1, INVEST_UNDERGROUND2, INVEST_UNDERGROUND3, INVEST_UNDERGROUND4, INVEST_UNDERGROUND5]
        r -= p.cost_invest_underground
        r -= p.cost_sust_invest_underground
    elseif a in [RESTORE1, RESTORE2, RESTORE3, RESTORE4, RESTORE5]
        r -= p.cost_restore_mine
        r += p.value_sust_restoration # Benefit/Rebate
    end

    # --- Operational revenues and costs ---
    for i in 1:p.num_targets
        if s.surface_mine_active[i]
            # Variable OPEX based on tonnage mined
            mined_tonnage = min(s.tonnage[i], p.Δtonnage_surface_mining)
            
            # Base cost per ton
            unit_cost = p.cost_mining_surface_ore_per_ton
            
            # Penalty for Surface Mining on Deep Deposit (> 200m)
            if s.d_top[i] >= 200.0
                # Dynamic Penalty: Increase multiplier by 0.5 for every 5m (Δd_top) beyond 200m
                excess_depth = s.d_top[i] - 200.0
                multiplier = 1.0 + (excess_depth / p.Δd_top) * 0.5
                unit_cost *= multiplier
            end

            op_cost = mined_tonnage * unit_cost
            r -= op_cost
            
            # Progressive Sustainability Cost
            # Base cost + scaling factor based on how negative the score is.
            current_score_penalty = abs(s.sustainability_score[i]) * p.cost_sust_penalty_scaling_surface
            r -= (p.cost_sust_operate_surface + current_score_penalty)

            if mined_tonnage > 0 
                r += ore_price_per_ton * s.grade[i] * mined_tonnage
            end

        elseif s.underground_mine_active[i]
            # Variable OPEX based on tonnage mined
            mined_tonnage = min(s.tonnage[i], p.Δtonnage_underground_mining)
            
            unit_cost = p.cost_mining_underground_ore_per_ton
            op_cost = mined_tonnage * unit_cost
            r -= op_cost
            
            # Progressive Sustainability Cost for Underground
            current_score_penalty = abs(s.sustainability_score[i]) * p.cost_sust_penalty_scaling_underground
            r -= (p.cost_sust_operate_underground + current_score_penalty)

            if mined_tonnage > 0 
                r += ore_price_per_ton * s.grade[i] * mined_tonnage
            end
        end
    end

    # --- Sustainability Catastrophe Penalty ---
    # This penalty is applied if the state 's' IS ALREADY in a catastrophic condition.
    # The action 'a' might be an attempt to get out of it, or it might have led to it.
    # The reward function evaluates the quality of being in state 's' and taking action 'a'.
    for i in 1:p.num_targets
        # Soft Threshold / Warning Zone
        if s.sustainability_score[i] <= p.threshold_sust_warning && s.sustainability_score[i] > p.threshold_sust_critical
             r -= p.cost_sust_warning_penalty
        end

        # Hard Threshold / Catastrophe
        if s.sustainability_score[i] <= p.threshold_sust_critical
            r -= p.cost_sust_catastrophe_penalty
            break # Apply penalty once if any target hits the threshold in this state
        end
    end

    return r
end


# --- 10. HELPER FUNCTIONS ---
# Miscellaneous utilities for belief updating, simulation stepping, and scenario generation.

#belief
POMDPs.initialize_belief(pomdp::SusMinExPOMDP) = POMDPs.initialstate(pomdp)
POMDPs.discount(p::SusMinExPOMDP) = p.discount

function stepthrough(pomdp::SusMinExPOMDP, policy, belief_updater, b0, s0, max_steps, rng)
    hist = []
    s = s0
    b = b0
    for t in 1:max_steps
        a = action(policy, b)        
        sp = rand(rng, transition(pomdp, s, a))
        o = rand(rng, observation(pomdp, s, a, sp))
        r = reward(pomdp, s, a)
        b = update(belief_updater, b, a, o)
        push!(hist, (t=t, s=s, a=a, r=r, sp=sp, o=o, b=b))
        s = sp
    end
    return hist
end

function generate_true_state(p::SusMinExPOMDP, scenario::Symbol=:random)
    # Helper to generate a specific true state for simulation
    s = rand(p.rng, initialstate(p)) # Start with a random valid state structure
    
    # Overwrite with scenario specific values
    if scenario == :high_grade
        s.grade = fill(0.045, p.num_targets) # High grade everywhere (4.5%)
    elseif scenario == :low_grade
        s.grade = fill(0.010, p.num_targets) # Low grade everywhere (1.0%)
    elseif scenario == :mixed
        # Target 1 & 3 are poor, Target 2 is great, 4 & 5 are mediocre
        s.grade = [0.010, 0.045, 0.010, 0.025, 0.025]
    elseif scenario == :random
        # Do nothing, keep the random draw from prior
    end
    
    # Reset dynamic variables to be sure
    s.surface_mine_active = fill(false, p.num_targets)
    s.underground_mine_active = fill(false, p.num_targets)
    s.time_operated = fill(0, p.num_targets)
    s.investment_made_surface = fill(false, p.num_targets)
    s.investment_made_underground = fill(false, p.num_targets)
    s.explored = fill(false, p.num_targets)
    s.exploration_count = fill(0, p.num_targets)
    s.restored = fill(false, p.num_targets)
    s.capex_bank = p.initial_budget
    
    return s
end

# --- Custom Updater for Robust Belief Updates ---
struct SusMinExUpdater{U<:Updater} <: Updater
    inner_updater::U
end

function POMDPs.update(up::SusMinExUpdater, b, a, o)
    # First, run the standard bootstrap filter update
    b_new = update(up.inner_updater, b, a, o)
    
    # Now, enforce the "Full Knowledge" constraint
    # If the action was EXPLORE, we know the true d_top from the observation
    if a in [EXPLORE1, EXPLORE2, EXPLORE3, EXPLORE4, EXPLORE5]
        site_index = Int(a) - Int(EXPLORE1) + 1
        # Observation o is a Vector{Float64} from product_distribution
        # Indices: 1:grade, 2:tonnage, 3:d_top, 4:sust, 5:price, 6:capex
        observed_d_top = o[3]
        
        # Force all particles to adopt the observed d_top for this site
        # This prevents particle deprivation where the true depth is lost
        if hasproperty(b_new, :particles)
            for s in b_new.particles
                s.d_top[site_index] = observed_d_top
                s.explored[site_index] = true 
            end
        end
    end
    
    # Prevent degeneracy in global variables (ore_price, capex_bank)
    # These are fully observable with high precision, so we sync them across all particles.
    observed_price = o[5]
    observed_capex = o[6]
    
    if hasproperty(b_new, :particles)
        for s in b_new.particles
            s.ore_price_per_ton = observed_price
            s.capex_bank = observed_capex
            
            # Sync discrete mine status
            # 0.0: Virgin, 1.0: Surf, 2.0: UG, 3.0: Closed, 4.0: Restored
            for i in 1:length(s.grade) # num_targets
                status = o[6 + i]
                if status == 4.0
                    s.restored[i] = true
                    s.surface_mine_active[i] = false
                    s.underground_mine_active[i] = false
                elseif status == 1.0
                    s.surface_mine_active[i] = true
                    s.underground_mine_active[i] = false
                    s.investment_made_surface[i] = true
                elseif status == 2.0
                    s.surface_mine_active[i] = false
                    s.underground_mine_active[i] = true
                    s.investment_made_underground[i] = true
                elseif status == 3.0
                    # Closed (Zombie)
                    s.surface_mine_active[i] = false
                    s.underground_mine_active[i] = false
                    # Ensure investment flags are set (we don't know which one, but at least one)
                    # Actually, we can't easily know which one was invested if we just see "Closed".
                    # But usually the particle history handles this.
                    # The critical part is ensuring active flags are FALSE so Mandatory Restoration triggers.
                elseif status == 0.0
                    # Virgin
                    s.surface_mine_active[i] = false
                    s.underground_mine_active[i] = false
                    s.investment_made_surface[i] = false
                    s.investment_made_underground[i] = false
                    s.restored[i] = false
                end
            end
        end
    end
    
    return b_new
end