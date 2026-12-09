# ========================================================================================
# DESCRIPTION:
#   This file defines the core Partially Observable Markov Decision Process (POMDP)
#   model for the Mineral Exploration problem. It specifies the State space, Action space,
#   Observations, Transition dynamics, and Reward function.
#
# KEY COMPONENTS:
#   1. System State (Resource geology, mine status, sustainability scores, financials).
#   2. Actions (Exploration, Surface/Underground Investment, Restoration).
#   3. Transition Dynamics (Mining depletion, price evolution, score degradation, minimum mine life).
#   4. Observation Strategy (Noisy exploration readings, precise production readings, exact price/budget/status).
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
    year::Int64 = 0                             # Years elapsed; exploration and investment end at year T
    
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

# Action groups
is_exploration(a::Action) = Int(EXPLORE1) <= Int(a) <= Int(EXPLORE5)
is_investment(a::Action) = Int(INVEST_SURFACE1) <= Int(a) <= Int(INVEST_UNDERGROUND5)

# --- 3. OBSERVATION DEFINITION ---
# Observations are Float64 vectors with a fixed layout (n = num_targets, slot helpers in section 8):
#   4(i-1)+1 .. 4i   Target i: grade, tonnage, d_top, sustainability score.
#                    Noisy after exploring target i, precise while target i produces,
#                    and the placeholder -1.0 (no information) otherwise.
#   4n+1             Ore price (fully observed).
#   4n+2             CAPEX bank, i.e. the budget (fully observed).
#   4n+2+i           Mine status of target i (fully observed, see mine_status_code).

# --- 4. POMDP DEFINITION ---
# The SusMinExPOMDP struct encapsulates the entire POMDP model, 
# including parameters for transitions and rewards.

@with_kw mutable struct SusMinExPOMDP <: POMDP{State, Action, Vector{Float64}}
    # Initialize an RNG parameter
    rng::AbstractRNG = MersenneTwister()  # Default to a new RNG if not provided

    # Model parameters
    num_targets::Int64 = 5                                         # Number of mining targets
    T::Int64 = 30                                                  # Planning horizon (years): exploration and investment only before year T, then open mines are wound down
    max_wind_down::Int64 = 40                                      # Safety cap on wind-down years after T (mines close well before)
    min_production_years::Int64 = 0                                # Minimum mine life: a new mine must produce this many years before it can be closed by choice; before that it closes only if its ore runs out or its score reaches threshold_sust_critical, which shuts it down (0 = no minimum, the earlier rule; the paper's campaigns set 5 in scripts/run_campaign.jl)
    shutdown_at_catastrophe::Bool = false                          # true: a score at threshold_sust_critical shuts a producing mine down at the end of the year at any age, and restoring it becomes mandatory; false: only within the minimum mine life (the earlier rule when min_production_years = 0; the paper's campaigns set true in scripts/run_campaign.jl)
    discount::Float64 = 0.95                                       # Discount factor for future rewards (Was 0.9)

    # Ore price parameters
    initial_ore_price_per_ton::Float64 = 0.009                     # Initial price per ton in Millions of dollars ($9000/ton)
    ore_price_mean_growth::Float64 = 0.066                         # Average growth rate of copper prices over the last 10 years is 6.6%
    ore_price_volatility::Float64 = 0.1                            # Annual volatility (standard deviation)
    σ_price_likelihood::Float64 = 0.02                             # Width of the price likelihood, as a fraction of the price (used by the planner's search tree)
    ore_price_mean_reversion::Float64 = 0.0                        # Mean-reversion speed of the log price per year (0 = geometric Brownian motion)
    ore_price_long_run::Float64 = 0.009                            # Long-run price level for mean reversion (millions of US$ per tonne)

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

    # Production readings: while a target produces, its grade, remaining tonnage and
    # sustainability score are measured precisely every year (grade control, production
    # reconciliation, environmental monitoring)
    σ_grade_production::Float64 = 0.0005                           # 0.05% Cu
    σ_tonnage_production::Float64 = 250000.0                       # 0.25 Mt
    σ_sustainability_score_production::Float64 = 0.1               # Score units


end

# --- 5. ACTION FILTERING LOGIC ---
# Determines which actions are legally permissible in a given state.
# Encodes constraints like budget, mine status, and restoration mandates.

function filtered_actions(p::SusMinExPOMDP, s::State)
    # Exploration and investment are only possible during the planning horizon (year < T).
    # After it, open mines are wound down and their closure is paid even if the budget is short.
    planning = s.year < p.T
    can_pay_closure = s.capex_bank >= p.cost_restore_mine || !planning

    # 1. Check for Mandatory Restoration
    # If any mine has been invested in (surface or underground) but is no longer active (ore depleted,
    # or shut down at the catastrophe threshold)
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
            if can_pay_closure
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
        if planning && s.exploration_count[i] < 3 && s.capex_bank >= p.cost_explore && !s.investment_made_surface[i] && !s.investment_made_underground[i] && s.tonnage[i] > 0.0
            push!(available_actions, Action(Int(EXPLORE1) + i - 1))
        end

        # 2. Investment Option (Only if explored at least once AND has ore)
        # We use the 'explored' flag to ensure we don't invest in completely unknown sites.
        # We check s.tonnage[i] > 0 to prevent investing in empty/dummy targets.
        if planning && s.explored[i] && s.tonnage[i] > 0.0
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

        # Restoration by choice, once the mine has produced for the minimum mine life
        # (min_production_years). Before that, a mine closes only when its ore runs out or its score
        # reaches the catastrophe threshold (see the transition); it is then restored as mandated above.
        if (s.investment_made_surface[i] || s.investment_made_underground[i]) && can_pay_closure &&
           s.time_operated[i] >= p.min_production_years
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
    
    s_rep = if b isa AbstractParticleBelief
        # ParticleCollection (usually unweighted from BootstrapFilter)
        base_s = first(particles(b))
        s_copy = deepcopy(base_s)
        
        # Robustly determine explored status and d_top from the ensemble
        if n_particles(b) > 0
            for i in 1:p.num_targets
                # Check if ANY particle is explored (Exploration is irreversible)
                # This handles cases where the first particle might be an outlier or stale
                is_explored = any(s.explored[i] for s in particles(b))
                
                if is_explored
                    s_copy.explored[i] = true
                    # Calculate minimum d_top for this site across ALL particles
                    # This ensures we are robust: if ANY particle thinks it's shallow, we treat it as shallow.
                    # This prevents gambling on uncertain depths.
                    min_d_top = minimum(s.d_top[i] for s in particles(b))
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

# One state drawn from the prior: grade, tonnage and depth of every target from their prior
# distributions, the known sustainability scores, and no activity yet
function sample_prior_state(p::SusMinExPOMDP, rng::AbstractRNG)
    s = State(
        grade = [rand(rng, p.grade_distributions[i]) for i in 1:p.num_targets],
        tonnage = [rand(rng, p.tonnage_discretization[i]) for i in 1:p.num_targets],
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

    # Depth to the top of each orebody, from the discrete prior
    for i in 1:p.num_targets
        s.d_top[i] = rand(rng, p.d_top_discretization)
    end
    return s
end

function POMDPs.initialstate(p::SusMinExPOMDP)
    # Build a support of diverse initial states to avoid a degenerate belief.
    K = 1000
    states = [sample_prior_state(p, p.rng) for _ in 1:K]
    w = fill(1.0 / K, K)
    return SparseCat(states, w)
end

# --- 7. TRANSITION DYNAMICS ---
# Defines how the state evolves given an action.
# This includes:
#   - Deterministic physics (resource depletion, mine opening/closing)
#   - Stochastic process (ore price); the sustainability score declines by fixed yearly amounts

# Define a custom distribution for transition that handles price noise in rand()
struct SusMinExDistribution
    sp_deterministic::State # State with deterministic updates applied (mining, etc), but old price
    μ::Float64
    σ::Float64
    Δt::Float64
    κ::Float64              # Mean-reversion speed of the log price (0 = GBM)
    log_long_run::Float64   # Log of the long-run price level (used when κ > 0)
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
# With ore_price_mean_reversion = κ > 0, the log price instead reverts to a long-run level P̄
# (one-factor model of Schwartz, 1997): ln 𝑃𝑡+1 = ln 𝑃𝑡 + κ(ln P̄ − ln 𝑃𝑡)Δ𝑡 + 𝜎 sqrt(Δ𝑡) 𝜖

function Base.rand(rng::AbstractRNG, d::SusMinExDistribution)
    sp = deepcopy(d.sp_deterministic)
    ε = randn(rng)
    if d.κ > 0.0
        # Mean-reverting log price (Schwartz, 1997)
        log_price = log(sp.ore_price_per_ton)
        sp.ore_price_per_ton = exp(log_price + d.κ * (d.log_long_run - log_price) * d.Δt + d.σ * sqrt(d.Δt) * ε)
    else
        sp.ore_price_per_ton = sp.ore_price_per_ton * exp((d.μ - 0.5 * d.σ^2)*d.Δt + d.σ*sqrt(d.Δt)*ε)
    end
    return sp
end

function POMDPs.transition(p::SusMinExPOMDP, s::State, a::Action)
    sp = deepcopy(s)
    sp.year += 1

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

        # Hard constraint: an underground mine operates only if the top of the deposit lies at 200 m
        # or deeper. The action filter offers the action only then, so the else branch below is a
        # safeguard that the campaigns never reach.
        if sp.d_top[site_index] >= 200.0
            sp.underground_mine_active[site_index] = true
            sp.surface_mine_active[site_index] = false # Switch mode
        else
            # Investment made (money spent), but the mine cannot operate; an active surface mine
            # stays as it is
            sp.underground_mine_active[site_index] = false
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
            # Apply grade change (Δgrade is 0 by default: in the paper, grade does not change with mining)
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

            # A score at the catastrophe threshold shuts the mine down at the end of the year, at any
            # age with shutdown_at_catastrophe and otherwise within the minimum mine life; restoring
            # it is then mandatory (see filtered_actions)
            if sp.sustainability_score[i] <= p.threshold_sust_critical &&
               (p.shutdown_at_catastrophe || sp.time_operated[i] < p.min_production_years)
                sp.surface_mine_active[i] = false
                sp.underground_mine_active[i] = false
            end
        end
    end

    # Deduct CAPEX and add Profit
    sp.capex_bank = sp.capex_bank - capex_spend + operational_profit

    # Return distribution that handles price noise in rand()
    return SusMinExDistribution(sp, p.ore_price_mean_growth, p.ore_price_volatility, 1.0,
                                p.ore_price_mean_reversion, log(p.ore_price_long_run))
end


# --- 8. OBSERVATION FUNCTION ---
# Defines the probabilistic relationship between latent State and observed Signals.
# Features:
#   - Exploring target i gives noisy grade, tonnage, depth and sustainability readings;
#     the noise shrinks with each repeated exploration (σ schedules).
#   - While target i produces, the same variables are measured precisely every year
#     (σ production parameters), so production reveals the deposit.
#   - Ore price, budget and mine status are fully observed every step.

# Positions in the observation vector (layout in section 3)
obs_grade_slot(i::Int) = 4 * (i - 1) + 1
obs_tonnage_slot(i::Int) = 4 * (i - 1) + 2
obs_d_top_slot(i::Int) = 4 * (i - 1) + 3
obs_sustainability_slot(i::Int) = 4 * (i - 1) + 4
obs_price_slot(p::SusMinExPOMDP) = 4 * p.num_targets + 1
obs_capex_slot(p::SusMinExPOMDP) = 4 * p.num_targets + 2
obs_status_slot(p::SusMinExPOMDP, i::Int) = 4 * p.num_targets + 2 + i

# Define a custom distribution that has tight sampling but loose likelihood
# This is used for the Ore Price: the observed value is exact (σ_rand = 0), while the pdf has a
# width of σ_price_likelihood × price, so the planner's search tree groups simulated futures with
# similar prices. The belief filter does not weight on it; it copies the observed price.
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

# Observation component that reports an exact value but carries no likelihood information:
# its pdf is constant, so it never changes particle weights. Used for the -1.0 placeholder of
# target variables that are not observed in a step, for the depth of a producing target (known
# since exploration) and for the budget, which the updater copies into every particle.
# rand() still draws one normal number, so every observation consumes the same random numbers
# whatever is observed, and policies simulated with the same seed see the same price path.
struct FlatLikelihood <: ContinuousUnivariateDistribution
    value::Float64
end

function Distributions.rand(rng::AbstractRNG, d::FlatLikelihood)
    randn(rng) # Keeps the random stream aligned across observation kinds
    return d.value
end
Distributions.pdf(d::FlatLikelihood, x::Real) = 1.0
Distributions.logpdf(d::FlatLikelihood, x::Real) = 0.0
Distributions.minimum(d::FlatLikelihood) = -Inf
Distributions.maximum(d::FlatLikelihood) = Inf

# Joint observation distribution: independent components in the slot order of section 3
struct SusMinExObservationDist
    components::Vector{UnivariateDistribution}
end

Base.rand(rng::AbstractRNG, d::SusMinExObservationDist) = Float64[rand(rng, c) for c in d.components]
Distributions.logpdf(d::SusMinExObservationDist, o::AbstractVector) = sum(logpdf(c, x) for (c, x) in zip(d.components, o))
Distributions.pdf(d::SusMinExObservationDist, o::AbstractVector) = exp(logpdf(d, o))

# Mine status code of target i (fully observed):
# 0.0 untouched, 1.0 surface active, 2.0 underground active,
# 3.0 closed (invested, inactive, not restored), 4.0 restored
function mine_status_code(s::State, i::Int)
    if s.restored[i]
        return 4.0
    elseif s.surface_mine_active[i]
        return 1.0
    elseif s.underground_mine_active[i]
        return 2.0
    elseif s.investment_made_surface[i] || s.investment_made_underground[i]
        return 3.0
    else
        return 0.0
    end
end

# What the step s -> sp reveals about target i:
#   :explore     the action explored target i and the exploration took place
#   :production  target i produced ore (its operating time increased)
#   :none        nothing target-specific
function site_observation_kind(s::State, a::Action, sp::State, i::Int)
    if a == Action(Int(EXPLORE1) + i - 1) && sp.exploration_count[i] > s.exploration_count[i]
        return :explore
    elseif sp.time_operated[i] > s.time_operated[i]
        return :production
    else
        return :none
    end
end

# Noise level of the k-th exploration (the last value of the schedule repeats)
schedule_σ(schedule::Vector{Float64}, k::Int) = schedule[min(k, length(schedule))]

function POMDPs.observation(p::SusMinExPOMDP, s::State, a::Action, sp::State) # s is pre-transition, sp is post-transition
    components = UnivariateDistribution[]

    # Target readings: noisy after exploration, precise while producing, placeholders otherwise
    for i in 1:p.num_targets
        kind = site_observation_kind(s, a, sp, i)
        if kind == :explore
            k = sp.exploration_count[i]
            push!(components, Normal(sp.grade[i], schedule_σ(p.σ_grade_schedule, k)))
            push!(components, Normal(sp.tonnage[i], schedule_σ(p.σ_tonnage_schedule, k)))
            push!(components, Normal(sp.d_top[i], schedule_σ(p.σ_d_top_schedule, k)))
            push!(components, Normal(sp.sustainability_score[i], schedule_σ(p.σ_sustainability_score_schedule, k)))
        elseif kind == :production
            push!(components, Normal(sp.grade[i], p.σ_grade_production))
            push!(components, Normal(sp.tonnage[i], p.σ_tonnage_production))
            push!(components, FlatLikelihood(sp.d_top[i]))
            push!(components, Normal(sp.sustainability_score[i], p.σ_sustainability_score_production))
        else
            append!(components, [FlatLikelihood(-1.0) for _ in 1:4])
        end
    end

    # Fully observed global variables: ore price (exact value) and budget
    push!(components, LooseLikelihoodNormal(sp.ore_price_per_ton, 0.0, p.σ_price_likelihood * sp.ore_price_per_ton))
    push!(components, FlatLikelihood(sp.capex_bank))

    # Fully observed mine status of every target
    for i in 1:p.num_targets
        push!(components, DiscreteNonParametric([mine_status_code(sp, i)], [1.0]))
    end

    return SusMinExObservationDist(components)
end

# --- 9. REWARD FUNCTION ---
# Computes the immediate reward (or cost) of taking action 'a' in state 's'.
# Components:
#   - Action costs (exploration, investment, restoration)
#   - Operational revenues and costs (mining, sustainability penalties)
#   - Catastrophic penalties for unsustainable states
# reward_components splits it into cash flow and sustainability cost; the reward is their difference.

# Cash flow and sustainability cost of taking action 'a' in state 's':
#   cash: revenue minus mining (OPEX), investment (CAPEX), exploration and restoration costs
#   sustainability: impacts of exploration, construction and operation plus threshold penalties,
#                   net of the restoration rebate
function reward_components(p::SusMinExPOMDP, s::State, a::Action)
    # Check if action is valid in the current state (e.g. sufficient funds)
    # If not, treat as NoAction (no cost, no effect)
    valid_actions = actions(p, s)
    if a ∉ valid_actions
        a = NoAction
    end

    cash = 0.0
    sustainability = 0.0
    ore_price_per_ton = s.ore_price_per_ton

    # --- Action-based costs ---
    if a in [EXPLORE1, EXPLORE2, EXPLORE3, EXPLORE4, EXPLORE5]
        cash -= p.cost_explore
        sustainability += p.cost_sust_explore
    elseif a in [INVEST_SURFACE1, INVEST_SURFACE2, INVEST_SURFACE3, INVEST_SURFACE4, INVEST_SURFACE5]
        cash -= p.cost_invest_surface
        sustainability += p.cost_sust_invest_surface
    elseif a in [INVEST_UNDERGROUND1, INVEST_UNDERGROUND2, INVEST_UNDERGROUND3, INVEST_UNDERGROUND4, INVEST_UNDERGROUND5]
        cash -= p.cost_invest_underground
        sustainability += p.cost_sust_invest_underground
    elseif a in [RESTORE1, RESTORE2, RESTORE3, RESTORE4, RESTORE5]
        cash -= p.cost_restore_mine
        sustainability -= p.value_sust_restoration # Benefit/Rebate
    end

    # --- Operational revenues and costs ---
    for i in 1:p.num_targets
        # As in the transition, a mine produces only if it stays active through the year:
        # restoring it, or switching it from surface to underground, stops production that year
        stops = a == Action(Int(RESTORE1) + i - 1) ||
                (a == Action(Int(INVEST_UNDERGROUND1) + i - 1) && s.surface_mine_active[i] && s.d_top[i] >= 200.0)
        if s.surface_mine_active[i] && !stops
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

            cash -= mined_tonnage * unit_cost

            # Progressive Sustainability Cost
            # Base cost + scaling factor based on how negative the score is.
            current_score_penalty = abs(s.sustainability_score[i]) * p.cost_sust_penalty_scaling_surface
            sustainability += p.cost_sust_operate_surface + current_score_penalty

            if mined_tonnage > 0
                cash += ore_price_per_ton * s.grade[i] * mined_tonnage
            end

        elseif s.underground_mine_active[i] && !stops
            # Variable OPEX based on tonnage mined
            mined_tonnage = min(s.tonnage[i], p.Δtonnage_underground_mining)

            unit_cost = p.cost_mining_underground_ore_per_ton
            cash -= mined_tonnage * unit_cost

            # Progressive Sustainability Cost for Underground
            current_score_penalty = abs(s.sustainability_score[i]) * p.cost_sust_penalty_scaling_underground
            sustainability += p.cost_sust_operate_underground + current_score_penalty

            if mined_tonnage > 0
                cash += ore_price_per_ton * s.grade[i] * mined_tonnage
            end
        end
    end

    # --- Sustainability Catastrophe Penalty ---
    # This penalty is applied if the state 's' IS ALREADY in a catastrophic condition.
    # The action 'a' might be an attempt to get out of it, or it might have led to it.
    # The reward function evaluates the quality of being in state 's' and taking action 'a'.
    for i in 1:p.num_targets
        # Only sites with a mine (built and not yet restored) carry these penalties; an untouched
        # site in a sensitive area costs nothing until it is developed
        (s.investment_made_surface[i] || s.investment_made_underground[i]) || continue

        # Soft Threshold / Warning Zone
        if s.sustainability_score[i] <= p.threshold_sust_warning && s.sustainability_score[i] > p.threshold_sust_critical
             sustainability += p.cost_sust_warning_penalty
        end

        # Hard Threshold / Catastrophe
        if s.sustainability_score[i] <= p.threshold_sust_critical
            sustainability += p.cost_sust_catastrophe_penalty
            break # Apply penalty once if any target hits the threshold in this state
        end
    end

    return (cash = cash, sustainability = sustainability)
end

function POMDPs.reward(p::SusMinExPOMDP, s::State, a::Action)
    rc = reward_components(p, s, a)
    return rc.cash - rc.sustainability
end


# --- 10. HELPER FUNCTIONS ---
# Miscellaneous utilities for belief updating, simulation stepping, and scenario generation.

#belief
POMDPs.initialize_belief(pomdp::SusMinExPOMDP) = POMDPs.initialstate(pomdp)
POMDPs.discount(p::SusMinExPOMDP) = p.discount

# An episode ends once the planning horizon is over and every mine has been closed and restored
# (restoration clears the investment flags), or after max_wind_down further years at the latest.
# Every mine opened during the horizon is therefore scored over its whole life, closure included.
function POMDPs.isterminal(p::SusMinExPOMDP, s::State)
    s.year < p.T && return false
    s.year >= p.T + p.max_wind_down && return true
    return !any(s.investment_made_surface[i] || s.investment_made_underground[i] for i in 1:p.num_targets)
end

# Simulates the policy until the episode ends (planning horizon plus wind-down) or for max_steps
# steps, whichever comes first
function stepthrough(pomdp::SusMinExPOMDP, policy, belief_updater, b0, s0, max_steps, rng)
    hist = []
    s = s0
    b = b0
    for t in 1:max_steps
        isterminal(pomdp, s) && break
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
# Factored particle filter. Targets are independent a priori and each observation slot concerns
# one target variable (or a fully observed global quantity), so the posterior factorizes over
# target variables. Each target variable is reweighted and resampled on its own: a precise
# reading of one target no longer collapses the belief about the others, and no reading can
# leave every particle with zero weight.
#   - Exploration readings of grade, tonnage and sustainability reweight those variables.
#   - Depth after an exploration has negligible noise and is copied into all particles.
#   - Readings of a producing target are precise; its belief is their running average.
#   - Ore price, budget and mine status are fully observed and copied into all particles.
struct SusMinExUpdater <: Updater
    pomdp::SusMinExPOMDP
    num_particles::Int
    rng::AbstractRNG
end

# Particles of a belief: a particle collection, or the uniform SparseCat from initialstate
belief_particles(b) = b isa AbstractParticleBelief ? particles(b) : support(b)

# Low-variance resampling of n indices from unnormalized weights.
# If no weight is positive, the weights are ignored so the belief keeps its spread.
function resample_indices(w::Vector{Float64}, n::Int, rng::AbstractRNG)
    m = length(w)
    total = sum(w)
    if !(total > 0.0 && isfinite(total))
        @warn "No particle explains the observation; keeping this variable's particles unweighted." maxlog=10
        w = ones(m)
        total = Float64(m)
    end
    indices = Vector{Int}(undef, n)
    spacing = total / n
    u = rand(rng) * spacing
    c = w[1]
    j = 1
    for k in 1:n
        while u > c && j < m
            j += 1
            c += w[j]
        end
        indices[k] = j
        u += spacing
    end
    return indices
end

# Particle weights for one observation slot, computed in log space for numerical stability
function slot_weights(dists::Vector{SusMinExObservationDist}, o, slot::Int)
    logw = [logpdf(d.components[slot], o[slot]) for d in dists]
    max_logw = maximum(logw)
    return isfinite(max_logw) ? exp.(logw .- max_logw) : zeros(length(logw))
end

# Set a particle's mine flags for target i from the observed status code (see mine_status_code)
function sync_mine_status!(s::State, status::Float64, i::Int)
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
        # Closed: active flags must be false so that mandatory restoration triggers
        s.surface_mine_active[i] = false
        s.underground_mine_active[i] = false
    elseif status == 0.0
        # Untouched target
        s.surface_mine_active[i] = false
        s.underground_mine_active[i] = false
        s.investment_made_surface[i] = false
        s.investment_made_underground[i] = false
        s.restored[i] = false
    end
end

# Copy the fully observed quantities (price, budget, mine status) into a particle
function sync_observed!(p::SusMinExPOMDP, s::State, o)
    s.ore_price_per_ton = o[obs_price_slot(p)]
    s.capex_bank = o[obs_capex_slot(p)]
    for i in 1:p.num_targets
        sync_mine_status!(s, o[obs_status_slot(p, i)], i)
    end
end

function POMDPs.update(up::SusMinExUpdater, b, a, o)
    p = up.pomdp
    prior = collect(belief_particles(b))
    m = length(prior)
    n = up.num_particles

    # Predict: push every particle through the transition model
    predicted = [rand(up.rng, transition(p, s, a)) for s in prior]

    # What the step revealed about each target (operational flags agree across particles)
    kinds = [site_observation_kind(prior[1], a, predicted[1], i) for i in 1:p.num_targets]
    obs_dists = SusMinExObservationDist[]
    if any(==(:explore), kinds)
        obs_dists = [observation(p, s, a, sp) for (s, sp) in zip(prior, predicted)]
    end

    # Start from n predicted particles, then resample every target variable independently
    new_particles = [deepcopy(predicted[j]) for j in resample_indices(ones(m), n, up.rng)]
    for i in 1:p.num_targets
        for (field, slot) in ((:grade, obs_grade_slot(i)), (:tonnage, obs_tonnage_slot(i)),
                              (:d_top, obs_d_top_slot(i)), (:sustainability_score, obs_sustainability_slot(i)))
            # Only exploration readings are weighted; depth and production readings are copied below
            weighted = kinds[i] == :explore && field != :d_top
            w = weighted ? slot_weights(obs_dists, o, slot) : ones(m)
            for (k, j) in enumerate(resample_indices(w, n, up.rng))
                getfield(new_particles[k], field)[i] = getfield(predicted[j], field)[i]
            end
        end

        # Depth after an exploration is copied into every particle
        if kinds[i] == :explore
            for s in new_particles
                s.d_top[i] = o[obs_d_top_slot(i)]
            end
        elseif kinds[i] == :production
            # Running average of the yearly readings: the k-th production reading gets weight 1/k.
            # Predicted values already include the known yearly changes (depletion, score decline).
            k = predicted[1].time_operated[i]
            for s in new_particles
                s.grade[i] = max(0.0, s.grade[i] + (o[obs_grade_slot(i)] - s.grade[i]) / k)
                s.tonnage[i] = max(0.0, s.tonnage[i] + (o[obs_tonnage_slot(i)] - s.tonnage[i]) / k)
                s.sustainability_score[i] += (o[obs_sustainability_slot(i)] - s.sustainability_score[i]) / k
            end
        end
    end

    # Fully observed quantities are identical in every particle
    for s in new_particles
        sync_observed!(p, s, o)
    end
    return ParticleCollection(new_particles)
end