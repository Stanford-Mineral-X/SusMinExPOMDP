# ========================================================================================
# DESCRIPTION:
#   This file defines the decision-making policies used by the agents in the
#   Mineral Exploration and Mining Development POMDP.
#
# POLICIES IMPLEMENTED:
#   1. RandPolicy: Selects actions uniformly at random from available actions.
#   2. DespotPolicy: A lookahead planner solving a simplified version of the belief tree
#      using scenario-based evaluation.
#   3. HierarchicalMCDMPolicy: A lexicographic heuristic that prioritizes investments 
#      based on NPV, then exploration based on grade variance (Value of Information).
#
# ========================================================================================

# --- 1. RANDOM POLICY ---
# A baseline policy that selects legally available actions uniformly at random.
# Useful for benchmarking performance against intelligent agents.
struct RandPolicy <: Policy
    p::SusMinExPOMDP
    rng::AbstractRNG
end

function RandPolicy(p::SusMinExPOMDP; rng=MersenneTwister())
    return RandPolicy(p, rng)
end

function POMDPs.action(policy::RandPolicy, belief)
    # Get the available actions from the POMDP given the belief
    # Use the belief-based actions function to ensure robust filtering
    available_actions = actions(policy.p, belief)
    
    # Randomly choose an action from the available actions
    return rand(policy.rng, available_actions)
end

# --- 2. DESPOT POLICY (SCENARIO-BASED LOOKAHEAD) ---
# A simplified lookahead planner that estimates value using Monte Carlo simulations
# over a fixed set of scenarios (belief particles).
struct DespotPolicy <: Policy
    pomdp::SusMinExPOMDP
    num_scenarios::Int
    max_depth::Int
    rng::AbstractRNG
end

function DespotPolicy(pomdp::SusMinExPOMDP; num_scenarios=10, max_depth=5, rng=MersenneTwister())
    # Use a separate planning model so RNG draws during lookahead don't perturb the environment model
    planning_p = deepcopy(pomdp)
    planning_p.rng = MersenneTwister(rand(rng, UInt))
    return DespotPolicy(planning_p, num_scenarios, max_depth, rng)
end

function get_action_values(policy::DespotPolicy, belief)
    # Generate scenarios from the belief
    scenarios = [rand(policy.rng, belief) for _ in 1:policy.num_scenarios]
    
    # Get available actions for the current state using the belief
    available_actions = actions(policy.pomdp, belief)
    
    action_values = Dict{Any, Float64}()
    
    # For each action, evaluate using scenarios
    for action in available_actions
        value = 0.0
        
        # Evaluate action on each scenario
        for scenario in scenarios
            # Simulate forward for max_depth steps
            value += simulate_scenario(policy, scenario, action)
        end
        
        # Average value across scenarios
        value /= policy.num_scenarios
        action_values[action] = value
    end
    
    return action_values
end

function POMDPs.action(policy::DespotPolicy, belief)
    action_values = get_action_values(policy, belief)
    
    # Find best action
    best_action = first(keys(action_values))
    best_value = -Inf
    
    for (a, v) in action_values
        if v > best_value
            best_value = v
            best_action = a
        end
    end
    
    return best_action
end

function simulate_scenario(policy::DespotPolicy, state, action, depth=0)
    # Base case: reached max depth
    if depth >= policy.max_depth
        return 0.0
    end
    
    # Get next state distribution
    sp_dist = transition(policy.pomdp, state, action)
    sp = rand(policy.rng, sp_dist)
    
    # Get reward
    r = reward(policy.pomdp, state, action)
    
    # Get available actions for next state
    next_actions = actions(policy.pomdp, sp)
    
    # If no actions available, return current reward
    if isempty(next_actions)
        return r
    end
    
    # Recursively simulate best next action
    best_next_value = -Inf
    for next_action in next_actions
        next_value = simulate_scenario(policy, sp, next_action, depth + 1)
        best_next_value = max(best_next_value, next_value)
    end
    
    # Return current reward plus discounted future value
    return r + discount(policy.pomdp) * best_next_value
end

# --- 3. HIERARCHICAL MCDM POLICY ---
# (Formerly Known As: MyopicNPVPolicy)
#
# A heuristic policy constructed using Multi-Criteria Decision Making (MCDM) principles.
# It uses a lexicographic ordering of objectives:
#   Priority 1: Exploitation (NPV). If any site has a positive Expected NPV, invest in the best one.
#   Priority 2: Exploration (VoI). If no profitable sites exist, explore the site with highest uncertainty (Grade Variance).
#   Priority 3: Wait. If no options are good, take NoAction.
#
# This mimics the behavior of a human expert combining different layers of information.

struct HierarchicalMCDMPolicy <: Policy
    p::SusMinExPOMDP
end


# Compute simple static NPV for a site assuming constant cash flow until depletion
function _site_npv_surface(p::SusMinExPOMDP, price, grade, tonnage, d_top)
    if tonnage <= 0
        return -Inf
    end
    annual_rev = price * grade * p.Δtonnage_surface_mining
    
    # Variable OPEX
    unit_cost = p.cost_mining_surface_ore_per_ton
    
    # Deep Penalty Logic (match pomdp.jl)
    if d_top >= 200.0
        excess_depth = d_top - 200.0
        multiplier = 1.0 + (excess_depth / p.Δd_top) * 0.5
        unit_cost *= multiplier
    end
    
    annual_cost = (unit_cost * p.Δtonnage_surface_mining) + p.cost_sust_operate_surface
    
    cf = annual_rev - annual_cost
    if cf <= 0
        return -p.cost_invest_surface + cf # still negative; will be filtered out
    end
    years = ceil(Int, tonnage / p.Δtonnage_surface_mining)
    γ = discount(p)
    npv_stream = sum((γ^t) * cf for t in 1:years)
    return -p.cost_invest_surface + npv_stream
end

function _site_npv_ug(p::SusMinExPOMDP, price, grade, tonnage)
    if tonnage <= 0
        return -Inf
    end
    annual_rev = price * grade * p.Δtonnage_underground_mining
    
    # Variable OPEX
    unit_cost = p.cost_mining_underground_ore_per_ton
    annual_cost = (unit_cost * p.Δtonnage_underground_mining) + p.cost_sust_operate_underground
    
    cf = annual_rev - annual_cost
    if cf <= 0
        return -p.cost_invest_underground + cf
    end
    years = ceil(Int, tonnage / p.Δtonnage_underground_mining)
    γ = discount(p)
    npv_stream = sum((γ^t) * cf for t in 1:years)
    return -p.cost_invest_underground + npv_stream
end

function _belief_means(belief, p::SusMinExPOMDP)
    parts = getfield(belief, :particles)
    nt = p.num_targets
    μg = zeros(nt); μton = zeros(nt); μdtop = zeros(nt)
    for s in parts
        @inbounds for i in 1:nt
            μg[i]   += s.grade[i]
            μton[i] += s.tonnage[i]
            μdtop[i] += s.d_top[i]
        end
    end
    n = max(length(parts), 1)
    μg ./= n; μton ./= n; μdtop ./= n
    return μg, μton, μdtop
end

function _grade_var(belief, p::SusMinExPOMDP)
    parts = getfield(belief, :particles)
    nt = p.num_targets
    μ = zeros(nt); m2 = zeros(nt); n = 0
    for s in parts
        n += 1
        @inbounds for i in 1:nt
            x = s.grade[i]
            δ = x - μ[i]
            μ[i] += δ / n
            m2[i] += δ * (x - μ[i])
        end
    end
    return n > 1 ? m2 ./ (n - 1) : zeros(nt)
end

function POMDPs.action(policy::HierarchicalMCDMPolicy, belief)
    p = policy.p
    # We need a representative state to check available actions (e.g. for restoration flags)
    # and to get the current ore price.
    # Since we are in a belief state, we can take the mean or the first particle.
    # Taking the first particle is sufficient for 'observable' variables like price/flags.
    s_rep = first(getfield(belief, :particles))
    
    avail = actions(p, s_rep)
    # If restoration is mandated, avail will contain only RESTORE actions (NoAction is removed in filtered_actions)
    if NoAction ∉ avail
        return first(avail)
    end

    μg, μton, μdtop = _belief_means(belief, p)
    price = s_rep.ore_price_per_ton

    # ------------------------------------------------------------------------
    # STEP 1: EXPLOITATION (NPV CRITERIA)
    # Check if any investment action yields a positive Naive NPV.
    # The Naive NPV assumes the current belief mean grade persists until depletion.
    # ------------------------------------------------------------------------
    # 1) Try investments with positive NPV among available actions
    best_a = NoAction
    best_v = -Inf
    for a in avail
        if a in (INVEST_SURFACE1, INVEST_SURFACE2, INVEST_SURFACE3, INVEST_SURFACE4, INVEST_SURFACE5)
            i = Int(a) - Int(INVEST_SURFACE1) + 1
            v = _site_npv_surface(p, price, μg[i], μton[i], μdtop[i])
            if v > best_v
                best_v = v; best_a = a
            end
        elseif a in (INVEST_UNDERGROUND1, INVEST_UNDERGROUND2, INVEST_UNDERGROUND3, INVEST_UNDERGROUND4, INVEST_UNDERGROUND5)
            i = Int(a) - Int(INVEST_UNDERGROUND1) + 1
            v = _site_npv_ug(p, price, μg[i], μton[i])
            if v > best_v
                best_v = v; best_a = a
            end
        end
    end
    if best_v > 0
        return best_a
    end

    # ------------------------------------------------------------------------
    # STEP 2: EXPLORATION (VARIANCE REDUCTION / VoI)
    # If no immediate profit is visible, prioritize information gathering.
    # Select the drill site with the highest uncertainty (grade variance).
    # ------------------------------------------------------------------------
    # 2) Otherwise, explore the site with highest grade variance if exploration available
    grade_var = _grade_var(belief, p)
    explore_candidates = filter(a -> a in (EXPLORE1, EXPLORE2, EXPLORE3, EXPLORE4, EXPLORE5), avail)
    if !isempty(explore_candidates)
        best_e = first(explore_candidates)
        best_var = -Inf
        for a in explore_candidates
            i = Int(a) - Int(EXPLORE1) + 1
            v = grade_var[i]
            if v > best_var
                best_var = v; best_e = a
            end
        end
        return best_e
    end

    # ------------------------------------------------------------------------
    # STEP 3: CONSERVATIVE DEFAULT
    # If neither profit nor information gain is attractive (or available), wait.
    # ------------------------------------------------------------------------
    # 3) Default
    return NoAction
end