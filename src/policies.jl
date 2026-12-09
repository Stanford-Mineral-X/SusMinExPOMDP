# ========================================================================================
# DESCRIPTION:
#   This file defines the decision-making policies used by the agents in the
#   Mineral Exploration and Mining Development POMDP.
#
# NAMES IN THE REVISED PAPER AND IN THIS FILE:
#   Myopic NPV -> HierarchicalMCDMPolicy (section 3): the comparator of the submitted paper, which
#                 that paper called "MCDM"; it ignores the sustainability penalties.
#   MCDM       -> SustainableMCDMPolicy (section 5): the rule with sustainability costs, penalties
#                 and a closure criterion.
#   POMCPOW    -> pomcpow_policy (section 4).
#   Rollout    -> RolloutPolicy (section 6): one-step lookahead over SustainableMCDMPolicy.
#   DespotPolicy (section 2) is the planner of the submitted paper, kept only so that the submitted
#   results can be reproduced. It searches each sampled state as if it were known and does not
#   update beliefs inside its search, so the revised paper does not use it.
#
# POLICIES IMPLEMENTED:
#   1. RandPolicy: Selects actions uniformly at random from available actions.
#   2. DespotPolicy: A lookahead planner solving a simplified version of the belief tree
#      using scenario-based evaluation.
#   3. HierarchicalMCDMPolicy: A lexicographic heuristic that prioritizes investments 
#      based on NPV, then exploration based on grade variance (Value of Information).
#   4. pomcpow_policy: POMCPOW online POMDP planner (Sunberg & Kochenderfer, 2018), whose search
#      tree keeps a weighted particle belief at every node, with an operate-and-restore rollout or a
#      rule rollout that also develops new mines as MCDM + sustainability would.
#   5. SustainableMCDMPolicy: the MCDM heuristic with sustainability costs, threshold penalties
#      and early closure added to its criteria.
#   6. RolloutPolicy: one-step lookahead over SustainableMCDMPolicy (rollout algorithm), which tries
#      every available action on the same sampled futures and lets the base policy carry on.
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
# Planner of the submitted paper, superseded in the revision (see the header of this file).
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
    # Base case: reached max depth or the end of the episode
    if depth >= policy.max_depth || isterminal(policy.pomdp, state)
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
# (The revised paper calls this policy "Myopic NPV"; its "MCDM" is SustainableMCDMPolicy, section 5.)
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
    parts = particles(belief)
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
    parts = particles(belief)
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
    s_rep = first(particles(belief))
    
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

# --- 4. POMCPOW POLICY ---
# Online POMDP planner for continuous observations (Sunberg & Kochenderfer, 2018), from
# POMCPOW.jl. Each node of its search tree keeps a weighted particle belief, so the search
# models how simulated readings (exploration, production) update the belief before acting.
# Leaf values come from the operate-and-restore rollout below, run on a sampled state.

# Change in this year's reward from keeping target i's mine instead of closing it. Closing stops
# the operation and, as restoration does, resets the sustainability score.
function keep_mine_margin(p::SusMinExPOMDP, s::State, i::Int)
    closed = deepcopy(s)
    closed.surface_mine_active[i] = false
    closed.underground_mine_active[i] = false
    closed.sustainability_score[i] = -1.0
    return reward(p, s, NoAction) - reward(p, closed, NoAction)
end

# Rollout rule on a known state: restore an active mine whose yearly margin is negative,
# otherwise wait. Mandatory restorations come first. The rule never explores or invests, so leaf
# values count only mines already built, including their remaining penalties and closure.
function operate_and_restore_action(p::SusMinExPOMDP, s::State)
    available = actions(p, s)
    NoAction in available || return first(available)
    for i in 1:p.num_targets
        restore = Action(Int(RESTORE1) + i - 1)
        is_active = s.surface_mine_active[i] || s.underground_mine_active[i]
        if restore in available && is_active && keep_mine_margin(p, s, i) < 0.0
            return restore
        end
    end
    return NoAction
end

# Discounted reward of the operate-and-restore rule over `steps` years, starting from state s
function rollout_value(p::SusMinExPOMDP, s::State, steps::Int, rng::AbstractRNG)
    value = 0.0
    weight = 1.0
    for _ in 1:steps
        isterminal(p, s) && break
        a = operate_and_restore_action(p, s)
        value += weight * reward(p, s, a)
        s = rand(rng, transition(p, s, a))
        weight *= discount(p)
    end
    return value
end

# Belief means of every target's grade, tonnage, depth and sustainability score
function _belief_target_means(belief, p::SusMinExPOMDP)
    μg, μton, μdtop = _belief_means(belief, p)
    return (grade = μg, tonnage = μton, d_top = μdtop, sust = _belief_mean_sustainability(belief, p))
end

# Geology the rule rollout acts on for target i: what production has revealed for a mined target,
# the depth an exploration revealed, and otherwise the means of the belief at the root of the search
function _rollout_geology(s::State, means, i::Int)
    s.time_operated[i] > 0 && return (s.grade[i], s.tonnage[i], s.d_top[i], s.sustainability_score[i])
    d_top = s.explored[i] ? s.d_top[i] : means.d_top[i]
    return (means.grade[i], means.tonnage[i], d_top, means.sust[i])
end

# Value of building target i now, surface or underground, on the geology the rule rollout acts on
function _rollout_site_value(p::SusMinExPOMDP, s::State, means, i::Int; underground::Bool)
    grade, tonnage, d_top, score = _rollout_geology(s, means, i)
    underground && d_top < 200.0 && return -Inf
    return _site_value_with_sustainability(p, s.ore_price_per_ton, grade, tonnage, d_top, score; underground=underground)
end

# Rollout rule that also develops new mines, deciding as the MCDM + sustainability rule would: restore
# an active mine whose yearly margin is negative (production has revealed it, so the simulated state is
# used); otherwise build the site with the highest positive value; otherwise explore the unexplored
# site worth most once built, so that it can be built next; otherwise wait. Undeveloped sites are
# valued on the root belief's means, not on the simulated state, so the rule never acts on grades it
# could not know (with the simulated state, later decisions would know the truth and waiting would
# always look best).
function rule_rollout_action(p::SusMinExPOMDP, s::State, means)
    available = actions(p, s)
    NoAction in available || return first(available)
    for i in 1:p.num_targets
        restore = Action(Int(RESTORE1) + i - 1)
        is_active = s.surface_mine_active[i] || s.underground_mine_active[i]
        if restore in available && is_active && keep_mine_margin(p, s, i) < 0.0
            return restore
        end
    end
    best_a, best_v = NoAction, 0.0
    for a in available
        is_investment(a) || continue
        underground = Int(a) >= Int(INVEST_UNDERGROUND1)
        i = underground ? Int(a) - Int(INVEST_UNDERGROUND1) + 1 : Int(a) - Int(INVEST_SURFACE1) + 1
        v = _rollout_site_value(p, s, means, i; underground=underground)
        v > best_v && ((best_a, best_v) = (a, v))
    end
    best_a == NoAction || return best_a
    for a in available
        is_exploration(a) || continue
        i = Int(a) - Int(EXPLORE1) + 1
        s.explored[i] && continue
        v = max(_rollout_site_value(p, s, means, i; underground=false), _rollout_site_value(p, s, means, i; underground=true))
        v > best_v && ((best_a, best_v) = (a, v))
    end
    return best_a
end

# Discounted reward of the rule rollout over `steps` years, starting from state s
function rule_rollout_value(p::SusMinExPOMDP, s::State, means, steps::Int, rng::AbstractRNG)
    value = 0.0
    weight = 1.0
    for _ in 1:steps
        isterminal(p, s) && break
        a = rule_rollout_action(p, s, means)
        value += weight * reward(p, s, a)
        s = rand(rng, transition(p, s, a))
        weight *= discount(p)
    end
    return value
end

# Timer for POMCPOW that also prints search progress on one updating line. POMCPOW calls its timer
# once when a search starts, once after every simulation and once when it ends, so counting calls
# counts simulations (this assumes max_time = Inf, so no search stops early).
function progress_timer(every::Int, total::Int)
    calls = 0
    return function ()
        calls += 1
        done = calls - 1                    # Simulations finished in the current search
        if done > 0 && done <= total && done % every == 0
            print("\r    simulations ", lpad(done, ndigits(total)), " / ", total)
            flush(stdout)
        end
        if done > total                     # Final call of a search: start counting afresh
            calls = 0
        end
        return 1e-9 * time_ns()
    end
end

# Leaf value of the rule rollout for POMCPOW. The root belief's means, on which the rule values
# undeveloped sites, are computed once per search.
function rule_rollout_estimate(rng::AbstractRNG)
    cache = Ref{Any}(nothing => nothing)   # Root belief of the current search and its means
    return function (m, s, h, steps)
        root = h.tree.root_belief
        first(cache[]) === root || (cache[] = root => _belief_target_means(root, m))
        return rule_rollout_value(m, s, last(cache[]), steps, rng)
    end
end

# POMCPOW planner on a private copy of the model, so planning never consumes the environment's
# random numbers. The UCB constant is in reward units (millions of US$) and should be close to the
# spread of returns; with a much smaller one the search stops trying an action after one bad sample.
# Leaf values come from the operate-and-restore rollout (rollout = :operate_restore), or from the rule
# rollout, which also explores and builds new mines as MCDM + sustainability would (rollout = :rule).
# With progress_every > 0, each search reports how many simulations it has run.
function pomcpow_policy(pomdp::SusMinExPOMDP; tree_queries=10_000, max_depth=30, ucb_c=2000.0,
                        k_observation=4.0, alpha_observation=0.1, max_time=Inf, progress_every=0,
                        rollout::Symbol=:operate_restore, rng=MersenneTwister())
    rollout in (:operate_restore, :rule) || error("Unknown rollout $rollout; use :operate_restore or :rule")
    planning_p = deepcopy(pomdp)
    planning_p.rng = MersenneTwister(rand(rng, UInt))
    timer = progress_every > 0 ? progress_timer(progress_every, tree_queries) : (() -> 1e-9 * time_ns())
    estimate = rollout == :rule ? rule_rollout_estimate(rng) : ((m, s, h, steps) -> rollout_value(m, s, steps, rng))
    solver = POMCPOW.POMCPOWSolver(
        tree_queries = tree_queries,
        max_depth = max_depth,
        max_time = max_time,
        criterion = POMCPOW.MaxUCB(ucb_c),
        k_observation = k_observation,
        alpha_observation = alpha_observation,
        enable_action_pw = false,   # The action space is small, so every action is expanded
        check_repeat_obs = false,   # Continuous observations never repeat
        estimate_value = estimate,
        rng = rng,
        timer = timer,
    )
    return solve(solver, planning_p)
end

# Plan from belief b. Returns the chosen action, the value estimate and visit count of every root
# action, and the planning time in seconds. A converged search gives its chosen action most visits.
function pomcpow_action_values(planner, b)
    start = time()
    a = action(planner, b)
    seconds = time() - start
    tree = planner.tree   # POMCPOW keeps the tree of its last search
    values = Dict{Action, Float64}(tree.a_labels[n] => tree.v[n] for n in tree.tried[1])
    visits = Dict{Action, Int}(tree.a_labels[n] => tree.n[n] for n in tree.tried[1])
    return a, values, visits, seconds
end

# --- 5. SUSTAINABILITY-AWARE MCDM POLICY ---
# The hierarchical MCDM heuristic with sustainability added to its criteria:
#   Priority 1: Closure. Restore an active mine once keeping it this year is worth less than
#               closing it, in expectation over the belief (operating result net of sustainability
#               costs and penalties), as soon as the minimum mine life allows it.
#   Priority 2: Investment. Invest in the site with the highest positive value: the NPV of the
#               operation net of investment, operating and closure sustainability costs and of the
#               penalties along the projected decline of the score, producing for at least the
#               minimum mine life and then closing the mine once a year's result would turn negative.
#   Priority 3: Exploration of the site with the highest grade variance, as in the MCDM policy.
#   Priority 4: Wait.
# Like the MCDM policy, it values each option on the current belief and price, without lookahead.

struct SustainableMCDMPolicy <: Policy
    p::SusMinExPOMDP
end

# Belief mean of each target's sustainability score
function _belief_mean_sustainability(belief, p::SusMinExPOMDP)
    parts = particles(belief)
    return [mean(s.sustainability_score[i] for s in parts) for i in 1:p.num_targets]
end

# Threshold penalty charged for a year spent at the given sustainability score
function _sustainability_penalty(p::SusMinExPOMDP, score)
    score <= p.threshold_sust_critical && return p.cost_sust_catastrophe_penalty
    score <= p.threshold_sust_warning && return p.cost_sust_warning_penalty
    return 0.0
end

# Value of opening a mine now: NPV of the operation with sustainability costs and penalties,
# producing for at least the minimum mine life, then until depletion or until a year's result would
# turn negative, then restoring. A score at the catastrophe threshold shuts the mine down earlier,
# at any age with shutdown_at_catastrophe and otherwise within the minimum life (as in the transition).
function _site_value_with_sustainability(p::SusMinExPOMDP, price, grade, tonnage, d_top, score; underground::Bool)
    tonnage <= 0 && return -Inf
    γ = discount(p)
    if underground
        capex, sust_invest = p.cost_invest_underground, p.cost_sust_invest_underground
        throughput, unit_cost = p.Δtonnage_underground_mining, p.cost_mining_underground_ore_per_ton
        sust_base, sust_scaling = p.cost_sust_operate_underground, p.cost_sust_penalty_scaling_underground
        impact = p.impact_sust_underground
    else
        capex, sust_invest = p.cost_invest_surface, p.cost_sust_invest_surface
        throughput, unit_cost = p.Δtonnage_surface_mining, p.cost_mining_surface_ore_per_ton
        if d_top >= 200.0
            # Deep deposits mined from the surface cost more per tonne (as in the reward)
            unit_cost *= 1.0 + ((d_top - 200.0) / p.Δd_top) * 0.5
        end
        sust_base, sust_scaling = p.cost_sust_operate_surface, p.cost_sust_penalty_scaling_surface
        impact = p.impact_sust_surface
    end

    # Construction now, production from next year, the score declining every production year
    value = -capex - sust_invest
    remaining = tonnage
    years = 0
    while remaining > 0
        mined = min(remaining, throughput)
        result = price * grade * mined - mined * unit_cost - (sust_base + abs(score) * sust_scaling) -
                 _sustainability_penalty(p, score)
        # Once the minimum mine life is over, the mine is closed rather than run at a loss
        result < 0 && years >= p.min_production_years && break
        years += 1
        value += γ^years * result
        remaining -= mined
        score += impact
        # A score at the catastrophe threshold shuts the mine down (at any age with
        # shutdown_at_catastrophe, otherwise within the minimum mine life)
        score <= p.threshold_sust_critical && (p.shutdown_at_catastrophe || years < p.min_production_years) && break
    end

    # Closure year: restoration cost net of the rebate, and the penalty on the final score
    value += γ^(years + 1) * (-p.cost_restore_mine + p.value_sust_restoration - _sustainability_penalty(p, score))
    return value
end

function POMDPs.action(policy::SustainableMCDMPolicy, belief)
    p = policy.p
    # Representative particle for the observable variables (price, flags, budget), which every
    # particle shares
    s_rep = first(particles(belief))
    avail = actions(p, s_rep)
    # If restoration is mandated, avail contains only RESTORE actions
    NoAction ∉ avail && return first(avail)

    # STEP 1: CLOSURE of an active mine that is expected to be worth less this year than closing it.
    # The expectation runs over all particles: in the first production year no production reading
    # has arrived yet, so the belief about the mine's grade can still be spread out.
    for i in 1:p.num_targets
        restore = Action(Int(RESTORE1) + i - 1)
        is_active = s_rep.surface_mine_active[i] || s_rep.underground_mine_active[i]
        if restore in avail && is_active && mean(keep_mine_margin(p, s, i) for s in particles(belief)) < 0.0
            return restore
        end
    end

    # STEP 2: INVESTMENT with the highest positive value net of sustainability costs and penalties
    μg, μton, μdtop = _belief_means(belief, p)
    μsust = _belief_mean_sustainability(belief, p)
    price = s_rep.ore_price_per_ton
    best_a, best_v = NoAction, -Inf
    for a in avail
        is_investment(a) || continue
        underground = Int(a) >= Int(INVEST_UNDERGROUND1)
        i = underground ? Int(a) - Int(INVEST_UNDERGROUND1) + 1 : Int(a) - Int(INVEST_SURFACE1) + 1
        v = _site_value_with_sustainability(p, price, μg[i], μton[i], μdtop[i], μsust[i]; underground=underground)
        if v > best_v
            best_v, best_a = v, a
        end
    end
    best_v > 0 && return best_a

    # STEP 3: EXPLORATION of the site with the highest grade variance
    grade_var = _grade_var(belief, p)
    explore_candidates = filter(is_exploration, avail)
    if !isempty(explore_candidates)
        return explore_candidates[argmax([grade_var[Int(a) - Int(EXPLORE1) + 1] for a in explore_candidates])]
    end

    # STEP 4: WAIT
    return NoAction
end

# --- 6. ROLLOUT POLICY OVER MCDM + SUSTAINABILITY ---
# One-step lookahead over a base policy, the rollout algorithm (Bertsekas, Tsitsiklis and Wu, 1997).
# At every decision, each available action is tried on the same sampled futures: a true state drawn
# from the belief, the price shocks, the readings and the filter's resampling. After the first
# action, the base policy (MCDM + sustainability) takes over with its own particle-filter belief,
# as in an actual run, until the episode ends. The base policy's own choice is kept unless another
# action does better on the same futures by at least `min_advantage_se` standard errors. With exact
# evaluation, a rollout policy does at least as well as its base policy; the shared futures and the
# margin keep simulation noise from making it worse.

struct RolloutPolicy <: Policy
    p::SusMinExPOMDP            # Private copy of the model, so planning never consumes the environment's random numbers
    base::Policy                # Policy that takes over after the first action
    num_futures::Int            # Sampled futures on which every candidate action is tried
    num_particles::Int          # Particles of the base policy's belief inside the simulations
    min_advantage_se::Float64   # Standard errors by which a candidate must beat the base policy's choice
    rng::AbstractRNG
end

function RolloutPolicy(pomdp::SusMinExPOMDP; num_futures::Int=20, num_particles::Int=50,
                       min_advantage_se::Float64=2.0, rng::AbstractRNG=MersenneTwister())
    planning_p = deepcopy(pomdp)
    planning_p.rng = MersenneTwister(rand(rng, UInt))
    return RolloutPolicy(planning_p, SustainableMCDMPolicy(planning_p), num_futures, num_particles,
                         min_advantage_se, rng)
end

# Discounted return of taking action a in the true state s, then following the base policy from the
# beliefs that the readings produce, starting from belief b, until the episode ends. The seeds fix
# the price shocks, the readings and the filter's resampling, so every candidate meets the same future.
function rollout_return(policy::RolloutPolicy, s::State, b, a::Action, seeds)
    p = policy.p
    price_rng, reading_rng = MersenneTwister(seeds[1]), MersenneTwister(seeds[2])
    updater = SusMinExUpdater(p, policy.num_particles, MersenneTwister(seeds[3]))
    value, weight = 0.0, 1.0
    while true
        value += weight * reward(p, s, a)
        sp = rand(price_rng, transition(p, s, a))
        isterminal(p, sp) && return value
        o = rand(reading_rng, observation(p, s, a, sp))
        b = update(updater, b, a, o)
        s, a = sp, action(policy.base, b)
        weight *= discount(p)
    end
end

function POMDPs.action(policy::RolloutPolicy, b)
    p = policy.p
    parts = particles(b)
    avail = actions(p, first(parts))
    length(avail) == 1 && return only(avail)
    base_a = action(policy.base, b)

    # Futures shared by every candidate: a true state, a smaller starting belief for the base
    # policy's filter, and the seeds of the price shocks, readings and resampling
    futures = map(1:policy.num_futures) do _
        start = ParticleCollection([rand(policy.rng, parts) for _ in 1:policy.num_particles])
        (rand(policy.rng, parts), start, (rand(policy.rng, UInt), rand(policy.rng, UInt), rand(policy.rng, UInt)))
    end
    returns = Dict(a => [rollout_return(policy, s, start, a, seeds) for (s, start, seeds) in futures] for a in avail)

    # Keep the base policy's choice unless a candidate beats it clearly on the same futures
    best_a, best_gain = base_a, 0.0
    for a in avail
        a == base_a && continue
        gains = returns[a] .- returns[base_a]
        gain = mean(gains)
        if gain > policy.min_advantage_se * std(gains) / sqrt(length(gains)) && gain > best_gain
            best_a, best_gain = a, gain
        end
    end
    return best_a
end