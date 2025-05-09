struct RandPolicy <: Policy
    p::SusMinExPOMDP
end

function POMDPs.action(policy::RandPolicy, belief, state)
    # Get the available actions from the POMDP given the sampled state
    available_actions = actions(policy.p, state)
    
    # Randomly choose an action from the available actions
    return rand(available_actions)
end

struct DespotPolicy <: Policy
    pomdp::SusMinExPOMDP
    num_scenarios::Int
    max_depth::Int
    rng::AbstractRNG
end

function DespotPolicy(pomdp::SusMinExPOMDP; num_scenarios=10, max_depth=5, rng=MersenneTwister())
    return DespotPolicy(pomdp, num_scenarios, max_depth, rng)
end

function POMDPs.action(policy::DespotPolicy, belief, state)
    # Generate scenarios from the belief
    scenarios = [rand(policy.rng, belief) for _ in 1:policy.num_scenarios]
    
    # Get available actions for the current state
    available_actions = actions(policy.pomdp, state)
    
    # Initialize best action and value
    best_action = available_actions[1]
    best_value = -Inf
    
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
        
        # Update best action if this one is better
        if value > best_value
            best_value = value
            best_action = action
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
