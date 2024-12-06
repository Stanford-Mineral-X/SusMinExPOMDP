struct RandPolicy <: Policy
    p::SusMinExPOMDP
    s::State
end

function POMDPs.action(policy::RandPolicy, belief)
    # Sample a state from the belief
    # state = rand(belief)
    
    # Get the available actions from the POMDP given the state
    available_actions = actions(policy.p, policy.s)
    println("Available actions: ", available_actions)
    println("State: ", policy.s)
    
    # Randomly choose an action from the available actions
    return rand(available_actions)
end
