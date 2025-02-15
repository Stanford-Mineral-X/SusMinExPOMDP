struct RandPolicy <: Policy
    p::SusMinExPOMDP
end

function POMDPs.action(policy::RandPolicy, belief, state)
    # Get the available actions from the POMDP given the sampled state
    available_actions = actions(policy.p, state)
    
    # Randomly choose an action from the available actions
    return rand(available_actions)
end

#TODO: [Mansur] to add action function POMCPOW
