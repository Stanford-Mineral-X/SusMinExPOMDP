struct RandPolicy <: Policy
    p::SusMinExPOMDP
end

function POMDPs.action(policy::RandPolicy, belief, A)
    # Use the most likely state from the belief or a sampled state to determine available actions
    # state = rand(policy.p.rng, belief)  # You can also use a specific function if you want the most likely state

    # Get the filtered actions based on the current state
    available_actions = A
    
    # Randomly choose an action from the filtered actions
    return rand(available_actions)
end


# struct RandPolicy <: Policy
#     p::SusMinExPOMDP
# end

# function POMDPs.action(p::RandPolicy, b)
#     return rand(actions(p.p))
# end