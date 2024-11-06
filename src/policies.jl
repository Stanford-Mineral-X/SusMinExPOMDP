struct RandPolicy <: Policy
    p::SusMinExPOMDP
end

function POMDPs.action(p::RandPolicy, b)
    return rand(actions(p.p))
end