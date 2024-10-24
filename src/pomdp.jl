using Parameters
using POMDPs
using POMDPModelTools
using Random
using Distributions


@with_kw struct State
    grade::Vector{Float64}           #grade of the ore
    volume::Vector{Float64}          #volume of the ore
    d_top::Vector{Float64}           #distance from the top
    d_bottom::Vector{Float64}        #distance from the bottom
    sustainability_score::Vector{Float64}       #sustainability score
    surface_mine_opened::Vector{Bool}           #surface mine opened
    underground_mine_opened::Vector{Bool}       #underground mine opened\
    time_operated::Vector{Int64}                #how long the mine has been operated
end


@enum Action EXPLORE1 = 1 EXPLORE2 = 2 EXPLORE3 = 3 EXPLORE4 = 4 EXPLORE5 = 5 SURFACE_MINE1 = 6 SURFACE_MINE2 = 7 SURFACE_MINE3 = 8 SURFACE_MINE4 = 9 SURFACE_MINE5 = 10 UNDERGROUND_MINE1 = 11 UNDERGROUND_MINE2 = 12 UNDERGROUND_MINE3 = 13 UNDERGROUND_MINE4 = 14 UNDERGROUND_MINE5 = 15 RESTORE1 = 16 RESTORE2 = 17 RESTORE3 = 18 RESTORE4 = 19 RESTORE5 = 20


@with_kw mutable struct SusMinExPOMDP <: POMDP{State, Action, Any}
    # parameters
    num_targets::Int64 = 5
    T::Int64 = 10
    discount::Float64 = 0.9
    grade_discretization = [0.1, 0.3, 0.5] #in percentage
    volume_discretization = [1000, 3000, 5000] #in tonnes cubic meters
    d_top_discretization = [50, 100, 150] #in meters
    d_bottom_discretization = [100, 200, 300] #in meters
    sustainability_score_discretization = [0, -1, -3, -5] #in percentage
    surface_mine_opened_discretization = [true, false]
    underground_mine_opened_discretization = [true, false]
    time_operated_discretization = 1:T
    rng = MersenneTwister(1)
    Δgrade = 0.1
    Δvolume = 1000
    Δd_top = 5
    Δsustainability_score = -0.5
    #add costs, observation noise, etc.
end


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


function POMDPs.actions(p::SusMinExPOMDP)
    return [EXPLORE1, EXPLORE2, EXPLORE3, EXPLORE4, EXPLORE5, SURFACE_MINE1, SURFACE_MINE2, SURFACE_MINE3, SURFACE_MINE4, SURFACE_MINE5, UNDERGROUND_MINE1, UNDERGROUND_MINE2, UNDERGROUND_MINE3, UNDERGROUND_MINE4, UNDERGROUND_MINE5, RESTORE1, RESTORE2, RESTORE3, RESTORE4, RESTORE5]
end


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


function POMDPs.transition(p::SusMinExPOMDP, s::State, a::Action)

    sp = deepcopy(s)

    # to update s.surface_mine_opened and s.underground_mine_opened give the action open mines or restore mines
    if a in [SURFACE_MINE1, SURFACE_MINE2, SURFACE_MINE3, SURFACE_MINE4, SURFACE_MINE5]
        sp.surface_mine_opened[a - SURFACE_MINE1 + 1] = true        
    elseif a in [UNDERGROUND_MINE1, UNDERGROUND_MINE2, UNDERGROUND_MINE3, UNDERGROUND_MINE4, UNDERGROUND_MINE5]
        sp.underground_mine_opened[a - UNDERGROUND_MINE1 + 1] = true
    elseif a in [RESTORE1, RESTORE2, RESTORE3, RESTORE4, RESTORE5]
        sp.surface_mine_opened[a - RESTORE1 + 1] = false
        sp.underground_mine_opened[a - RESTORE1 + 1] = false
    end

    # to update s.time_operated for any opened mines
    for i in 1:p.num_targets
        if sp.surface_mine_opened[i] || sp.underground_mine_opened[i]
            sp.time_operated[i] += 1
        end
    end

    #for any opened mine, the grade of the ore decreases by Δgrade, the volume of the ore decreases by Δvolume, the distance from the top increases by Δd_top, the sustainability score increases by Δsustainability_score (in negative sense)
    for i in 1:p.num_targets
        if sp.surface_mine_opened[i] || sp.underground_mine_opened[i]
            sp.grade[i] -= p.Δgrade
            sp.volume[i] -= p.Δvolume
            sp.d_top[i] += p.Δd_top
            sp.sustainability_score[i] += p.Δsustainability_score
        end
    end

    return Deterministic(sp)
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



#create a base fcuntion - or + for action1 action2 = Int(action1) + Int(action2)
Base.:+(a::Action, b::Action) = Int(a) + Int(b)
Base.:-(a::Action, b::Action) = Int(a) - Int(b)




rng = MersenneTwister(2)
p = SusMinExPOMDP()

p_0 = initialstate(p)
s0 = rand(rng, p_0)

a = rand(rng, actions(p))

p_sp = transition(p, s0, a)
sp = rand(rng, p_sp)


#next steps:
s = deepcopy(sp)
a = rand(rng, actions(p))



# reward function



# rand

