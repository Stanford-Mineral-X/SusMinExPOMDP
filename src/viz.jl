function parser_hist(pomdp, hist)
    explore_actions = []
    explore_times = []
    surfmine_actions = []
    surfmine_times = []
    undrmine_actions = []
    undrmine_times = []
    operate_actions = []
    operate_times = []
    restore_actions = []
    restore_times = []
    donothing_actions = []
    donothing_times = []

    # r1 = []
    # r2_domestic = []
    # r2_imported = []
    # r3 = []
    # r4 = []
    # r5 = []
    rewards = []
    
    for (_, step) in enumerate(hist)
        a = step.a
        s = step.s
        println(a)
        dnum = Int(a) - Int(EXPLORE1) + 1
        
        if a ∈ [EXPLORE1, EXPLORE2, EXPLORE3, EXPLORE4, EXPLORE5]
            push!(explore_actions, dnum)
            push!(explore_times, step.t)
        elseif a ∈ [SURFACE_MINE1, SURFACE_MINE2, SURFACE_MINE3, SURFACE_MINE4, SURFACE_MINE5]
            push!(surfmine_actions, dnum)
            push!(surfmine_times, step.t)
        elseif a ∈ [UNDERGROUND_MINE1, UNDERGROUND_MINE2, UNDERGROUND_MINE3, UNDERGROUND_MINE4, UNDERGROUND_MINE5]
            push!(undrmine_actions, dnum)
            push!(undrmine_times, step.t)
        elseif a ∈ [RESTORE1, RESTORE2, RESTORE3, RESTORE4, RESTORE5]
            push!(restore_actions, dnum)
            push!(restore_times, step.t)
        else
            push!(donothing_actions, dnum)
            push!(donothing_times, step.t)
        end

        return (
            a_explore=explore_actions, t_explore=explore_times, 
            a_surfmine=surfmine_actions, t_surfmine=surfmine_times, 
            a_undrmine=undrmine_actions, t_undrmine=undrmine_times,
            a_restore=restore_actions, t_restore=restore_times)
    end
end


function plot_results(pomdp::SusMinExPOMDP, df::NamedTuple;ylims=(-200, 200), T=30)
    #plot 1: actions vs time
    p0 = scatter(df.t_explore, df.a_explore, label="EXPLORE", markersize=10, xticks=1:T);
    scatter!(df.t_surfmine, df.a_surfmine, label="SURFACE MINE", markersize=10);
    scatter!(df.t_undrmine, df.a_undrmine, label="UNDERGROUND MINE", markersize=10);
    scatter!(df.t_operate, df.a_operate, label="OPERATE", markersize=10);
    scatter!(df.t_restore, df.a_restore, label="RESTORE", markersize=10);
    
    p0 = plot!(legend=:outertop)
    return (action=p0)
end

function parse_hist(rhist)
    explore_actions = []
    explore_times = []
    surfmine_actions = []
    surfmine_times = []
    undrmine_actions = []
    undrmine_times = []
    operate_actions = []
    operate_times = []
    restore_actions = []
    restore_times = []

    for (i, step) in enumerate(rhist)
        println("Step $i: $(step.a)")

        # r1 = []
        # r2_domestic = []
        # r2_imported = []
        # r3 = []
        # r4 = []
        # r5 = []
        
        a = step.a
        s = step.s
        println(a)
        #get action site
        dnum = Int(a) - Int(EXPLORE1) + 1
        
        if a ∈ [EXPLORE1, EXPLORE2, EXPLORE3, EXPLORE4, EXPLORE5]
            push!(explore_actions, dnum)
            push!(explore_times, step.t)
        elseif a ∈ [SURFACE_MINE1, SURFACE_MINE2, SURFACE_MINE3, SURFACE_MINE4, SURFACE_MINE5]
            push!(surfmine_actions, dnum)
            push!(surfmine_times, step.t)
        elseif a ∈ [UNDERGROUND_MINE1, UNDERGROUND_MINE2, UNDERGROUND_MINE3, UNDERGROUND_MINE4, UNDERGROUND_MINE5]
            push!(undrmine_actions, dnum)
            push!(undrmine_times, step.t)
        elseif a ∈ [RESTORE1, RESTORE2, RESTORE3, RESTORE4, RESTORE5]
            push!(restore_actions, dnum)
            push!(restore_times, step.t)
        else
            push!(operate_actions, dnum)
            push!(operate_times, step.t)
        end
    end
    return (
        a_explore=explore_actions, t_explore=explore_times, 
        a_surfmine=surfmine_actions, t_surfmine=surfmine_times, 
        a_undrmine=undrmine_actions, t_undrmine=undrmine_times,
        a_operate=operate_actions, t_operate=operate_times,
        a_restore=restore_actions, t_restore=restore_times)
end