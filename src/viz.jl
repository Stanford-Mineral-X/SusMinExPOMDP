function parser_hist(pomdp, hist)
    explore_actions = []
    explore_times = []
    invest_surf_actions = []
    invest_surf_times = []
    invest_undr_actions = []
    invest_undr_times = []
    surfmine_actions = []
    surfmine_times = []
    undrmine_actions = []
    undrmine_times = []
    restore_actions = []
    restore_times = []
    noaction_actions = []
    noaction_times = []
    
    # State tracking
    mine_active = []
    mine_active_times = []
    mine_inactive = []
    mine_inactive_times = []
    
    # Rewards tracking
    r1 = []
    r2 = []
    r3 = []
    r4 = []
    r5 = []
    
    # Define explicit lists of actions for clarity
    explore_range = [EXPLORE1, EXPLORE2, EXPLORE3, EXPLORE4, EXPLORE5]
    invest_surf_range = [INVEST_SURFACE1, INVEST_SURFACE2, INVEST_SURFACE3, INVEST_SURFACE4, INVEST_SURFACE5]
    invest_undr_range = [INVEST_UNDERGROUND1, INVEST_UNDERGROUND2, INVEST_UNDERGROUND3, INVEST_UNDERGROUND4, INVEST_UNDERGROUND5]
    surfmine_range = [SURFACE_MINE1, SURFACE_MINE2, SURFACE_MINE3, SURFACE_MINE4, SURFACE_MINE5]
    undrmine_range = [UNDERGROUND_MINE1, UNDERGROUND_MINE2, UNDERGROUND_MINE3, UNDERGROUND_MINE4, UNDERGROUND_MINE5]
    restore_range = [RESTORE1, RESTORE2, RESTORE3, RESTORE4, RESTORE5]
    
    for (_, step) in enumerate(hist)
        a = step.a
        s = step.s
        t = step.t
        
        # Track actions
        if a in explore_range
            target = Int(a) - Int(EXPLORE1) + 1
            push!(explore_actions, target)
            push!(explore_times, t)
        elseif a in invest_surf_range
            target = Int(a) - Int(INVEST_SURFACE1) + 1
            push!(invest_surf_actions, target)
            push!(invest_surf_times, t)
        elseif a in invest_undr_range
            target = Int(a) - Int(INVEST_UNDERGROUND1) + 1
            push!(invest_undr_actions, target)
            push!(invest_undr_times, t)
        elseif a in surfmine_range
            target = Int(a) - Int(SURFACE_MINE1) + 1
            push!(surfmine_actions, target)
            push!(surfmine_times, t)
        elseif a in undrmine_range
            target = Int(a) - Int(UNDERGROUND_MINE1) + 1
            push!(undrmine_actions, target)
            push!(undrmine_times, t)
        elseif a in restore_range
            target = Int(a) - Int(RESTORE1) + 1
            push!(restore_actions, target)
            push!(restore_times, t)
        elseif a == NoAction
            push!(noaction_actions, 0)
            push!(noaction_times, t)
        end

        # Track mine states
        for i in 1:pomdp.num_targets
            if s.m[i]
                push!(mine_active, i)
                push!(mine_active_times, t)
            else
                push!(mine_inactive, i)
                push!(mine_inactive_times, t)
            end
        end

        # Track rewards
        push!(r1, compute_r1(pomdp, s, a))
        push!(r2, compute_r2(pomdp, s, a))
        push!(r3, compute_r3(pomdp, s, a))
        push!(r4, compute_r4(pomdp, s, a))
        push!(r5, compute_r5(pomdp, s, a))
    end

    return (
        a_explore=explore_actions, t_explore=explore_times,
        a_invest_surf=invest_surf_actions, t_invest_surf=invest_surf_times,
        a_invest_undr=invest_undr_actions, t_invest_undr=invest_undr_times,
        a_surfmine=surfmine_actions, t_surfmine=surfmine_times, 
        a_undrmine=undrmine_actions, t_undrmine=undrmine_times,
        a_restore=restore_actions, t_restore=restore_times,
        a_noaction=noaction_actions, t_noaction=noaction_times,
        mine_active=mine_active, t_mine_active=mine_active_times,
        mine_inactive=mine_inactive, t_mine_inactive=mine_inactive_times,
        r1=r1, r2=r2, r3=r3, r4=r4, r5=r5)
end


using Plots
using Measures  # Import Measures to use units like mm

function plot_results(pomdp::SusMinExPOMDP, df::NamedTuple; T=30)
    cols = theme_palette(:auto)
    
    # Plot size and margins
    plot_width = 1000
    plot_height = 600
    left_margin = 5mm
    bottom_margin = 5mm

    # Plot 1: Actions and States vs Time
    p0 = scatter(
        df.t_mine_active, df.mine_active,
        label="MINE ACTIVE", 
        markersize=10,
        markerstrokewidth=1,
        markerstrokecolor=:black,
        markercolor=cols[1],
        markershape=:circle,
        xticks=0:1:T, 
        yticks=(1:pomdp.num_targets, ["Site $i" for i in 1:pomdp.num_targets]),
        ylims=(0.5, pomdp.num_targets + 0.5), 
        ylabel="Deposit Site", 
        xlabel="Time", 
        title="Actions and Mine States Over Time",
        size=(plot_width, plot_height),
        left_margin=left_margin,
        bottom_margin=bottom_margin,
        legend=:outertopright
    );
    
    # Mine inactive indicators
    scatter!(
        df.t_mine_inactive, df.mine_inactive,
        label="MINE INACTIVE", 
        markersize=10,
        markerstrokewidth=1,
        markerstrokecolor=:lightgrey,
        markercolor=RGBA(1,1,1,0),
        markershape=:circle,
        linestyle=:dash
    );
    
    # Actions
    scatter!(df.t_explore, df.a_explore, 
        label="EXPLORE", 
        markersize=8,
        markershape=:star5,
        markercolor=cols[2]
    );
    
    scatter!(df.t_invest_surf, df.a_invest_surf, 
        label="INVEST SURFACE", 
        markersize=8,
        markershape=:diamond,
        markercolor=cols[3]
    );
    
    scatter!(df.t_invest_undr, df.a_invest_undr, 
        label="INVEST UG", 
        markersize=8,
        markershape=:diamond,
        markercolor=cols[4]
    );
    
    scatter!(df.t_surfmine, df.a_surfmine, 
        label="SURFACE MINE", 
        markersize=8,
        markershape=:square,
        markercolor=cols[5]
    );
    
    scatter!(df.t_undrmine, df.a_undrmine, 
        label="UG MINE", 
        markersize=8,
        markershape=:square,
        markercolor=cols[6]
    );
    
    scatter!(df.t_restore, df.a_restore, 
        label="RESTORE", 
        markersize=8,
        markershape=:utriangle,
        markercolor=cols[7]
    );
    
    scatter!(df.t_noaction, df.a_noaction,
        label="NO ACTION",
        markersize=8,
        markershape=:xcross,
        markercolor=:gray
    );
    
    return p0
end


function calculate_incremental_cash_flow(p::SusMinExPOMDP, history)
    cash_flows = []
    for step in history
        s = step.s
        a = step.a
        r = reward(p, s, a)
        push!(cash_flows, r)
    end
    return cash_flows
end

function plot_incremental_cash_flow(cash_flows; T=nothing)
    if T == nothing
        T = length(cash_flows)
    end
    time_steps = 1:T
    p_cash_flow = bar(
        time_steps, cash_flows,
        title="Cash Flow Over Time",
        xlabel="Time Step",
        ylabel="\$ Value (in Millions)",
        legend=false,
        color=:blue,
        alpha=0.7,
        label=""
    )
    return p_cash_flow
end


# function plot_results(pomdp::SusMinExPOMDP, df::NamedTuple; T=30)
#     # Plot actions grouped by target (Y-axis 1 to 5)
#     p0 = scatter(df.t_explore, df.a_explore, label="EXPLORE", markersize=10, color=:blue, ylim=(0.5, 5.5), xlabel="Time", ylabel="Targets")
#     scatter!(df.t_surfmine, df.a_surfmine, label="SURFACE MINE", markersize=10, color=:orange)
#     scatter!(df.t_undrmine, df.a_undrmine, label="UNDERGROUND MINE", markersize=10, color=:green)
#     scatter!(df.t_restore, df.a_restore, label="RESTORE", markersize=10, color=:brown)
#     plot!(p0, legend=:outertopright, title="Actions Over Time")
#     return p0
# end


function parse_hist(pomdp::SusMinExPOMDP, rhist)
    explore_actions = []
    explore_times = []
    invest_surf_actions = []
    invest_surf_times = []
    invest_undr_actions = []
    invest_undr_times = []
    surfmine_actions = []
    surfmine_times = []
    undrmine_actions = []
    undrmine_times = []
    restore_actions = []
    restore_times = []
    noaction_actions = []
    noaction_times = []
    
    # State tracking
    mine_active = []
    mine_active_times = []
    mine_inactive = []
    mine_inactive_times = []

    # Define explicit lists of actions for clarity
    explore_range = [EXPLORE1, EXPLORE2, EXPLORE3, EXPLORE4, EXPLORE5]
    invest_surf_range = [INVEST_SURFACE1, INVEST_SURFACE2, INVEST_SURFACE3, INVEST_SURFACE4, INVEST_SURFACE5]
    invest_undr_range = [INVEST_UNDERGROUND1, INVEST_UNDERGROUND2, INVEST_UNDERGROUND3, INVEST_UNDERGROUND4, INVEST_UNDERGROUND5]
    surfmine_range = [SURFACE_MINE1, SURFACE_MINE2, SURFACE_MINE3, SURFACE_MINE4, SURFACE_MINE5]
    undrmine_range = [UNDERGROUND_MINE1, UNDERGROUND_MINE2, UNDERGROUND_MINE3, UNDERGROUND_MINE4, UNDERGROUND_MINE5]
    restore_range = [RESTORE1, RESTORE2, RESTORE3, RESTORE4, RESTORE5]

    # Loop through each step in the history
    for (t, step) in enumerate(rhist)
        a = step.a
        s = step.s

        # Track actions
        if a in explore_range
            target = Int(a) - Int(EXPLORE1) + 1
            push!(explore_actions, target)
            push!(explore_times, t)
        elseif a in invest_surf_range
            target = Int(a) - Int(INVEST_SURFACE1) + 1
            push!(invest_surf_actions, target)
            push!(invest_surf_times, t)
        elseif a in invest_undr_range
            target = Int(a) - Int(INVEST_UNDERGROUND1) + 1
            push!(invest_undr_actions, target)
            push!(invest_undr_times, t)
        elseif a in surfmine_range
            target = Int(a) - Int(SURFACE_MINE1) + 1
            push!(surfmine_actions, target)
            push!(surfmine_times, t)
        elseif a in undrmine_range
            target = Int(a) - Int(UNDERGROUND_MINE1) + 1
            push!(undrmine_actions, target)
            push!(undrmine_times, t)
        elseif a in restore_range
            target = Int(a) - Int(RESTORE1) + 1
            push!(restore_actions, target)
            push!(restore_times, t)
        elseif a == NoAction
            push!(noaction_actions, 0)
            push!(noaction_times, t)
        end

        # Track mine states
        for i in 1:pomdp.num_targets
            if s.surface_mine_opened[i] || s.underground_mine_opened[i]
                push!(mine_active, i)
                push!(mine_active_times, t)
            else
                push!(mine_inactive, i)
                push!(mine_inactive_times, t)
            end
        end
    end

    return (
        t_explore=explore_times, a_explore=explore_actions,
        t_invest_surf=invest_surf_times, a_invest_surf=invest_surf_actions,
        t_invest_undr=invest_undr_times, a_invest_undr=invest_undr_actions,
        t_surfmine=surfmine_times, a_surfmine=surfmine_actions,
        t_undrmine=undrmine_times, a_undrmine=undrmine_actions,
        t_restore=restore_times, a_restore=restore_actions,
        t_noaction=noaction_times, a_noaction=noaction_actions,
        t_mine_active=mine_active_times, mine_active=mine_active,
        t_mine_inactive=mine_inactive_times, mine_inactive=mine_inactive
    )
end


# function parse_hist(rhist)
#     explore_actions = []
#     explore_times = []
#     surfmine_actions = []
#     surfmine_times = []
#     undrmine_actions = []
#     undrmine_times = []
#     restore_actions = []
#     restore_times = []

#     # Define explicit lists of actions for clarity
#     explore_range = [EXPLORE1, EXPLORE2, EXPLORE3, EXPLORE4, EXPLORE5]
#     surfmine_range = [SURFACE_MINE1, SURFACE_MINE2, SURFACE_MINE3, SURFACE_MINE4, SURFACE_MINE5]
#     undrmine_range = [UNDERGROUND_MINE1, UNDERGROUND_MINE2, UNDERGROUND_MINE3, UNDERGROUND_MINE4, UNDERGROUND_MINE5]
#     restore_range = [RESTORE1, RESTORE2, RESTORE3, RESTORE4, RESTORE5]

#     # Loop through each step in the history
#     for step in rhist
#         a = step.a
#         t = step.t

#         # Determine the target number for the action
#         if a in explore_range
#             target = Int(a) - Int(EXPLORE1) + 1
#             push!(explore_actions, target)
#             push!(explore_times, t)
#         elseif a in surfmine_range
#             target = Int(a) - Int(SURFACE_MINE1) + 1
#             push!(surfmine_actions, target)
#             push!(surfmine_times, t)
#         elseif a in undrmine_range
#             target = Int(a) - Int(UNDERGROUND_MINE1) + 1
#             push!(undrmine_actions, target)
#             push!(undrmine_times, t)
#         elseif a in restore_range
#             target = Int(a) - Int(RESTORE1) + 1
#             push!(restore_actions, target)
#             push!(restore_times, t)
#         end
#     end

#     return (
#         t_explore=explore_times, a_explore=explore_actions,
#         t_surfmine=surfmine_times, a_surfmine=surfmine_actions,
#         t_undrmine=undrmine_times, a_undrmine=undrmine_actions,
#         t_restore=restore_times, a_restore=restore_actions
#     )
# end


function plot_ore_price(ore_prices; T)
    # Create a time vector
    time = 1:T

    # Plot ore prices over time
    p = plot(time, ore_prices,
             xlabel="Time",
             ylabel="Ore Price per Ton",
             title="Ore Price Over Time",
             legend=false,
             linewidth=2,
             color=:blue,
             grid=true)

    return p
end
