# ========================================================================================
# DESCRIPTION:
#   This file contains visualization tools and data parsing logic for analyzing
#   simulation results. It includes functions to plot agent behavior, cash flows,
#   ore price evolution, and belief states (grade distributions).
#
# KEY FUNCTIONS:
#   1. parse_hist: Extractor function to convert generic POMDP history into structured arrays.
#   2. plot_results: Main timeline visualization of Actions and System States.
#   3. plot_incremental_cash_flow: Financial performance verification.
#   4. plot_grade_distributions: Uncertainty visualization for geological beliefs.
# ========================================================================================

using Distributions

# --- 1. HISTORY PARSING ---
# Extracts simulation data (actions, states, times) into a structured NamedTuple
# for easy plotting.

function parse_hist(pomdp::SusMinExPOMDP, rhist)
    # Initialize lists to store actions and times for each action type
    explore_actions, explore_times = [], []
    invest_surf_actions, invest_surf_times = [], []
    invest_undr_actions, invest_undr_times = [], []
    restore_actions, restore_times = [], []
    noaction_actions, noaction_times = [], []
    
    # State tracking
    mine_active, mine_active_times = [], []
    mine_inactive, mine_inactive_times = [], []

    # Define explicit lists of actions for clarity
    explore_range = [EXPLORE1, EXPLORE2, EXPLORE3, EXPLORE4, EXPLORE5]
    invest_surf_range = [INVEST_SURFACE1, INVEST_SURFACE2, INVEST_SURFACE3, INVEST_SURFACE4, INVEST_SURFACE5]
    invest_undr_range = [INVEST_UNDERGROUND1, INVEST_UNDERGROUND2, INVEST_UNDERGROUND3, INVEST_UNDERGROUND4, INVEST_UNDERGROUND5]
    restore_range = [RESTORE1, RESTORE2, RESTORE3, RESTORE4, RESTORE5]

    # Loop through each step in the history
    for (t, step) in enumerate(rhist)   
        a = step.a      # Action taken at this step
        s = step.s      # State at this step

        # Track actions
        if a in explore_range                                 # Check if action is in explore range            
            target = Int(a) - Int(EXPLORE1) + 1               # Convert action to target index
            push!(explore_actions, target)                    # Store target index   
            push!(explore_times, t)                           # Store time step
        
        elseif a in invest_surf_range                         # Check if action is in invest surface range     
            target = Int(a) - Int(INVEST_SURFACE1) + 1        # Convert action to target index
            push!(invest_surf_actions, target)                # Store target index
            push!(invest_surf_times, t)                       # Store time step
        
        elseif a in invest_undr_range                         # Check if action is in invest underground range            
            target = Int(a) - Int(INVEST_UNDERGROUND1) + 1    # Convert action to target index
            push!(invest_undr_actions, target)                # Store target index
            push!(invest_undr_times, t)                       # Store time step
        
        elseif a in restore_range                             # Check if action is in restore range
            target = Int(a) - Int(RESTORE1) + 1               # Convert action to target index
            push!(restore_actions, target)                    # Store target index    
            push!(restore_times, t)                           # Store time step
        
        elseif a == NoAction                                  # Check if action is NoAction
            push!(noaction_actions, 0)                        # Store 0 for no action
            push!(noaction_times, t)                          # Store time step
        end

        # Track mine states
        for i in 1:pomdp.num_targets

            # Check if the mine is active or inactive for each target
            if s.surface_mine_active[i] || s.underground_mine_active[i]
                push!(mine_active, i)               # Store the target index for active mines
                push!(mine_active_times, t)         # Store the time step for active mines
            
            # If the mine is not active, it is considered inactive
            else
                push!(mine_inactive, i)             # Store the target index for inactive mines
                push!(mine_inactive_times, t)       # Store the time step for inactive mines
            end
        end
    end

    return (
        t_explore=explore_times, a_explore=explore_actions,
        t_invest_surf=invest_surf_times, a_invest_surf=invest_surf_actions,
        t_invest_undr=invest_undr_times, a_invest_undr=invest_undr_actions,
        t_restore=restore_times, a_restore=restore_actions,
        t_noaction=noaction_times, a_noaction=noaction_actions,
        t_mine_active=mine_active_times, mine_active=mine_active,
        t_mine_inactive=mine_inactive_times, mine_inactive=mine_inactive
    )
end


# --- 2. MAIN SIMULATION VISUALIZATION ---
# Plots a comprehensive timeline of the agent's decisions and the resulting state changes.
# - Active Mines are solid dots.
# - Inactive Mines are hollow circles.
# - Actions (Explore, Invest, Restore) are overlaid as symbols.

function plot_results(pomdp::SusMinExPOMDP, df::NamedTuple; policyname="Policy", T=30)
    cols = theme_palette(:auto)
    font_size=15
    
    # Plot size and margins
    # plot_width = 1000
    # plot_height = 600

    left_margin  = 5mm  
    right_margin = 5mm
    top_margin   = 10mm
    bottom_margin= 10mm

    # Plot 1: Actions and States vs Time
    p0 = scatter(
        df.t_mine_active, df.mine_active,
        label="MINE ACTIVE", 
        markersize=10,
        markerstrokewidth=1,
        markerstrokecolor=:black,
        markercolor=cols[1],
        markershape=:circle,
        xticks=0:5:T, 
        yticks=(1:pomdp.num_targets, ["Site $i" for i in 1:pomdp.num_targets]),
        ylims=(0.4, pomdp.num_targets + 0.4), 
        ylabel="Deposit Site", 
        xlabel="Time", 
        title="Actions and States Over Time for $policyname",
        size=(1000,600),
        legend=:outertopright,
        left_margin=left_margin,
        right_margin=right_margin,
        top_margin=top_margin,
        bottom_margin=bottom_margin,
        # Set font sizes
        titlefont = font(font_size),       # Font size for the title
        legendfont = font(font_size),      # Font size for the legend
        guidefont = font(font_size),       # Font size for axis labels
        tickfont = font(font_size)         # Font size for ticks
    )

    
    # Mine inactive indicators
    scatter!(
        df.t_mine_inactive, df.mine_inactive,
        label="NO ACTIVITY", 
        markersize=10,
        markerstrokewidth=1,
        markerstrokecolor=:lightgrey,
        markercolor=RGBA(1,1,1,0),
        markershape=:circle,
        linestyle=:dash
    )
    
    # Actions
    scatter!(df.t_explore, df.a_explore, 
        label="EXPLORE", 
        markersize=8,
        markershape=:star5,
        markercolor=cols[2]
    )
    
    scatter!(df.t_invest_surf, df.a_invest_surf, 
        label="INVEST SURFACE", 
        markersize=8,
        markershape=:diamond,
        markercolor=cols[3]
    )
    
    scatter!(df.t_invest_undr, df.a_invest_undr, 
        label="INVEST UG", 
        markersize=8,
        markershape=:diamond,
        markercolor=cols[4]
    )
    
    scatter!(df.t_restore, df.a_restore, 
        label="RESTORE", 
        markersize=8,
        markershape=:utriangle,
        markercolor=cols[5]
    )
    
    return p0
end


# --- 3. FINANCIAL ANALYSIS ---
# Utilities for tracking and plotting the economic performance (Cash Flow) over time.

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


# --- 4. PRICE ENVIRONMENT VISUALIZATION ---
# Plotting tools to visualize the dynamics of the ore price (GBM or Historical).

function plot_all_price_functions(all_scenario_prices; T)
    time = 1:T  # Create a time vector
    font_size=12

    # Initialize the plot
    p = plot(xlabel="Time",
             ylabel="Ore Price per Ton (Millions of US\$)",
             title="Ore Price Functions Over Scenarios",
             legend=false,  # Optionally set to true to identify scenarios
             color=:gray,
             alpha=0.5,
             grid=true,
             #size=(1000,600),
             titlefont = font(font_size),       # Font size for the title
             guidefont = font(font_size),       # Font size for axis labels
             tickfont = font(font_size)         # Font size for tick labels
    )

    # Loop through each scenario's prices and plot them
    for (i, prices) in enumerate(all_scenario_prices)
        plot!(time, prices, linewidth=2)#, label="Scenario $(i)")
    end
    
    return p
end

# --- 5. GEOLOGICAL BELIEF VISUALIZATION ---
# Plots the probability density functions (Beta distributions) for grade beliefs
# against the true values, showing uncertainty and bias.

function plot_grade_distributions(grade_dists::Vector{Distribution}, grades_initial_belif::Vector{Float64})
    # Set up the range for plotting; 
    x_range = 0.0:0.001:0.1  # Adjust based on expected range for the distributions (0% to 10%)
    font_size=12

    # Initialize an empty plot
    p = plot(title="Target Deposits Uncertainty and Initial Grade", 
             xlabel="Grade", 
             ylabel="Probability Density", 
             lw=2,
             titlefont = font(font_size .+2),      # Font size for the title
             legendfont = font(font_size),      # Font size for the legend
             guidefont = font(font_size),       # Font size for axis labels
             tickfont = font(font_size)         # Font size for ticks
             )

    # Predefine colors for each target distribution
    cols = theme_palette(:auto)  # Get a color palette suitable for plotting
    
    # Loop through each distribution and add to the plot
    for (i, dist) in enumerate(grade_dists)
        # Calculate the y values for the plot
        y_values = pdf(dist, x_range)

        # Add the current distribution to the plot
        plot!(x_range, y_values, linewidth=2, label="Target $i", color=cols[i])# Beta(α=$(dist.α), β=$(dist.β))")
    end

    # Overlay initial grades with scatter points on the x-axis (y=0)
    for (i, grade) in enumerate(grades_initial_belif)
        # Plot the true grade on the x-axis (y=0)
        scatter!(
            [grade], 
            [0.0],  # Y-coordinate is 0
            markercolor=cols[i], 
            markersize=8,
            label=nothing) # No label to avoid clutter
    end

    # Return the combined plot
    return p
end