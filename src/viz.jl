# ========================================================================================
# DESCRIPTION:
#   This file contains visualization tools and data parsing logic for analyzing
#   simulation results. It includes functions to plot agent behavior, cash flows,
#   ore price evolution, and belief states (grade distributions).
#
# KEY FUNCTIONS:
#   1. parse_hist: Extractor function to convert generic POMDP history into structured arrays.
#   2. plot_results: Main timeline visualization of Actions and System States.
#   2.5 plot_ensemble_results: Action frequencies and mine states over many simulations.
#   3. plot_incremental_cash_flow: Financial performance verification.
#   4. plot_grade_distributions: Uncertainty visualization for geological beliefs.
#   The plots draw their colours from PLOT_COLORS, which stay distinct under red-green colour blindness.
# ========================================================================================

using Distributions

# --- 0. COLOURS ---
# Colour-blind-safe palette of Okabe and Ito (2008), as recommended by Wong (2011, Nature Methods 8, 441)
const OKABE_ITO = (
    blue           = RGB(0/255, 114/255, 178/255),
    vermillion     = RGB(213/255, 94/255, 0/255),
    bluish_green   = RGB(0/255, 158/255, 115/255),
    reddish_purple = RGB(204/255, 121/255, 167/255),
    orange         = RGB(230/255, 159/255, 0/255),
    sky_blue       = RGB(86/255, 180/255, 233/255),
)

# Colours in the order the plots use them, in the hues of the default palette they replace:
# 1 active mine (blue), 2 explore (red), 3 invest surface (green), 4 invest underground (purple),
# 5 restore (gold). Grade distributions use them for targets 1-5.
const PLOT_COLORS = [OKABE_ITO.blue, OKABE_ITO.vermillion, OKABE_ITO.bluish_green,
                     OKABE_ITO.reddish_purple, OKABE_ITO.orange]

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
    cols = PLOT_COLORS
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


# --- 2.5 ENSEMBLE VISUALIZATION ---
# Averages actions across multiple simulations (like Monte Carlo policy rollouts)
# and displays them as a Bubble Chart (Action probability) + Heatmap (State probability).
# Each history is a vector of steps with the action `a` and the state `s` at the start of the step.
# An action taken in a single simulation keeps a visible symbol (min_bubble_size). The shading has
# a fixed 0-1 scale, so that plots of different policies compare. If `horizon` is given, a dashed
# line marks the end of the planning horizon (runs can continue past it until every mine is closed).

function plot_ensemble_results(pomdp::SusMinExPOMDP, hists::Vector; policyname="Policy", T=30, prob_colormap=nothing,
                               horizon=nothing)
    N = length(hists)

    # Store counts
    # Dimensions: (Target, TimeStep)
    explore_counts      = zeros(Int, pomdp.num_targets, T)
    invest_surf_counts  = zeros(Int, pomdp.num_targets, T)
    invest_undr_counts  = zeros(Int, pomdp.num_targets, T)
    restore_counts      = zeros(Int, pomdp.num_targets, T)
    active_mine_counts  = zeros(Int, pomdp.num_targets, T)

    explore_range       = [EXPLORE1, EXPLORE2, EXPLORE3, EXPLORE4, EXPLORE5]
    invest_surf_range   = [INVEST_SURFACE1, INVEST_SURFACE2, INVEST_SURFACE3, INVEST_SURFACE4, INVEST_SURFACE5]
    invest_undr_range   = [INVEST_UNDERGROUND1, INVEST_UNDERGROUND2, INVEST_UNDERGROUND3, INVEST_UNDERGROUND4, INVEST_UNDERGROUND5]
    restore_range       = [RESTORE1, RESTORE2, RESTORE3, RESTORE4, RESTORE5]

    for hist in hists
        # Only iterate up to T or length(hist)
        steps_to_check = min(T, length(hist))
        for t in 1:steps_to_check
            step_record = hist[t]
            a = step_record.a
            s = step_record.s

            # Action tally
            if a in explore_range
                target = Int(a) - Int(EXPLORE1) + 1
                explore_counts[target, t] += 1
            elseif a in invest_surf_range
                target = Int(a) - Int(INVEST_SURFACE1) + 1
                invest_surf_counts[target, t] += 1
            elseif a in invest_undr_range
                target = Int(a) - Int(INVEST_UNDERGROUND1) + 1
                invest_undr_counts[target, t] += 1
            elseif a in restore_range
                target = Int(a) - Int(RESTORE1) + 1
                restore_counts[target, t] += 1
            end

            # State tally
            for i in 1:pomdp.num_targets
                if s.surface_mine_active[i] || s.underground_mine_active[i]
                    active_mine_counts[i, t] += 1
                end
            end
        end
    end

    # Convert counts to arrays for scatter plot (Bubbles)
    ex_t, ex_tgt, ex_sz = Int[], Int[], Float64[]
    is_t, is_tgt, is_sz = Int[], Int[], Float64[]
    iu_t, iu_tgt, iu_sz = Int[], Int[], Float64[]
    res_t, res_tgt, res_sz = Int[], Int[], Float64[]

    max_bubble_size = 15.0 # Max visual size for 100% probability
    min_bubble_size = 3.0  # Visual size near 0% probability, so that rare actions stay visible
    bubble_size(count) = min_bubble_size + (max_bubble_size - min_bubble_size) * (count / N)

    for t in 1:T
        for i in 1:pomdp.num_targets
            if explore_counts[i, t] > 0
                push!(ex_t, t); push!(ex_tgt, i); push!(ex_sz, bubble_size(explore_counts[i, t]))
            end
            if invest_surf_counts[i, t] > 0
                push!(is_t, t); push!(is_tgt, i); push!(is_sz, bubble_size(invest_surf_counts[i, t]))
            end
            if invest_undr_counts[i, t] > 0
                push!(iu_t, t); push!(iu_tgt, i); push!(iu_sz, bubble_size(invest_undr_counts[i, t]))
            end
            if restore_counts[i, t] > 0
                push!(res_t, t); push!(res_tgt, i); push!(res_sz, bubble_size(restore_counts[i, t]))
            end
        end
    end

    cols = PLOT_COLORS
    font_size = 15
    cmap = prob_colormap === nothing ? cgrad([:white, :lightgrey, cols[1]], [0.0, 0.5, 1.0]) : prob_colormap

    # Base plot (Empty grid)
    p0 = scatter(
        [1], [1], alpha=0, label="", # Invisible point to set up axis
        xticks=0:5:T, xlims=(0, T+1),
        yticks=(1:pomdp.num_targets, ["Site $i" for i in 1:pomdp.num_targets]),
        ylims=(0.5, pomdp.num_targets + 0.5),
        ylabel="Deposit Site",
        xlabel="Time (Years)",
        title="Ensemble Actions & Mine States Over Time ($policyname, N=$N)",
        size=(1100, 650),
        legend=:bottomright, # Late years of the first-developed sites; scripts/plot_campaigns.jl replaces it with a strip below the panel, because late restorations can fall there
        bottom_margin=15mm,
        left_margin=20mm,
        right_margin=20mm,
        top_margin=10mm,
        titlefont = font(font_size), legendfont = font(11), guidefont = font(font_size), tickfont = font(font_size)
    )

    # 1. Heatmap overlay (Probability of Mine Active)
    # We use a custom subtle color scale so bubbles remain visible
    active_prob = active_mine_counts ./ N
    heatmap!(p0, 1:T, 1:pomdp.num_targets, active_prob,
             c=cmap,
             clims=(0, 1), # Probability scale shared by every policy
             alpha=0.4, # Semi-transparent
             colorbar=true,
             colorbar_title="Prob. Mine is Active")

    # 2. Bubble overlay (Action Probabilities)
    if length(ex_t) > 0
        scatter!(p0, ex_t, ex_tgt, markersize=ex_sz, label="EXPLORE", markershape=:star5, markercolor=cols[2], markerstrokewidth=0, alpha=0.8)
    end
    if length(is_t) > 0
        scatter!(p0, is_t, is_tgt, markersize=is_sz, label="INVEST SURF", markershape=:diamond, markercolor=cols[3], markerstrokewidth=0, alpha=0.8)
    end
    if length(iu_t) > 0
        scatter!(p0, iu_t, iu_tgt, markersize=iu_sz, label="INVEST UG", markershape=:diamond, markercolor=cols[4], markerstrokewidth=0, alpha=0.8)
    end
    if length(res_t) > 0
        scatter!(p0, res_t, res_tgt, markersize=res_sz, label="RESTORE", markershape=:utriangle, markercolor=cols[5], markerstrokewidth=0, alpha=0.8)
    end

    # 3. End of the planning horizon, when the time axis runs past it
    if horizon !== nothing
        vline!(p0, [horizon], color=:black, linestyle=:dash, linewidth=1.5, label="PLANNING HORIZON")
    end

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
    cols = PLOT_COLORS  # Colour-blind-safe palette (section 0)
    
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