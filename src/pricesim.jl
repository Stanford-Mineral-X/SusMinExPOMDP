## Price Simulation with Dynamic Parameters
# Author: Jonas Kloeckner, jkloeckn@stanford.edu
#
# This script simulates future price trajectories for a commodity using a Geometric Brownian Motion (GBM) model. 
# The simulation includes dynamic updates to the GBM parameters based on observed prices each year. 
# The script also visualizes the true price trajectory and multiple realizations for each year.

## Importing Required Packages
using Random               # MersenneTwister and random number generation
using Distributions        # Gaussian distributions (randn usage)
using DataStructures       # Dict to store realizations efficiently
using Plots                # Plotting
using StatsBase            # Sampling
using CSV                  # Reading CSV files
using DataFrames           # DataFrames for data manipulation
using Statistics           # Mean and standard deviation
using Dates                # Date parsing and year extraction


## Simulate the True Price
# Generate the single "true" price trajectory over T years
function simulate_true_price(T::Int, P0::Float64, μ::Float64, σ::Float64, rng::AbstractRNG)
    # T: Total number of years (e.g., 30).
    # P0: Initial price at year 0.
    # μ: Mean growth rate.
    # σ: Volatility.
    # rng: Random number generator.
 
    Δt = 1.0
    prices = Float64[]
    current_price = P0

    for t in 1:T
        ε = randn(rng)
        current_price *= exp((μ - 0.5 * σ^2) * Δt + σ * sqrt(Δt) * ε)
        push!(prices, current_price)
    end

    println("True Prices Array: ", prices)  # Debug print
    return prices
end

## Generate Price Realizations
# Generates multiple GBM-based forecasts for the next 'horizon' years
function generate_price_realizations(Pt::Float64, horizon::Int, num_realizations::Int, μ::Float64, σ::Float64, rng::AbstractRNG)
    # Pt: Observed price at the current time step.
    # horizon: Forecast length (e.g., 5 years).
    # num_realizations: Number of realizations to simulate.
    # μ and σ: GBM parameters.
    # rng: Random number generator.

    Δt = 1.0
    realizations = []

    for _ in 1:num_realizations
        price = Pt
        future_prices = Float64[]  # Store the future prices

        for _ in 1:horizon
            ε = randn(rng)
            price *= exp((μ - 0.5 * σ^2) * Δt + σ * sqrt(Δt) * ε)
            push!(future_prices, price)
        end

        # Add the full realization, including the present value as the starting point
        push!(realizations, vcat(Pt, future_prices))
    end

    return realizations  # Realizations include the present price and extend fully for the horizon
end

## Yearly Agent Simulation with Parameter Updates
# A high-level function ties everything together
function simulate_dynamic_price_environment(
    T::Int, horizon::Int, num_realizations::Int, historical_prices::Vector{Float64}, rng::AbstractRNG)
    # Step 1: Initialize historical dataset and GBM parameters
    log_returns = calculate_log_returns(historical_prices)
    μ, σ = estimate_gbm_parameters(log_returns)
    P0 = historical_prices[end] / 1e6  # Convert to Millions
    
    true_price = Float64[]  # Store the simulated true price
    realizations_dict = Dict{Int, Vector{Vector{Float64}}}()
    
    current_price = P0  # Start simulation from the last observed price
    
    for t in 1:T
        # Step 2: Simulate true price for current year
        ε = randn(rng)
        current_price *= exp((μ - 0.5 * σ^2) + σ * ε)
        push!(true_price, current_price)
        
        # Step 3: Add observed price to historical dataset
        push!(historical_prices, current_price * 1e6)  # Convert back to original units for consistency
        
        # Step 4: Recalculate log returns and re-estimate GBM parameters
        log_returns = calculate_log_returns(historical_prices)
        μ, σ = estimate_gbm_parameters(log_returns)
        
        # Debug Log
        println("Year $(t): Observed Price = $(round(current_price * 1e6, digits=2)), μ = $(round(μ, digits=5)), σ = $(round(σ, digits=5))")

        # Step 5: Generate realizations for the current year
        realizations_dict[t] = generate_price_realizations(current_price, horizon, num_realizations, μ, σ, rng)
    end
    
    return true_price, realizations_dict
end



## Plot Price Simulations
# Plot the true price trajectory and realizations at selected time steps
function plot_price_simulations(true_price::Vector{Float64}, realizations_dict::Dict{Int,Vector{Vector{Float64}}}, 
                                time_steps::Vector{Int}, horizon::Int; scale_factor::Float64=1.0)
    # true_price: True price trajectory
    # realizations_dict: Realizations dictionary
    # time_steps: Selected time steps to visualize realizations
    # horizon: Forecast horizon
    # scale_factor: Scaling factor for price (1.0 for millions, 1000.0 for thousands)

    # Initialize plot
    p = plot(title="True Price and Realizations", xlabel="Time Step", ylabel="Price (Thousands)",
             legend=:topright, size=(800, 600))

    # Plot true price only up to the current year
    for t in time_steps
        if t <= length(true_price)
            plot!(1:t, true_price[1:t] .* scale_factor, label="True Price (up to year $(t))", linewidth=2, color=:red)
        end
    end

    # Plot realizations for selected time steps
    for t in time_steps
        if haskey(realizations_dict, t)
            realizations = realizations_dict[t]
            for realization in realizations
                steps = t:min(t + length(realization) - 1, length(true_price) + horizon)
                if length(steps) == length(realization)
                    plot!(steps, realization .* scale_factor, label=false, color=:gray, alpha=0.3)
                end
            end
        end
    end

    return p
end



## Load historical data from CSV
# Load historical copper prices from a CSV file and return the annual prices
function load_historical_data(filepath::String)
    df = CSV.read(filepath, DataFrame)
    
    # Parse observation_date into Date format
    df[!, :observation_date] = Date.(df.observation_date)
    
    # Ensure prices are Float64
    df[!, :PCOPPUSDQ] = Float64.(df.PCOPPUSDQ)
    
    # Extract year from observation_date and add as a new column
    df[!, :year] = year.(df.observation_date)
    
    # Aggregate to annual prices (end-of-year values)
    annual_df = combine(groupby(df, :year), 
                        :PCOPPUSDQ => last => :annual_price)
    
    println("Annual Prices Extracted: ", annual_df)
    return annual_df.annual_price
end


## Log returns calculation
# Calculate log returns from annual prices
function calculate_log_returns(prices::Vector{Float64})
    log_returns = Float64[]
    for i in 1:(length(prices) - 1)
        push!(log_returns, log(prices[i+1] / prices[i]))
    end
    return log_returns
end


## Estimate μ and σ
# Estimate the GBM parameters (growth rate μ and volatility σ) from the log returns of historical prices
function estimate_gbm_parameters(log_returns::Vector{Float64})
    mean_return = mean(log_returns)
    variance_return = var(log_returns)
    
    μ = mean_return + 0.5 * variance_return
    σ = sqrt(variance_return)
    
    # println("Estimated Parameters:")
    # println("Mean Growth Rate (μ): ", μ)
    # println("Volatility (σ): ", σ)
    
    return μ, σ
end


## Main pipeline 
# Learn from data and simulate future price 
function run_price_simulation_with_historical_data(filepath::String, T::Int, horizon::Int, num_realizations::Int, rng::AbstractRNG)
    # Step 1: Load historical data
    annual_prices = load_historical_data(filepath)
    
    # Step 2: Calculate log returns
    log_returns = calculate_log_returns(annual_prices)
    
    # Step 3: Estimate μ and σ
    μ, σ = estimate_gbm_parameters(log_returns)
    
    # Step 4: Initialize P0 with the last historical price
    P0 = annual_prices[end] / 1e6  # Convert to Millions if needed
    
    # Step 5: Simulate price environment
    true_price, realizations_dict = simulate_price_environment(T, horizon, num_realizations, P0, μ, σ, rng)
    
    return true_price, realizations_dict
end


# Directory for saving images
save_dir = joinpath(@__DIR__, "..", "images", "prices")

# Directory with real historical data of copper prices
filepath = joinpath(@__DIR__, "..", "report", "PCOPPUSDQ.csv")


########### Test with learned parameters ###########
# Parameters
T = 30
horizon = 5
num_realizations = 100
rng = MersenneTwister()

# Load historical data
historical_prices = load_historical_data(filepath)

# Run dynamic simulation with yearly updates
true_price, realizations_dict = simulate_dynamic_price_environment(T, horizon, num_realizations, historical_prices, rng)

# Plot and save
save_dir = joinpath(@__DIR__, "..", "images", "prices")

# Determine the axis limits
x_min = 1
x_max = T + horizon  # Extend the x-axis to include the forecast horizon

# Flatten all realizations into a single vector of Float64
all_realization_prices = vcat([realization for t in 1:T for realization in realizations_dict[t]]...)

# Combine true prices and flattened realization prices
all_prices = vcat(true_price, all_realization_prices)

# Calculate global y-axis limits
y_min = minimum(all_prices) * 0.9  # Slight buffer below the minimum
y_max = maximum(all_prices) * 1.1  # Slight buffer above the maximum

# Generate and save static plots for each year
for year in 1:T  # Loop only up to T
    # Generate the plot for the selected year
    selected_time_steps = [year]  # Select only the current year
    p = plot_price_simulations(true_price, realizations_dict, selected_time_steps, horizon; scale_factor=1000.0)

    # Apply fixed axis limits
    xlims!(p, x_min, x_max)
    ylims!(p, (y_min * 1000.0, y_max * 1000.0))  # Apply global y-axis limits scaled by 1000

    # Define the file name dynamically
    file_name = joinpath(save_dir, "price_sim_year_$(year).png")

    # Save the plot
    savefig(p, file_name)
    println("Saved plot for year $(year) to $(file_name)")
end


# Create an animation object
anim = Plots.Animation()

# Generate frames and add them to the animation
for year in 1:T
    selected_time_steps = [year]  # Select only the current year
    p = plot_price_simulations(true_price, realizations_dict, selected_time_steps, horizon; scale_factor=1000.0)

    # Apply fixed axis limits
    xlims!(p, x_min, x_max)
    ylims!(p, (y_min * 1000.0, y_max * 1000.0))  # Apply global y-axis limits scaled by 1000

    # Add the current plot as a frame to the animation
    frame(anim, p)
end

# Save the animation as a GIF
gif_path = joinpath(save_dir, "price_simulation.gif")
Plots.gif(anim, gif_path, fps=2)  # Adjust fps (frames per second) as needed

println("Saved GIF at $(gif_path)")




############ Test with fixed parameters ############
# Parameters
# T = 30                      # Total years
# horizon = 5                 # Forecast horizon
# num_realizations = 100      # Number of realizations per step
# P0 = 0.01                   # Initial price per ton (in millions)
# μ = 0.066                   # Mean growth rate
# σ = 0.15                    # Volatility
# rng = MersenneTwister()     # Random seed

# # Simulate the price environment
# true_price, realizations_dict = simulate_price_environment(T, horizon, num_realizations, P0, μ, σ, rng)

# # Directory for saving images
# save_dir = joinpath(@__DIR__, "..", "images", "prices")

# # Determine the axis limits
# x_min = 1
# x_max = T + horizon  # Extend the x-axis to include the forecast horizon

# # Calculate global y-axis limits by iterating over realizations (in thousands)
# all_prices = vcat([realizations_dict[t][i] for t in 1:T for i in 1:length(realizations_dict[t])]...)
# y_min = minimum(all_prices) * 1000 * 0.9  # Slight buffer below the minimum
# y_max = maximum(all_prices) * 1000 * 1.1  # Slight buffer above the maximum

# # Loop through all years (time steps) from 1 to 30
# for year in 1:T  # Loop only up to T
#     # Generate the plot for the selected year
#     selected_time_steps = [year]  # Select only the current year
#     p = plot_price_simulations(true_price, realizations_dict, selected_time_steps, horizon)

#     # Apply fixed axis limits
#     xlims!(p, x_min, x_max)
#     ylims!(p, (y_min, y_max))  # Pass a tuple for ylims!

#     # Define the file name dynamically
#     file_name = joinpath(save_dir, "price_sim_year_$(year).png")

#     # Save the plot
#     savefig(p, file_name)
#     println("Saved plot for year $(year) to $(file_name)")
# end

# # Create an animation object
# anim = Plots.Animation()

# # Generate frames and add them to the animation
# for year in 1:T
#     selected_time_steps = [year]  # Select only the current year
#     p = plot_price_simulations(true_price, realizations_dict, selected_time_steps, horizon)

#     # Apply fixed axis limits
#     xlims!(p, x_min, x_max)
#     ylims!(p, (y_min, y_max))  # Pass a tuple for ylims!

#     # Add the current plot as a frame to the animation
#     frame(anim, p)
# end

# # Save the animation as a GIF
# gif_path = joinpath(save_dir, "price_simulation.gif")
# Plots.gif(anim, gif_path, fps=2)  # Adjust fps (frames per second) as needed

# println("Saved GIF at $(gif_path)")


