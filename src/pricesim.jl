## Price Simulation with Dynamic Parameters
# Author: Jonas Kloeckner, jkloeckn@stanford.edu
#
# This script simulates future price trajectories for a commodity using a Geometric Brownian Motion (GBM) model.
# The simulation includes dynamic updates to the GBM parameters based on observed prices each year.
# It then visualizes:
#   - The historical prices (blue),
#   - The synthetic “true” price trajectory (red) – drawn only up to the current simulation time,
#   - And forecast realizations (gray) extending into the future.

##########################
# Importing Required Packages
##########################
using Random               # For random number generation
using Distributions        # For Gaussian distributions
using DataStructures       # To store realizations efficiently
using Plots                # For plotting
using StatsBase            # For sampling
using CSV                  # For reading CSV files
using DataFrames           # For data manipulation
using Statistics           # For mean and standard deviation
using Dates                # For date parsing and extraction

##########################
# Simulation Functions
##########################

## (For reference) Simulate the True Price over T years.
function simulate_true_price(T::Int, P0::Float64, μ::Float64, σ::Float64, rng::AbstractRNG)
    Δt = 1.0
    prices = Float64[]
    current_price = P0
    for t in 1:T
        ε = randn(rng)
        current_price *= exp((μ - 0.5 * σ^2) * Δt + σ * sqrt(Δt) * ε)
        push!(prices, current_price)
    end
    println("True Prices Array: ", prices)
    return prices
end

## Generate Price Realizations (forecast paths for a given horizon)
function generate_price_realizations(Pt::Float64, horizon::Int, num_realizations::Int, μ::Float64, σ::Float64, rng::AbstractRNG)
    Δt = 1.0
    realizations = []
    for _ in 1:num_realizations
        price = Pt
        future_prices = Float64[]
        for _ in 1:horizon
            ε = randn(rng)
            price *= exp((μ - 0.5 * σ^2) * Δt + σ * sqrt(Δt) * ε)
            push!(future_prices, price)
        end
        # Each realization starts at the current price Pt.
        push!(realizations, vcat(Pt, future_prices))
    end
    return realizations
end

## Yearly Dynamic Simulation with Parameter Updates
function simulate_dynamic_price_environment(T::Int, horizon::Int, num_realizations::Int, historical_prices::Vector{Float64}, rng::AbstractRNG)
    # Compute initial GBM parameters from historical data (in dollars).
    log_returns = calculate_log_returns(historical_prices)
    μ, σ = estimate_gbm_parameters(log_returns)
    # Use the last historical price as the starting point (in dollars).
    P0 = historical_prices[end]
    true_price = Float64[]  # To store simulated true prices (in dollars)
    realizations_dict = Dict{Int, Vector{Vector{Float64}}}()
    
    current_price = P0
    for t in 1:T
        # Simulate the true price for the current year.
        ε = randn(rng)
        current_price *= exp((μ - 0.5 * σ^2) + σ * ε)
        push!(true_price, current_price)
        
        # Append the new observed price to the historical series.
        push!(historical_prices, current_price)
        
        # Update GBM parameters based on the updated historical data.
        log_returns = calculate_log_returns(historical_prices)
        μ, σ = estimate_gbm_parameters(log_returns)
        
        println("Year $(t): Observed Price = $(round(current_price, digits=2)), μ = $(round(μ, digits=5)), σ = $(round(σ, digits=5))")
        
        # Generate future price realizations for the current simulation year.
        realizations_dict[t] = generate_price_realizations(current_price, horizon, num_realizations, μ, σ, rng)
    end
    return true_price, realizations_dict
end

##########################
# Plotting Function
##########################

## Plot Price Simulations
# - historical_years: Vector of years for historical data (e.g. 1990, 1991, …, 2024)
# - historical_curve: Historical prices (in dollars)
# - true_price: Simulated true price values (one per simulation year; in dollars)
# - realizations_dict: For each simulation year t, a collection of forecast paths (each in dollars)
# - time_steps: The simulation time steps to show (e.g., [t] for the current frame)
# - horizon: Forecast horizon (years)
#
# In each frame, the red curve is drawn from the last historical point to true_price[1:t],
# and then forecast (gray) lines extend from that point.
function plot_price_simulations(historical_years::Vector{Int}, historical_curve::Vector{Float64},
                                true_price::Vector{Float64}, realizations_dict::Dict{Int,Vector{Vector{Float64}}},
                                time_steps::Vector{Int}, horizon::Int)
    last_year = historical_years[end]
    
    p = plot(title="Price Simulation", xlabel="Year", ylabel="Price (Dollars)", legend=:topright, size=(800,600))
    # Plot historical data in blue.
    plot!(p, historical_years, historical_curve, label="Historical Prices", linewidth=2, color=:blue)
    
    # For each simulation time step (typically one value per frame).
    for t in time_steps
        if t <= length(true_price)
            # Build the red curve: starting at the last historical price and then the simulated values up to t.
            red_years = (last_year):(last_year + t)
            red_values = vcat(historical_curve[end], true_price[1:t])
            plot!(p, red_years, red_values, label="True Price (up to year $(last_year+t))", linewidth=2, color=:red)
        end
        # Plot forecast realizations (gray) for the current simulation step.
        if haskey(realizations_dict, t)
            for realization in realizations_dict[t]
                # Each forecast realization begins at year (last_year + t)
                forecast_years = (last_year + t):(last_year + t + length(realization) - 1)
                plot!(p, forecast_years, realization, label="", color=:gray, alpha=0.3)
            end
        end
    end
    # Add a dummy series so that the legend shows the gray curves represent n realizations.
    plot!(p, [NaN, NaN], [NaN, NaN], label="$(num_realizations) realizations", color=:gray)
    return p
end

##########################
# Data Loading and Helper Functions
##########################

## Load historical data from CSV
# Returns two vectors: years (Int) and annual prices (Float64, in dollars)
function load_historical_data(filepath::String)
    df = CSV.read(filepath, DataFrame)
    df[!, :observation_date] = Date.(df.observation_date)
    df[!, :PCOPPUSDQ] = Float64.(df.PCOPPUSDQ)
    df[!, :year] = year.(df.observation_date)
    annual_df = combine(groupby(df, :year), :PCOPPUSDQ => last => :annual_price)
    println("Annual Prices Extracted:")
    println(annual_df)
    years = annual_df.year
    prices = annual_df.annual_price
    return years, prices
end

## Calculate log returns from annual prices.
function calculate_log_returns(prices::Vector{Float64})
    log_returns = Float64[]
    for i in 1:(length(prices)-1)
        push!(log_returns, log(prices[i+1] / prices[i]))
    end
    return log_returns
end

## Estimate GBM parameters (μ and σ) from log returns.
function estimate_gbm_parameters(log_returns::Vector{Float64})
    mean_return = mean(log_returns)
    variance_return = var(log_returns)
    μ = mean_return + 0.5 * variance_return
    σ = sqrt(variance_return)
    return μ, σ
end

## Main Pipeline
function run_price_simulation_with_historical_data(filepath::String, T::Int, horizon::Int, num_realizations::Int, rng::AbstractRNG)
    historical_years, annual_prices = load_historical_data(filepath)
    true_price, realizations_dict = simulate_dynamic_price_environment(T, horizon, num_realizations, annual_prices, rng)
    return historical_years, annual_prices, true_price, realizations_dict
end

##########################
# Main Execution
##########################

# Define directories (adjust these paths as needed)
save_dir = joinpath(@__DIR__, "..", "images", "prices")
filepath = joinpath(@__DIR__, "..", "report", "PCOPPUSDQ.csv")

# Parameters
T = 30             # Number of simulation years
horizon = 5        # Forecast horizon (years)
num_realizations = 100
rng = MersenneTwister(12345678)

# Load historical data.
historical_years, historical_curve = load_historical_data(filepath)  # For example, years 1990 to 2024.
historical_prices = copy(historical_curve)  # This copy will be updated during simulation.

# Run dynamic simulation (all values in dollars).
true_price, realizations_dict = simulate_dynamic_price_environment(T, horizon, num_realizations, historical_prices, rng)

# Set y-axis limits.
y_min = minimum(historical_curve) * 0.9
y_max = maximum(true_price) * 1.2

# Set x-axis limits using real years.
x_min = historical_years[1]
last_year = historical_years[end]
x_max = last_year + T + horizon  # Extend far enough to include forecasts.

# Generate and save static plots for each simulation year.
for sim_year in 1:T
    selected_time_steps = [sim_year]  # Plot only up to the current simulation year.
    p = plot_price_simulations(historical_years, historical_curve, true_price, realizations_dict, selected_time_steps, horizon)
    xlims!(p, x_min, x_max)
    ylims!(p, (y_min, y_max))
    file_name = joinpath(save_dir, "price_sim_year_$(sim_year).png")
    savefig(p, file_name)
    println("Saved plot for simulation year $(sim_year) to $(file_name)")
end

# Create an animation from the frames.
anim = Animation()
for sim_year in 1:T
    selected_time_steps = [sim_year]
    p = plot_price_simulations(historical_years, historical_curve, true_price, realizations_dict, selected_time_steps, horizon)
    xlims!(p, x_min, x_max)
    ylims!(p, (y_min, y_max))
    frame(anim, p)
end

gif_path = joinpath(save_dir, "price_simulation.gif")
gif(anim, gif_path, fps=2)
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


