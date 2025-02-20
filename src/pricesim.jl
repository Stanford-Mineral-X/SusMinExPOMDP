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