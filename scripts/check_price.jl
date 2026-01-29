using Random
using Statistics

function simulate_price(seed, T, p0, μ, σ)
    rng = MersenneTwister(seed)
    prices = Float64[p0]
    current_p = p0
    Δt = 1.0
    
    for t in 1:T
        ε = randn(rng)
        current_p = current_p * exp((μ - 0.5 * σ^2)*Δt + σ*sqrt(Δt)*ε)
        push!(prices, current_p)
    end
    return prices
end

# Parameters from SusMinExPOMDP
p0 = 0.009
μ = 0.066
σ = 0.1
T = 30
seed = 1234

prices = simulate_price(seed, T, p0, μ, σ)

println("Price Simulation (Seed $seed):")
for (t, p) in enumerate(prices)
    println("t=$(t-1): $p")
end

# Check profitability at Low Grade (0.3%)
# Revenue = Price * 0.003 * 1,000,000
# Cost = 30.0 (approx)
# Profit = Revenue - Cost

println("\nProfitability Analysis (Low Grade 0.3%):")
for (t, p) in enumerate(prices)
    revenue = p * 0.003 * 1_000_000
    cost = 30.0 # Base OPEX
    profit = revenue - cost
    println("t=$(t-1): Price=$(round(p, digits=5)), Rev=$(round(revenue, digits=2)), Profit=$(round(profit, digits=2))")
end
