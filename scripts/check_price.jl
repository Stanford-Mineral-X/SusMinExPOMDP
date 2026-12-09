# ==================================================================================================
# CHECK: ONE PRICE PATH AND THE MARGIN OF A LOW-GRADE DEPOSIT
# ==================================================================================================
#
# PROBLEM IT CHECKS:
#   A quick look at one simulated price path of the submitted portfolio (geometric Brownian motion,
#   initial price 0.009 million US$ per tonne of metal, drift 6.6% and volatility 10% a year) and at
#   whether a low-grade deposit (0.3% Cu) earns more than its operating cost along that path. It was
#   written for the submitted version; the revised portfolio uses prices without drift, so change μ
#   below to 0.0 to look at the revised baseline.
#
# REQUIREMENTS:
#   Julia 1.10 or later. No packages beyond the standard library; it does not load the model.
#
# HOW TO USE (from the repository folder):
#     julia scripts/check_price.jl
#
# WHAT THE OUTPUT MEANS:
#   First the price of every year (millions of US$ per tonne of metal). Then, per year, the revenue
#   and the profit of mining one million tonnes of ore at 0.3% Cu against an operating cost of
#   30 million US$: a negative profit means that the deposit loses money at that price.
#
# ==================================================================================================
using Random
using Statistics

# One price path of a geometric Brownian motion: T yearly steps from p0 with drift μ and volatility σ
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

# --- SETTINGS ---
# Price parameters of the submitted portfolio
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
