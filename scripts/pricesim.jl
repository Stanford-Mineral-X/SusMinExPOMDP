# ==================================================================================================
# PRICE SIMULATION FIGURE (Fig. 2 of the paper) AND ITS ANIMATION
# ==================================================================================================
#
# PROBLEM IT SOLVES:
#   The paper illustrates the price model with the historical copper price followed by simulated
#   paths: at every simulated year, an agent looks a few years ahead along many possible price paths
#   (geometric Brownian motion fitted to the historical series). This script draws that picture for
#   every simulated year and joins the pictures into an animation.
#
# REQUIREMENTS:
#   This repository's environment (the SusMinEx package) and the historical price series in
#   report/PCOPPUSDQ.csv.
#
# HOW TO USE (from the repository folder):
#     julia --project=. scripts/pricesim.jl
#   Change the horizon, the number of paths or the seed in the parameters below.
#
# WHAT THE OUTPUT MEANS:
#   images/prices/price_sim_year_<n>.png: the historical price, the simulated true price up to year n
#   and the forecast paths that start in year n. images/prices/price_simulation.gif: the same pictures
#   as an animation, two per second.
#
# ==================================================================================================
using SusMinEx
using Random
using Plots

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

