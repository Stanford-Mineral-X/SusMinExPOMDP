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
    num_realizations = length(realizations_dict[1])

    p = plot(title="Price Simulation", xlabel="Year", ylabel="Price (Dollars)", legend=:topright, size=(800, 600))
    # Plot historical data in blue.
    plot!(p, historical_years, historical_curve, label="Historical Prices", linewidth=2, color=:blue)

    # For each simulation time step (typically one value per frame).
    for t in time_steps
        if t <= length(true_price)
            # Build the red curve: starting at the last historical price and then the simulated values up to t.
            red_years = (last_year):(last_year+t)
            red_values = vcat(historical_curve[end], true_price[1:t])
            plot!(p, red_years, red_values, label="True Price (up to year $(last_year+t))", linewidth=2, color=:red)
        end
        # Plot forecast realizations (gray) for the current simulation step.
        if haskey(realizations_dict, t)
            for realization in realizations_dict[t]
                # Each forecast realization begins at year (last_year + t)
                forecast_years = (last_year+t):(last_year+t+length(realization)-1)
                plot!(p, forecast_years, realization, label="", color=:gray, alpha=0.3)
            end
        end
    end
    # Add a dummy series so that the legend shows the gray curves represent n realizations.
    plot!(p, [NaN, NaN], [NaN, NaN], label="$(num_realizations) realizations", color=:gray)
    return p
end