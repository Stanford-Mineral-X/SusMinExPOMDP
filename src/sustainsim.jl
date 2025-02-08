## Importing Required Packages
using Random               # MersenneTwister and random number generation
using Distributions        # Gaussian distributions (randn usage)
using DataStructures       # Dict to store realizations efficiently
using Shapefile            # For reading shapefiles
using ArchGDAL             # For reading shapefiles
using GeoStats             # For geostatistical modeling
using GeoStatsBase         # For geostatistical modeling
using GeoIO                # For reading shapefiles
using GeoDataFrames        # For handling spatial data
using Pkg                  # Package manager
using Plots                # Plotting
using StatsBase            # Sampling
using CSV                  # Reading CSV files
using DataFrames           # DataFrames for data manipulation
using Statistics           # Mean and standard deviation
using Dates                # Date parsing and year extraction
import GLMakie as Mke      # GLMakie for plotting
import CairoMakie as CMke  # CairoMakie for plotting
import GeoMakie as GeoMke  # GLMakie for plotting

# Load the shapefiles
recognized_lands = GeoIO.load("data/tis_poligonais.shp")
unrecognized_lands = GeoIO.load("data/tis_pontosPoint.shp")
conservation_units = GeoIO.load("data/lm_bioma_250.shp")


fig = CMke.Figure()
ax2 = CMke.Axis(fig[1, 1], aspect=CMke.DataAspect())
viz!(ax2, unrecognized_lands.geometry)
CMke.display(fig)

describe(unrecognized_lands)

# Plot the map
plot()
plot!(recognized_lands.geometry, color=:green, label="Recognized Indigenous Lands", lw=1)
plot!(unrecognized_lands.geometry, color=:red, marker=:circle, label="Unrecognized Indigenous Lands", ms=2)
plot!(conservation_units.geometry, color=:blue, alpha=0.3, label="Conservation Units")

# Finalize the plot
title!("Brazil - Sustainability Map")
xlabel!("Longitude")
ylabel!("Latitude")
legend(:topleft)