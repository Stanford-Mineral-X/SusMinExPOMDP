# ========================================================================================
# DESCRIPTION:
#   This file handles the geospatial simulation of initial sustainability scores for
#   the mining targets. It loads real-world datasets (Shapefiles/KMLs) for Brazil's
#   biomes, conservation units, and indigenous lands, and then places synthetic
#   deposits to calculate their sustainability metrics.
#
# KEY COMPONENTS:
#   1. Data Loading (GeoIO, ArchGDAL).
#   2. Geospatial Processing (Meshes, GeoStats, Projections).
#   3. Deposit Generation (Random points in polygon).
#   4. Visualization (GeoMakie plots of targets vs protected areas).
#   5. Scoring Logic (Distance-based and Inclusion-based metrics).
# ========================================================================================

# --- 1. IMPORTS AND DEPENDENCIES ---
using Random               # MersenneTwister and random number generation
using Distributions        # Gaussian distributions (randn usage)
using DataStructures       # Dict to store realizations efficiently
using Shapefile            # For reading shapefiles
using Meshes               # For handling mesh data structures
using GeoArtifacts         # For handling geospatial artifacts
using ArchGDAL             # For reading shapefiles
using GeoStats             # For geostatistical modeling
using GeoTables            # loads the KML into a GeoTable
using GeoDataFrames        # For handling spatial data
using GeoInterface         # For handling geometries and geospatial data
using GeoIO                # For reading shapefiles
using Pkg                  # Package manager
using Tables               # For handling tabular data
using Plots                # Plotting
using StatsBase            # Sampling
using CSV                  # Reading CSV files
using DataFrames           # DataFrames for data manipulation
using Statistics           # Mean and standard deviation
using Dates                # Date parsing and year extraction
using LibGEOS              # For handling geometries and geospatial data
using GeoMakie             # plotting recipes for GeoInterface geometries
import GLMakie as Mke      # GLMakie for plotting
# import CairoMakie as CMke  # CairoMakie for plotting
# import GeoMakie as GeoMke  # GLMakie for plotting

# --- 2. DATA LOADING & PROJECTION ---
# Load layers
brazil_territory = GeoBR.country()
brazil_conservation_units = GeoBR.conservationunits()
brazil_biomes = GeoIO.load("data/lm_bioma_250.shp")
indigenous_people_land_in_process = GeoIO.load("data/tis_pontos.kml")
indigenous_people_land_recognised = GeoIO.load("data/tis_poligonais.kml")

# Transform to Mercator projection
brazil_territory_proj = brazil_territory |> GeoStats.Proj(Mercator)
brazil_conservation_units_proj = brazil_conservation_units |> GeoStats.Proj(Mercator)
brazil_biomes_proj = brazil_biomes |> GeoStats.Proj(Mercator)
indigenous_people_land_in_process_proj = indigenous_people_land_in_process |> GeoStats.Proj(Mercator)
indigenous_people_land_recognised_proj = indigenous_people_land_recognised |> GeoStats.Proj(Mercator)

# --- 3. SYNTHETIC DEPOSIT GENERATION ---
# ------------------------------------------------------------
# Generate synthetic target deposits
# ------------------------------------------------------------

# Bounding box
br_poly = first(brazil_territory_proj.geometry)
bbox = Meshes.boundingbox(br_poly)

# Extract coordinates usin seeds
xmin = GeoStats.coords(bbox.min).x.val
ymin = GeoStats.coords(bbox.min).y.val
xmax = GeoStats.coords(bbox.max).x.val
ymax = GeoStats.coords(bbox.max).y.val

# 2 out of 5 are totally unsustainable
# seed_1 = 92931 # -> inside conservation units
# seed_2 = 23369 # -> inside Amazon biome
# seed_3 = 78969
# seed_4 = 38767 # -> inside indigenous people land recognised
# seed_5 = 23729  

# # Generate individual synthetic target deposits
# target_deposits = [
#     (x = rand(MersenneTwister(seed_1), Distributions.Uniform(xmin, xmax)),
#      y = rand(MersenneTwister(seed_1*2), Distributions.Uniform(ymin, ymax))),
#     (x = rand(MersenneTwister(seed_2), Distributions.Uniform(xmin, xmax)),
#      y = rand(MersenneTwister(seed_2*2), Distributions.Uniform(ymin, ymax))),
#     (x = rand(MersenneTwister(seed_3), Distributions.Uniform(xmin, xmax)),
#      y = rand(MersenneTwister(seed_3*2), Distributions.Uniform(ymin, ymax))),
#     (x = rand(MersenneTwister(seed_4), Distributions.Uniform(xmin, xmax)),
#      y = rand(MersenneTwister(seed_4*2), Distributions.Uniform(ymin, ymax))),
#     (x = rand(MersenneTwister(seed_5), Distributions.Uniform(xmin, xmax)),
#      y = rand(MersenneTwister(seed_5*2), Distributions.Uniform(ymin, ymax)))
# ]


"""
    random_point_in_poly(poly::MultiPolygon, seed::Integer)

Draw one (x,y) within `bbox(poly)`, but only return it once it lies inside `poly`.
Uses two independent MersenneTwister RNGs (one for x, one for y) so that
x and y are reproducible but still “un‐coupled.”
"""
function random_point_in_poly(poly, seed)
    # bounding‐box in projected metres
    bb = Meshes.boundingbox(poly)
    xmin = GeoStats.coords(bb.min).x.val
    ymin = GeoStats.coords(bb.min).y.val
    xmax = GeoStats.coords(bb.max).x.val
    ymax = GeoStats.coords(bb.max).y.val

    rngx = MersenneTwister(seed)
    rngy = MersenneTwister(seed * 37)  # arbitrary different seed

    while true
        x = rand(rngx, Distributions.Uniform(xmin, xmax))
        y = rand(rngy, Distributions.Uniform(ymin, ymax))
        pt = Meshes.Point(x, y)
        # test point‐in‐poly
        if pt ∈ poly
            return (x = x, y = y)
        end
    end
end

# --- now replace your manual target_deposits with:

seeds = [78968, 287131, 789767, 39737, 2173461] # 5 targets at Northeast of Brazil
target_deposits = [random_point_in_poly(br_poly, s) for s in seeds ]

# --- 4. VISUALIZATION ---
# ------------------------------------------------------------
# Plotting
# ------------------------------------------------------------
save_dir = joinpath(@__DIR__, "..", "images", "sustainability_layer")
mkpath(save_dir)

fig = Mke.Figure(size = (800, 600))
ax  = Mke.Axis(fig[1, 1])

# Plot biomes and conservation units layers
viz!(ax, brazil_biomes_proj.geometry[1]; color = :darkseagreen1, label = "Amazon")
viz!(ax, brazil_biomes_proj.geometry[2]; color = :wheat1, label = "Caatinga")
viz!(ax, brazil_biomes_proj.geometry[3]; color = :khaki1, label = "Cerrado")
viz!(ax, brazil_biomes_proj.geometry[4]; color = :darkolivegreen2, label = "Atlantic Forest")
viz!(ax, brazil_biomes_proj.geometry[5]; color = :indianred1, label = "Pampa")
viz!(ax, brazil_biomes_proj.geometry[6]; color = :skyblue1, label = "Pantanal")
viz!(ax, brazil_conservation_units_proj.geometry; color = :green, label = "Conservation units")
Mke.axislegend(ax; position = :rt, backgroundcolor = (:white, 1.0))
outfile = joinpath(save_dir, "brazil_biomes_and_conservation_units.png")
Mke.save(outfile, fig)

# Plot Brazil outline and indigenous land layers
fig = Mke.Figure(size = (800, 600))
ax  = Mke.Axis(fig[1, 1])

viz!(ax, brazil_territory_proj.geometry; color = :gray, strokewidth = 2, label = "Brazil")
viz!(ax, indigenous_people_land_in_process_proj.geometry; color = "blue", marker = :●, label = "Indigenous land in process")
viz!(ax, indigenous_people_land_recognised_proj.geometry; color = "red", label = "Indigenous land recognized")
Mke.axislegend(ax; position = :rt, backgroundcolor = (:white, 1.0))
outfile = joinpath(save_dir, "brazil_indigenous_land.png")
Mke.save(outfile, fig)




# Plot synthetic deposits
fig = Mke.Figure(size = (800, 600))
ax  = Mke.Axis(fig[1, 1])

#viz!(ax, brazil_territory_proj.geometry; color = :gray, strokewidth = 2, label = "Brazil")
viz!(ax, brazil_biomes_proj.geometry[1]; color = :darkseagreen1, label = "Amazon")
viz!(ax, brazil_biomes_proj.geometry[2]; color = :wheat1, label = "Caatinga")
viz!(ax, brazil_biomes_proj.geometry[3]; color = :khaki1, label = "Cerrado")
viz!(ax, brazil_biomes_proj.geometry[4]; color = :darkolivegreen2, label = "Atlantic Forest")
viz!(ax, brazil_biomes_proj.geometry[5]; color = :indianred1, label = "Pampa")
viz!(ax, brazil_biomes_proj.geometry[6]; color = :skyblue1, label = "Pantanal")
viz!(ax, brazil_conservation_units_proj.geometry; color = :green, label = "Conservation units")
viz!(ax, indigenous_people_land_in_process_proj.geometry; color = "blue", marker = :●, label = "Indigenous land in process")
viz!(ax, indigenous_people_land_recognised_proj.geometry; color = "red", label = "Indigenous land recognized")

target_colors = [:cyan, :pink, :orange, :magenta, :yellow]
for (i, deposit) in enumerate(target_deposits)
    Mke.scatter!(ax, deposit.x, deposit.y;
        color = target_colors[i], markersize = 24, marker = :x, strokewidth = 2,
        label = "Target Deposit $i")
end

Mke.axislegend(ax; position = :rt, backgroundcolor = (:white, 1.0))
outfile = joinpath(save_dir, "brazil_targets.png")
Mke.save(outfile, fig)


# --- 5. SCORING LOGIC ---
# ------------------------------------------------------------
# Function to calculate sustainability scores
# ------------------------------------------------------------

# 0) createpoint: build a CRS-aware point
createpoint(x,y) = GeoStats.Point(x,y)

# 1) distance in km to nearest indigenous land in process
function distance_km(pt::Meshes.Point, tbl::GeoTable)
    ds = Float64[]
    for row in Tables.rows(tbl)
        cent = Meshes.centroid(row.geometry)
        px, py = GeoStats.coords(pt).x.val, GeoStats.coords(pt).y.val
        cx, cy = GeoStats.coords(cent).x.val, GeoStats.coords(cent).y.val
        push!(ds, hypot(px-cx, py-cy))
    end
    return minimum(ds)/1e3
end

# 2) inside_any?
function inside_any(pt::Meshes.Point, tbl::GeoTable)
    for row in Tables.rows(tbl)
        if pt ∈ row.geometry
            return true
        end
    end
    return false
end

# 3) biome lookup
const biome_scores = Dict(
  "Pantanal"       => 1,
  "Amazônia"       => 2,
  "Mata Atlântica" => 3,
  "Pampa"          => 7,
  "Cerrado"        => 8,
  "Caatinga"       => 9
)
function biome_score(pt::Meshes.Point, tbl::GeoTable)
    for row in Tables.rows(tbl)
        if pt ∈ row.geometry
            return get(biome_scores, row.Bioma, 10)
        end
    end
    return 10
end

# 4) indigenous-in-process score
minimum_distance = 20.0 # km
maximum_distance = 200.0 # km
function indigenous_process_score(pt::Meshes.Point, tbl::GeoTable)
    d = distance_km(pt, tbl)
    d < minimum_distance && return 0 # return 0 if closer tran minimum_distance from indigenous land in process
    d >= maximum_distance && return 10 # return 10 if maximum_distance away from indigenous land in process
    return (d - minimum_distance)/(maximum_distance - minimum_distance)*10
end

# 5) combine, keep the minimum
function calculate_sustainability(targets, cuc, indi_rec, biomes, indi_proc)
    scores = Float64[]
    for t in targets
        pt = createpoint(t.x, t.y)
        cands = Float64[]

        # rule 1: inside a protected area ⇒ original score = 0
        if inside_any(pt, cuc) || inside_any(pt, indi_rec)
            push!(cands, 0.0)
        end

        # rule 2: biome lookup gives original score ∈ [1…10]
        push!(cands, biome_score(pt, biomes))

        # rule 3: distance‐based score ∈ [0…10]
        push!(cands, indigenous_process_score(pt, indi_proc))

        # pick the *smallest* original score (0…10),
        # then shift into the POMDP scale [–10…0] by subtracting 10
        original = minimum(cands)
        pomdp_score = original - 10
        push!(scores, pomdp_score)
    end
    return scores
end

# Print each target’s distance to the in-process indigenous land
for (i, t) in enumerate(target_deposits)
    pt = createpoint(t.x, t.y)
    d = distance_km(pt, indigenous_people_land_in_process_proj)
    print("Target $i: distance to indigenous-in-process = $d km\n")
end


sust_scores = calculate_sustainability(
  target_deposits,
  brazil_conservation_units_proj,
  indigenous_people_land_recognised_proj,
  brazil_biomes_proj,
  indigenous_people_land_in_process_proj,
)
println("Sustainability scores: ", sust_scores)






 