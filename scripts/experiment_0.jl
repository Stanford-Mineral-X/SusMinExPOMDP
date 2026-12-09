# NOTE: script of the submitted version of the paper, kept for reference. The revised paper uses
# scripts/run_campaign.jl and scripts/plot_campaigns.jl instead (see README.md). This script runs
# against the current model, so its output differs from the submitted figures.
using Plots
using Measures
using Random
using POMDPs
using ParticleFilters
using SusMinEx

# ==================================================================================================
# EXPERIMENT 0: BASIC SYSTEM CHECK
# ==================================================================================================
#
# This script serves as a basic system check for the SusMinEx simulation environment.
# Its primary purpose is to verify that all core components are functioning correctly:
# 1. Environment (POMDP) physics and transitions.
# 2. Random Agent policy execution.
# 3. Particle Filter belief updates.
# 4. Data collection and Visualization pipelines.
#
# If this script runs without error and produces a plot, the system should ready for complex experiments.
#
# ==================================================================================================

# --- CONFIGURATION & SETUP ---

# Define the directory path for saving plots
print("Running Experiment 0: System Check... ")
save_dir = joinpath(@__DIR__, "..", "images", "experiment_0", "00")
mkpath(save_dir)  # ensure the directory exists

# Set a random number generator for reproducibility
seed = 69069069
rng = MersenneTwister(seed)

# Also seed the global RNG to avoid accidental global draws impacting results
Random.seed!(seed)

# --- MODEL INITIALIZATION ---

# Define your POMDP model (The Environment)
# Uses default parameters defined in src/SusMinEx.jl
pomdp = SusMinExPOMDP(rng=rng)

# Define the Agent Policy
# RandPolicy simply chooses actions uniformly at random from the available set
random_policy = RandPolicy(pomdp)

# Define a Belief Updater based on Particle Filtering
# num_particles determines the accuracy of the belief approximation
num_particles = 1000
belief_updater = SusMinExUpdater(pomdp, num_particles, rng)

# --- SIMULATION STATE SETUP ---

# Initialize the starting belief distribution
initial_belief = initialize_belief(pomdp)
b0 = ParticleCollection(support(initial_belief))

# Sample an initial 'True State' (s0) from the initial belief
# This represents the actual geological reality the agent is interacting with
s0 = rand(rng, initial_belief)

# Print the true state for debugging/verification
println("\nTrue State Configuration (s0):")
println("  Grades:         ", s0.grade)
println("  Tonnages:       ", s0.tonnage)
println("  Depths (Top):   ", s0.d_top)
println("  Sustainability: ", s0.sustainability_score)
println("-"^40)

# --- EXECUTION ---

# Run the Simulation Loop
# `stepthrough` manages the POMDP cycle: State -> Observation -> Belief Update -> Action -> Reward
max_steps = 30
random_hist = []

println("Simulating $max_steps steps...")
for step in SusMinEx.stepthrough(pomdp, random_policy, belief_updater, b0, s0, max_steps, rng)
    push!(random_hist, step)
end
println("Simulation complete.")

# --- VISUALIZATION ---

# Parse the simulation history into a DataFrame for easier plotting
df = parse_hist(pomdp, random_hist)

# Generate standard results plot (Actions, Rewards, State Variables)
plt = plot_results(pomdp, df)

# Save plot to disk
savefig(plt, joinpath(save_dir, "actions_and_states_in_time.png"))
println("System check passed. Plot saved to: $save_dir")

# # To check NoAction indicators we can print a quick summary
# no_action_steps = [st.t for st in random_hist if st.a == SusMinEx.NoAction];
# if !isempty(no_action_steps)
#     unique_steps = unique(no_action_steps)
#     first_label = true
#     for t in unique_steps
#         # Draw a light vertical line for each NoAction step
#         vline!(plt, [t], color=:gray, alpha=0.2, label=(first_label ? "NoAction" : ""))
#         first_label = false
#     end;
#     println("NoAction occurred at steps: ", sort(unique_steps))
# else
#     println("NoAction did not occur in this run.")
# end

