# ========================================================================================
# DESCRIPTION:
#   This is the main module file for the SusMinExPOMDP package. It aggregates all
#   components of the Mineral Exploration and Mining Development POMDP, including the 
#   core model, policies, visualization tools, and price simulation utilities.
#
# KEY EXPORTS:
#   - Core POMDP types: `SusMinExPOMDP`, `State`, `Action` (observations are Float64 vectors)
#   - Policies (names in the revised paper in brackets): `HierarchicalMCDMPolicy` (Myopic NPV),
#     `SustainableMCDMPolicy` (MCDM), `pomcpow_policy` (POMCPOW), `RolloutPolicy` (Rollout);
#     `DespotPolicy` is the superseded planner of the submitted paper (see policies.jl)
#   - Experiment tools: `run_episode`, `episode_metrics`, `policy_summary`, `paired_comparison`
#   - Visualization: `plot_results`, `plot_ensemble_results`, `plot_price_simulations`
# ========================================================================================

module SusMinEx

# --- 1. IMPORTS AND DEPENDENCIES ---
using Parameters
using Plots
using Measures
using POMDPs
using Random
using Distributions        # For Gaussian distributions
using DataStructures       # To store realizations efficiently
using StatsBase            # For sampling
using CSV                  # For reading CSV files
using DataFrames           # For data manipulation
using Statistics           # For mean and standard deviation
using Dates  
using ParticleFilters      # For SusMinExUpdater
import POMCPOW             # Online POMDP planner (Sunberg & Kochenderfer, 2018)


# --- 2. MODULE INCLUDES & EXPORTS ---

# Core POMDP Model
include("pomdp.jl")
export State, Action, filtered_actions, stepthrough, SusMinExPOMDP, SusMinExUpdater
export reward_components, sample_prior_state

# Decision Policies
include("policies.jl")
export RandPolicy, DespotPolicy, HierarchicalMCDMPolicy, SustainableMCDMPolicy, RolloutPolicy, pomcpow_policy, pomcpow_action_values

# Experiment Tools (scenario campaigns and their summaries)
include("experiments.jl")
export scenario_rng, single_target_state, sample_prior_state_uncertain_sust, run_episode, episode_metrics, policy_summary, paired_comparison

# Visualization Tools
include("viz.jl")
export parse_hist, plot_results, plot_ensemble_results, calculate_incremental_cash_flow, plot_ore_price, plot_all_price_functions
export plot_incremental_cash_flow, plot_price_simulations, plot_grade_distributions

# Price Simulation Logic
include("pricesim.jl")
export simulate_true_price, generate_price_realizations, simulate_dynamic_price_environment
export run_price_simulation_with_historical_data
export load_historical_data, calculate_log_returns, estimate_gbm_parameters

# Price Simulation Visualization
include("viz_pricesim.jl")
export plot_price_simulations


end # module