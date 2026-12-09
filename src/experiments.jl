# ========================================================================================
# DESCRIPTION:
#   Tools to run policies on many sampled scenarios with common random numbers and to
#   summarize the results the way the revised paper reports them.
#
# KEY COMPONENTS:
#   1. Scenario helpers (random streams per role, single-target states, the portfolio prior with
#      uncertain sustainability scores).
#   2. Episode runner with separate random streams for prices, readings and the filter; it
#      records every target's true values and belief each year.
#   3. Episode metrics: cash flow, sustainability cost and total objective, undiscounted
#      and discounted, plus activity counts and planning time.
#   4. Summaries: per-policy distributions and paired comparisons between policies.
# ========================================================================================

# --- 1. SCENARIO HELPERS ---

# Random stream for one role of a scenario seed (1 prices, 2 readings, 3 belief filter,
# 4 planner, 5 true state, 6 prior particles). Seeds are spread out so that no two streams
# of a campaign coincide.
scenario_rng(seed::Integer, role::Integer) = MersenneTwister(1000 * seed + role)

# State with one target of the given attributes (target 1). Targets 2-5 are empty and marked
# explored, so no action is offered for them.
function single_target_state(p::SusMinExPOMDP; grade::Float64, tonnage::Float64=40_000_000.0,
                             d_top::Float64=50.0, sustainability_score::Float64=-1.0)
    n = p.num_targets
    return State(
        grade = [grade; zeros(n - 1)],
        tonnage = [tonnage; zeros(n - 1)],
        d_top = fill(d_top, n),
        sustainability_score = [sustainability_score; fill(-1.0, n - 1)],
        surface_mine_active = fill(false, n),
        underground_mine_active = fill(false, n),
        time_operated = fill(0, n),
        investment_made_surface = fill(false, n),
        investment_made_underground = fill(false, n),
        explored = [false; fill(true, n - 1)],
        exploration_count = fill(0, n),
        ore_price_per_ton = p.initial_ore_price_per_ton,
        restored = fill(false, n),
        capex_bank = p.initial_budget,
    )
end

# State drawn from the portfolio prior with uncertain sustainability scores: grade, tonnage and depth
# as in sample_prior_state, and each target's score either its mapped value or, with probability
# bad_probability, bad_shift points worse. The scores are drawn after the geology, so a seed gives
# the same deposits as the portfolio with known scores.
function sample_prior_state_uncertain_sust(p::SusMinExPOMDP, rng::AbstractRNG; bad_probability::Float64,
                                           bad_shift::Float64)
    s = sample_prior_state(p, rng)
    for i in 1:p.num_targets
        rand(rng) < bad_probability && (s.sustainability_score[i] += bad_shift)
    end
    return s
end

# --- 2. EPISODE RUNNER ---

# Action actually carried out: actions not allowed in the state become NoAction (as in the model)
effective_action(p::SusMinExPOMDP, s::State, a::Action) = a in actions(p, s) ? a : NoAction

# Mean and standard deviation of one per-target field of the state (e.g. :grade) over the
# belief's particles
function belief_moments(b, field::Symbol, i::Int)
    values = [getfield(s, field)[i] for s in belief_particles(b)]
    return mean(values), std(values; corrected=false)
end

# Every target at the start of a year: mine status (0 untouched, 1 surface, 2 underground,
# 3 closed, 4 restored), true grade, tonnage and sustainability score, and the belief's mean and
# standard deviation of each of the three
function site_records(p::SusMinExPOMDP, s::State, b)
    records = NamedTuple[]
    for i in 1:p.num_targets
        grade_mean, grade_sd = belief_moments(b, :grade, i)
        tonnage_mean, tonnage_sd = belief_moments(b, :tonnage, i)
        sust_mean, sust_sd = belief_moments(b, :sustainability_score, i)
        push!(records, (status = Int(mine_status_code(s, i)), grade = s.grade[i], tonnage = s.tonnage[i],
                        sust = s.sustainability_score[i],
                        belief_grade_mean = grade_mean, belief_grade_sd = grade_sd,
                        belief_tonnage_mean = tonnage_mean, belief_tonnage_sd = tonnage_sd,
                        belief_sust_mean = sust_mean, belief_sust_sd = sust_sd))
    end
    return records
end

# Simulates one policy from the true state s0 and the prior belief b0 until the episode ends
# (planning horizon plus wind-down). Prices, readings and the belief filter draw from their own
# streams of `seed`, so every policy run with the same seed faces the same price shocks and
# reading noise. Returns one record per year: the action, the year's cash and sustainability
# cost, the price, the budget at the end of the year, the planning time, and every target's true
# values and belief at the start of the year (`sites`).
function run_episode(p::SusMinExPOMDP, policy, s0::State, b0; seed::Integer, num_particles::Int)
    price_rng = scenario_rng(seed, 1)
    reading_rng = scenario_rng(seed, 2)
    updater = SusMinExUpdater(p, num_particles, scenario_rng(seed, 3))
    steps = NamedTuple[]
    s, b = deepcopy(s0), b0
    while !isterminal(p, s)
        sites = site_records(p, s, b)   # The true state and the belief the decision is made on
        start = time()
        a = action(policy, b)
        planning_time = time() - start
        rc = reward_components(p, s, a)
        sp = rand(price_rng, transition(p, s, a))
        o = rand(reading_rng, observation(p, s, a, sp))
        b = update(updater, b, a, o)
        push!(steps, (year=sp.year, action=effective_action(p, s, a), cash=rc.cash,
                      sustainability=rc.sustainability, price=s.ore_price_per_ton,
                      budget=sp.capex_bank, planning_time=planning_time, sites=sites))
        s = sp
    end
    return steps
end

# --- 3. EPISODE METRICS ---
# Cash flow: revenue minus mining, investment, exploration and closure costs. Sustainability
# cost: exploration, construction and operating impacts plus threshold penalties, net of the
# restoration rebate. Their difference is the reward the planner maximizes (total).
function episode_metrics(p::SusMinExPOMDP, steps)
    γ = discount(p)
    weights = [γ^(k - 1) for k in 1:length(steps)]
    cash = Float64[st.cash for st in steps]
    sust = Float64[st.sustainability for st in steps]
    investment_years = [st.year for st in steps if is_investment(st.action)]
    return (
        cash_flow = sum(cash; init=0.0),
        economic_value = sum(weights .* cash; init=0.0),
        sustainability_cost = sum(sust; init=0.0),
        sustainability_cost_discounted = sum(weights .* sust; init=0.0),
        total = sum(cash .- sust; init=0.0),
        total_discounted = sum(weights .* (cash .- sust); init=0.0),
        years = length(steps),
        explorations = count(st -> is_exploration(st.action), steps),
        investments = length(investment_years),
        first_investment_year = isempty(investment_years) ? missing : minimum(investment_years),
        planning_time_total = sum((st.planning_time for st in steps); init=0.0),
        planning_time_max = maximum((st.planning_time for st in steps); init=0.0),
    )
end

# --- 4. SUMMARIES ---

# Distribution of a metric for every (regime, policy): mean, median, 5th and 95th percentiles,
# with the mean economic value and sustainability cost and the planning time per decision
function policy_summary(runs::DataFrame; metric::Symbol=:total_discounted)
    groups = groupby(runs, [:regime, :policy])
    return combine(groups,
                   metric => mean => :mean,
                   metric => median => :median,
                   metric => (x -> quantile(x, 0.05)) => :p05,
                   metric => (x -> quantile(x, 0.95)) => :p95,
                   :economic_value => mean => :mean_economic_value,
                   :sustainability_cost_discounted => mean => :mean_sustainability_cost,
                   [:planning_time_total, :years] => ((t, y) -> sum(t) / sum(y)) => :seconds_per_decision,
                   nrow => :runs)
end

# Paired comparison of policy a against policy b on the same scenarios of one regime: mean
# difference of a metric with a bootstrap 95% interval, median difference, share of scenarios
# where a does better and where both tie, and the 5th percentile of the difference (downside)
function paired_comparison(runs::DataFrame, regime::AbstractString, a::AbstractString, b::AbstractString;
                           metric::Symbol=:total_discounted, resamples::Int=2000,
                           rng::AbstractRNG=MersenneTwister(1))
    runs_a = filter(r -> r.regime == regime && r.policy == a, runs)
    runs_b = filter(r -> r.regime == regime && r.policy == b, runs)
    paired = innerjoin(select(runs_a, :scenario, metric => :value_a),
                       select(runs_b, :scenario, metric => :value_b), on=:scenario)
    sort!(paired, :scenario)   # Fixed order, so the bootstrap does not depend on which job finished first
    d = paired.value_a .- paired.value_b
    n = length(d)
    n == 0 && return nothing
    boot = [mean(d[rand(rng, 1:n, n)]) for _ in 1:resamples]
    return (regime=regime, policy_a=a, policy_b=b, scenarios=n,
            mean_difference=mean(d), ci_low=quantile(boot, 0.025), ci_high=quantile(boot, 0.975),
            median_difference=median(d), share_a_better=mean(d .> 0), share_tied=mean(d .== 0),
            p05_difference=quantile(d, 0.05))
end
