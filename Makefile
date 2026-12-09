# Shortcuts for the revised paper (see README.md). CAMPAIGN names a campaign of scripts/run_campaign.jl,
# e.g.  make campaign CAMPAIGN=grade_trap

CAMPAIGN ?= portfolio_sust

# Install the packages of this repository's environment
install:
	julia --project=. -e "using Pkg; Pkg.instantiate()"

# Run one campaign (100 scenarios per condition; results go to results/)
campaign:
	julia --threads=auto --project=. scripts/run_campaign.jl $(CAMPAIGN)

# Redraw the paper's figures from the campaign folders named in scripts/plot_campaigns.jl
figures:
	julia --threads=auto --project=. scripts/plot_campaigns.jl

# Check the closure rules of the model (about a minute)
check:
	julia --project=. scripts/check_minimum_life.jl

# Price simulation figure and animation (Fig. 2)
price:
	julia --project=. scripts/pricesim.jl
