"""English display labels for the Streamlit platform's stable model keys."""

FIELD_EN = {
    "access_discount": "Member service access-cost discount",
    "literacy_bonus": "Member digital literacy gain",
    "n_farmers": "Number of farmers", "seasons": "Seasons", "n_providers": "Number of providers",
    "mean_area_mu": "Mean farm area (mu)", "service_density": "Service density",
    "irrigation_share": "Irrigated share", "farmer_alpha": "Farmer risk aversion: beta α",
    "farmer_beta": "Farmer risk aversion: beta β", "provider_alpha": "Provider risk aversion: beta α",
    "provider_beta": "Provider risk aversion: beta β", "base_verifiability": "Baseline effort verifiability",
    "shirk_effort_multiplier": "Effort multiplier when unverified", "gamma_provider": "Provider effort cost (γ)",
    "u_min_provider_base": "Provider reservation utility", "social_learning_weight": "Social learning weight",
    "base_yield_value_per_mu": "Baseline output value (CNY/mu)",
    "eta_drought": "Drought loss mitigation efficiency", "eta_flood": "Flood loss mitigation efficiency",
    "eta_compound": "Compound hazard mitigation efficiency", "routine_benefit_per_mu": "Routine benefit (CNY/mu/season)",
    "opex_per_mu": "Operating cost (CNY/mu/season)", "learning_cost": "Learning cost",
    "digital_literacy_threshold": "Digital literacy threshold", "availability_base": "Baseline availability",
    "service_price_per_mu_annual": "Annual platform fee (CNY/mu)", "capex_per_mu": "Purchase cost (CNY/mu)",
    "capex_own_per_unit": "Purchase cost (CNY/unit)", "service_price_per_mu": "Service price (CNY/mu)",
    "failure_rate_annual": "Annual equipment failure probability",
    "capacity_mu_per_unit_per_day": "Machine productivity (mu/day)",
    "annual_probability_prior": "Annual hazard probability", "yield_damage_max": "Maximum yield loss",
    "spatial_correlation": "Spatial correlation", "tech_availability_multiplier": "Technology availability multiplier",
    "irrigation_offset": "Existing irrigation protection", "action_window_days": "Action window (days)",
    "subsidy_rate": "Subsidy rate", "cap_per_farm": "Subsidy cap (CNY/farm)",
    "eligibility_min_area_mu": "Minimum eligible area (mu)", "disbursement_lag_days": "Payment lag (days)",
    "voucher_value_per_mu": "Voucher face value (CNY/mu)", "max_mu_per_farm": "Maximum area (mu/farm)",
    "targeting": "Eligible recipients", "validity_days": "Validity (days)",
    "coverage_added_per_year": "Annual capacity expansion (share of farmland)",
    "mountain_allocation_share": "Share allocated to uplands",
    "share_of_farmers_per_year": "Annual training coverage (share of farmers)",
    "followup_support": "Follow-up support", "skill_gain": "Skills gain",
    "decay_rate_annual": "Annual skills decay", "lead_time_gain_days": "Added warning lead time (days)",
    "reserved_capacity_share": "Emergency capacity reserve", "false_alarm_penalty": "False-alarm trust penalty",
    "premium_subsidy_rate": "Premium subsidy rate", "payout_lag_days": "Payout lag (days)",
    "coverage_ratio": "Coverage ratio", "basis_risk": "Basis risk",
    "light_equipment_share": "Share of light machinery", "remote_service_points": "Remote service points",
    "transport_support": "Transport support intensity",
}

FIELD_HELP = {
    "farmer_beta": ("与 alpha 共同决定农户风险规避系数的分布。提高 beta 会降低该分布的均值。",
                    "Together with alpha, this shapes farmer risk aversion. A higher beta lowers the distribution mean."),
    "premium_subsidy_rate": ("保费补贴改变投保方的成本与风险承担，也可能改变技术选择。",
                             "Premium support changes insurance costs and exposure and may affect technology choices."),
    "payout_lag_days": ("仿真按季运行。在同一离散季内的不同等待时长可能产生相同结果。",
                        "The model runs in seasons. Delays that fall within the same discrete season may have identical effects."),
    "tech_availability_multiplier": ("设定灾害期间可用性的折减幅度。数值越接近 1，折减越小。",
                                     "Controls the loss of technology availability during a hazard. Values closer to 1 mean less degradation."),
}

METRIC_EN = {
    "adopt_T1": "T1 adoption", "adopt_T2": "T2 adoption", "adopt_T3": "T3 adoption",
    "service_T3": "T3 service-mode share", "effort_T3": "T3 mean delivered effort",
    "effective_use_rate": "Effective use rate",
    "mitigation_rate": "Loss mitigation rate", "mean_loss_fraction": "Mean loss rate",
    "mean_wait_days": "Mean waiting time (days)", "backlog_mu": "Service backlog (mu)",
    "mean_income": "Mean farm income", "income_p10": "Farm income, 10th percentile",
    "gini_income": "Income Gini coefficient", "exit_rate": "Farm exit rate",
    "fiscal_spend": "Seasonal public spending", "fiscal_cumulative": "Cumulative public spending",
    "equity_gap": "Farm-size equity gap", "mountain_gap": "Upland–plain mitigation gap",
    "capacity_units": "Service capacity (units)", "reliability": "Infrastructure reliability",
    "trust": "Institutional trust", "capable_share": "Share of capable farmers",
    "recovery_seasons_mean": "Mean recovery time (seasons)",
}

COUNTY_EN = {
    "C1": "Plain, dense service network", "C2": "Plain, mixed service access",
    "C3": "Hills, fragmented plots", "C4": "Hills, flood-exposed",
    "C5": "Hills, drought-exposed", "C6": "Remote mountain area",
}

OPTION_EN = {
    "universal": "Universal", "smallholder": "Smallholders", "remote": "Remote areas",
    "mountain": "Mountain areas",
}
