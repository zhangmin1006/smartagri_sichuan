"""Role-specific controls and paired classroom experiments for Streamlit."""

from copy import deepcopy

from classroom_questions import LESSONS


ROLES = {
    "government": {
        "name": ("政府与公共部门", "Government and public agencies"),
        "question": ("如何在预算约束下提高减损效果并兼顾公平？",
                     "Which support package improves loss mitigation within budget and serves vulnerable farms?"),
        "metrics": ("mitigation_rate", "fiscal_cumulative", "income_p10", "mountain_gap", "exit_rate"),
    },
    "farmer": {
        "name": ("农户与种植经营者", "Farmers and farm managers"),
        "question": ("在不同购置成本和外包报价下，技术采纳、收入和受灾损失会如何变化？",
                     "How do equipment costs and service quotes affect uptake, income and disaster losses?"),
        "metrics": ("mean_income", "mean_loss_fraction", "effective_use_rate", "adopt_T3", "service_T3"),
    },
    "provider": {
        "name": ("农业服务商", "Agricultural service providers"),
        "question": ("调整服务报价和单机作业能力后，积压、等待和有效使用如何变化？",
                     "How do service pricing and machine productivity affect backlog, waiting and effective use?"),
        "metrics": ("mean_wait_days", "backlog_mu", "capacity_units", "effort_T3", "effective_use_rate"),
    },
    "cooperative": {
        "name": ("合作社与农技推广机构", "Cooperatives and extension agencies"),
        "question": ("组织服务和开展数字辅导能否改善有效使用和山区服务可及性？",
                     "Can coordinated service access and digital coaching improve effective use and access in upland areas?"),
        "metrics": ("effective_use_rate", "mean_wait_days", "mountain_gap", "equity_gap", "income_p10"),
    },
    "research": {
        "name": ("完整仿真设置", "Full simulation controls"),
        "question": ("自定义政策、技术、农户、契约和灾害情景，探索模型机制。",
                     "Explore model mechanisms by configuring policies, technologies, farms, contracts and hazards."),
        "metrics": ("mitigation_rate", "effective_use_rate", "mean_wait_days", "fiscal_cumulative"),
    },
}


def decision_spec(role, shared, changes, presets, *, compare_default=False):
    """Construct a scenario and its comparator using the existing runner contract."""
    spec = deepcopy(shared)
    spec["baseline_overrides"] = deepcopy(spec["overrides"])
    if compare_default:
        spec["baseline_overrides"].pop("shocks", None)
    spec["baseline_instruments"] = {}
    spec["instruments"] = {}
    if role == "government":
        spec["instruments"] = deepcopy(presets[changes["preset"]])
        spec["baseline_instruments"] = deepcopy(presets[changes["comparator"]])
    elif role in ("farmer", "provider"):
        spec["overrides"]["technologies"] = {"T3": dict(changes)}
    elif role == "cooperative":
        spec["overrides"]["cooperative"] = dict(changes)
    return spec


def lesson_spec(case, seed, presets, availability_default, value=None, repeat=False):
    spec = {
        "overrides": {"population": {"n_farmers": 100, "seasons": 4}},
        "instruments": {}, "baseline_instruments": {},
        "forced_shocks": {2: [LESSONS[case]["shock"]]},
        "seed": seed, "replicates": 3, "compare_baseline": True,
    }
    spec["baseline_overrides"] = deepcopy(spec["overrides"])
    if case == "voucher":
        spec["baseline_instruments"] = deepcopy(presets["voucher"])
        spec["instruments"] = deepcopy(presets["voucher_plus_capacity"])
        spec["instruments"]["P2"] = deepcopy(spec["baseline_instruments"]["P2"])
        if value is not None:
            spec["instruments"]["P3"]["coverage_added_per_year"] = value
    elif case == "reliability":
        spec["overrides"]["shocks"] = {
            "D3": {"tech_availability_multiplier": (1 + availability_default) / 2 if value is None else value},
        }
        if repeat:
            spec["forced_shocks"][3] = ["D3"]
    elif case == "monitoring":
        spec["overrides"]["behaviour"] = {"t3_verifiability": value}
    elif case == "ownership":
        spec["instruments"] = deepcopy(presets["voucher"])
        spec["baseline_instruments"] = deepcopy(presets["subsidy"])
    return spec


def classroom_preference(comparison, metric, direction):
    """Prefer an arm only when the selected paired interval excludes zero."""
    item = comparison.get(metric)
    if not item or item["half95"] is None or abs(item["diff"]) <= item["half95"]:
        return None
    return 0 if (direction == "max") == (item["diff"] > 0) else 1
