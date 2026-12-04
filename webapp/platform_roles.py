"""Role-specific controls and paired classroom experiments for Streamlit."""

from copy import deepcopy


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


LESSONS = {
    "voucher": {
        "name": ("案例一：服务券与运力", "Case 1: Service vouchers and capacity"),
        "brief": ("县里已经发放服务券。比较仅发券与在同等券面值下增加运力，观察等待天数、有效使用率与财政支出。",
                  "A county already offers service vouchers. Hold their face value constant and add capacity. Examine waiting time, effective use and fiscal spending."),
        "prompt": ("为什么两个情景要使用相同的服务券面值和随机种子？",
                   "Why hold the voucher value and random seeds constant across the two scenarios?"),
        "choices": [("把差异集中到新增运力", "Isolate the capacity intervention"),
                    ("保证两个情景的减损率相同", "Guarantee identical loss mitigation"),
                    ("消除参数不确定性", "Eliminate parameter uncertainty")],
        "feedback": ("保持券面值和灾害设计一致，可在模型内比较新增运力的效果。比较等待与减损，并解释两者是否同步改善。",
                     "Holding the voucher and shock design fixed isolates the capacity intervention in the model. Compare changes in waiting and mitigation and explain whether both improve."),
        "metrics": ("mean_wait_days", "mitigation_rate", "effective_use_rate", "fiscal_cumulative"),
        "answer": 0,
        "shock": "D2",
    },
    "reliability": {
        "name": ("案例二：复合灾害与技术可用性", "Case 2: Compound hazards and technology availability"),
        "brief": ("在同一次高温干旱与电网通信中断的压力测试下，提高技术可用性乘数，比较采用、有效使用与减损。",
                  "Hold the heat, drought and infrastructure-disruption scenario fixed. Raise the technology availability multiplier and compare uptake, effective use and mitigation."),
        "prompt": ("检验灾时保护效果时，应优先比较哪项结果？",
                   "Which outcome should take priority when evaluating protection during the hazard?"),
        "choices": [("采用率", "Adoption rate"), ("减损率与损失率", "Mitigation and loss rates"),
                    ("模拟农户数量", "Number of simulated farmers")],
        "feedback": ("采用率体现技术覆盖，减损率和损失率反映保护效果。结合第 2 季的曲线，解释技术在冲击中仍能运行的价值。",
                     "Adoption measures uptake. Mitigation and loss rates measure realised protection. Use season 2 in the charts to explain the value of keeping technology operational."),
        "metrics": ("mitigation_rate", "mean_loss_fraction", "effective_use_rate", "adopt_T3"),
        "answer": 1,
        "shock": "D3",
    },
}


def decision_spec(role, shared, changes, presets):
    """Construct a scenario and its comparator using the existing runner contract."""
    spec = deepcopy(shared)
    spec["baseline_overrides"] = deepcopy(spec["overrides"])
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


def lesson_spec(case, seed, presets, availability_default):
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
    else:
        spec["overrides"]["shocks"] = {
            "D3": {"tech_availability_multiplier": (1 + availability_default) / 2},
        }
    return spec
