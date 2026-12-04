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
        "brief": ("县里已经发放服务券，帮助农户购买农机作业服务。洪涝时，服务商必须在有限的作业窗口内响应集中需求。县里正在考虑是否增加运力。",
                  "A county offers vouchers to help farms purchase machinery services. During a flood, providers face a surge in orders and a short window to complete the work. The county is considering adding capacity."),
        "prompt": ("已有服务券时，增加农机运力最可能怎样影响农业服务供应链的韧性？",
                   "With vouchers already in place, how is added machinery capacity most likely to affect agricultural service supply chain resilience?"),
        "choices": [("平均等待时间有望缩短，额外减损取决于新增服务能否赶上关键作业窗口。",
                     "Average waits are likely to shorten. Additional loss reduction depends on whether the extra work is delivered within the critical window."),
                    ("减损将明显改善，高峰排队也会随平均等待同步缓解。",
                     "Loss reduction will improve substantially, and peak queues will ease as much as average waits."),
                    ("运力增加主要通过鼓励农户自购农机来增强防灾能力。",
                     "Additional capacity builds protection mainly by encouraging farms to buy their own equipment.")],
        "feedback": ("论文 E4 在校准灾害情景下发现，服务券在所比较政策中的单位财政支出减损收益最高。加运力主要缩短平均等待，额外减损较小，高峰等待的变化尚不明确。E5 也显示，扩容幅度与减损收益并非简单的递增关系。运行课堂案例后，请比较等待时间、减损率和财政支出，判断新增支出是否值得。",
                     "Under calibrated hazards, E4 finds that vouchers deliver the highest estimated mitigation gain per unit of public spending among the policies compared. Adding capacity mainly shortens average waits, with a modest mitigation gain and an uncertain change in peak waits. E5 finds that more capacity does not consistently yield greater mitigation. Use the classroom results to compare waiting time, mitigation and spending, then judge whether the extra cost is justified."),
        "metrics": ("mean_wait_days", "mitigation_rate", "effective_use_rate", "fiscal_cumulative"),
        "answer": 0,
        "shock": "D2",
    },
    "reliability": {
        "name": ("案例二：复合灾害与技术可用性", "Case 2: Compound hazards and technology availability"),
        "brief": ("高温干旱发生时，农场对灌溉与监测的需求上升，电力和通信却同时中断。部分农户此前已经采用智慧农业技术。",
                  "During a heat–drought event, farms need irrigation and monitoring more urgently, while power and communications are disrupted. Some farms have already adopted smart agricultural technologies."),
        "prompt": ("即使农户已经采用智慧农业，为什么复合高温干旱仍可能造成更大的损失和更慢的恢复？",
                   "Why can compound heat and drought still cause larger losses and slower recovery on farms that have adopted smart agriculture?"),
        "choices": [("灾害造成的损失主要取决于设备购置规模，电力和通信中断的影响较小。",
                     "Losses depend mainly on how much equipment farms have purchased, with little effect from power or communications outages."),
                    ("灾害既损害作物，也会让灌溉、监测和部分农机服务在最需要时难以运转。",
                     "The hazard damages crops and also disrupts irrigation, monitoring and some machinery services when farms need them most."),
                    ("高温干旱主要增加短期损失，连续冲击对恢复速度的影响较小。",
                     "Heat and drought mainly increase immediate losses, and successive shocks have little effect on recovery time.")],
        "feedback": ("论文 E3 中，复合高温干旱造成的收入降幅最大，但技术避免损失的比例低于洪涝情景。连续两次复合冲击还延长了恢复时间，累计损失近乎翻倍。本课堂案例比较一次复合冲击下的两种技术可用性。请查看第 2 季的减损率和损失率，解释维持服务运转能保护哪些生产环节。",
                     "In E3, compound heat and drought produces the largest income drop, while the share of damage avoided by technology is lower than under flooding. Two consecutive compound events also extend recovery and nearly double cumulative losses. This classroom case compares two levels of technology availability during a single compound event. Use season 2 mitigation and loss rates to explain which farm operations benefit from keeping services running."),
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
