"""Streamlit Community Cloud entry point for the Sichuan decision platform."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "webapp")]

import contract_cache
import runner
from classroom_questions import CONCEPTS, LESSONS
from platform_labels import COUNTY_EN, FIELD_EN, FIELD_HELP, METRIC_EN, OPTION_EN
from platform_roles import ROLES, classroom_preference, decision_spec, lesson_spec
from schema import build_schema


@st.cache_data
def load_schema():
    return build_schema()


@st.cache_resource
def load_cache():
    return contract_cache.install()


SCHEMA = load_schema()
PRESETS = {item["key"]: item for item in SCHEMA["presets"]}
PACKAGES = {key: item["instruments"] for key, item in PRESETS.items()}
SHOCKS = {item["id"]: item for item in SCHEMA["shocks"]}
T3 = next(item for item in SCHEMA["technologies"] if item["id"] == "T3")
LATEST_REFERENCE = ROOT / "outputs" / "supplement_refresh_20261007" / "pooled_policy.csv"
LEGACY_REFERENCE = ROOT / "outputs" / "replication_audit" / "mc_pooled.csv"
DEFAULT_SEED = int(SCHEMA["default_seed"])
LANGUAGE = st.session_state.get("language", "zh")

st.set_page_config(
    page_title="四川智慧农业决策平台 · Sichuan Smart Agriculture",
    page_icon="🌾", layout="wide",
)


def tr(zh, en):
    return zh if LANGUAGE == "zh" else en


def localized(pair):
    return tr(*pair)


def title(item):
    return f"{item['id']} · {tr(item['name_zh'], item['name_en'])}"


def preset_label(key):
    item = PRESETS[key]
    return tr(item["label"], item["label_en"])


def metric_label(key):
    return tr(SCHEMA["metrics"].get(key, key), METRIC_EN.get(key, key))


def field_label(field):
    key = field["key"].split(".")[-1]
    return tr(field["label"], FIELD_EN.get(key, key))


def preserve_widgets():
    # Streamlit drops widget keys on a rerun where their workspace is hidden.
    # Keep drafts when users move between their role and the teaching workspace.
    for key in list(st.session_state):
        if key.startswith(("control:", "lesson:")):
            st.session_state[key] = st.session_state[key]


def number_or_choice(field, key):
    default = field["default"]
    field_key = field["key"].split(".")[-1]
    help_text = FIELD_HELP.get(field_key, (field.get("help", ""), ""))
    kwargs = {"key": key, "help": localized(help_text) or None}
    if key not in st.session_state:
        st.session_state[key] = default
    if field["type"] == "bool":
        return st.checkbox(field_label(field), **kwargs)
    if field["type"] == "select":
        options = {item["value"]: item["label"] for item in field["options"]}
        return st.selectbox(field_label(field), list(options), **kwargs,
                            format_func=lambda value: tr(options[value], OPTION_EN.get(value, str(value))))
    bounds = (default, field["min"], field["max"], field["step"])
    cast = int if all(type(v) is int for v in bounds) else float
    return st.number_input(field_label(field), min_value=cast(field["min"]),
                           max_value=cast(field["max"]), step=cast(field["step"]), **kwargs)


def edit_fields(fields, prefix):
    """Return changed model inputs only, preserving calibrated defaults."""
    out = {}
    columns = st.columns(2)
    for index, field in enumerate(fields):
        with columns[index % 2]:
            value = number_or_choice(field, f"control:{prefix}:{field['key']}")
        if value != field["default"]:
            out[field["key"].split(".")[-1]] = value
    return out


def run_setup(role):
    prefix = f"control:{role}:setup:"
    fields = SCHEMA["population"]["fields"]
    sizes = edit_fields(fields if role == "research" else fields[:2], prefix)
    seasons = int(sizes.get("seasons", fields[1]["default"]))
    options = [(season, shock) for season in range(1, seasons + 1) for shock in SHOCKS]
    event_key = prefix + "events"
    selected = st.session_state.get(event_key, [])
    valid = [event for event in selected if event in options]
    if selected != valid:
        st.session_state[event_key] = valid
    events = st.multiselect(
        tr("指定灾害季节（可选）", "Scheduled hazards (optional)"), options, key=event_key,
        format_func=lambda event: tr(f"第 {event[0]} 季 · {title(SHOCKS[event[1]])}",
                                     f"Season {event[0]} · {title(SHOCKS[event[1]])}"),
        help=tr("指定季节使用所选冲击，其余季节按该情景的灾害概率抽样。",
                "Assigned hazards apply in the selected seasons. Other seasons use the scenario’s hazard probabilities."),
    )
    forced = {}
    for season, shock in events:
        forced.setdefault(season, []).append(shock)
    col1, col2 = st.columns(2)
    with col1:
        seed = st.number_input(tr("随机种子", "Random seed"), 1, 99_999_999, DEFAULT_SEED,
                               key=prefix + "seed")
    with col2:
        reps = st.number_input(tr("配对重复次数", "Paired replications"), 1, 10, 3, key=prefix + "reps")
    compare = True
    if role == "research":
        compare = st.checkbox(tr("同时运行基准情景", "Run a paired baseline"), value=True, key=prefix + "pair")
    return {"overrides": {"population": sizes}, "instruments": {}, "forced_shocks": forced,
            "seed": int(seed), "replicates": int(reps), "compare_baseline": compare}


def advanced_controls(spec):
    overrides = spec["overrides"]
    policy_tab, hazard_tab, tech_tab, farmer_tab = st.tabs([
        tr("政策工具", "Policy instruments"), tr("灾害参数", "Hazard parameters"),
        tr("技术参数", "Technology parameters"), tr("农户与契约", "Farms and contracts"),
    ])
    with policy_tab:
        key = st.selectbox(tr("载入预设", "Load a preset"), list(PRESETS),
                           key="control:research:preset", format_func=preset_label)
        # Separate widget keys per preset preserve each customised policy draft.
        defaults = PACKAGES[key]
        for item in SCHEMA["instruments"]:
            ident = item["id"]
            with st.expander(title(item)):
                enabled = st.checkbox(tr("启用", "Enable"), value=ident in defaults,
                                      key=f"control:research:{key}:{ident}:on")
                values = defaults.get(ident, {})
                if enabled:
                    fields = [dict(field, default=values.get(field["key"], field["default"]))
                              for field in item["variables"]]
                    spec["instruments"][ident] = values | edit_fields(fields, f"research:{key}:{ident}")
    with hazard_tab:
        overrides["shocks"] = {}
        for item in SHOCKS.values():
            with st.expander(title(item)):
                changes = edit_fields(item["fields"], "research:hazards")
                if changes:
                    overrides["shocks"][item["id"]] = changes
    with tech_tab:
        overrides["technologies"] = {}
        for item in SCHEMA["technologies"]:
            with st.expander(title(item)):
                changes = edit_fields(item["fields"], "research:technologies")
                if changes:
                    overrides["technologies"][item["id"]] = changes
    with farmer_tab:
        population = SCHEMA["population"]
        with st.expander(tr("风险态度与契约", "Risk attitudes and contracts")):
            overrides["risk"] = edit_fields(population["risk"], "research:risk")
            overrides["behaviour"] = edit_fields(population["behaviour"], "research:behaviour")
        st.caption(tr("调整县域农户数会以六县合计作为总样本。其他县域修改保留上方设定的样本规模。",
                      "Editing county farmer counts sets the sample to their sum. Other county edits retain the selected sample size."))
        overrides["counties"] = {}
        for county in population["counties"]:
            with st.expander(f"{county['id']} · {tr(county['label'], COUNTY_EN[county['id']])}"):
                changes = edit_fields(county["fields"], "research:counties")
                if changes:
                    overrides["counties"][county["id"]] = changes


def run_model(spec):
    population = spec["overrides"].get("population", {})
    counties = spec["overrides"].get("counties", {})
    n = population.get("n_farmers", SCHEMA["population"]["fields"][0]["default"])
    if any("n_farmers" in fields for fields in counties.values()):
        n = sum(counties.get(c["id"], {}).get("n_farmers", c["fields"][0]["default"])
                for c in SCHEMA["population"]["counties"])
    seasons = population.get("seasons", SCHEMA["population"]["fields"][1]["default"])
    reps = spec["replicates"]
    if n < 1 or n * seasons * reps > 180_000:
        st.error(tr("样本规模超出可运行范围。请检查农户数、季数和重复次数。",
                    "Simulation size is out of range. Check the farm count, seasons and replications."))
        return None

    progress_bar = st.progress(0.02, text=tr("准备配置", "Preparing configuration"))
    cache = load_cache()
    workdir = runner.temp_workdir()
    try:
        cfg = runner.build_config_dir(spec["overrides"], workdir / "scenario")
        baseline = comparison = None
        arms = 2 if spec["compare_baseline"] else 1
        completed = 0

        def progress(tag, i, total):
            nonlocal completed
            completed += 1
            progress_bar.progress(0.05 + 0.9 * completed / (reps * arms),
                                  text=tr(f"{tag} · 第 {i}/{total} 次", f"{tag} · Replication {i}/{total}"))

        seed, forced = spec["seed"], spec["forced_shocks"]
        scenario = runner.run_scenario(cfg, spec["instruments"], seed, reps, forced,
                                       progress, tr("试验情景", "Scenario"))
        if spec["compare_baseline"]:
            base_overrides = spec.get("baseline_overrides", spec["overrides"])
            if base_overrides != spec["overrides"]:
                cfg = runner.build_config_dir(base_overrides, workdir / "comparator")
            baseline = runner.run_scenario(cfg, spec.get("baseline_instruments", {}), seed, reps, forced,
                                           progress, tr("对照情景", "Comparator"))
            comparison = runner.compare(scenario, baseline)
        cache.save()
        progress_bar.progress(1.0, text=tr("仿真完成", "Simulation complete"))
        return {"policy": scenario, "baseline": baseline, "comparison": comparison, "spec": spec}
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


RATE_METRICS = {"mitigation_rate", "effective_use_rate", "mean_loss_fraction", "exit_rate",
                "adopt_T1", "adopt_T2", "adopt_T3", "service_T3"}
MONEY_METRICS = {"mean_income", "income_p10", "fiscal_cumulative", "fiscal_spend"}


def format_value(value, metric, *, change=False):
    if value is None:
        return "—"
    sign = "+" if change else ""
    if metric in RATE_METRICS:
        if change:
            return tr(f"{100 * value:+.2f} 个百分点", f"{100 * value:+.2f} pp")
        return f"{value:.2%}"
    if metric in MONEY_METRICS:
        return f"{value:{sign},.0f} CNY"
    return f"{value:{sign},.3f}"


def render_results(result, metrics, scope, labels):
    st.subheader(tr("情景比较", "Scenario comparison"))
    spec = result["spec"]
    st.caption(tr(f"随机种子 {spec['seed']} · {spec['replicates']} 次重复 · 模拟值",
                  f"Seed {spec['seed']} · {spec['replicates']} replications · simulated values"))
    scenario, baseline = map(localized, labels)
    policy = result["policy"]
    comparison = result["comparison"] or {}
    for col, metric in zip(st.columns(len(metrics)), metrics):
        with col:
            item = comparison.get(metric, {})
            st.metric(metric_label(metric), format_value(policy["summary"].get(metric, {}).get("mean"), metric),
                      delta=format_value(item["diff"], metric, change=True) if item else None,
                      delta_color="off")
            if item and item["half95"] is None:
                st.caption(tr("单次运行，无法估计区间", "One run. Interval unavailable."))
            elif item and not item["distinguishable"]:
                st.caption(tr("配对 95% 区间包含零", "Paired 95% interval includes zero"))
    rows = []
    for metric, summary in policy["summary"].items():
        if summary["mean"] is None:
            continue
        item = comparison.get(metric, {})
        half = item.get("half95")
        row = {tr("指标", "Metric"): metric_label(metric),
               scenario: format_value(summary["mean"], metric)}
        if spec["compare_baseline"]:
            row.update({
                baseline: format_value(item.get("baseline"), metric),
                tr("情景差异", "Difference"): format_value(item.get("diff"), metric, change=True),
                tr("配对 95% 区间", "Paired 95% interval"): "—" if half is None else
                "± " + format_value(half, metric, change=metric in RATE_METRICS).lstrip("+"),
            })
        rows.append(row)

    series = policy["series"]
    base_series = (result["baseline"] or {}).get("series", {})
    available = [key for key in runner.SERIES_KEYS if key in series]
    metric = st.selectbox(tr("逐季图表指标", "Seasonal chart metric"), available,
                          index=available.index(next((k for k in metrics if k in available), available[0])),
                          key=f"control:{scope}:chart", format_func=metric_label)
    season = tr("季节", "Season")
    data = {season: series["season"], scenario: series[metric]}
    if metric in base_series:
        data[baseline] = base_series[metric]
    st.line_chart(pd.DataFrame(data), x=season, y=[key for key in data if key != season],
                  y_label=metric_label(metric))
    with st.expander(tr("查看全部指标和下载", "All metrics and downloads")):
        st.dataframe(rows, hide_index=True, width="stretch")
        data = {"season": series["season"], "shocks": series["shocks"]}
        for arm, values in (("policy", series), ("baseline", base_series)):
            data.update({f"{arm}_{key}": values[key] for key in available if key in values})
        csv = pd.DataFrame(data).to_csv(index=False).encode("utf-8-sig")
        left, right = st.columns(2)
        left.download_button(tr("下载逐季 CSV", "Download seasonal CSV"), csv, "sichuan_results.csv", "text/csv")
        right.download_button(tr("下载复现实验设置", "Download experiment settings"),
                              json.dumps(spec, ensure_ascii=False, indent=2),
                              "sichuan_scenario.json", "application/json")


def submit_and_show(spec, scope, metrics, labels):
    key = f"result:{scope}"
    if st.button(tr("运行仿真比较", "Run simulation"), type="primary", key=f"run:{scope}"):
        st.session_state.pop(key, None)
        try:
            result = run_model(spec)
            if result:
                st.session_state[key] = result, labels
        except Exception:
            st.error(tr("仿真未完成。请调整参数或联系平台维护人员。",
                        "The simulation could not finish. Adjust the inputs or contact the platform maintainer."))
            import logging
            logging.getLogger(__name__).exception("Simulation failed")
    if key in st.session_state:
        result, run_labels = st.session_state[key]
        if result["spec"] != spec:
            st.info(tr("下方显示上次运行。请重新运行以应用本次修改。",
                       "Showing the previous run. Run again to apply the current inputs."))
        render_results(result, metrics, scope, run_labels)
        if result["spec"] == spec:
            return result
    return None


@st.cache_data
def reference_rows():
    if LATEST_REFERENCE.exists():
        data = pd.read_csv(LATEST_REFERENCE).rename(columns={
            "relative_pct": "pooled_rel_pct", "relative_half95": "pooled_rel_half", "n": "pooled_n",
        })
        date = "2026-10"
    elif LEGACY_REFERENCE.exists():
        data = pd.read_csv(LEGACY_REFERENCE)
        date = "2026-09"
    else:
        return [], ""
    return data.sort_values("pooled_rel_pct", ascending=False).to_dict("records"), date


def government_reference():
    rows, date = reference_rows()
    if not rows:
        return
    with st.expander(tr("查看已归档的政策仿真结果", "View archived policy simulation results")):
        st.caption(tr(f"归档批次 {date}。校准冲击下的配对结果，变化以无新增政策的减损率为分母。",
                      f"Archive {date}. Paired results under calibrated shocks. Relative effects use the no-new-policy mitigation rate as the denominator."))
        st.dataframe([{
            tr("政策包", "Package"): preset_label(row["scenario"]),
            tr("减损率相对变化", "Relative change in mitigation"): f"{row['pooled_rel_pct']:+.1f}%",
            tr("95% 区间", "95% interval"): (
                f"[{row['pooled_rel_pct'] - row['pooled_rel_half']:+.1f}%, "
                f"{row['pooled_rel_pct'] + row['pooled_rel_half']:+.1f}%]"),
            tr("配对种子数", "Paired seeds"): int(row["pooled_n"]),
        } for row in rows], hide_index=True, width="stretch")


def scenario_assumptions(role):
    """Return a named hazard and changed assumptions for the paired decision."""
    st.subheader(tr("1. 设置情景假设", "1. Set scenario assumptions"))
    prefix = f"control:{role}:assumptions"
    hazard = st.selectbox(
        tr("选择要调整的灾害", "Hazard to customise"), ["calibrated", *SHOCKS], key=prefix + ":hazard",
        format_func=lambda value: title(SHOCKS[value]) if value in SHOCKS else tr("采用研究校准值", "Use study calibration"),
    )
    if hazard == "calibrated":
        return {}, False
    keys = {
        "annual_probability_prior", "yield_damage_max", "spatial_correlation",
        "action_window_days", "tech_availability_multiplier", "irrigation_offset",
    }
    assumptions = edit_fields(
        [field for field in SHOCKS[hazard]["fields"] if field["key"].split(".")[-1] in keys],
        prefix,
    )
    st.caption(tr("发生概率和最大损失以 0 到 1 输入。最大损失是该类灾害最严重时的产量损失上限。",
                  "Enter event probability and maximum loss on a 0–1 scale. The latter caps yield loss at maximum event severity."))
    compare_default = st.radio(
        tr("对照方案采用什么灾害假设？", "Which hazard assumptions should the comparator use?"),
        (False, True), horizontal=True, key=prefix + ":comparator",
        format_func=lambda value: tr("研究校准值", "Study calibration") if value
        else tr("与试验情景相同", "Same as the scenario"),
    )
    if compare_default and assumptions:
        st.caption(tr("本次比较同时反映灾害假设及所选措施的变化。比较灾害假设本身时，请保持两组措施一致。",
                      "This comparison reflects changes in hazard assumptions and any selected intervention. Keep the intervention the same to isolate the assumptions."))
    return ({"shocks": {hazard: assumptions}} if assumptions else {}), compare_default


def decision_workspace(role):
    info = ROLES[role]
    st.header(localized(info["name"]))
    st.write(localized(info["question"]))
    assumptions, compare_default = scenario_assumptions(role) if role != "research" else ({}, False)
    with st.expander(tr("样本、灾害与运行设置", "Sample, shocks and run settings")):
        shared = run_setup(role)
    shared["overrides"].update(assumptions)
    if role != "research":
        st.subheader(tr("2. 选择方案并比较结果", "2. Choose and compare scenarios"))

    varied_hazards = compare_default and bool(assumptions)
    labels = (("试验情景", "Scenario"), ("对照情景", "Comparator"))
    if role == "government":
        left, right = st.columns(2)
        with left:
            preset = st.selectbox(tr("拟评估政策包", "Policy package to assess"), list(PRESETS),
                                  index=list(PRESETS).index("voucher"), format_func=preset_label,
                                  key="control:government:preset")
        with right:
            comparator = st.selectbox(tr("对照政策包", "Comparator package"), list(PRESETS),
                                      format_func=preset_label, key="control:government:comparator")
        changes = {"preset": preset, "comparator": comparator}
        labels = ((PRESETS[preset]["label"], PRESETS[preset]["label_en"]),
                  (PRESETS[comparator]["label"], PRESETS[comparator]["label_en"]))
        st.caption(tr("比较减损、支出与低收入农户结果，可查看全部指标中的山区差距和退出率。",
                      "Compare mitigation, spending and outcomes at the lower end of farm income. The full table includes upland gaps and exit rates."))
        government_reference()
        if preset == comparator and not varied_hazards:
            st.info(tr("请更改政策包，或用研究校准值作为灾害假设的对照。",
                       "Choose a different policy package or compare your hazard assumptions with the study calibration."))
            return
    elif role in ("farmer", "provider"):
        st.markdown(f"**{title(T3)}**")
        keys = {"service_price_per_mu", "capex_own_per_unit"} if role == "farmer" else {
            "service_price_per_mu", "capacity_mu_per_unit_per_day",
        }
        changes = edit_fields([field for field in T3["fields"] if field["key"].split(".")[-1] in keys], role)
        st.caption(tr("结果为代表性农户群体的模拟值。可在逐季图表中比较服务模式占比与交付努力。",
                      "Results describe a representative farm population. Use the seasonal chart to compare service-mode uptake and delivered effort."))
    elif role == "cooperative":
        values = SCHEMA["cooperative"]
        changes = edit_fields([
            {"key": "access_discount", "label": "成员服务获取成本折减比例",
             "default": float(values["access_discount"]), "min": 0.0, "max": 1.0, "step": 0.01, "type": "number"},
            {"key": "literacy_bonus", "label": "成员数字素养提升",
             "default": float(values["literacy_bonus"]), "min": 0.0, "max": 1.0, "step": 0.01, "type": "number"},
        ], role)
    else:
        advanced_controls(shared)
        labels = (("试验情景", "Scenario"), ("无新增政策", "No new policy"))
        submit_and_show(shared, role, info["metrics"], labels)
        return
    if role != "government" and not changes and not varied_hazards:
        st.info(tr("请更改一项角色参数，或用研究校准值作为灾害假设的对照。",
                   "Change a role parameter or compare your hazard assumptions with the study calibration."))
        if f"result:{role}" not in st.session_state:
            return
    if varied_hazards:
        labels = ((labels[0][0] + "（输入假设）", labels[0][1] + " (custom assumptions)"),
                  (labels[1][0] + "（校准假设）", labels[1][1] + " (study calibration)"))
    spec = decision_spec(role, shared, changes, PACKAGES, compare_default=varied_hazards)
    submit_and_show(spec, role, info["metrics"], labels)


def teaching_workspace():
    st.header(tr("课堂实验", "Teaching lab"))
    st.subheader(tr("1. 管理概念", "1. Management concepts"))
    st.write(tr("模型把农户和服务商的决策、灾时作业和政府支持联系起来。先选一个概念，看看它如何影响韧性。",
                "The model links farm and provider decisions, service delivery during hazards, and public support. Start with a concept and see how it affects resilience."))
    for index, (name, description) in enumerate(CONCEPTS):
        with st.expander(localized(name), expanded=index == 0):
            st.write(localized(description))

    st.subheader(tr("2. 作出管理决策", "2. Make a management decision"))
    case = st.selectbox(tr("教学案例", "Classroom case"), list(LESSONS), key="lesson:case",
                        format_func=lambda key: localized(LESSONS[key]["name"]))
    lesson = LESSONS[case]
    st.write(localized(lesson["brief"]))
    default = next(field["default"] for field in SHOCKS["D3"]["fields"]
                   if field["key"] == "D3.tech_availability_multiplier")
    value = None
    repeat = False
    if case == "voucher":
        value = st.select_slider(
            tr("服务券基础上，每年新增的运力覆盖率", "Annual capacity coverage added on top of vouchers"),
            options=(0.025, 0.05, 0.1), value=0.05,
            format_func=lambda v: tr(f"+{v * 100:g} 个百分点", f"+{v * 100:g} pp"),
            key="lesson:voucher:value",
        )
        labels = (("服务券＋运力", "Vouchers + capacity"), ("仅服务券", "Vouchers only"))
    elif case == "reliability":
        value = st.select_slider(
            tr("改进后的灾时技术可用性乘数", "Improved technology availability multiplier during the hazard"),
            options=tuple(sorted({round(default + (1 - default) * x, 2) for x in (0.25, 0.5, 0.75, 1)})),
            format_func=lambda v: f"{v:.0%}", key="lesson:reliability:value",
        )
        repeat = st.checkbox(tr("第 3 季再发生一次复合冲击", "Add a second compound event in season 3"),
                             key="lesson:reliability:repeat")
        labels = (("提高可用性", "Improved availability"), ("默认灾时可用性", "Default hazard availability"))
        st.caption(tr("改进可用性表示模拟技术能继续运转的程度。具体备用电力或通信措施的成本需另行估算。",
                      "Improved availability represents how much technology can remain operational. Estimate the costs of specific backup power or communications measures separately."))
    elif case == "monitoring":
        standard = float(SCHEMA["t3_verifiability"])
        value = st.select_slider(
            tr("改进后的 T3 作业可核查概率", "Improved probability of verifying T3 work"),
            options=tuple(sorted({round(standard + (1 - standard) * x, 2) for x in (0.25, 0.5, 0.75, 1)})),
            format_func=lambda v: f"{v:.0%}", key="lesson:monitoring:value",
        )
        labels = (("改进核查", "Improved verification"), ("现有核查", "Current verification"))
        st.caption(tr(f"现有核查参数为 {standard:.0%}。核查措施的执行成本需另行估算。",
                      f"The current verification parameter is {standard:.0%}. Estimate implementation costs separately."))
    else:
        labels = (("按亩服务券", "Service vouchers"), ("设备购置补贴", "Equipment purchase subsidy"))

    metric = st.selectbox(tr("优先决策目标", "Primary decision objective"), list(lesson["objectives"]),
                          format_func=metric_label, key=f"lesson:{case}:objective")
    st.caption(tr(f"比较方案：{localized(labels[0])} 与 {localized(labels[1])}。",
                  f"Compare {localized(labels[0])} with {localized(labels[1])}."))
    answer = None
    if "prompt" in lesson:
        answer = st.radio(localized(lesson["prompt"]), range(len(lesson["choices"])), index=None,
                          key=f"lesson:{case}:answer", format_func=lambda i: localized(lesson["choices"][i]))
    else:
        st.radio(tr("你预计哪个方案更能达到所选目标？", "Which option do you predict will do better on your chosen objective?"),
                 (0, 1, 2), index=None, key=f"lesson:{case}:prediction",
                 format_func=lambda i: localized(labels[i]) if i < 2 else tr("预计接近", "Expect similar outcomes"))

    st.subheader(tr("3. 运行模拟并比较", "3. Simulate and compare"))
    with st.expander(tr("课堂仿真设置", "Classroom simulation settings")):
        st.caption(tr("100 户、4 季、3 次配对重复。指定冲击在第 2 季发生。",
                      "100 farms, four seasons and three paired replications. The designated shock occurs in season 2."))
        st.caption(title(SHOCKS[lesson["shock"]]))
    spec = lesson_spec(case, DEFAULT_SEED, PACKAGES, default, value, repeat)
    result = submit_and_show(spec, f"lesson:{case}", lesson["metrics"], labels)
    if result is None:
        return

    st.subheader(tr("4. 解释结果并作出建议", "4. Interpret and recommend"))
    comparison = result["comparison"] or {}
    direction = lesson["objectives"][metric]
    preferred = classroom_preference(comparison, metric, direction)
    goal = metric_label(metric)
    if preferred is None:
        st.info(tr(f"以「{goal}」为目标，本次课堂运行的结果不足以判定哪个方案更优。请结合其他指标讨论取舍。",
                   f"For {goal}, the classroom run does not resolve which option performs better. Discuss trade-offs using the other outcomes."))
    else:
        label = localized(labels[preferred])
        st.success(tr(f"只按「{goal}」判断，本次模拟支持「{label}」。再检查其他指标是否支持同一决策。",
                      f"On {goal} alone, this simulation favours {label}. Check whether the other outcomes support the same decision."))
    if answer is not None:
        st.caption(tr("你的判断与论文所述机制一致。" if answer == lesson["answer"] else "请结合结果重新考虑你的判断。",
                      "Your prediction matches the mechanism in the paper." if answer == lesson["answer"]
                      else "Revisit your prediction in light of the results."))
    st.write(localized(lesson["feedback"]))


preserve_widgets()
with st.sidebar:
    st.selectbox("语言 / Language", ("zh", "en"), key="language",
                 format_func=lambda language: {"zh": "简体中文", "en": "English"}[language])
    mode = st.radio(tr("工作空间", "Workspace"), ("decision", "teaching"), key="workspace",
                    format_func=lambda key: {"decision": tr("决策工作台", "Decision workspace"),
                                             "teaching": tr("教学实验", "Teaching lab")}[key])
    if mode == "decision":
        role = st.selectbox(tr("决策视角", "Decision perspective"), list(ROLES), key="control:role",
                            format_func=lambda key: localized(ROLES[key]["name"]))
    st.caption(tr(f"模型版本 {SCHEMA['model_version']}", f"Model version {SCHEMA['model_version']}"))
    if st.button(tr("重置本工作台", "Reset this workspace")):
        prefix = f"control:{role}:" if mode == "decision" else "lesson:"
        for key in list(st.session_state):
            if key.startswith((prefix, "result:lesson:" if mode == "teaching" else f"result:{role}")):
                st.session_state.pop(key)
        st.rerun()

st.title(tr("四川智慧农业决策平台", "Sichuan Smart Agriculture Decision Platform"))
st.caption(tr("基于契约、主体仿真与系统动力学的农户韧性情景实验",
              "Farm resilience scenarios using contracts, agent-based modelling and system dynamics"))
with st.expander(tr("模型与指标说明", "Model and metric guide")):
    st.write(tr("平台输出是在设定参数和灾害条件下的模拟结果。成对情景共享随机种子。减损率表示模型内避免的潜在损失占比，百分比指标的差值用百分点表示。",
                "Outputs are conditional simulations. Paired scenarios share random seeds. The mitigation rate is the modelled share of potential losses avoided. Differences between rates are expressed in percentage points."))
if mode == "decision":
    decision_workspace(role)
else:
    teaching_workspace()
