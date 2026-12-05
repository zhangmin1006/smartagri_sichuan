# Sichuan Smart Agriculture: adoption, effort, resilience and policy

An ABM + SD model of smart-agriculture technology adoption in Sichuan, whose
decision core is the risk-averse principal–agent model of **Guo, Parlar &
Zhang (2025)**, *Optimal Effort Under Managerial Supervision with Risk-Averse
Participants* — plus a program that collects the evidence needed to scope and
calibrate it.

Risk attitude is the organising agent attribute: every farmer and every
service provider carries a power-utility coefficient, and the **pair**
determines the contract form, the effort level, and ultimately the loss the
farmer suffers when a shock arrives.

---

## Quick start

**September 2026 interview calibration (v0.3.0):** the default T1 platform fee
now uses the locally reported 7 CNY/mu/year proxy. Interview-informed settlement
and regional reliability assumptions are available as
explicit sensitivity profiles. See [the calibration note](docs/04_interview_calibration.md)
and `outputs/interview_calibration/`. Earlier numerical results below and in
other output folders remain historical; the interview profiles are conditional
scenarios, not statistically fitted estimates.

**Second interview pass (v0.4.0):** a re-reading of the same five records
recalibrates T3's labour saving from 22 to 52 CNY/mu on I2 P122 (manual
spraying covers 2-3 mu per person-day, not the 5-8 previously assumed),
corroborates the 300 mu/unit/day drone capacity against three independent
field reports, and adds two optional mechanisms that four of the five records
describe and the model had no representation of: the **disclosure cost of
being monitored**, which makes supervision a trade-off inside the
participation constraint rather than a free gain, and **demand-driven
provider entry above a local viability floor**, which closes the reinforcing
capacity loop and supplies its thin-market failure mode. Both are off unless
a profile switches them on. A new suite validates the model against nine
interview-derived patterns that were never fitted. See
[the evidence and validation note](docs/05_interview_evidence_and_validation.md).

**v0.4.1** then fixed the two failures that suite found. The queue was
saturated in every season and the hills emptied out, and these turned out to
be largely the same defect: at a 20-day wait the queue term dominates a
farmer's access cost, which priced small remote holdings out of the market.
Three causes, all repaired — capacity was allocated to providers by *random*
fleet weights (a third of it idle beside providers capped at a 30-day queue),
the baseline fleet decayed to half over the run with nothing replacing it, and
the coverage ratio had no source. Validation goes from **20 pass / 6 fail** to
**34 pass / 1 fail**; the one remaining failure is the deliberately pessimistic
`interview_high` stress corner, left untuned on purpose.

Single-mechanism ablations, 10 paired seeds (§5 of that note), regenerated
against v0.4.1:

| Effect isolated | adopt T3 | mean wait, days | same in v0.4.0 |
|---|---:|---:|---:|
| demand-driven provider entry | +0.012 | −1.62 | −3.59 |
| disclosure cost of being monitored | −0.036 | −0.58 | −2.50 |
| T3 labour recalibration, 22 → 52 | **+0.134** | — | +0.084 |
| 7 CNY/mu/year fee anchor alone | +0.003 | — | +0.001 |

The last column is the point. Endogenous entry looked worth 3.6 days of wait
against the broken baseline and is worth 1.6 against the repaired one — a
broken baseline inflates everything measured against it, which is the same
reason the capacity-policy results had to be regenerated. Meanwhile the fee
anchor that was the headline of the first interview pass moves almost nothing,
while the labour-productivity correction taken from a single sentence
(I2 P122) raises T3 adoption by 48% and is the largest parameter effect either
pass has produced.

**v0.4.9** closed a class of defect rather than a defect. The v0.4.7 audit had
found four provider risk-attitude covariates that no code read; that suggested
checking every key in all five config files against the source for a reader.
Six more were declared and never read:

| Key | Status before v0.4.9 |
|---|---|
| `failure_rate_annual`, `repair_delay_days_prior` | equipment never broke, and nothing was ever repaired |
| `requires_water_source` | the gate was hardcoded to `tech == "T2"` |
| `congestion_sensitive` | the queue was hardcoded to `("T2","T3")` |
| `mountain_allocation_share` | P3's own `equity_flag: depends_on_allocation` described a lever that did nothing |
| `false_alarm_penalty` | P5 bought warning lead time at no cost in precision |

A declared-but-unread key is worse than a missing one, because a declared key
is a claim, and three rounds of documentation had cited these files as the
specification.

The two failure keys name a mechanism the interviews describe from three
separate sites — I3 P18/P152 on heat, humidity and ammonia corrosion ageing
equipment so that data capture becomes intermittent and nobody maintains it
afterwards, I3 P152 on equipment that works when installed and breaks after a
period, I4 P30 on a third-party repair response that lags exactly when the
season is busiest. Equipment now breaks, worse on hill terrain (14.55% against
11.09% on plains) and with repairs 1.58× longer at the peak, and the downtime
multiplies realised mitigation rather than penalising adoption directly.

`false_alarm_penalty` was the sharpest, because its absence flattered a policy
instrument in the direction every interview contradicts: I3 P40, I3 P67 and
I4 P23 all say precision, not timeliness, is the binding limit. Making it live
then exposed a second defect underneath. The only thing the model called a
false alarm was a *realised* flood whose warning arrived under 0.6 days ahead
— and D2 draws its lead uniformly from [0.5, 3.0], so that catches 4% of
events with the instrument off and **exactly zero** with P5's default 0.5-day
gain applied. *The one instrument carrying a false-alarm cost was the one
instrument guaranteed never to pay it.* The canonical case — a warning in a
season where nothing then happened — sat behind an early return besides. Both
are fixed; T1-user trust now runs 0.5386, 0.5231, 0.5040 as the penalty goes
0, 0.05, 0.20.

Writing the regression test found a seventh, of a different kind. D2 lists
`flowering` among its `crop_stages_at_risk`; `stage_vulnerability` had no entry
for it; `damage_fraction` defaulted a missing stage to 1.0, the top of the
declared range. A quarter of all flood events had silently been taking the most
damaging value in the table. The value is defensible — rice flowering is the
most water- and heat-sensitive stage there is — but it was undeclared, and a
default that sits at the top of the range biases damage upward wherever a name
is missing. It is declared now and the lookup raises instead of defaulting.

The audit itself is now a test (`tests/test_no_unread_configuration.py`): every
config key must have a reader in `src/`, or sit on an exemption list with its
reason. Five keys are knowingly descriptive and say so.

Two of the newly-live levers turned out to be worth more as findings than as
features. `mountain_allocation_share` works — with fleet mobility switched off
it raises the upland share of capacity in 12 of 12 paired seeds — but at the
configured `capacity_mobility: 0.60` the effect is about half the seed standard
deviation. The reason is structural: mobility re-points 60% of the fleet at
recent demand every season, and demand is on the plains. Mobility pulls roughly
**17 points of fleet share off the uplands; the instrument at maximum setting
moves about 4 back.** That is the fleet behaviour I2 P165 describes, and it
says something specific about P3 — *you cannot fix a spatial access problem by
siting capacity if the capacity drives away.* Its `equity_flag:
depends_on_allocation` is only conditionally true; without an anchoring
condition most of the tilt is arbitraged back within a season.

And equipment failure, once correctly scoped to kit farmers actually hold,
reaches only 0.4% of held bundles — because nobody in the population owns T2
and T3 is bought as a service by all but the largest holdings. The interview
accounts of abandoned demonstration installations (I3 P164, I3 P200) concern
publicly funded assets, which this farmer-side channel does not represent; the
model carries no public-capital abandonment mechanism.


**v0.4.2** removed a circularity in that fix. v0.4.1 raised capacity until the
mean wait fell inside validation target V4's band — but V4 *is* a bound on
waiting days, so the same interview statement was doing the calibrating and
the validating. It also passed for the wrong reason: every season used
`critical_window_months[0]`, so the model had no slack season and could only
satisfy a bound on a season-average by being uniformly mediocre. Three
changes:

- **seasonal operational intensity** — the main season needs a bought
  operation on all of a farm's area, the small season 0.45 of it, so the
  peak/slack alternation I2 P165 describes is structural. Peak seasons now
  wait 6.6 days, slack seasons 2.1. Hazard is deliberately *not* made
  seasonal: annual shock probability is converted per-season assuming every
  season is in-window, so a spring month for the small season would halve
  realised shock frequency;
- **capacity calibrated on service fulfilment**, not waiting time — plains
  peak fulfilment targeted at 0.94 (I2 P19/P135 mechanisation) and achieved
  at 0.943. Waiting time is now an out-of-sample prediction, so V4 is a real
  test again. The two rules disagree (wait-days gave 0.80, fulfilment gives
  0.88), which is the circularity made visible;
- **a ranking-robustness sweep** over the two weakest parameters.

```bash
cd src
python -m evidence.interview_validation --reps 10 --farmers 150 --seasons 12
python -m smartagri.capacity_sensitivity --reps 3
```

Sweeping coverage against slack intensity, 12 grid points, run under BOTH the
bare default specification and the central interview profile:

| `interview_central` | v0.4.2 | v0.4.9 | v0.5.0 | **v0.5.1** |
|---|---:|---:|---:|---:|
| minimum Spearman vs the calibrated point | 0.617 | 0.833 | 0.667 | **0.683** |
| top-2 scenario set unchanged | 8 of 12 | 3 of 12 | 6 of 12 | **7 of 12** |
| grid points won by a voucher-containing package | 12 of 12 | 12 of 12 | 12 of 12 | **12 of 12** |
| gain over baseline | 12–33% | 15–33% | 12–33% | **17–39%** |

**Quote the ordering, not the magnitude, and use Spearman rather than the
top-2 set.** The two robustness measures moved in opposite directions in
v0.4.9, and the disagreement is informative about the measures rather than
about the policy. Rank correlation against the calibrated point ROSE — the
minimum over the whole grid is now 0.833, so the full ordering is markedly
more stable than it was. The top-2 set-equality count FELL, to 3 of 12, and
all three surviving points are the three at the reference coverage of 1.18.

Those are consistent once you look at what each measures. The winner is very
stable: `integrated` takes 10 of 12 grid points and `voucher_plus_capacity`
the other 2, so a voucher-containing package wins at all twelve, as in v0.4.2.
What moves is second place. Top-2 set equality is a knife-edge discrete test
that a noisy runner-up flips, while Spearman uses the whole ordering — so the
higher-information measure improved and the brittle one degraded. Spearman is
the one to quote.

Gains run 11.9% to 32.8% across the grid, so the magnitude remains unquotable.

**v0.5.0 degraded this, and the degradation is a real cost of closing the SD
feedback loops.** Two of the four SD stocks had no feedback path into the ABM
until v0.5.0 -- they could be pinned at either extreme for twelve seasons with
bit-identical ABM output. Coupling them makes the model more dynamically
coupled and therefore more path-dependent, and minimum Spearman fell from 0.833
to 0.667. The top-2 count rose from 3 to 6 of 12, but that measure is a
knife-edge and Spearman is the one to quote. The headline claim is unaffected:
every one of the twelve grid points is still won by a voucher-containing
package.

v0.5.1 recovered a little of what v0.5.0 cost -- minimum Spearman 0.667 to
0.683, top-2 6 to 7 of 12 -- after a fourth declared-but-dead mechanism was
found and implemented. `Cooperative` had carried `access_discount: 0.45` and
`literacy_bonus: 0.08` since it was written, under a header reading
"lowers access cost and raises literacy for members", and nothing read either;
`coop_member` appeared nowhere in agents.py at all, so membership touched no
agent decision. Neither figure recovers v0.4.9's 0.833, and the honest reading
is that closing feedback loops trades ranking robustness for structural
correctness.

**v0.5.2** removed the infrastructure maintenance-funding sensitivity rule at
the model owner's request, together with its validation target (V8), its
ablation profile, its test and every documentation citation for it. It lived
only in the interview profiles, so the default model is untouched: the headline
RQ3 table and the integrity audit reproduce v0.5.1 bit for bit. Validation is
now **28 pass, 1 fail, 1 indeterminate**, the one change being V8's rows. On
`interview_central` the ranking sweep's minimum Spearman rose from 0.683 to
**0.800**, and all twelve grid points are still won by a voucher-containing
package. The re-audit also found two older defects that were presenting false
information: the training scenario was labelled "Training plus maintenance
guarantee" when no guarantee was ever modelled (now "Training plus skills
follow-up"), and the Word report printed validation target V7 as failing where
the scorecard scores it indeterminate.

**Round 9** audited the deliverable rather than the model, and found it had
been misinforming its reader. The Word report's robustness table read an older
**default-specification** sweep instead of the `interview_central` sweep this
README reports, so it showed non-voucher winners and concluded the ranking was
not robust. **17 of 21 paragraph locators** cited for mechanisms added since
v0.4.9 pointed one paragraph early, having been read off scripts that counted
from zero; all are corrected against the evidence ledger and pinned by
`tests/test_citation_locators.py`. The report's mechanism table and the ledger
both omitted five interview-grounded mechanisms, several prose figures
contradicted the tables beside them (they are now computed from the output
files), and three different version numbers were in circulation (now one:
0.5.2). 111 tests pass; model behaviour is unchanged.

**Round 10** reran every output producer from scratch and regenerated all six
Word deliverables from the new files. Model behaviour did not change, and the
RQ3 table reproduces round 9 exactly; what changed is that the outputs, the
audits and the documents now describe the same version. Four things surfaced,
all of them stale artefacts rather than model defects:

- the **technical validation suite had not been run since 27 August** and failed
  when rerun. Its "no capacity" extreme test pooled service-mode and
  own-equipment effort, and operating entities — added in v0.4.3-0.4.5 — now own
  drones, so one owner at effort 0.25 held the pooled mean at 0.246 while every
  service user delivered exactly zero. Rescored on service-mode effort:
  **25 of 25 pass**;
- **two sensitivity sweeps explored the wrong neighbourhood**, carrying v0.2
  base values for capacity coverage (0.55 against 1.18 in use) and the T3
  routine benefit (22 against 52). Both are re-centred. *(Round 11 correction: an
  earlier version of this bullet said capacity coverage became the most
  influential parameter at 212.7%. That figure is its effect on waiting time
  from a base of a few days; the audit ranks by the largest change in any
  output, so the small denominator put it first. Ranked on adoption, effort,
  effective use and mitigation, **provider effort cost is first** at 56.5% and
  capacity coverage ninth of 21. See §6J.2.)*
- the **endogenous-risk-attitude figure was four versions old**. The correlation
  between measured risk aversion and realised loss is now **−0.08**, not the
  +0.78 the documents quoted, because the transient stress term fires on only
  6.7% of farmer rows in this calibration. The mechanism and the design
  implication stand; the magnitude does not;
- `requests` **was missing from the calibration environment**, which made the
  validation suite die on import inside V4. The affected steps were first rerun
  against their caches with an offline stand-in that raises on any network call;
  `requests` 2.34.2 is now installed in
  `C:\Users\3054109\AppData\Local\sichuan_deps` (OneDrive refuses pip's
  directory replacement inside `.calibration_deps314`, so both paths belong on
  `PYTHONPATH`).

Validation stands at **25/25** technical, **28 pass / 1 fail / 1 indeterminate**
on the interview patterns, **15/15** integrity, 111 tests, and minimum Spearman
**0.800** with a voucher-containing package winning **12 of 12** grid points.
The paired Monte Carlo, rerun with a 400-replication ceiling, **converged at 300**:
the voucher, capacity, mountain and integrated packages are clearly positive on
mitigation, insurance clearly negative, training and the subsidy
indistinguishable from zero — but no package ranks first more than 27% of the
time. See §6J of the evidence note.

**Round 11** audited the deliverables round 10 generated rather than the model.
It corrected a misleading headline (capacity coverage's 212.7% was its effect on
a few-day waiting time; ranked on delivery outcomes it is ninth, and provider
effort cost is first), made the parameter dossier and calibration report read
live figures instead of v0.2 constants, and proofread every generated Word
section against the code and outputs, fixing stale season ordering, instrument
variables, shock probabilities and rank-dependent data priorities. Model
behaviour is unchanged. See §6K of the evidence note.

The Monte Carlo was then rerun at the headline design (500 farmers, 12 seasons):
it converged at 125 replications. It agrees with the 150-farmer run that voucher
plus capacity edges the voucher alone and that the warning package is clearly
positive. Table 7 is the outlier on both: it has five replicates under an imposed
shock mix, and none of its paired contrasts is distinguishable from zero. Integrated
ranks first with probability 0.42; training and the subsidy become small
positives (the subsidy opposite in sign to Table 7). See §6K.5.
Across 30 parameter-envelope draws at the same design, integrated and both voucher
packages raise mitigation in every draw and integrated ranks first in 20. Provider
effort cost (gamma) decides the order below it, and the equipment subsidy ranks
first in 5 draws where that cost is high. See §6K.6
(`scripts/run_epistemic_monte_carlo.py` runs the epistemic stage alone).

**Round 12** moved every policy claim in the generated documents off the
five-replicate, imposed-shock headline table (whose contrasts with baseline are
all indistinguishable from zero) and onto the paired Monte Carlo, with 95%
intervals. Most claims held. Two did not: the warning package raises mitigation
(+6.3%) while lengthening waits, and the equipment subsidy's mitigation effect is
small and positive (+1.4%), though it still lowers effective use. The round also
fixed epistemic intervals that treated runs within a parameter draw as
independent, read `__version__` from the configuration (it had stayed at 0.4.8),
reran the capacity sweeps at 20 seeds (voucher-containing package best at 12 of
12 points, but the leader separated from the runner-up at only 2), and moved the
Pareto front onto Monte Carlo means. 113 tests pass. See §6L.

**Round 13** checked replication adequacy of every other quoted analysis
(`scripts/replication_audit.py`, seed 0 reproducing each original run). The
sensitivity ranking at 20 seeds keeps its top two but moves six parameters by
more than two ranks, so flood efficacy of machinery services is now third
(`audit.py` now defaults to 20 seeds). Single-seed RQ1/RQ2 figures were
unrepresentative: drought and flood do cut income (5% and 15%, not 0.05% and
0.7%), and the compound-shock "wrong sign" for the naive estimate was one seed
(it is ≈0). Forty seeds under both shock regimes resolve every policy contrast.
The subsidy's 9% exit and 36% cut to low-end income are confirmed. Which package
leads depends on the shock regime: under the imposed mix mountain adaptation ties
the integrated package. The warning package's Monte Carlo magnitude fails an
independent cross-check (pooled +5.5%, not +6.3%). All deliverables now report
seed-replicated means with intervals. 113 tests pass. See §6M.

**Round 14** settled the last three sampling questions and moved replication into
the package (`python -m smartagri.replication --all --workers 13`, with its own
parallel runner and tests). The parameter ranking does not depend on the shock
regime (Spearman 0.95 between regimes, same top three), so the data priorities
stand. The risk-aversion sweep at 20 seeds now resolves the loss-truncation
prediction: more risk-averse populations adopt more, use more and lose less, in
20 of 20 seeds. And 200 further calibrated-shock seeds give three independent
samples, pooled to 365: integrated +12.2% ± 0.8, voucher plus capacity +9.7,
voucher +8.9, mountain +7.2, warning +5.3, training +0.8, **equipment subsidy
+0.5 ± 0.6 — no longer distinguishable from zero** — and insurance −8.5. The
warning package's earlier cross-check failure was chance (adjusted p = 0.25).
115 tests pass. See §6N.

*(Superseded: earlier versions of this README reported the sweep on the bare
default specification, which carries none of the interview mechanisms, and
read 2 of 12 as evidence the ranking was not robust. That said more about the
missing settlement friction than about the policy. The `interview_central`
column is the specification that matters.)*

```bash
pip install -r requirements.txt
cd src

# 1. Validate the contract core against the paper's published tables
python ../tests/test_contract.py

# 2. Collect scoping evidence (disruptions, technologies, policies)
python -m evidence.collect --offline
python -m evidence.collect --online --targets disruptions,technologies,policies,theory

# 3. Run the experiments that answer the three research questions
python -m smartagri.experiments --quick
python -m smartagri.experiments --full --reps 5

# 4. Run paired stochastic + parameter-envelope Monte Carlo analysis
python -m smartagri.monte_carlo --min-reps 30 --max-reps 100 \
  --batch-size 10 --parameter-draws 30 --inner-reps 5
```

## Sichuan Smart Agriculture Decision Platform

The online entry point is a bilingual Streamlit app. Use the sidebar to switch
between simplified Chinese and English, choose a decision perspective, or enter
the teaching lab.

```bash
streamlit run streamlit_app.py
```

The Streamlit Community Cloud entry point is `streamlit_app.py` at the
repository root. The Flask interface at `webapp/app.py` is a separate legacy
entry point. Both share the simulation runner and YAML configuration.

| 工作台 / Workspace | 可比较的决策 / Comparison |
|---|---|
| 政府 / Government | 两个政策包的减损、公共支出和分配结果 / Mitigation, public spending and distribution under two policy packages |
| 农户 / Farmers | T3 农机购置成本和外包报价 / T3 purchase costs and outsourcing quotes |
| 服务商 / Providers | T3 服务报价与单机作业能力 / T3 prices and machine productivity |
| 合作社 / Cooperatives | 成员服务获取成本折减与数字辅导 / Member access-cost discounts and digital coaching |
| 完整仿真 / Full simulation | 自定义政策工具、技术、契约、灾害与样本 / Custom policy, technology, contract, hazard and sample inputs |
| 教学实验 / Teaching lab | 服务券与运力、复合灾害、服务核查、购置补贴与服务券 / Vouchers and capacity, compound hazards, verification, and purchase subsidies versus vouchers |

Role workspaces are different views of the same simulation. Values describe a
representative farm population. The government and classroom workspaces label
their comparators explicitly. The classroom cases use 100 farms, four seasons
and three paired replications, with a designated shock in season 2.

Decision workspaces open with editable hazard assumptions for drought, flood
or compound events. Use the same custom assumptions for both arms to compare
interventions, or use the study calibration in the comparator to assess
changed assumptions. Hold interventions fixed to isolate the change in hazard
assumptions. The full simulation controls offer additional technology,
population and contract parameters.

The teaching lab introduces management concepts from experiments E1–E5,
then lets learners choose a scenario intervention and a primary outcome.
The live simulation shows both arms and favours an option on that outcome
when the paired interval excludes zero. Use the other metrics to discuss
trade-offs. The compound-hazard case also allows a second consecutive event.

Interactive runs default to three replications and use common seeds for both
arms. The app reports paired 95% intervals when estimable and identifies
intervals that include zero. The government view also shows archived reference
results from the October refresh in `outputs/supplement_refresh_20261007/pooled_policy.csv`,
with a dated September fallback when the October file is absent. Each completed run exports
seasonal outcomes and its scenario settings. These conditional simulation
results describe the model under the selected assumptions.

---

## What is here

```
config/            scope decisions and parameters, all human-readable
  disruptions.yaml     which shocks, and why
  technologies.yaml    which technology bundles, and why
  policies.yaml        policy documents + the 7 modelled instruments
  model_params.yaml    population, risk-attitude distributions, SD stocks

src/smartagri/     the model
  contract.py          Guo-Parlar-Zhang solver (validated against the paper)
  agents.py            Farmer, ServiceProvider, Cooperative, Government
  shocks.py            correlated shock generator
  sd.py                System Dynamics stocks and the ABM interface
  model.py             the coupled season loop
  experiments.py       RQ1 / RQ2 / RQ3 analyses
  monte_carlo.py       paired stochastic + epistemic robustness experiments

src/evidence/      the information-collection program
  registry.py          curated knowledge base from config/
  harvesters.py        Crossref, OpenAlex, official-source probes
  report.py            CSV / JSON / Markdown exports
  collect.py           CLI

scripts/           deliverable generators (each reads only files on disk)
  build_interview_use_report.py                    evidence-to-model traceability report
  build_interview_calibration_validation_guide.py  how the interviews calibrate and validate
  update_model_documents.py                        updates the five legacy Word documents in place
  summarize_interview_calibration.py               calibration run summary
  docupdate/                                       facts loader, docx editors, per-document rules

docs/
  01_model_design.md          theory -> ABM mapping
  02_abm_sd_architecture.md   architecture and the three RQs
  03_scope_decisions.md       disruptions / technologies / policies

tests/test_contract.py        reproduces Tables 2 and 3 of the paper
outputs/                      generated evidence and experiment results
```

---

## The three scope decisions

**Disruptions** — D1 summer drought (伏旱), D2 rainstorm/flood, **D3 compound
heat–drought with power and network interruption**. D3 is the diagnostic case:
it is the only shock that degrades the technology itself, and it is where
fixed-percentage benefit assumptions fail. All three act through the same
biophysical loss channel, which keeps the efficacy parameters jointly
identifiable. An input-price shock (D4) was deferred in the Aug-2026 scope
revision because it acted on cash rather than yield.

**Technologies** — T1 digital early warning (acts on *information*), T2 smart
irrigation and fertigation (acts on *biophysical state*), T3 drone and BeiDou
machinery services (acts on *operating capacity*). Three different causal
channels, three different access modes. Service-type adoption, not ownership,
is treated as the main pathway.

**Policies** — seven instruments: equipment subsidy, per-mu service voucher,
service capacity expansion, digital skills training, warning plus reserved
emergency capacity, precision insurance, and mountain adaptation.

Full reasoning in [docs/03_scope_decisions.md](docs/03_scope_decisions.md).

---

## Headline results

Regenerated against v0.4.1 on 9 September 2026: 500 farmers, 12 seasons,
5 replicates, contract grid 25 (`outputs/experiments/run_meta.json`). These
supersede every earlier figure quoted here. They remain **conditional
scenarios, not predictions** — the parameters they rest on are documented
priors, not fitted estimates.

**Contract core is faithful.** Table 2 reproduced to three decimals, Table 3
to ~1e-3, including the interior optimum `e* = 0.9` — the paper's result that
demanding maximum effort is not always optimal.

**Adoption and effort fall monotonically as risk aversion rises** (adoption
0.744 → 0.304 across risk quartiles; effective use 0.360 → 0.120; effort
0.212 → 0.076). This runs against the naive intuition: the avoided loss is
itself a risky payoff, so a more risk-averse farmer discounts it *more*.

**Contract form sorts on the risk-attitude pair**, and effort follows:
concave region (flat per-mu fee) 0.964 mean demanded effort; convex region
(guaranteed-yield trusteeship) 0.802, with **55% of optima interior** — the
paper's result that maximum effort is not always optimal, reproduced at
population scale.

**Monitoring technology is load-bearing, not decorative.** Delivered effort
falls from 0.703 under full verifiability to 0.389 with no monitoring, and the
effective-use rate from 0.407 to **zero**: without a way to verify effort, no
farmer reaches sustained correct use at all. Note that v0.4.0 added the other
side of this ledger — monitoring also carries a disclosure cost to the party
being monitored, worth about 0.03 of adoption (§5 of the interview note).

**The compound shock breaks technology-based resilience.** D3 produces a 28.0%
income drop against 0.06% (drought) and 0.73% (flood), and is the only shock
that costs a recovery season. Mitigation under D3 falls to 2.6% against 7.1%
under D2 — availability collapses exactly when demand peaks. A repeated
compound shock doubles recovery from 1 season to 2.

**Cross-sectional adopter comparisons overstate the effect by up to 30×** —
and under the compound shock the naive estimate goes *negative* (−0.083, an
inflation factor of −3.2) while true mitigation is positive. That is the
queue: adopters who cannot be reached inside the action window end the season
no better off than non-adopters, so an observational study run on a bad year
would conclude the technology actively hurts.

**Capacity is still the binding constraint**, and the fixes in v0.4.1 did not
overturn it — they sharpened it, because the repaired baseline is a fairer
comparator.

| scenario | mitigation vs baseline | effective use | mean wait (d) | fiscal cost |
|---|---:|---:|---:|---:|
| baseline | — | 0.294 | 8.22 | 0 |
| **integrated** | **+44.2%** | **0.457** | 2.34 | 259,049 |
| **voucher + capacity** | **+40.7%** | 0.402 | **1.92** | 340,468 |
| subsidy | +12.7% | 0.286 | 6.30 | 3,377,604 |
| mountain adaptation | +12.2% | 0.317 | 8.67 | 0 |
| voucher alone | +9.9% | 0.317 | **10.22** | 297,218 |
| training + skills follow-up | +1.3% | 0.344 | 8.61 | 0 |
| insurance | −0.9% | 0.293 | 8.23 | 4,279,348 |
| warning + reserved capacity | −3.5% | 0.268 | **14.76** | 0 |

The two scenarios that expand service capacity are the only ones that
materially improve outcomes, at **one-tenth and one-thirteenth** of the
equipment subsidy's fiscal cost. A voucher issued *alone* still backfires on
the queue — it raises the mean wait from 8.22 to 10.22 days by adding demand
to a fixed fleet, for a 9.9% mitigation gain. Reserving emergency capacity
without expanding it remains the only scenario that finishes **below
baseline**, and it is the worst scenario for waiting time in the suite.

Two findings are new to this regeneration and worth attention:

- **The equipment subsidy pushes 9.6% of farmers out of production** and cuts
  10th-percentile income from 2,225 to 1,321. It is the only scenario with any
  exit at all. A capital subsidy draws marginal operators into a fixed cost
  they cannot carry — which is the mechanism I3 P110 and I4 P24 describe from
  the other end, mid-sized operators declining to invest because the payback
  period is too long.
- **The integrated package has the *worst* peak wait of any capacity
  scenario** (17.11 days against a baseline 11.99) even though its mean wait
  is 2.34. Averaging hides it: the package raises adoption enough that the
  peak season overwhelms even the expanded fleet. Any policy read from mean
  waiting time alone would miss this.

---

## Status and honest limits

The contract core is **validated against published results**. Everything
downstream is a **conditional scenario, not a prediction**.

**Interview validation (v0.4.2): 33 pass, 2 fail** over four profiles. The
two failures v0.4.0 found — a permanently saturated queue and a collapse of
hill adoption — are fixed ([docs/05 §6](docs/05_interview_evidence_and_validation.md)),
and the circular calibration behind that fix is removed (§6A). Both remaining
failures are substantive rather than cosmetic:

- **V7, the liquidity gradient, fails on the DEFAULT specification only.**
  Every profile carrying the interview-supported settlement friction passes
  (+0.032 to +0.042); the default inverts (−0.016), because there liquidity
  reaches adoption through nothing but a risk-aversion covariate. The
  mechanism I2 P145 describes is implemented only in the profiles. Whether it
  should become a default is an open modelling decision;
- **V9 fails on `interview_high`** (0.128 against a 0.15 floor), the
  deliberately pessimistic corner of the stress design, left untuned on
  purpose — tuning a stress profile to clear a plausibility floor defeats
  both.

Also:

- shock probabilities, technology efficacies `η_k`, effort disutility `γ`,
  reservation utility `U_min` and the risk-aversion distributions are
  documented **priors**, listed for calibration in
  `outputs/evidence/parameters.csv`;
- micro, macro and external validation all require data not yet in hand —
  chiefly an anonymously linkable chain of *farmer and plot → policy receipt →
  verified technology use → shock exposure → loss → recovery*;
- provincial 2025 policy details are at evidence grade B pending
  primary-source verification (several provincial hosts were unreachable from
  the machine that ran the collector).

Results should be labelled **Observed / Estimated / Simulated** wherever they
are presented, and simulated outputs described as conditional scenarios.

The Monte Carlo parameter layer is an **audit envelope**, not a fitted
posterior: its uniform Latin-hypercube draws express plausible parameter
uncertainty until interview, administrative and secondary data support
empirical distributions. A short debug run is not decision-grade; use the
adaptive production command above and inspect `outputs/monte_carlo/run_manifest.json`
for the convergence flag and achieved replicate count.

---

## Reference

Guo, H., Parlar, M. and Zhang, M. (2025) *Optimal Effort Under Managerial
Supervision with Risk-Averse Participants*. Queen's Business School, Queen's
University Belfast; DeGroote School of Business, McMaster University.
