# Interview-based model calibration — results and validation

17 September 2026 · model v0.5.2

The model now uses the Dayi platform's reported **7 CNY/mu/year** fee ([I2 P131/P152](source_extracts/interview_2.txt)) as a T1 access-cost proxy (**3.5 CNY/mu/season** at two seasons). The prior default was 4 CNY/mu/year. Regional reliability and payment timing are implemented as separate sensitivity assumptions.

The comparison completed **170 runs**, using 10 paired seeds, 150 synthetic farmers and 12 seasons per run. The new structural assumptions remain neutral in the default model; the central profile is an exploratory candidate.

## What changed in the simulations

| Baseline configuration | T1 adoption | T3 adoption | Effective use | Mean wait, days | Mean income, CNY/farm/season | Final system reliability |
|---|---:|---:|---:|---:|---:|---:|
| Previous tariff | 36.3% | 35.0% | 27.8% | 3.70 | 62,527 | 0.744 |
| Updated default: fee only | 37.4% | 45.6% | 31.2% | 4.03 | 63,421 | 0.744 |
| Low constraints | 35.0% | 41.9% | 29.0% | 3.35 | 63,353 | 0.744 |
| Central constraints | 28.8% | 27.6% | 21.7% | 2.62 | 63,162 | 0.744 |
| High constraints | 21.4% | 5.2% | 10.6% | 1.66 | 62,588 | 0.744 |

Rates and income are averages over simulated seasons with active-farmer denominators. Income is per farm, not per mu. System reliability excludes the additional terrain multipliers. These are conditional simulations, not estimated provincial outcomes.

The fee-only change moves T1 adoption by **+1.08 percentage points** (95% Monte Carlo interval +0.06 to +2.10). The central constraint profile moves effective use by **-6.04 percentage points** relative to the previous tariff (interval -7.85 to -4.24).

## Which unmeasured mechanisms matter

The following remove one constraint from the central profile. Positive values mean higher effective use.

| Counterfactual relative to central | Effective-use change, percentage points | 95% Monte Carlo interval |
|---|---:|---:|
| Remove settlement friction | +6.11 | +4.31 to +7.90 |
| Remove additional regional reliability penalty | +1.17 | +0.31 to +2.04 |

Removing payment friction is not an estimate of a credit programme: online/offline shares and credit terms are unobserved.

## Policy sensitivity

Each policy is compared with the same profile's baseline using paired seeds. These are screening comparisons.

| Policy | Fee-only default: effective-use change, pp | Central profile: change, pp |
|---|---:|---:|
| voucher | +1.42 | +3.47 |
| voucher plus capacity | +2.24 | +3.97 |
| training + skills follow-up (P4) | +1.89 | +2.04 |

Full contrasts and intervals for adoption, income, waiting, losses and mitigation are in [paired_differences.csv](paired_differences.csv). No convergence or policy-ranking precision target was imposed.

## Validation and evidence limits

**Assessment: share with caveats for exploratory calibration; not a validated predictive model.**

- The regression suite passed: 113 passed, 0 failed (`outputs/rerun_v052/37_tests_round13.log`). Calibration checks cover annual fee units, actual billing, liquidity sensitivity, regional income/mitigation, belief attenuation, unchanged risk/efficacy parameters and web-control forwarding.
- Export QA verified 170 unique runs, 2040 season records, 168 paired metric contrasts, probability bounds, finite headline metrics, consistent shock paths and unchanged source/code/config fingerprints.
- Five documents cover four purposively selected localities. The two Dayi records overlap; summaries and transcripts are not independent observations. No survey weights or inferred sample sizes were assigned.
- The 7 CNY tariff is self-reported and covers a wider platform than T1. Mapping-fee inclusion needs invoice confirmation.
- The reported 100–150 CNY/mu/year platform benefit, mechanisation rates, demonstration yields and informatization percentages were not used as causal loss-reduction or adoption targets. Risk distributions and loss efficacies remain prior assumptions.
- Low/central/high values are analyst-selected sensitivity settings, not fitted estimates or empirical uncertainty bounds. Monte Carlo intervals describe seed variation only. Rotation mismatch, data consent and provider viability remain unmodelled.

## Reusable outputs

- [Calibration method and exact assumptions](../../docs/04_interview_calibration.md)
- [Source evidence ledger](evidence_ledger.csv) and [original-source manifest](source_manifest.json)
- [Central profile parameters](profiles/interview_central/model_params.yaml)
- [Summary by profile](profile_summary.csv), [run-level results](run_summary.csv) and [terrain checks](terrain_summary.csv)
- [Run manifest](run_manifest.json) and [QA results](validation.json)

Other output folders are written by their own commands, not by this calibration run; check their timestamps against this report before reading them together.
