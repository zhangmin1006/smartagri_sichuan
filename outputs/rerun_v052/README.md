# Full rerun of model version 0.5.2, 15-16 September 2026

Every output producer in the repository was rerun from scratch, and all six Word
deliverables were regenerated from the resulting files. `STATUS.txt` is the raw
log of the serial job and records four non-zero exits; read it with this note,
because each of those steps was rerun successfully afterwards.

## What ran, in order

| Step | Log | Result |
|---|---|---|
| Unit and regression tests | `01_tests.log` | 111 passed (30.9 min) |
| Technical validation suite | `02_validate.log` | **failed on import**, see below |
| Experiment suite (RQ1-RQ3) | `03_experiments.log` | 500 farmers, 12 seasons, 5 reps (25.1 min) |
| Risk designs and sweep | `04_risk.log` | ok (11.5 min) |
| Audit A1-A5 | `05_audit.log` | ok (17.2 min) |
| Shock calibration | `06_shocks.log` | **failed on import** |
| Evidence collection (offline) | `07_collect.log` | **failed on import** |
| Literature extraction | `08_literature.log` | **failed on import** |
| Parameter dossier | `09_dossier.log` | **failed on import** |
| Interview calibration | `10_interview_cal.log` | 170 runs, 10 paired seeds |
| Calibration summary | `11_cal_summary.log` | ok |
| Interview validation | `12_interview_val.log` | 28 pass, 1 fail, 1 indeterminate |
| Capacity sweep, default spec | `13_capacity_default.log` | 12 grid points |
| Capacity sweep, `interview_central` | `14_capacity_central.log` | 12 grid points |
| Integrity audit | `15_integrity.log` | 15 of 15 (36 min) |
| Policy lever audit | `16_lever.log` | 25 levers, 4 inert (37 min) |
| Monte Carlo | `17_monte_carlo.log` | 100 reps, `converged: false` (13.6 h) |

## The two things that needed intervention

**1. `requests` is not installed in the calibration environment.**
`calibrate_shocks.py`, `harvesters.py` and `literature_calibration.py` import it
at module load, so steps 02, 06, 07, 08 and 09 died on import — step 02 because
validation target V4 imports the shock calibrator. Nothing about the model was
involved. Those steps were rerun from their on-disk caches with an offline
stand-in for `requests` that raises on any network call, so a cache miss fails
loudly rather than silently fetching different data:

* `06_shocks_offline.log`, `07_collect_offline.log`, `08_literature_offline.log`,
  `09_dossier_offline.log` — all exit 0, see `STATUS_offline_steps.txt`.

**Resolved on 16 September.** `requests` 2.34.2 (with `urllib3`, `idna`,
`charset_normalizer`, `certifi`) is installed in
`C:\Users\3054109\AppData\Local\sichuan_deps`, **not** in
`.calibration_deps314`: that folder sits in OneDrive and refused pip's
directory replacement with `PermissionError: [WinError 5]`. Put both on
`PYTHONPATH`:

```
$env:PYTHONPATH = "<repo>\..\.calibration_deps314;C:\Users\3054109\AppData\Local\sichuan_deps;<repo>\src"
```

`smartagri.calibrate_shocks`, `evidence.harvesters` and
`evidence.literature_calibration` then import without the stub. The stub was
used only for the 15-16 September steps listed above.

**2. The validation suite had not been run since 27 August and failed.**
`02_validate_offline.log` shows the first genuine run: 24 pass, 1 fail. The
failure was the extreme-condition test "no capacity: waiting time at ceiling and
effort collapses" — wait 30.0 days as expected, but delivered T3 effort 0.246
against a bound of 0.15.

The model was right; the test was stale. With capacity at 1e-3 every
service-mode farmer delivers exactly zero effort. The residue is one operating
entity that owns its drone and supplies effort to itself, and `effort_T3` pools
own and service modes. Operating entities did not exist when the test was
written. The test now scores service-mode effort and reports the pooled figure
alongside it: `02_validate_fixed.log` — **25 pass, 0 fail**.

## Monte Carlo rerun with a higher ceiling (16 September)

Step 17 stopped at its 100-replication ceiling with `converged: false`: 16 of 56
paired intervals were still wider than tolerance. Extrapolating each half-width
as 1/√n put the worst row (mountain adaptation, mitigation) at about 360
replications, so the stochastic design was rerun with a ceiling of 400:

```
python -m smartagri.monte_carlo --min-reps 100 --max-reps 400 --batch-size 25 --parameter-draws 0
```

Log `19_monte_carlo_400.log`: **converged at 300 replications** in 131.5
minutes, all 56 intervals inside tolerance. It needed fewer replications than
the extrapolation because the half-widths narrowed faster than 1/√n from 100.

`--parameter-draws 0` means this run rewrote only the `stochastic_*` files.
The `epistemic_*` files and `parameter_design.csv` are still those of step 17,
whose manifest was saved as `run_manifest_2026-09-16_stochastic100_epistemic30.json`
before the new run overwrote `run_manifest.json` (which now records zero
epistemic rows).

Those 150-farmer results were copied to `outputs/monte_carlo_150farmers_6seasons/`.

## Monte Carlo at the headline design (16 September)

Step 23 (`23_monte_carlo_headline.log`): `--n-farmers 500 --seasons 12
--min-reps 100 --max-reps 400 --batch-size 25 --parameter-draws 0`. Exit 0 after
195 minutes, **converged at 125 replications**. Again only `stochastic_*` and
`run_manifest.json` were rewritten. Comparison with the 150-farmer run and with
Table 7 is in `docs/05_interview_evidence_and_validation.md` §6K.5. The five
Word documents were regenerated from the archive afterwards.

Step 24 (`24_monte_carlo_epistemic_headline.log`):
`python scripts/run_epistemic_monte_carlo.py --parameter-draws 30 --inner-reps 5`,
the epistemic stage alone at the same 500 × 12 design, reusing step 23's
stochastic files. Exit 0 after 282 minutes, 1,350 rows. `outputs/monte_carlo/`
now holds a complete, consistent 500-farmer run; a copy is in
`outputs/monte_carlo_500farmers_12seasons/`. (`monte_carlo_500farmers_12seasons_stochastic/`
is an interim backup of step 23 alone; OneDrive refused its deletion.) Findings in
`docs/05_interview_evidence_and_validation.md` §6K.6. Word documents regenerated
again afterwards.

## Audit round 12 (17 September)

Steps 25-30 (`STATUS.txt`), after `src/` edits to `monte_carlo.py`
(clustered epistemic intervals), `capacity_sensitivity.py` (per-seed output) and
`__init__.py` (version read from configuration):

| Step | Log | Result |
|---|---|---|
| Interview calibration | `25_interview_cal.log` | 170 runs |
| Calibration summary | `26_cal_summary.log` | ok (hash guard satisfied) |
| Interview validation | `27_interview_val.log` | 28 pass, 1 fail, 1 indeterminate |
| Capacity sweep, default, 20 seeds | `28_capacity_default_20seeds.log` | 66.6 min |
| Capacity sweep, `interview_central`, 20 seeds | `29_capacity_central_20seeds.log` | 35.7 min |
| Full test suite | `30_tests_round12.log` | 113 passed |

Monte Carlo summaries were recomputed from the raw rows with
`scripts/run_epistemic_monte_carlo.py --resummarise` (no simulation); the copy in
`outputs/monte_carlo_500farmers_12seasons/` was refreshed. All five Word
documents, the interview use report and the calibration and validation guide
were regenerated. Findings: `docs/05_interview_evidence_and_validation.md` §6L.

## Audit round 13 (17 September)

| Step | Log | Result |
|---|---|---|
| Replication audit, 13 parallel chunks | `31_replication_*.log` | sensitivity 20 seeds, RQ1 20, RQ2 20, RQ3 40 × 2 regimes; 111 min, 0 failed |
| Summary | `32_replication_summary.log` | `outputs/replication_audit/summary.json`; also rewrote `outputs/audit/a3_sensitivity_*` at 20 seeds (2-seed originals in `outputs/replication_audit/*_2seeds.csv`) |
| Interview calibration, summary, validation | `33`-`35` | hash guard satisfied after `audit.py` default change; 28 / 1 / 1 |
| Parameter dossier (offline stub) | `36_dossier_offline.log` | regenerated from the 20-seed ranking |
| Full test suite | `37_tests_round13.log` | 113 passed |

All five Word documents and both interview reports were regenerated. Findings:
`docs/05_interview_evidence_and_validation.md` §6M.

## Audit round 14 (17 September)

| Step | Log | Result |
|---|---|---|
| Replication: sensitivity under calibrated shocks, risk sweep, 200 extra policy seeds | `38_replication_round14.log` | 33 chunks on 13 workers, 118 min, 0 failed |
| Summary | `39_replication_summary_round14.log` | rank-by-regime, `risk_sweep_ci.csv`, `mc_pooled.csv`; rewrote `outputs/risk/risk_sweep*` at 20 seeds and added `outputs/audit/a3_sensitivity_calibrated_*` |
| Interview calibration, summary, validation | `40`-`42` | hash guard satisfied after the `replication.py`, `risk_analysis.py` and `experiments.py` changes; 28 / 1 / 1 |
| Parameter dossier (offline stub) | `43_dossier_offline.log` | regenerated |
| Full test suite | `44_tests_round14.log` | 115 passed (two new replication tests) |

Replication now lives in the package: `python -m smartagri.replication --all
--workers 13`. All five Word documents and both interview reports were
regenerated, and now report the pooled 365-seed policy effects. Findings:
`docs/05_interview_evidence_and_validation.md` §6N.

## Source changes made during the rerun

* `src/smartagri/validate.py` — the V5 test above.
* `src/smartagri/audit.py` — two sensitivity sweep ranges re-centred on the
  values actually in use: capacity coverage (base 0.55 → 1.18) and T3 routine
  benefit (22 → 52). Both had swept a region the model left four versions ago.
* `src/evidence/interview_validation.py` — docstring corrected: capacity has
  rested on an external machine count since v0.4.8, not on plains fulfilment.

The full suite was rerun after these edits: `18_tests_after_edits.log`,
**111 passed**.

## Where the results are

Standard locations, all rewritten by this run: `outputs/experiments/`,
`outputs/risk/`, `outputs/audit/`, `outputs/validation/`, `outputs/calibration/`,
`outputs/evidence/`, `outputs/literature/`, `outputs/dossier/`,
`outputs/interview_calibration/`, `outputs/interview_validation/`,
`outputs/capacity_sensitivity/` and `outputs/monte_carlo/`.

Findings are written up in `docs/05_interview_evidence_and_validation.md` §6J.
