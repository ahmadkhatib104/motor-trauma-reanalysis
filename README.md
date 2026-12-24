# MOTOR trial reanalysis: reproducible code

This repository contains the analysis and independent numerical checks for a secondary analysis of the publicly released MOTOR trial dataset. No participant-level data are included.

This repository is a release snapshot. The analysis was completed before it was placed under version control, so the commit history dates from publication rather than from the work itself.

The source dataset and data dictionary are available from [Mendeley Data, version 1](https://doi.org/10.17632/bgpmkpcwdt.1) under CC BY 4.0. The acquisition script checks the downloaded files against the SHA-256 values in `data/manifest.json` and stops if the dataset differs. The raw dataset is downloaded to `data/raw/motor/` locally and is not tracked in this repository.

## Reproduce

Tested with Python 3.12. Install the pinned dependencies:

```sh
python -m venv .venv
python -m pip install -r requirements.txt
python src/acquire_motor.py
python src/motor_analysis.py
python tests/verify_motor_independent.py
python src/make_outputs.py
```

The scripts produce aggregate analysis results in `outputs/motor/`, tables in `tables/`, figures in `figures/`, and audit files in `audit/`. The downloaded source data under `data/raw/` are ignored by Git.

The analysis uses recorded end-of-follow-up vital status in the released cohort, not verified 90-day survival. Its six-hospital allocation reference is exact for the recorded hospital summaries, while the reported confidence intervals are working-model approximations. These analyses do not remove possible post-randomization selection bias or missing-outcome uncertainty.

The original investigators' dataset and code are credited through the Mendeley Data record.

## Exploratory extension (S14-S19)

These additional analyses were developed after the original specification.
They do not change the specification, original analyses or S1-S13. Start
with the dependency installation and source acquisition above. From the
repository root, using the same environment, run:

```sh
python src/extend_motor.py "data/raw/motor/Appendix 13 MOTOR TRIAL DATASET.dta" outputs/extension
python tests/test_extension.py -v
```

Use a **new output directory** for each run. The script verifies the public
version 1 Stata file by SHA-256, and writes only six aggregate CSVs. The tests
rerun the script in a temporary directory. If the input file is elsewhere,
pass its path to the script and set the optional `MOTOR_DTA` environment
variable for the tests.

- S14-S15: completions of missing vital status across hospitals. S14 reports
  how many extra training-arm deaths could reach each target under some
  distribution, and how many would suffice under every distribution. Blank
  thresholds are infeasible. The -5 and -2 percentage point targets illustrate
  attenuation and are not validated clinical cutoffs. Zero denotes no difference.
  S15 reports the range over site distributions for each pair of arm totals.
  Tests independently enumerate feasible hospital counts.
- S16: equal-hospital and pooled-patient risk differences across balanced
  assignments of the six intact hospitals. Tail indicators include ties.
- S17-S18: coding sensitivity and ascertainment by injury flag. Enrolment and
  known-status denominators are distinct. A missing flag is not a diagnosis.
- S19: arithmetic checks against reported statistics in the
  [trial report](https://doi.org/10.2196/82591). These do not identify an
  original model or establish how a published analysis was run. Outcome codes
  are categorical; their numerical mean is not a mortality measure.

Contrasts ending in `_pp` are training minus control in percentage points.
The original analysis remains available unchanged at commit
`92219f8910bd898b64fcc5b564000ea30719d194`.

## Exploratory hospital-level checks (S20)

After running the original analysis, use the two aggregate tables
`S4_hospital_periods.csv` and `S5_missing_by_period.csv` in `tables/`.
No Stata file or individual records are needed for this step.

```sh
python src/hospital_checks.py tables outputs/S20_hospital_effects.csv
python tests/test_hospital_checks.py -v
```

The first argument can instead be the extracted supplement directory.
Set `MOTOR_TABLES` to the same directory when running the tests. The script
requires SciPy and creates a **new** output file. It checks all 72 cells,
their denominators and each hospital's fixed assignment.

- The first two rows use known vital status. The risk ratio divides the
  arithmetic means of the hospital risks, not the pooled patient risks.
  Its approximate interval uses the delta method on the log ratio and a
  Welch-Satterthwaite t reference. This is a supplementary effect scale.
- The equal-period row gives each period equal weight within a hospital.
  Both risk differences use the same 20 assignments of whole hospitals
  for permutation tails, including ties. Periods are not randomised again.
- The final row adds everyone lost to follow-up to the denominators with
  no extra deaths. This is a scenario, not an estimate of missing mortality.

Arm means are percentages. Differences, their standard errors and limits
are in percentage points. The ratio and its limits are unitless; only its
standard error is on the log scale. Blank fields mean not calculated.
These checks do not change the original specification or S1-S19.

## Citation

Ahmad Khatib, Fawzi Mualla, Mohammad Yaaseen, Saleh Awad, Zayan Syed, Moustafa Hazin.
*Recorded mortality after rural trauma-team training in MOTOR: a hospital-level reanalysis.*
Creighton University School of Medicine, Phoenix, Arizona, USA.

Machine-readable metadata is in `CITATION.cff`.

## License

Released under the MIT License. See `LICENSE`.
