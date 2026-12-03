# Predicting clinical decline in preclinical Alzheimer's disease

### MRI, PET and biomarkers in the A4 study

**What does another brain scan or biomarker add after clinical assessment and amyloid measurement?**

This project studies that question in cognitively unimpaired, amyloid-positive
participants of the A4 prevention trial. It compares models on the same held-out
participants and separates three outcomes: accurate risk probabilities, correct
risk ranking, and the yield of hypothetical research invitations.

The repository includes preprocessing and model code, matched survival analyses,
aggregate results, statistical checks and reproducible figures. The current
reporting analysis is dated **27 November 2026**, packaged on **3 December 2026**.
Earlier experiments remain available with their original scope.

> Internal, post-hoc exploratory research. No independent external validation,
> validated clinical testing policy, or Alzheimer's diagnostic tool is claimed.
> Public code availability does not grant access to restricted A4/LEARN records.

![MRI and biomarkers evaluated for probability accuracy, ranking and research invitations](analyses/prognostic_value_20261127/figures/Graphical_abstract.svg)

## Main findings

The main MRI cohort comprises **1,059 participants**, with **104 confirmed events
by three years** and **239 events across longer follow-up**. The target is
confirmed CDR progression, not a diagnosis of dementia. Subsets overlap but differ
in eligibility; their results are not a head-to-head ranking of modalities.

| Added measurement and reference | Participants / 3-year events | Change in accuracy, IPA points | Change in ranking, Uno C |
|---|---:|---:|---:|
| Learned MRI beyond clinical + amyloid | 1,059 / 104 | −0.24 [−0.95, +0.42] | −0.000 [−0.010, +0.010] |
| 23-region MRI panel beyond clinical + amyloid | 1,053 / 102 | +0.29 [−4.63, +5.12] | +0.015 [−0.038, +0.070] |
| Entorhinal tau beyond clinical + amyloid, Cox model | 358 / 47 | +5.17 [−3.50, +12.61] | +0.073 [+0.015, +0.144] |
| Entorhinal tau beyond CFI-based clinical + amyloid | 358 / 47 | +5.83 [−1.78, +12.95] | +0.061 [+0.002, +0.136] |

Positive changes favor addition. Conditional paired bootstrap intervals adjust
across **nine comparisons within each metric**; they omit repeated-development
uncertainty. With the broader **18-comparison across-metric adjustment**, the
CFI-based tau ranking interval includes zero: **−0.003 to +0.144**. See
[all nine comparisons](analyses/prognostic_value_20261127/README.md), including
amyloid imaging and plasma p-tau217.

The tested MRI pipelines did not establish added prediction accuracy. Some tau
comparisons improved internal ranking, but neither more accurate probabilities
nor a better invitation policy was established. This does not imply that MRI is
generally unhelpful, that a null effect is proved, or that tau-guided care helps.

## Inspect without restricted data

Python's standard library is sufficient for these offline checks. They do not
train models, download data or read participant records.

```bash
python -B check_package.py
python -B analyses/prognostic_value_20261127/verify.py
python -B -m unittest discover -s tests -p test_prognostic_value_release.py -v
```

These establish packaged-file integrity and implemented aggregate invariants,
**not** independent scientific validation. Figure regeneration additionally uses
NumPy and Matplotlib:

```bash
python -B analyses/prognostic_value_20261127/review_displays.py
```

Run the integrity check before generating local figure files, which are outside
the frozen manifest. [Reproduction instructions](docs/REPRODUCING.md) distinguish
aggregate inspection from reconstruction using governed study records.

## From images to prognosis

1. Link baseline measurements to a common clinical time origin and apply recorded
   acquisition, geometry, intensity and availability checks.
2. Fit image experts and survival heads in disjoint training partitions. Primary
   image fusion averages nine component curves per outer fold: three partitions
   by three seeds.
3. Evaluate on five subject-separated outer folds; compare reference and augmented
   models in the same eligible people.
4. Examine IPCW integrated Brier score, Uno concordance, calibration, conditional
   paired uncertainty, endpoint/selection sensitivities and research-use rules.
5. Keep association, incremental prediction and clinical usefulness distinct.

The primary fusion MRI expert is the compact local `amuse_x_hybrid3d` architecture
(297,181 parameters), **not** standard ResNet18 or a pretrained encoder. Other MRI
architectures and the FP32 companion are separate experiments. The current
statistical update did not retrain the CNNs.

## Where to start

| Question | Entry point |
|---|---|
| Current evidence, figures and all nine comparisons | [November analysis](analyses/prognostic_value_20261127/README.md) |
| Which reporting version takes precedence? | [Current evidence](docs/CURRENT_EVIDENCE.md) |
| How are preprocessing, Method X, Method Y and fusion connected? | [Study map](docs/STUDY_MAP.md) and [active routes](docs/active_routes.json) |
| What does the separate FP32 analysis support? | [FP32 sensitivity](docs/FP32_SENSITIVITY.md) |
| Negative and not-estimable results | [Negative findings](reports/06_fusion/NEGATIVE_RESULTS.md) and [release gaps](docs/RELEASE_GAPS.md) |
| Reconstruction requirements | [Reproduction](docs/REPRODUCING.md), [data access](docs/DATA_ACCESS.md), [environment](environment/) |

```text
analyses/          Dated statistical implementations and aggregate evidence
configs/           Versioned model and analysis configurations
docs/              Study routes, data restrictions, provenance and limitations
figures/           Earlier figures; current figures sit with their analysis
reports/           Branch reports and retained negative findings
results/aggregate/ Earlier aggregate evidence projections
scripts/, src/     Preprocessing, training, fusion and evaluation implementations
tests/             Selected numerical, privacy, contract and recovery regressions
```

## Scientific boundaries

- **Post-hoc internal evidence:** decisions developed over time on the same study;
  no new prospective protocol or independent replication is implied.
- **Method X is technical:** cohort identity and label are confounded. Its metrics
  do not establish disease-specific diagnosis.
- **Attribution is incompletely validated:** the FP32 panel passed 36 of 66
  numerical baseline checks, not full biological or attribution validation.
- **Scanner transport is not proved:** sparse manufacturer/site support cannot
  be repaired by relabelling a probe as external validation.
- **No validated four-way model:** MRI, amyloid imaging, tau and blood comparisons
  have different support and ancestry constraints.
- **No blanket PET equivalence:** pattern-based image processing does not prove
  official Centiloid or CenTauR calibration.

## Data, licensing and publication

Participant records, scans, individual predictions, weights, private memberships,
credentials and journal correspondence are excluded. Researchers need their own
authorized A4/LEARN access and must respect its data-use agreement.

Public visibility is not a license grant. Project licensing remains unresolved;
third-party rights apply. See [licensing](docs/LICENSING.md) and
[citation status](CITATION_PENDING.md). The manuscript is not represented as
published or accepted. Changes are in the [changelog](CHANGELOG.md); the
[October overview](docs/README_ARCHIVE_20261025.md) is historical, not current authority.
