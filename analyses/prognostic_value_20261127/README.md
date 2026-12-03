# Incremental prognostic value of MRI and biomarkers

Analysis: 27 November 2026. Package: 3 December 2026.
Status: `POST_HOC_INTERNAL_EXPLORATORY`.

This bundle connects probability accuracy, ranking and hypothetical research
invitations in A4. It retains all nine matched comparisons, not only favorable
tau findings. It is not a new independent validation sample.

## Numerical authority

- `tables/review/*_performance.json`: current estimates, K=1/K=9/K=18 intervals,
  valid resampling counts and aggregate fold support.
- `tables/review/*_calibration.json`: both arms of nine pairs; 2,000 resamples
  each, without test-set recalibration.
- `tables/review/performance_current.csv`: compact numerical summary.
- `tables/review/baseline.json`, `selection.json`, `capacity_overlap.json`:
  demographics, modality selection and invitation-rule overlap.
- `tables/frozen_contrasts.json`, `new_comparisons.json`: earlier November
  estimates and policy calculations. Use `review/` intervals for current
  performance reporting, not these older multiplicity families.
- `tables/research_enrichment.json`: within-fold capacity selection, reranking
  bootstrap, trial-mix/placebo scenarios and observed risk by risk group.
- `figures/`: aggregate SVG figures and separate graphical abstract.
- `provenance.json`: safe artifact hashes and run metadata; no governed-file
  paths/digests or participant identities.
- `references.json`: citation metadata, not copies of papers or full abstracts.

IPA change is `100 * (IBS_reference - IBS_augmented) / IBS_training_KM_null`.
Higher IPA and Uno C are better; lower IBS is better. Three-year event counts
must not replace longer-follow-up training-event counts.

Each pair uses 20,000 paired within-fold draws. Intervals condition on saved
predictions; model-selection and training uncertainty are omitted. K=9 adjusts
across nine additions within each metric; K=18 is the across-metric sensitivity.
CFI-based tau ranking excludes zero under K=9 but not K=18. Neither policy
analysis establishes clinical usefulness.

## Offline checks and figures

```bash
python -B analyses/prognostic_value_20261127/verify.py
python -B -m unittest discover -s tests -p test_prognostic_value_release.py -v
python -B analyses/prognostic_value_20261127/review_displays.py
```

Only the last command needs NumPy/Matplotlib (recorded versions are in the root
environment specification). It writes SVG/PDF/PNG/TIFF figures locally without
participant records. Hashes refer to committed SVGs; different renderer/library
versions may alter bytes without changing values.

## Full reconstruction is different

`executed_source/analysis.py` and `review_analysis.py` preserve executed sources
byte-for-byte, including original relative-workspace assumptions. They are
**not standalone public entrypoints**. Authorized reconstruction requires:

1. original governed MRI/clinical and tau frames, dates, split membership,
   censoring references and saved model curves;
2. the 23-region NeuroQuant ratios and baseline CFI source inputs;
3. earlier `selected_analyses.py` and dependencies, retained in prior bundles;
4. restored import/directory contracts or a separately reviewed path migration,
   with a new private output root.

Do not run archived sources here just to inspect results. Aggregate tables do
not replace predictions; no fresh-machine training reproduction is claimed.
The dated plans are historical post-hoc amendments, not preregistration. The
new comparisons do not remove same-cohort selection limits or sparse tau support.
