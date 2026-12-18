---
license: other
license_name: upstream-terms-preserved
license_link: LICENSE.md
task_categories:
- tabular-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: extract/public/train.csv
  - split: validation
    path: extract/public/eval.csv
  - split: test
    path: extract/private/holdout.csv
---

<!-- dataset-factory:links -->
**Dataset Factory · v-97e87fd81ab777d5**

[Dataset website](https://earino.github.io/factory-ca-water-rights-inspection-violations/versions/v-97e87fd81ab777d5/) · [GitHub release](https://github.com/earino/factory-ca-water-rights-inspection-violations/releases/tag/v-97e87fd81ab777d5) · [Hugging Face](https://huggingface.co/datasets/earino/factory-ca-water-rights-inspection-violations/tree/v-97e87fd81ab777d5) · [Catalogue](https://earino.github.io/dataset-factory-site/)

Artifact: 0beb24f7a1e91d74a100a6c27113c9d43047f9a72f152dbfacf9b6d28d3e9194
<!-- /dataset-factory:links -->

# Will a California water-rights inspection lead to at least one violation?

Will a California water-rights investigation opened from an inspection record produce at least one violation?

Derived from California State Water Resources Control Board, Division of Water Rights. This is not its official product.

Prediction time: At the earliest valid INSPECTION_DATE for the investigation. Features are inspection and investigation attributes; INVESTIGATION_CLOSURE_DATE and NUM_OF_VIOLATIONS are used only to establish the observed label and are not shipped.

Evaluation scope: `retrospective_research`. Public validation is development data. The downloadable labeled holdout is public; it is not cryptographically sealed. No final holdout benchmark score is claimed.

## Measured baseline

The existing runner was used unchanged on public validation. See `evaluation.json` for rows, controls, per-year results and limitations.

```json
{
  "full_model": {
    "auc": 0.8327139861128509,
    "brier": 0.24790027742956666
  },
  "majority_prior": {
    "auc": 0.5,
    "brier": 0.22827952184584274
  },
  "calendar_identity": {
    "auc": 0.5101641068690771,
    "brier": 0.23498036574002323
  }
}
```

## Limitations

- The publisher has discontinued the file, has not updated it since July 2025, and says it will be removed in the near future; freeze a local copy and record the download date and SHA-256.
- An investigation can have multiple inspections; the earliest-inspection dedupe is required to avoid within-investigation leakage.
- NUM_OF_VIOLATIONS is investigation-level and is not necessarily attributable to the specific inspection.
- Some records are incomplete or not QA/QC'd, and narrative fields are free text.
- Investigator names and narrative summaries exist; exclude them and do not use them as features.
- The early years are sparse; most events are concentrated in 2014-2025.
- Water-right type and status attributes live in separate flat files; the first release should stay within the inspection file rather than add a join.
- The publisher has discontinued the file and states that it has not been updated since July 2025; this is a frozen current snapshot, not a live feed.
- No historical vintages or publication ledger are available. At-event feature availability and training-label timing are unverified; the construction is retrospective research, not a forecasting claim.
- Rows are conditioned on a non-null INVESTIGATION_CLOSURE_DATE and at least one observed NUM_OF_VIOLATIONS; unclosed or all-null investigations are excluded. This selection uses outcome observation availability but not the outcome value.
- NUM_OF_VIOLATIONS is investigation-level. The label uses the maximum across inspections for the investigation, so later inspections can contribute to the label even though features come from the earliest inspection.
- INVESTIGATION_CLOSURE_DATE and NUM_OF_VIOLATIONS are post-outcome and are not shipped as features.
- Blank categorical and numeric feature values are preserved as blanks, not imputed to zero. ASSOCIATED_WR_COUNT is blank when ASSOCIATED_WR_TO_INV is blank.
- Earliest-inspection ties are broken by INSPECTION_ID for deterministic row selection.
- No water-right type or status join is used; the construction stays within the inspection CSV.
- Early years are sparse, so split counts and positive counts may be small.
- No persistence score column is available in this source; references.persistence_column is null.
- No uncertainty interval; observed differences do not establish universal headroom

## Loading and reproduction

Verify all downloaded files with `verify_dataset.py`. CSV splits live under `extract/`; `meta.json` declares the target and identifiers. `MANIFEST.json` binds data, source snapshot, code and measured evidence.

To reconstruct without network source drift, extract `source-snapshot.tar.gz` into a new cache directory, install `reproduction/requirements.txt` in an isolated Python environment, then run `python reproduction/dataset_run.py --output NEW_EMPTY_DIRECTORY --source-cache CACHE_DIRECTORY`. Compare the qualification artifact digest with this manifest. This performs full validation and baseline evaluation and may need worker resources.

See `LICENSE.md` for source terms and preserved attribution.
