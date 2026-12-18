# Experiment settings

All observations of a location stay in the supplied train/validation split. For each
fold, train a fresh model on its training locations and predict its validation locations.
Concatenate the five held-out prediction tables before calculating overall F1.

| Experiment | Folds | Seeds | Epochs |
|---|---|---|---|
| Original MLP | 0–4 | 0 | 10 |
| Fast MLP training recipe | 0–4 | 0 | 20 |
| Normal S1 + S2 | 0–4 | 0, 1, 2 | 20 |
| Hourly weather | 0–4 | 0, 1, 2 | 20 |
| Sentinel-2 only | 0–4 | 0 | 20 |

Reported results use the final epoch. The execution-only MLP keeps the original
batch size 16 and constant learning rate 0.001. The faster training recipe uses
batch size 4096, 20 epochs and a scheduled peak learning rate of 0.003. These are
different optimization recipes when comparing performance or training time.

The normal/weather recipes use batches of four locations, BF16 GPU training and
a 33 GiB allocator allowance. Changing batch size, precision or the training schedule
creates a different experiment. Runtime also includes input loading and validation.

## Saved model layout

The default result scripts read:

```text
saved-models/
  normal/fold0/seed0/predictions.parquet
  normal/fold0/seed0/weights.pt
  weather/fold0/seed0/predictions.parquet
  weather/fold0/seed0/weights.pt
  ...
```

Use the existing exported files, or copy the final prediction file and checkpoint from
each training run into this layout. `weights.pt` can contain the full Lightning checkpoint
or the exported `state_dict`. Consensus reads `state_dict["class_weights"]`; these come
from training data. Adjust the two path templates in `configs/results.yaml` to your files.
Single-model results only require predictions. `--predictor NAME` selects a comparison.
Training/export paths are given in the README. Standalone export names its output
`epoch_000.parquet`; that identifies the export pass, not the training epoch.

## Scoring

Macro F1 equally averages the six disturbance-class event F1 scores. Binary F1 uses
class-agnostic matching of the existing class-filtered alerts. It is distinct from
micro F1, which pools the six classes' true positives, false positives and false
negatives before computing F1, and from the evaluator's separate `negative_binary` result.

The original strict scorer rejects three Clear Cut events before monitoring starts in
fold 4 (locations 398, 399 and 400). The explicit `--pre-monitoring-events retain`
policy keeps these events and all predictions, with the same one-year warm-up, matching
windows, cutoffs and counters. Unmatched early events remain false negatives. These
outputs are labeled corrected scoring. The default remains the original strict policy.
Training keeps the original behavior: predictions are exported, and invalid operational
scores are skipped with a warning. Corrected scores are calculated separately afterward.

The paper uses the arithmetic mean of all three seeds of the same model and fold,
without class-weight correction; see [paper reproduction](paper_reproduction.md).
The consensus commands above are retained for earlier experiments. Their members
always come from the same held-out fold. The equal-family blend was
the primary mixed comparison in that earlier study; closest-three-of-six was a secondary comparison. Validation
folds informed development, so these results describe this benchmark rather than an
untouched external test set. Hourly weather is a retrospective archive experiment:
past-only valid times do not establish availability in a real-time deployment.
