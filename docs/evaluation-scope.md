# Grip evaluation and hardware timing

Run `python tools/verify_grip_results.py` to compare the dataset's recording lengths with [the saved evaluation](../paper_benchmarks_summary.json). This recalculates window counts and timing budgets. Retraining and checking individual predictions are separate experiments.

## How 10,000 observations become 1,880 windows

Four subjects each completed five 500-sample blocks. In each block, use a 20-sample window and a five-sample stride. The first 400 samples give 77 training windows. The remaining 100 give 17 test windows. Three windows would span the boundary and are excluded. Across 20 blocks that gives 1,540 training and 340 test windows, or 81.91% and 18.09% of retained windows.

The three-zone neural classifier reports 94.71% accuracy on this split, consistent with 322 correct out of 340. Its saved macro-F1 is 94.00%. Computing macro-F1 independently requires predictions by class. Leaving out entire subjects gives a separate 76.17% mean accuracy for the neural model, versus 82.61% for calibrated RF. The runtime still reads sEMG. The fingertip force sensor provides training supervision only.

## Component timing and physical measurements

The reported component budget adds a 10 ms sampling interval, 50 ms hop, inference and a 12 ms servo scheduling interval. This gives about 72.00 ms for lookup, 72.95 ms for neural inference and 110.41 ms for RF including feature extraction. These sums cannot establish mechanical response time or guarantee that a power reset will never occur.

For a separate bench test, record a common-clock input and observed motion onset. Keep each load, mode and power setup in a separate CSV with this header.

```csv
trial,mode,load,supply,input_ms,motion_ms,reset
```

Use a unique trial ID and a reset status of `none`, `brownout`, `other` or `unknown`. Log interrupted trials too. Leave missing timestamps blank on reset trials. Use `python tools/verify_grip_results.py --bench trials.csv` to count outcomes and compute the median and nearest-rank p95 over reset-free trials only. Retain the recording procedure, trial count and reset-cause evidence with any summary.

## Source checks

Reviewed [revision 0a873ee508](https://github.com/dimrishashank/EMG-Prosthetic-Hand-Control/commit/0a873ee508a323b26ab3fe37da00a27c487609d2) on 2026-12-31 14:33 UTC.

The data file contains four subject groups of 2,500 records and five load groups of 2,000. The firmware declares a 12 ms servo step. The four held-out subject scores average 76.17% for the neural model and 82.61% for the calibrated random forest.

The split was counted from the CSV. Scores and parameter count come from the saved JSON. No physical measurements were made.

- 1540 train, 340 test, 60 crossing windows excluded
- Three-zone chronology: 322/340 implied correct, 94.71% accuracy, 94.00% saved macro-F1
- Saved leave-one-subject-out mean: 76.17%
- Saved parameter count: 112932
- RF lookup: 72.00 ms summed budget, excluding physical travel
- CNN/Bi-LSTM: 72.95 ms summed budget, excluding physical travel
- RF with feature extraction: 110.41 ms summed budget, excluding physical travel
