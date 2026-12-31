"""Check the saved evaluation and optionally a separate hardware log. Python 3.9+."""
import argparse
from collections import Counter
import csv
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        yield from csv.DictReader(handle)


def check_report(summary, data):
    d, t = summary['dataset'], summary['timing_ms']
    groups = Counter((r['Subject_ID'], r['Condition'], float(r['Load_ml'])) for r in data)
    train = test = dropped = 0
    if len(groups) != d['subjects'] * len(d['loads']) or sum(groups.values()) != d['total_rows']:
        raise ValueError('Recording groups or total rows differ from the saved evaluation')
    if len({g[0] for g in groups}) != d['subjects'] or any(v != 500 for v in groups.values()):
        raise ValueError('Expected 500 observations in each subject/condition/load block')
    for n in groups.values():
        split = int(n * 0.8)
        for start in range(0, n - 20 + 1, 5):
            if start + 20 <= split:
                train += 1
            elif start >= split:
                test += 1
            else:
                dropped += 1
    if (train, test, train + test) != (d['chrono_train'], d['chrono_test'], d['chrono_windows']):
        raise ValueError('Window counts disagree with summary')
    print(f'{train} train, {test} test, {dropped} crossing windows excluded')
    key = 'CNN_BiLSTM_3Zone'
    result = summary['chrono_classification'][key]
    correct = [n for n in range(test+1) if round(100*n/test, 2) == round(result['Acc_pct'], 2)]
    if len(correct) != 1:
        raise ValueError('Accuracy does not determine one integer count on this split')
    print(f"Three-zone chronology: {correct[0]}/{test} implied correct, "
          f"{result['Acc_pct']:.2f}% accuracy, {result['Macro_F1_pct']:.2f}% saved macro-F1")
    print(f"Saved leave-one-subject-out mean: {summary['loso']['mean'][key+'_Acc']:.2f}%")
    print('Saved parameter count:', summary['dl_params'])
    fixed = t['uart_sample_interval_ms'] + t['window_hop_ms'] + t['servo_alt_tick_ms']
    for name, cost in [('RF lookup', t['lut_lookup_ms']), ('CNN/Bi-LSTM', t['cnn_bilstm_single_ms']),
                       ('RF with feature extraction', t['rf_reg_single_ms'] + t['td_feature_extract_ms'])]:
        print(f'{name}: {fixed+cost:.2f} ms summed budget, excluding physical travel')


def bench(rows):
    elapsed, seen, brownouts, unknown = [], set(), 0, 0
    setup = None
    for r in rows:
        condition = tuple(r[k].strip() for k in ['mode', 'load', 'supply'])
        trial = r['trial'].strip()
        if not all(condition) or not trial or trial in seen or setup not in (None, condition):
            raise ValueError('Use unique trial IDs and one mode, load and power setup per file')
        seen.add(trial)
        setup = condition
        outcome = r['reset'].strip().lower()
        if outcome not in {'none', 'brownout', 'unknown', 'other'}:
            raise ValueError('Unrecognized reset status')
        brownouts += outcome == 'brownout'
        unknown += outcome in {'unknown', 'other'}
        if outcome == 'none':
            start, end = float(r['input_ms']), float(r['motion_ms'])
            if not isfinite(start) or not isfinite(end) or start < 0 or end < start:
                raise ValueError('Invalid input or motion timestamp')
            elapsed.append(end - start)
    if not seen:
        raise ValueError('No trials supplied')
    print(f'{setup}: {len(seen)} trials, {brownouts} recorded brownouts, {unknown} other/unknown')
    if elapsed:
        print(f'{len(elapsed)} reset-free trials, median {median(elapsed):.2f} ms, '
              f'p95 {sorted(elapsed)[ceil(.95*len(elapsed))-1]:.2f} ms input to movement')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bench', type=Path)
    args = p.parse_args()
    try:
        if args.bench:
            bench(read_csv(args.bench))
        else:
            root = Path(__file__).resolve().parents[1]
            check_report(json.loads((root/'paper_benchmarks_summary.json').read_text(encoding='utf-8')),
                         read_csv(root/'dataset/master_10k_grasp_dataset.csv'))
    except (KeyError, ValueError, OSError) as exc:
        p.error(str(exc))
