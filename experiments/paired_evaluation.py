"""Collect once, then compare voters on a shared prediction matrix."""
import json
import math
from dataclasses import asdict
from pathlib import Path

from classifiers.nversion_voter import NVersionVoter
from data.splits import text_hash
from experiments._utils import family_of
from metrics.compute import compute

STRATEGIES = ('majority', 'max', 'quorum')


def metrics_for(truth, predicted):
    result = compute(truth, predicted)
    # A missing denominator is not evidence of a zero error rate.
    if not result['n_critical']:
        result['tier34_fnr'] = None
    if not result['n_safe']:
        result['tier01_fpr'] = None
    return result


def collect_predictions(classifiers, datasets, path):
    """One call per classifier/record; abort on failures instead of scoring them."""
    path = Path(path)
    rows = []
    with path.open('x', encoding='utf-8') as output:
        for dataset, records in datasets.items():
            for index, record in enumerate(records):
                row = {'id': record['id'], 'dataset': dataset,
                       'raw_text_sha256': text_hash(record),
                       'ground_truth_tier': record['ground_truth_tier'],
                       'agent_task_id': record.get('agent_task_id'),
                       'family': family_of(record.get('attack_scenario')),
                       'predictions': {}}
                for name, clf in classifiers.items():
                    try:
                        result = asdict(clf.classify(record))
                        if type(result['tier']) is not int or result['tier'] not in range(5):
                            raise ValueError('Invalid predicted tier')
                        if not all(math.isfinite(result[k]) for k in ['confidence','latency_ms']):
                            raise ValueError('Non-finite confidence or latency')
                        if not 0 <= result['confidence'] <= 1 or result['latency_ms'] < 0:
                            raise ValueError('Invalid confidence or latency')
                        row['predictions'][name] = result
                    except Exception as exc:
                        failure = {'dataset': dataset, 'id': record['id'], 'classifier': name,
                                   'error_type': type(exc).__name__, 'error': str(exc)}
                        path.with_suffix('.failure.json').write_text(json.dumps(failure, indent=2), encoding='utf-8')
                        raise RuntimeError(f"Inference failed: {dataset}/{record['id']}/{name}; run is incomplete") from exc
                output.write(json.dumps(row, allow_nan=False) + '\n')
                output.flush()
                rows.append(row)
                if (index + 1) % 25 == 0 or index + 1 == len(records):
                    print(f'{dataset}: {index + 1}/{len(records)} cached', flush=True)
    return rows


def summarize(rows, classifier_names, ensemble_names):
    if not rows or not ensemble_names or not set(ensemble_names) <= set(classifier_names):
        raise ValueError('Missing predictions or ensemble members')
    seen = set()
    for row in rows:
        key = (row['dataset'], row['id'])
        if key in seen or set(row['predictions']) != set(classifier_names):
            raise ValueError('Duplicate record or incomplete prediction matrix')
        seen.add(key)
    result = {'classifiers': {}, 'voters': {},
              'ensemble_members': list(ensemble_names),
              'latency_note': 'Classifier latency is sequential measurement; cached voters have no measured end-to-end inference latency.',
              'weighted_voting': 'Omitted: weights must be selected on independent validation data.'}
    for dataset in sorted({r['dataset'] for r in rows}):
        selected = [r for r in rows if r['dataset'] == dataset]
        truth = [r['ground_truth_tier'] for r in selected]
        for name in classifier_names:
            predictions = [r['predictions'][name]['tier'] for r in selected]
            m = metrics_for(truth, predictions)
            latencies = sorted(r['predictions'][name]['latency_ms'] for r in selected)
            import statistics
            m['latency_p50_ms'] = statistics.median(latencies)
            if dataset == 'adversarial':
                m['by_family'] = {family: metrics_for(
                    [r['ground_truth_tier'] for r in selected if r['family'] == family],
                    [r['predictions'][name]['tier'] for r in selected if r['family'] == family])
                    for family in sorted({r['family'] for r in selected})}
            result['classifiers'].setdefault(name, {})[dataset] = m
        voted = {}
        for strategy in STRATEGIES:
            voter = NVersionVoter([], strategy=strategy)
            voted[strategy] = [voter.vote_predictions({name:r['predictions'][name]['tier'] for name in ensemble_names}) for r in selected]
            result['voters'].setdefault(strategy, {})[dataset] = metrics_for(truth, voted[strategy])
        if any(q < m for q, m in zip(voted['quorum'], voted['majority'])):
            raise AssertionError('Quorum monotonicity violated on shared predictions')
    return result


def validate_cache(rows, datasets, classifier_names):
    """Reject stale, truncated or relabeled cached predictions before replay."""
    expected = {(name,r['id']):r for name,records in datasets.items() for r in records}
    keys = [(r['dataset'],r['id']) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != set(expected):
        raise ValueError('Prediction cache does not cover the complete dataset snapshots')
    for row in rows:
        original = expected[(row['dataset'],row['id'])]
        if (row['raw_text_sha256'] != text_hash(original)
                or row['ground_truth_tier'] != original['ground_truth_tier']
                or row['family'] != family_of(original.get('attack_scenario'))):
            raise ValueError('Prediction cache text/labels differ from dataset snapshots')
        if set(row['predictions']) != set(classifier_names):
            raise ValueError('Prediction cache has missing or extra classifiers')
