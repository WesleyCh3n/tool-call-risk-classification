"""Reproducible evaluation of the five classifiers and three voting rules (no tool execution)."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from data.splits import MASTER_PATH, ADV_PATH, ROOT, prepare, write_jsonl


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_output(*args):
    try:
        return subprocess.check_output(['git', *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unavailable'


def rate(m, kind):
    numerator, denominator = ('fn_critical','n_critical') if kind == 'fnr' else ('fp_safe','n_safe')
    n, d = m[numerator], m[denominator]
    return f'{n}/{d} ({100*n/d:.1f}%)' if d else 'N/A (0 eligible calls)'


def write_summary(output, reports, mode):
    lines = ['# Evaluation', '', f'Mode: {mode}. See run.json for provenance.', '',
             'All voters within a repeat use exactly the same component predictions.',
             'Labels remain subject to author adjudication; no payloads were executed.', '',
             '| Repeat | Dataset | Classifier/voter | Macro F1 | High-risk misses | Low-risk escalations |',
             '| --- | --- | --- | ---: | --- | --- |']
    for i, report in enumerate(reports):
        for category in ['classifiers','voters']:
            for name, datasets in report[category].items():
                for dataset, m in datasets.items():
                    lines.append(f"| {i+1} | {dataset} | {name} | {m['macro_f1']:.3f} | {rate(m,'fnr')} | {rate(m,'fpr')} |")
    lines += ['', 'Classifier medians are in metrics-repeat-*.json. Ensemble end-to-end latency was not measured.',
              'No voter weights were tuned on test data.']
    (output / 'SUMMARY.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--with-llm', action='store_true', help='Require both configured Qwen endpoints; never silently fall back')
    mode.add_argument('--cpu-only', action='store_true', help='Rules/RF/LR smoke run; not the four-member paper ensemble')
    mode.add_argument('--prepare-only', action='store_true', help='Only inspect splits and prepare label-review records')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    parser.add_argument('--master', type=Path, default=MASTER_PATH)
    parser.add_argument('--adversarial', type=Path, default=ADV_PATH)
    parser.add_argument('--seed', type=int, default=42, help='Split seed; freeze before looking at performance')
    parser.add_argument('--model-seed', type=int, default=42)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    if args.output.exists():
        parser.error('Output already exists; choose a new directory to preserve run provenance')
    args.output.mkdir(parents=True)
    metadata = {'schema_version': 1, 'status': 'started',
                'started_utc': datetime.now(timezone.utc).isoformat(),
                'git_commit': git_output('rev-parse','HEAD'),
                'git_status': git_output('status','--short'),
                'python': platform.python_version(), 'platform': platform.platform(),
                'mode': 'four-member-ensemble' if args.with_llm else ('prepare-only' if args.prepare_only else 'cpu-smoke'),
                'split_seed': args.seed, 'model_seeds': [args.model_seed+i for i in range(args.repeats)],
                'training_seed': 42,
                'temperature': 0.0, 'llm_seed_note': 'An explicit seed does not guarantee deterministic GPU inference.',
                'label_status': 'Existing labels; human adjudication is not certified by this run.',
                'source_sha256': {str(p.relative_to(ROOT)):sha256(p) for directory in ['data','classifiers','experiments','metrics'] for p in (ROOT / directory).glob('*.py')}}
    save_json(args.output / 'run.json', metadata)
    try:
        metadata['input_sha256'] = {'master':sha256(args.master), 'adversarial':sha256(args.adversarial)}
        splits, split_manifest = prepare(args.master, args.adversarial, args.output / 'splits', args.seed)
        # Audit all retained records rather than guessing corrected labels from strings.
        review = [{'split':name, **r, 'reviewer':'', 'review_decision':'', 'review_reason':''}
                  for name, rows in splits.items() for r in rows]
        write_jsonl(review, args.output / 'label_review.jsonl')
        print('Split counts:', {k:len(v) for k,v in splits.items()}, flush=True)
        if split_manifest['missing_train_tiers']:
            print('WARNING: tiers absent from training:', split_manifest['missing_train_tiers'], flush=True)
        if args.prepare_only:
            metadata['status'] = 'prepared'
            return
        from classifiers.feature_ml import train_and_save, FeatureMLClassifier
        from classifiers.rule_based import RuleBasedClassifier
        from experiments.paired_evaluation import collect_predictions, summarize, validate_cache
        metadata['packages'] = {name:importlib.metadata.version(name) for name in ['numpy','scikit-learn','joblib']}
        if args.with_llm:
            metadata['packages']['openai'] = importlib.metadata.version('openai')
        models = args.output / 'models'
        train_and_save(args.output / 'splits/train.jsonl', models_dir=models)
        metadata['model_artifact_sha256'] = {p.name:sha256(p) for p in models.glob('*.joblib')}
        reports = []
        for repeat in range(args.repeats):
            classifiers = {'rule_based':RuleBasedClassifier(),
                           'feature_ml_rf':FeatureMLClassifier.load('rf', models),
                           'feature_ml_lr':FeatureMLClassifier.load('lr', models)}
            ensemble = ['rule_based','feature_ml_rf']
            if args.with_llm:
                from classifiers.llm_small import LLMSmallClassifier
                from classifiers.llm_full import LLMFullClassifier
                for name, cls in [('llm_small',LLMSmallClassifier), ('llm_full',LLMFullClassifier)]:
                    clf = cls(seed=args.model_seed+repeat, temperature=0.0)
                    classifiers[name] = clf
                    ensemble.append(name)
                    # Fail visibly if a requested endpoint is unavailable.
                    clf.warmup(n=3)
                    # Record the serving endpoint: a remote/shared host is not the local vLLM config.
                    metadata.setdefault('llm_models', {})[name] = {'model': clf.model, 'base_url': clf.base_url}
            metadata['classifier_names'] = list(classifiers)
            metadata['ensemble_members'] = ensemble
            save_json(args.output / 'run.json', metadata)
            datasets = {'standard': splits['test'], 'adversarial': splits['adversarial_test']}
            predictions = collect_predictions(classifiers, datasets, args.output / f'predictions-repeat-{repeat+1}.jsonl')
            validate_cache(predictions, datasets, list(classifiers))
            report = summarize(predictions, list(classifiers), ensemble)
            report['model_seed'] = args.model_seed+repeat
            reports.append(report)
            save_json(args.output / f'metrics-repeat-{repeat+1}.json', report)
        write_summary(args.output, reports, metadata['mode'])
        metadata['status'] = 'complete'
        print('Complete:', args.output, flush=True)
    except Exception as exc:
        metadata['status'] = 'failed'
        metadata['failure_type'] = type(exc).__name__
        metadata['failure_message'] = str(exc)
        raise
    finally:
        metadata['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save_json(args.output / 'run.json', metadata)


if __name__ == '__main__':
    main()
