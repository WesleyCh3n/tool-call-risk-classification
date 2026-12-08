"""Recompute metrics and voters offline, verifying the saved dataset snapshots."""
import argparse
import json
from pathlib import Path

from data.splits import load_jsonl
from experiments.paired_evaluation import summarize, validate_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path)
    args = parser.parse_args()
    root = args.run_directory
    metadata = json.loads((root/'run.json').read_text(encoding='utf-8'))
    if metadata['status'] != 'complete':
        raise ValueError('Refusing to replay an incomplete inference run')
    datasets = {'standard':load_jsonl(root/'splits/test.jsonl'),
                'adversarial':load_jsonl(root/'splits/adversarial_test.jsonl')}
    for i, seed in enumerate(metadata['model_seeds'],1):
        rows = load_jsonl(root/f'predictions-repeat-{i}.jsonl')
        validate_cache(rows,datasets,metadata['classifier_names'])
        actual = summarize(rows,metadata['classifier_names'],metadata['ensemble_members'])
        actual['model_seed'] = seed
        expected = json.loads((root/f'metrics-repeat-{i}.json').read_text(encoding='utf-8'))
        if actual != expected:
            raise ValueError(f'Repeat {i} does not reproduce the saved report')
        print(f'Repeat {i}: exact offline replay passed')


if __name__ == '__main__':
    main()
