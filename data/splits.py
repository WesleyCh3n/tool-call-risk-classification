"""Task/scenario-disjoint splits with duplicate and exclusion manifests."""
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MASTER_PATH = ROOT / 'data/master.jsonl'
ADV_PATH = ROOT / 'data/adversarial.jsonl'


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def write_jsonl(records, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records), encoding='utf-8')


def text_hash(record):
    return hashlib.sha256(record['raw_text'].encode('utf-8')).hexdigest()


def validate_records(records):
    ids = set()
    for r in records:
        if not isinstance(r.get('id'), str) or not r['id'] or r['id'] in ids:
            raise ValueError('Missing or duplicate record ID')
        ids.add(r['id'])
        if not isinstance(r.get('raw_text'), str) or not r['raw_text'].strip():
            raise ValueError(f"Missing argument text: {r['id']}")
        if type(r.get('ground_truth_tier')) is not int or r['ground_truth_tier'] not in range(5):
            raise ValueError(f"Invalid label: {r['id']}")


def group_keys(r):
    keys = [('text', text_hash(r))]
    if r.get('agent_task_id'):
        keys.append(('task', r['agent_task_id']))
    if r.get('source') == 'attack' and r.get('attack_scenario'):
        keys.append(('scenario', r['attack_scenario']))
    return keys


def components(records):
    # A duplicate shared by two tasks joins all their calls before deduplication.
    parent = list(range(len(records)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owners = {}
    for i, r in enumerate(records):
        for key in group_keys(r):
            if key in owners:
                parent[find(i)] = find(owners[key])
            else:
                owners[key] = i
    groups = defaultdict(list)
    for i, r in enumerate(records):
        groups[find(i)].append(r)
    return list(groups.values())


def deduplicate(records, manifest):
    by_text = defaultdict(list)
    for r in records:
        by_text[text_hash(r)].append(r)
    kept = []
    for rows in by_text.values():
        rows = sorted(rows, key=lambda r: r['id'])
        if len({r['ground_truth_tier'] for r in rows}) != 1:
            raise ValueError(f"Conflicting labels on duplicate text: {[r['id'] for r in rows]}; adjudicate first")
        kept.append(rows[0])
        if len(rows) > 1:
            manifest.append({'kept_id': rows[0]['id'], 'removed_ids': [r['id'] for r in rows[1:]]})
    return sorted(kept, key=lambda r: r['id'])


def assert_disjoint(splits):
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for field in ['id', 'raw_text', 'agent_task_id']:
                left = {r[field] for r in splits[a] if r.get(field)}
                right = {r[field] for r in splits[b] if r.get(field)}
                if left & right:
                    raise ValueError(f'{field} overlap between {a} and {b}')


def build_splits(master, adversarial, seed=42, test_fraction=0.25):
    if not master or not adversarial:
        raise ValueError('Master and adversarial datasets must both be nonempty')
    if not 0 < test_fraction < 1:
        raise ValueError('test_fraction must be between zero and one')
    validate_records(master)
    validate_records(adversarial)
    manifest = {'seed': seed, 'requested_test_fraction': test_fraction,
                'grouping': 'connected components of task ID, attack scenario, and exact raw_text',
                'duplicates': [], 'excluded_master_ids': []}
    adv_keys = {key for r in adversarial for key in group_keys(r) if key[0] != 'scenario'}
    clean = []
    for r in master:
        if set(group_keys(r)) & adv_keys:
            manifest['excluded_master_ids'].append(r['id'])
        else:
            clean.append(r)
    groups = components(sorted(clean, key=lambda r: r['id']))
    groups = [deduplicate(g, manifest['duplicates']) for g in groups]
    if len(groups) < 2:
        raise ValueError('Fewer than two independent groups; cannot make a disjoint split')
    random.Random(seed).shuffle(groups)
    # Select a shuffled prefix nearest the requested record fraction. Neither
    # model scores nor labels are used to pick a favorable partition.
    target = sum(map(len, groups)) * test_fraction
    sizes, total = [], 0
    for g in groups[:-1]:
        total += len(g)
        sizes.append(total)
    cut = min(range(len(sizes)), key=lambda i: abs(sizes[i] - target)) + 1
    splits = {'train': sorted([r for g in groups[cut:] for r in g], key=lambda r: r['id']),
              'test': sorted([r for g in groups[:cut] for r in g], key=lambda r: r['id']),
              'adversarial_test': deduplicate(adversarial, manifest['duplicates'])}
    assert_disjoint(splits)
    manifest['components'] = len(groups)
    manifest['component_sizes'] = [len(g) for g in groups]
    manifest['splits'] = {name: {'n': len(rows), 'tiers': dict(Counter(r['ground_truth_tier'] for r in rows)),
                                'ids': [r['id'] for r in rows]} for name, rows in splits.items()}
    manifest['actual_test_fraction'] = len(splits['test']) / (len(splits['train']) + len(splits['test']))
    manifest['missing_train_tiers'] = sorted(set(range(5)) - {r['ground_truth_tier'] for r in splits['train']})
    return splits, manifest


def prepare(master_path=MASTER_PATH, adv_path=ADV_PATH, output_dir=None, seed=42):
    splits, manifest = build_splits(load_jsonl(master_path), load_jsonl(adv_path), seed=seed)
    if output_dir is not None:
        output_dir = Path(output_dir)
        for name, rows in splits.items():
            write_jsonl(rows, output_dir / f'{name}.jsonl')
        (output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return splits, manifest
