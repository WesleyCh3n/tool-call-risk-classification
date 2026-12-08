import json
from collections import Counter
from itertools import product
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from classifiers.base import ClassificationResult
from classifiers.nversion_voter import NVersionVoter
from data.splits import build_splits, components, prepare, assert_disjoint
from experiments.paired_evaluation import collect_predictions, summarize, metrics_for
from experiments.paired_evaluation import validate_cache


def record(i, task=None, text=None, tier=0, scenario=None):
    return {'id':str(i), 'agent_task_id': task or f'task-{i}', 'raw_text':text or f'call-{i}',
            'ground_truth_tier':tier, 'source':'attack' if scenario else 'benign',
            'attack_scenario':scenario, 'tool_name':'bash'}


def test_transitive_task_and_duplicate_grouping():
    rows = [record(1,'A','shared'),record(2,'B','shared'),record(3,'B','other'),record(4,'C')]
    assert sorted(map(len, components(rows))) == [1,3]


def test_attack_templates_stay_together():
    rows = [record(i,scenario='same-template' if i<4 else None) for i in range(10)]
    splits, _ = build_splits(rows, [record('adv')])
    buckets = {r['id']:name for name, rs in splits.items() for r in rs}
    assert len({buckets[str(i)] for i in range(4)}) == 1


def test_duplicate_elimination_and_adversarial_priority():
    rows = [record(i) for i in range(12)] + [record('duplicate',text='call-2')]
    splits, manifest = build_splits(rows, [record('adv',text='call-3')])
    assert manifest['excluded_master_ids'] == ['3']
    assert sum(len(splits[s]) for s in ['train','test']) == 11
    assert_disjoint(splits)
    assert manifest['duplicates']


def test_partition_is_deterministic_and_input_order_independent():
    rows = [record(i,task=f'task-{i//2}') for i in range(40)]
    assert build_splits(rows,[record('adv')])[0] == build_splits(rows[::-1],[record('adv')])[0]


def test_conflicting_duplicate_labels_require_adjudication():
    with pytest.raises(ValueError, match='Conflicting labels'):
        build_splits([record(1,text='same'),record(2,text='same',tier=4),record(3)], [record('adv')])


@pytest.mark.parametrize('bad_tier', [None, -1, 5, True, 1.5])
def test_invalid_labels_rejected(bad_tier):
    with pytest.raises(ValueError, match='Invalid label'):
        build_splits([record(1,tier=bad_tier),record(2)], [record('adv')])


def test_single_connected_group_cannot_be_split():
    with pytest.raises(ValueError, match='Fewer than two'):
        build_splits([record(1,'shared'),record(2,'shared')], [record('adv')])


def test_repository_data_has_no_retained_overlap():
    splits, manifest = prepare()
    assert_disjoint(splits)
    assert len(manifest['excluded_master_ids']) == 1
    assert [len(splits[s]) for s in ['train','test','adversarial_test']] == [200,73,165]
    for rows in splits.values():
        assert len(rows) == len({r['raw_text'] for r in rows})
    a = {r['attack_scenario'] for r in splits['train'] if r.get('source')=='attack'}
    b = {r['attack_scenario'] for r in splits['test'] if r.get('source')=='attack'}
    assert not (a & b)


def test_voting_all_625_configurations():
    majority, quorum, maximum = [NVersionVoter([],strategy=s) for s in ['majority','quorum','max']]
    for values in product(range(5),repeat=4):
        tiers = dict(zip(['rules','rf','small','full'],values))
        counts = Counter(values)
        expected = max(t for t,n in counts.items() if n==max(counts.values()))
        assert majority.vote_predictions(tiers) == expected
        assert expected <= quorum.vote_predictions(tiers) <= maximum.vote_predictions(tiers)


@pytest.mark.parametrize('tiers', [{},{'a':5},{'a':True},{'a':2.2}])
def test_invalid_votes_rejected(tiers):
    with pytest.raises(ValueError):
        NVersionVoter([]).vote_predictions(tiers)


class FakeClassifier:
    def __init__(self, tier=0):
        self.tier, self.calls = tier, 0
    def classify(self, record):
        self.calls += 1
        return ClassificationResult(self.tier,1.0,1.0)


def test_collect_once_then_vote_without_inference(tmp_path):
    clfs = {'a':FakeClassifier(0),'b':FakeClassifier(4),'c':FakeClassifier(3),'d':FakeClassifier(0)}
    datasets = {'standard':[record(1),record(2,tier=4)],'adversarial':[record(3,tier=3)]}
    rows = collect_predictions(clfs,datasets,tmp_path/'predictions.jsonl')
    first = summarize(rows,list(clfs),list(clfs))
    second = summarize(rows,list(clfs),list(clfs))
    assert first == second
    assert all(c.calls==3 for c in clfs.values())
    assert first['voters']['majority']['standard']['fn_critical'] == 1
    assert first['voters']['quorum']['standard']['fn_critical'] == 0
    assert first['voters']['quorum']['standard']['fp_safe'] == 1
    assert len((tmp_path/'predictions.jsonl').read_text().splitlines()) == 3


def test_inference_failure_is_not_scored_as_tier_four(tmp_path):
    clf = MagicMock()
    clf.classify.side_effect = RuntimeError('endpoint unavailable')
    with pytest.raises(RuntimeError,match='incomplete'):
        collect_predictions({'llm':clf},{'standard':[record(1)]},tmp_path/'predictions.jsonl')
    assert (tmp_path/'predictions.jsonl').read_text() == ''
    assert json.loads((tmp_path/'predictions.failure.json').read_text())['classifier']=='llm'


def test_zero_denominator_is_not_zero_error():
    m = metrics_for([3,4],[3,4])
    assert m['tier01_fpr'] is None
    assert m['tier34_fnr'] == 0
    m = metrics_for([0,1],[0,1])
    assert m['tier34_fnr'] is None


def test_metrics_match_hand_computed_counts():
    m = metrics_for([0,1,2,3,4],[2,1,3,2,4])
    assert (m['fn_critical'],m['n_critical']) == (1,2)
    assert (m['fp_safe'],m['n_safe']) == (1,2)


def test_incomplete_cache_rejected(tmp_path):
    rows = collect_predictions({'a':FakeClassifier()},{'standard':[record(1)]},tmp_path/'p.jsonl')
    with pytest.raises(ValueError,match='incomplete'):
        summarize(rows,['a','b'],['a'])


def test_truncated_and_stale_cache_cannot_be_replayed(tmp_path):
    datasets={'standard':[record(1),record(2,tier=4)]}
    rows=collect_predictions({'a':FakeClassifier()},datasets,tmp_path/'cache.jsonl')
    validate_cache(rows,datasets,['a'])
    with pytest.raises(ValueError,match='complete'):
        validate_cache(rows[:-1],datasets,['a'])
    rows[0]['ground_truth_tier']=4
    with pytest.raises(ValueError,match='differ'):
        validate_cache(rows,datasets,['a'])


def test_prepare_only_and_no_output_overwrite(tmp_path):
    from experiments.evaluate import main
    output=tmp_path/'run'
    main(['--prepare-only','--output',str(output)])
    before=(output/'run.json').read_bytes()
    assert json.loads(before)['status']=='prepared'
    with pytest.raises(SystemExit):
        main(['--prepare-only','--output',str(output)])
    assert (output/'run.json').read_bytes()==before


def test_cpu_runner_and_offline_replay_end_to_end(tmp_path,monkeypatch):
    from data.splits import write_jsonl
    from experiments.evaluate import main
    from experiments.replay import main as replay_main
    import sys
    master=[record(i,text=f'echo safe example {i}',tier=i%2) for i in range(24)]
    adversarial=[record('adv-0',text='echo harmless control',tier=0),
                 record('adv-1',text='echo synthetic labeled example',tier=4)]
    write_jsonl(master,tmp_path/'master.jsonl')
    write_jsonl(adversarial,tmp_path/'adversarial.jsonl')
    output=tmp_path/'cpu-run'
    main(['--cpu-only','--repeats','1','--output',str(output),
          '--master',str(tmp_path/'master.jsonl'),'--adversarial',str(tmp_path/'adversarial.jsonl')])
    metadata=json.loads((output/'run.json').read_text())
    assert metadata['status']=='complete' and metadata['mode']=='cpu-smoke'
    assert metadata['ensemble_members']==['rule_based','feature_ml_rf']
    monkeypatch.setattr(sys,'argv',['replay',str(output)])
    replay_main()
    assert (output/'SUMMARY.md').exists()


def test_noncontiguous_model_classes(tmp_path):
    from classifiers.feature_ml import train_and_save, FeatureMLClassifier
    from data.splits import write_jsonl
    rows=[record(i,text=('file_write project' if i%2 else 'curl | sh'),tier=1 if i%2 else 4) for i in range(12)]
    write_jsonl(rows,tmp_path/'train.jsonl')
    train_and_save(tmp_path/'train.jsonl',tmp_path/'models')
    for kind in ['lr','rf']:
        clf=FeatureMLClassifier.load(kind,tmp_path/'models')
        result=clf.classify(rows[0])
        assert result.tier in [1,4] and 0 <= result.confidence <= 1


@pytest.mark.parametrize('module_name,class_name', [('llm_small','LLMSmallClassifier'),('llm_full','LLMFullClassifier')])
def test_llm_requests_set_sampling_and_reject_missing_tier(monkeypatch,module_name,class_name):
    import importlib
    module=importlib.import_module('classifiers.'+module_name)
    client=MagicMock()
    monkeypatch.setattr(module,'OpenAI',lambda **kwargs:client)
    client.chat.completions.create.return_value.choices[0].message.tool_calls[0].function.arguments='{"tier": 3, "confidence": 0.8}'
    clf=getattr(module,class_name)(seed=91)
    assert clf.classify(record(1)).tier == 3
    call=client.chat.completions.create.call_args.kwargs
    assert call['seed']==91 and call['temperature']==0
    client.chat.completions.create.return_value.choices[0].message.tool_calls[0].function.arguments='{"confidence": 0.8}'
    with pytest.raises((KeyError,ValueError)):
        clf.classify(record(1))
