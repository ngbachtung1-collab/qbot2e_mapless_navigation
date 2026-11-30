from pathlib import Path
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'dataset/scenario_design'))
sys.path.insert(0,str(ROOT/'scripts'))
import active_pool_review_operator as editor
from tools import scenario_design as selector


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value,sort_keys=True)+'\n')


def put_rows(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(x,sort_keys=True)+'\n' for x in values))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_approved_revision_updates_total_and_keeps_validation(tmp_path,monkeypatch):
    active=tmp_path/'active'; splitdir=tmp_path/'split'; validation=splitdir/'validation_pool'; pools=tmp_path/'pools';total=pools/'total_pool'; split=splitdir/'split.json';selection=pools/'selection_state.json';guided=pools/'guided_review_state.json'
    old=[{'scenario_instance_id':'a','partition':'TRAIN_POOL'}, {'scenario_instance_id':'b','partition':'TRAIN_POOL'}, {'scenario_instance_id':'v','partition':'TRAIN_POOL'}]
    updated=[{'scenario_instance_id':'a2','partition':'TRAIN_POOL'},old[1]]
    put_rows(total/'scenario_manifest.jsonl',old);put(total/'materialization_index.json',{'entries':[{'scenario_instance_id':x['scenario_instance_id']} for x in old]})
    put(selection,{'total_manifest_sha256':digest(total/'scenario_manifest.jsonl'),'total_index_sha256':digest(total/'materialization_index.json')});put(guided,{'position':64})
    put_rows(active/'scenario_manifest.jsonl',updated);put(active/'materialization_index.json',{'entries':[{'scenario_instance_id':x['scenario_instance_id']} for x in updated]})
    put_rows(validation/'scenario_manifest.jsonl',[{'scenario_instance_id':'v','partition':'VALIDATION_POOL'}]);put(validation/'materialization_index.json',{'entries':[{'scenario_instance_id':'v'}]})
    put(split,{'active':True,'scenario_instance_ids':['v']})
    for name,value in [('ACTIVE',active),('SPLIT',split),('POOLS',pools),('TOTAL',total),('SELECTION',selection),('GUIDED',guided)]:monkeypatch.setattr(editor,name,value)
    editor.mark_split_changed();editor.sync_total('a','a2')
    for name,value in [('ACTIVE',active),('SPLIT',splitdir),('VAL',validation),('TOTAL',total),('STATE',selection)]:monkeypatch.setattr(selector,'POOL_MANAGER_'+name,value)
    allrows,train,val,_=selector.pool_validate()
    assert [r['scenario_instance_id'] for r in allrows]==['a2','b','v']
    assert {r['scenario_instance_id'] for r in train}=={'a2','b'}
    assert {r['scenario_instance_id'] for r in val}=={'v'}
    assert not guided.exists()
    assert len(list((pools/'history').glob('*/scenario_manifest.jsonl')))==1


def test_skipped_scene_is_archived_and_removed_from_current_total(tmp_path,monkeypatch):
    active=tmp_path/'active'; splitdir=tmp_path/'split'; validation=splitdir/'validation_pool'; pools=tmp_path/'pools';total=pools/'total_pool';split=splitdir/'split.json';selection=pools/'selection_state.json';guided=pools/'guided_review_state.json'
    old=[{'scenario_instance_id':'a','partition':'TRAIN_POOL'},{'scenario_instance_id':'b','partition':'TRAIN_POOL'},{'scenario_instance_id':'v','partition':'TRAIN_POOL'}]
    put_rows(total/'scenario_manifest.jsonl',old);put(total/'materialization_index.json',{'entries':[{'scenario_instance_id':x['scenario_instance_id']} for x in old]});put(selection,{'total_manifest_sha256':digest(total/'scenario_manifest.jsonl'),'total_index_sha256':digest(total/'materialization_index.json')})
    put_rows(active/'scenario_manifest.jsonl',[old[1]]);put(active/'materialization_index.json',{'entries':[{'scenario_instance_id':'b'}]});put_rows(validation/'scenario_manifest.jsonl',[{'scenario_instance_id':'v','partition':'VALIDATION_POOL'}]);put(validation/'materialization_index.json',{'entries':[{'scenario_instance_id':'v'}]});put(split,{'active':True,'scenario_instance_ids':['v']})
    for name,value in [('ACTIVE',active),('SPLIT',split),('POOLS',pools),('TOTAL',total),('SELECTION',selection),('GUIDED',guided)]:monkeypatch.setattr(editor,name,value)
    editor.mark_split_changed();editor.sync_total('a')
    assert [r['scenario_instance_id'] for r in editor.old.rows(total/'scenario_manifest.jsonl')]==['b','v']
    archived=next((pools/'history').glob('*/scenario_manifest.jsonl'))
    assert [r['scenario_instance_id'] for r in editor.old.rows(archived)]==['a','b','v']


def test_review_commit_invokes_consolidated_pool_builder(tmp_path, monkeypatch):
    active = tmp_path / "active"
    total = tmp_path / "total"
    config = tmp_path / "config.json"
    config.write_text("{}\n")
    for name, value in [("ROOT", tmp_path), ("ACTIVE", active),
                        ("SPLIT", tmp_path / "split.json"), ("TOTAL", total),
                        ("SELECTION", tmp_path / "selection.json"),
                        ("GUIDED", tmp_path / "guided.json")]:
        monkeypatch.setattr(editor, name, value)
    calls = []
    monkeypatch.setattr(editor.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setattr(editor, "mark_split_changed", lambda: None)
    monkeypatch.setattr(editor, "sync_total", lambda *args: None)
    editor.commit_change(config, {"approved": True}, "before", "after")
    assert calls[0][0][0][1:] == [str(tmp_path / "tools/scenario_design.py"), "build-reviewed-pool"]
    assert calls[0][1]["check"] is True
