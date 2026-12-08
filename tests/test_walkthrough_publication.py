"""Submission guards for output-free sources and explicit missing-evidence states."""
import json
from pathlib import Path

import pandas as pd
import pytest

from explainability.build_walkthroughs import definitions


def test_walkthrough_sources_do_not_publish_execution_outputs():
    paths=sorted(Path('notebooks').glob('*.ipynb'))
    assert {p.name for p in paths} == {'01_Project_and_Age.ipynb','02_Exercise6_Results.ipynb','03_Exercise7_Language.ipynb'}
    for path in paths:
        notebook=json.loads(path.read_text())
        for cell in notebook['cells']:
            if cell['cell_type']=='code':
                assert not cell.get('outputs'), f'{path}: clear outputs or execute a local copy under results/'
                assert cell.get('execution_count') is None


@pytest.mark.parametrize('state',['missing','empty'])
def test_restoration_casebook_missing_or_empty_is_explicit(tmp_path,state):
    if state=='empty':
        folder=tmp_path/'walkthrough_57c0b28';folder.mkdir()
        (folder/'restoration_casebook.json').write_text('[]')
    seen=[]
    source=next(text for kind,text in definitions()['02_Exercise6_Results.ipynb']
                if kind=='code' and text.startswith('casefile='))
    exec(source,{'LOCAL':tmp_path,'json':json,'display':seen.append,'Markdown':str})
    assert seen and 'walkthrough_data' in seen[0]
    if state=='empty':assert 'empty' in seen[0]


def test_missing_language_records_are_not_silently_skipped(tmp_path):
    seen=[]
    aggregate=tmp_path/'aggregate';aggregate.mkdir()
    (aggregate/'language_evaluation_summary.json').write_text('{}')
    namespace={'LOCAL':tmp_path,'E':tmp_path,'TEAM':aggregate,
               'pd':pd,'json':json,'display':seen.append,'Markdown':str,'JSON':lambda x:x}
    for kind,text in definitions()['03_Exercise7_Language.ipynb']:
        if kind=='code' and text.startswith(('lang=','old_file=','record_file=')):
            exec(text,namespace)
    messages='\n'.join(x for x in seen if isinstance(x,str))
    assert 'Optional aggregate language comparison is missing' in messages
    assert 'Historical individual language records are not included in Git' in messages
    assert 'No local language comparison records are available' in messages
