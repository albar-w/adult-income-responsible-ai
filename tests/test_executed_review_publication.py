"""Executed review copies are intentional; audit their allowed output projection."""
import hashlib
import json
from pathlib import Path
import re

import nbformat
import numpy as np
import pytest

from explainability.review_notebooks import public_waterfall,HIDDEN_FEATURES,redact_execution_diagnostics


def textual_outputs(book):
    texts=[]
    for cell in book.cells:
        for output in cell.get('outputs',[]):
            if output.output_type=='stream':texts.append(output.text)
            for mime,value in output.get('data',{}).items():
                if mime!='image/png':texts.append(json.dumps(value) if not isinstance(value,str) else value)
    return '\n'.join(texts)


def test_executed_review_copies_exist_and_have_no_private_payloads():
    names=['01_Project_and_Age','02_Exercise6_Results','03_Exercise7_Language']
    for name in names:
        path=Path('notebooks/history/57c0b28')/(name+'_executed.ipynb')
        book=nbformat.read(path,as_version=4);nbformat.validate(book)
        canonical=Path('notebooks/history/57c0b28')/(name+'.ipynb')
        assert book.metadata.review_publication.canonical_source_sha256==hashlib.sha256(canonical.read_bytes()).hexdigest()
        assert book.metadata.review_publication.source_commit=='57c0b28'
        assert 'widgets' not in book.metadata
        code=[c for c in book.cells if c.cell_type=='code']
        assert code and all(c.execution_count is not None for c in code)
        for cell in code:
            assert not cell.metadata
            for output in cell.outputs:
                assert output.output_type not in ['error','stream']
                assert 'application/json' not in output.get('data',{})
        text=textual_outputs(book)
        assert not re.search(r'/Users/|/private/|file://|Traceback|BEGIN .*PRIVATE KEY',text)
        assert not re.search(r'\b(?:sample_id|sensitive_original|sensitive_noisy|raw_text|raw_selection)\b',text)
        assert not re.search(r'<script\b|<iframe\b|(?:href|src)=[\"\x27](?:https?://|file:)',text,re.I)
        assert not re.search(r'/Users/|/private/|file://',json.dumps(book.metadata))


def test_review_copies_retain_expected_figures_and_excerpts():
    counts=[]
    table_counts=[]
    for p in sorted(Path('notebooks/history/57c0b28').glob('*_executed.ipynb')):
        book=nbformat.read(p,as_version=4)
        outputs=[o for c in book.cells for o in c.get('outputs',[])]
        counts.append(sum('image/png' in o.get('data',{}) for o in outputs))
        tables=[table for o in outputs for table in re.findall(r'<table\b.*?</table>',o.get('data',{}).get('text/html',''),re.S)]
        assert all(re.search(r'<tbody>\s*<tr>',table) for table in tables)
        table_counts.append(len(tables))
        if p.name.startswith('02'):
            text=textual_outputs(book)
            assert text.count('### Illustration ')==7
            assert 'not anonymization' in text
        if p.name.startswith('03'):
            text=textual_outputs(book)
            assert text.count('### Language excerpt ')==5
            assert text.count('<blockquote>')==9  # four prose, two fallbacks, two bounded texts, one failure sentence
            assert 'single-sentence excerpt' in text and 'Redaction' in text
            assert 'assistant review' in text and 'human review' in text
    assert counts==[1,12,0]
    assert table_counts==[8,8,2]


def test_waterfall_projection_is_exact_and_omits_restricted_feature_detail():
    source={'reference_probability':.24,'grouped_shap':{'age_band':.03,'sex':-.01,'race':.02,
        'relationship':.04,'native-country':.01,'capital-gain':.12,'education-num':-.06,
        'occupation':.05,'hours-per-week':.04,'workclass':.01}}
    reference,projected=public_waterfall(source)
    assert reference==.24 and len(projected)==5
    assert not set(projected.index)&HIDDEN_FEATURES
    assert np.isclose(projected.sum(),sum(source['grouped_shap'].values()),atol=1e-12)
    for name,value in projected.iloc[:-1].items():assert value==source['grouped_shap'][name]
    assert projected.index[-1]=='Other contributions (detail withheld)'


def test_only_known_presentation_diagnostic_can_be_redacted(tmp_path):
    def book(text):
        cell=nbformat.v4.new_code_cell('pass')
        cell.outputs=[nbformat.v4.new_output('stream',name='stderr',text=text)]
        return nbformat.v4.new_notebook(cells=[cell])
    message='optional UI library: TqdmWarning: IProgress not found; local diagnostic details'
    b=book(message);log=tmp_path/'diagnostics.txt'
    assert redact_execution_diagnostics(b,log)==1 and log.read_text()==message
    assert 'diagnostic redacted' in textual_outputs(b)
    assert message not in textual_outputs(b)
    with pytest.raises(ValueError):redact_execution_diagnostics(book('unexpected output'),log)
