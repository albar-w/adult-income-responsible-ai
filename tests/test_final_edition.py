"""Final integration guards: source identity, presentation claims and disclosure."""
import hashlib
import json
from pathlib import Path
import re

import nbformat
import numpy as np
import pandas as pd

from explainability.final_audit import tree_fingerprint
from sklearn.tree import DecisionTreeClassifier

E=Path('docs/explainability/evidence')


def test_tree_fingerprint_excludes_padding_but_detects_changed_values():
    import copy
    model=DecisionTreeClassifier(random_state=42).fit([[0],[1],[2],[3]],[0,0,1,1])
    other=copy.deepcopy(model)
    state=other.tree_.__getstate__()
    nodes=state['nodes']
    used=set()
    for name in nodes.dtype.names:
        typ,offset=nodes.dtype.fields[name][:2]
        used.update(range(offset,offset+typ.itemsize))
    padding=sorted(set(range(nodes.dtype.itemsize))-used)
    assert padding
    raw=nodes.view(np.uint8).reshape(len(nodes),nodes.dtype.itemsize)
    raw[:,padding] ^= 0xff
    other.tree_.__setstate__(state)
    assert tree_fingerprint(model)==tree_fingerprint(other)
    other.tree_.threshold[0] += .25
    assert tree_fingerprint(model)!=tree_fingerprint(other)


def test_final_evidence_proves_correct_age_and_actual_models():
    a=json.loads((E/'team_c54a412/alignment.json').read_text())
    assert a['team_commit'].startswith('c54a412') and len(a['team_commit'])==40
    assert a['split_sizes']==[20838,5210,6513] and all(a['verified'].values())
    models=json.loads((E/'team_c54a412/private_model_provenance.json').read_text())
    assert {m['epsilon_total'] for m in models}=={1,2,3,5}
    for m in models:
        assert m['joint_categories']==4 and m['age_definition']['right'] is True
        assert m['age_definition']['edges']==['-inf',37,'inf']
        assert m['age_definition']['bands']==['≤37','>37']
        assert m['rng_draw_order']==[3,1,2,5]
        assert m['team_commit']==a['team_commit']
        for name,key in [('ProjectNotebook.ipynb','baseline_notebook_sha256'),('Question04_Privacy.ipynb','privacy_notebook_sha256')]:
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==m[key]


def test_final_claims_are_computed_from_new_tables():
    s=pd.read_csv(E/'team_c54a412/private_thresholds_and_restorations.csv')
    b=s.query('epsilon_total==3 and threshold==.9 and condition=="noisy"').iloc[0]
    both=s.query('epsilon_total==3 and threshold==.9 and condition=="both"').iloc[0]
    assert (b.n_errors,b.n_high_confidence_errors,b.false_positives,b.false_negatives)==(909,115,12,103)
    assert both.corrected==0
    c=pd.read_csv(E/'team_c54a412/baseline_private_comparison.csv').query('epsilon_total==3 and cohort=="private_error_confidence_ge_0.9" and condition=="both"').iloc[0]
    assert (c.shared_baseline_private_errors,c.noise_increases_wrong_probability,c.noise_decreases_wrong_probability,c.noise_unchanged_wrong_probability)==(115,10,2,103)
    r=pd.read_csv(E/'language_c54a412/review_summary.csv')
    assert (r.n.sum(),r.prose_automatic_accept.sum(),r.prose_assistant_delivery_allowed.sum(),r.bounded_valid_selection.sum())==(22,9,7,22)
    p=json.loads((E/'team_c54a412/final_reproduction.json').read_text())
    assert p['two_fresh_training_runs'] and p['source_notebooks_unchanged']
    assert p['Q3_repeat_validation_test_weights_oracles_and_mixture_probabilities_identical']
    assert all(m['repeat_fit_identical'] and m['repeat_SHAP_32_rows_identical'] for m in p['models'])




def test_independent_review_packet_escapes_generated_markup_and_starts_pending(tmp_path):
    from explainability.human_review import build
    records=[{'payload':{'audience':'user','prediction':'>50K','sample_id':'do-not-publish'},
        'B_original_prose':{'raw_text':'<script>unsafe()</script>','issues':[]},
        'reviewed_prose_text':'safe fallback','C_bounded_selection':{'text':'bounded text','fact_ids':['prediction']},
        'A_template':{'text':'template text'},'assistant_review':{'semantically_faithful':False},
        'reviewed_prose_delivery_allowed':False}]
    path=tmp_path/'records.json';path.write_text(json.dumps(records));out=tmp_path/'packet.html'
    assert build(path,out)==1
    text=out.read_text()
    assert '<script>unsafe()</script>' not in text
    assert '&lt;script&gt;unsafe()&lt;/script&gt;' in text
    assert 'do-not-publish' not in text
    assert '<option value="pending">Pending</option>' in text
    assert 'Independent human review is pending' in text

from explainability.review_notebooks import public_waterfall, HIDDEN_FEATURES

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
