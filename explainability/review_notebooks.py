"""Current SHAP disclosure projection and execution-diagnostic handling."""
from pathlib import Path
import nbformat
import numpy as np
import pandas as pd

HIDDEN_FEATURES = {'age','age_band','age_bin','sex','race','native-country','relationship'}

CASE_LABELS = {
    'corrected_error':'Error corrected after restoration',
    'introduced_error':'New error after restoration',
    'reduced_wrong_confidence_same_prediction':'Lower confidence, same wrong prediction',
    'increased_wrong_confidence':'Higher confidence in a wrong prediction',
    'no_effect_on_error':'No change for this error',
    'high_confidence_FP':'High-confidence false positive',
    'high_confidence_FN':'High-confidence false negative',
}

def public_waterfall(case, top=4):
    """Retain top nonrestricted contributions; combine EVERY other contribution.

    Withholding values/IDs does not imply anonymity. The combined bar is a sum,
    not a newly estimated attribution, and the sum still explains the same P(>50K).
    """
    values=pd.Series(case['grouped_shap'],dtype=float)
    allowed=[c for c in values.index if c.lower() not in HIDDEN_FEATURES
             and not c.lower().startswith(('age','sex'))]
    selected=values[allowed].sort_values(key=abs,ascending=False).head(top)
    hidden=[c for c in values.index if c not in selected.index]
    projected=selected.copy()
    projected.loc['Other contributions (detail withheld)']=float(values[hidden].sum())
    reference=float(case['reference_probability'])
    assert np.isclose(projected.sum(),values.sum(),rtol=0,atol=1e-12)
    assert np.isfinite(projected).all() and np.isfinite(reference)
    return reference,projected

def redact_execution_diagnostics(book,local_log):
    """Only the known optional UI warning is replaceable, with an explicit note.

    Unknown streams fail closed: a new warning/stdout could be scientific output
    or contain a private path. Never silently erase it to pass publication checks.
    """
    diagnostics=[]
    for cell in book.cells:
        cleaned=[]
        for output in cell.get('outputs',[]):
            if output.output_type=='stream':
                if (output.get('name')!='stderr' or 'TqdmWarning: IProgress not found' not in output.text):
                    raise ValueError('Unexpected execution stream: inspect locally before publication')
                diagnostics.append(output.text)
                cleaned.append(nbformat.v4.new_output('display_data',data={'text/markdown':
                    '**Runtime presentation note — diagnostic redacted:** an optional progress-widget '
                    'warning included a local environment path. Its full text is retained only in the '
                    'ignored local build log. This affects progress display, not the scientific results.'}))
            else:cleaned.append(output)
        if cell.cell_type=='code':cell.outputs=cleaned
    if diagnostics:
        local_log=Path(local_log);local_log.parent.mkdir(parents=True,exist_ok=True)
        local_log.write_text('\n'.join(diagnostics))
    return len(diagnostics)
