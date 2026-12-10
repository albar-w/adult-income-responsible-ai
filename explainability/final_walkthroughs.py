"""Execute the standalone Q6/Q7 notebook; optionally project existing local figures."""
import argparse
import json
from pathlib import Path
import sys
import nbformat
from .review_notebooks import redact_execution_diagnostics

def project_figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import shap
    from .review_notebooks import public_waterfall, CASE_LABELS
    from .cli import write_json
    out=Path('docs/explainability/evidence/walkthrough_c54a412')
    cases=json.loads(Path('results/walkthrough_c54a412/restoration_casebook.json').read_text())
    manifest=[]
    for i,c in enumerate(cases):
        ref,values=public_waterfall(c)
        shap.plots.waterfall(shap.Explanation(values=values.to_numpy(),base_values=ref,feature_names=list(values.index)),max_display=5,show=False)
        fig=plt.gcf();fig.set_size_inches(10,5);plt.title(CASE_LABELS[c['purpose']]+'; P(>50K)',fontsize=11)
        fig.tight_layout();name='public_'+c['purpose']+'.png';fig.savefig(out/name,dpi=140);plt.close(fig)
        manifest.append({'title':chr(65+i)+' — '+CASE_LABELS[c['purpose']],'figure':name})
    write_json(out/'public_illustrations.json',manifest)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--project-figures',action='store_true')
    p.add_argument('--output', type=Path, help='Save execution to a separate notebook instead of replacing the submitted copy')
    p.add_argument('--cwd', type=Path, help='Kernel working directory (default: repository root)')
    a=p.parse_args()
    if a.project_figures:project_figures()
    if not a.execute:return
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    root = Path(__file__).resolve().parents[1]
    for path in [root / 'Question06_07_Explainability.ipynb']:
        book=nbformat.read(path,as_version=4)
        for cell in book.cells:
            if cell.cell_type=='code':cell.outputs=[];cell.execution_count=None
        manager=KernelManager(kernel_name='python3')
        manager.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
        try:NotebookClient(book,km=manager,timeout=180,resources={'metadata':{'path':str((a.cwd or root).resolve())}}).execute()
        finally:
            if manager.has_kernel:manager.shutdown_kernel(now=True)
        # Preserve the integrated notebook's explicit mode/replay status messages.
        # Unexpected streams still fail the existing diagnostic publication check.
        status_prefixes = ('Mode:', 'Verified ε=3 edition claims',
                           'Fresh LLM generation disabled.',
                           'Complete private 22-case replay not enabled;',
                           'All 22 frozen generations, recorded assistant decisions,')
        for cell in book.cells:
            for output in cell.get('outputs', []):
                if output.output_type == 'stream' and output.get('name') == 'stdout':
                    if not output.text.strip().startswith(status_prefixes):
                        raise ValueError('Unexpected stdout: inspect before publication')
                    output.output_type = 'display_data'
                    output.data = {'text/plain': output.pop('text')}
                    output.pop('name', None)
                    output.metadata = {}
        redact_execution_diagnostics(book,root/'results/notebook_diagnostics'/(path.stem+'.txt'))
        for c in book.cells:
            c.metadata={}
            for o in c.get('outputs',[]):
                o.pop('transient',None)
                if 'metadata' in o:o['metadata']={}
        target = a.output or path
        nbformat.validate(book);nbformat.write(book,target)
        print('Executed',target,flush=True)


if __name__=='__main__':main()
