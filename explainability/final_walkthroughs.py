"""Project current SHAP figures and execute the single submission notebooks."""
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
    a=p.parse_args()
    if a.project_figures:project_figures()
    if not a.execute:return
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    for path in sorted(Path('notebooks').glob('*.ipynb')):
        book=nbformat.read(path,as_version=4)
        for cell in book.cells:
            if cell.cell_type=='code':cell.outputs=[];cell.execution_count=None
        manager=KernelManager(kernel_name='python3')
        manager.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
        try:NotebookClient(book,km=manager,timeout=180,resources={'metadata':{'path':str(Path.cwd())}}).execute()
        finally:
            if manager.has_kernel:manager.shutdown_kernel(now=True)
        redact_execution_diagnostics(book,Path('results/notebook_diagnostics')/(path.stem+'.txt'))
        for c in book.cells:
            c.metadata={}
            for o in c.get('outputs',[]):
                o.pop('transient',None)
                if 'metadata' in o:o['metadata']={}
        nbformat.validate(book);nbformat.write(book,path)
        print('Executed',path,flush=True)


if __name__=='__main__':main()
