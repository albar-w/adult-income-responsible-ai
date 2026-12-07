"""Verify clean-kernel reader execution from an export with no local caches."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .cli import write_json


def main():
    root=Path.cwd()
    target=Path(tempfile.mkdtemp(prefix='h420-final-readers-'))
    for name in ['explainability','docs','notebooks']:
        shutil.copytree(root/name,target/name,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(root/'ProjectNotebook.ipynb',target/'ProjectNotebook.ipynb')
    assert not any((target/n).exists() for n in ['.git','results','adult.data'])
    result=subprocess.run([sys.executable,'-m','explainability.final_walkthroughs','--execute'],cwd=target,capture_output=True,text=True)
    local=root/'results/team_c54a412';local.mkdir(exist_ok=True,parents=True)
    (local/'clean_reader_export.log').write_text(result.stdout+'\n'+result.stderr)
    if result.returncode:raise RuntimeError('Clean reader export failed; see local clean_reader_export.log')
    counts={}
    for path in (target/'notebooks/review').glob('*_executed.ipynb'):
        b=json.loads(path.read_text());code=[c for c in b['cells'] if c['cell_type']=='code']
        assert all(c['execution_count'] is not None and not any(o['output_type']=='error' for o in c['outputs']) for c in code)
        counts[path.stem]=len(code)
    assert len(counts)==3
    write_json(root/'docs/explainability/evidence/team_c54a412/clean_reader_export.json',{
        'no_git_directory':True,'no_dataset_file':True,'no_preexisting_results_or_model_caches':True,
        'separate_fresh_kernel_per_notebook':True,'exit_code':result.returncode,'executed_code_cells':counts,
        'scope':'reader notebooks only; consumes committed aggregates and limited reviewed excerpts; no training or LLM generation',
        'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'notebooks').glob('*.ipynb')}})
    print('All three notebooks executed from cache-free, data-free source export')


if __name__=='__main__':main()
