"""Verify clean-kernel reader execution from an export with no local caches."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .cli import write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-tests',action='store_true',help='Also run tests in the tracked-file export without local caches')
    args=parser.parse_args()
    root=Path.cwd()
    target=Path(tempfile.mkdtemp(prefix='h420-final-readers-'))
    tracked=subprocess.run(['git','ls-files','-z'],capture_output=True,check=True).stdout.decode().split('\0')
    for name in filter(None,tracked):
        source=root/name
        if source.is_file():
            destination=target/name;destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,destination)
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
    test_result=None
    if args.with_tests:
        tests=subprocess.run([sys.executable,'-m','pytest','-q'],cwd=target,capture_output=True,text=True)
        (local/'clean_reader_tests.log').write_text(tests.stdout+'\n'+tests.stderr)
        if tests.returncode:raise RuntimeError('Tracked export tests failed; see local clean_reader_tests.log')
        test_result=tests.stdout.strip().splitlines()[-1]
    write_json(root/'docs/explainability/evidence/team_c54a412/clean_reader_export.json',{
        'no_git_directory':True,'no_dataset_file':True,'no_preexisting_results_or_model_caches':True,
        'separate_fresh_kernel_per_notebook':True,'tracked_files_only':True,'export_tests':test_result,'exit_code':result.returncode,'executed_code_cells':counts,
        'scope':'reader notebooks only; consumes committed aggregates and limited reviewed excerpts; no training or LLM generation',
        'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'notebooks').glob('*.ipynb')}})
    print('All three notebooks executed from cache-free, data-free source export')


if __name__=='__main__':main()
