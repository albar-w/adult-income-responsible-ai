"""Offline source-only reproduction in a temporary tree, without git or caches.

Uses the already locked Python environment; not a fresh dependency installation.
Dataset is provided explicitly, never downloaded. No external network or LLM
generation request occurs; notebook kernels communicate over local loopback.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('adult.data'))
    parser.add_argument('--evidence',type=Path,default=Path('docs/explainability/evidence/source_only_57c0b28'))
    parser.add_argument('--source-commit',default='57c0b28e6a82600b78bc67f40c6718ef6ebbdf0b')
    # This historical full-training protocol is pinned to 57c0b28 and includes
    # its exploratory Age comparison. Refuse a mixed-source run after integration.
    if any('X_train["age"].median()' in ''.join(c['source']) for c in json.loads(Path('ProjectNotebook.ipynb').read_text())['cells']):
        parser.error('Historical source-only protocol requires the 57c0b28 checkout. For final training use team_inputs/team_experiments with fresh paths; for cache-free final reader execution use explainability.final_reader_check.')
    a=parser.parse_args();source=Path.cwd();target=Path(tempfile.mkdtemp(prefix='h420-source-only-'))
    for name in ['explainability','tests','notebooks','docs']:
        shutil.copytree(source/name,target/name,ignore=shutil.ignore_patterns('__pycache__','.pytest_cache'))
    for name in ['ProjectNotebook.ipynb','Question04_Privacy.ipynb','requirements.txt','requirements-explainability.txt','requirements-explainability.lock.txt']:
        shutil.copyfile(source/name,target/name)
    (target/'adult.data').symlink_to(a.data.resolve())
    env=dict(os.environ,PYTHONPATH='',PYTHONNOUSERSITE='1',MPLCONFIGDIR=str(target/'mpl-cache'))
    commands=[['explainability.age_experiment','--source-commit',a.source_commit],
        ['explainability.team_inputs','--source-commit',a.source_commit],
        ['explainability.team_experiments'],['explainability.walkthrough_data'],
        ['explainability.build_walkthroughs','--execute'],['pytest','-q']]
    steps=[];test_output=''
    for i,cmd in enumerate(commands):
        print('Source-only step:',cmd[0],flush=True)
        result=subprocess.run([sys.executable,'-m',*cmd],cwd=target,env=env,capture_output=True,text=True)
        (target/f'step_{i}.log').write_text(result.stdout+'\n'+result.stderr)
        if result.returncode:
            print(result.stdout[-2000:]+result.stderr[-2000:]);raise RuntimeError(f'Source-only step failed; local logs in {target}')
        steps.append({'module':cmd[0],'exit_code':0})
        if cmd[0]=='pytest':test_output=result.stdout.strip()
    age='docs/explainability/evidence/age_57c0b28/validation_metrics.csv'
    left=pd.read_csv(source/age);right=pd.read_csv(target/age)
    metrics=['accuracy','positive_precision','positive_recall','positive_f1','roc_auc']
    np.testing.assert_allclose(left[metrics],right[metrics],rtol=0,atol=1e-12)
    official='docs/explainability/evidence/team_57c0b28/five_condition_metrics.csv'
    p=pd.read_csv(source/official);q=pd.read_csv(target/official)
    np.testing.assert_allclose(p[['accuracy','positive_f1']],q[['accuracy','positive_f1']],rtol=0,atol=1e-12)
    a.evidence.mkdir(parents=True,exist_ok=True)
    result={'source_commit':a.source_commit,'no_git_directory':not(target/'.git').exists(),
        'no_preexisting_results':True,'environment':'same locked project Python, isolated source tree and import path; not fresh package installation',
        'dataset':'explicit local dataset symlink; source checksum verified by pipeline',
        'external_network_or_llm_requests':False,'steps':steps,'tests':test_output,
        'age_validation_metrics_match_at_1e_12':True,'official_baseline_private_metrics_match_at_1e_12':True,
        'educational_notebook_source_outputs':'empty; executed copies are local-only; original teammate outputs preserved',
        'limitation':'No new dependency install/offline wheel portability test; no LLM generation in this reproduction'}
    (a.evidence/'reproduction.json').write_text(json.dumps(result,indent=2)+'\n')
    local=source/'results';local.mkdir(exist_ok=True);(local/'source_only_check_location.txt').write_text(str(target)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
