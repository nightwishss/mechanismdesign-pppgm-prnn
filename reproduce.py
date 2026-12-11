"""Run the fixed protocols through their section entry points."""
from pathlib import Path
import argparse,subprocess,sys

ROOT=Path(__file__).resolve().parent
P=ROOT/'section_04_experiments'
ENTRY={
    'main':P/'4_1_1_main_benchmark/run.py',
    'phantom':P/'4_1_2_phantom_selection/run_single_start.py',
    'learning':P/'4_1_3_learning_baselines/run.py',
    'scale':P/'4_1_4_scalability/run.py',
    'search-audit':ROOT/'appendix_b_search_audit/run.py',
    'smoke':ROOT/'section_03_prnn/smoke_test.py',
}
UNIFORM=P/'4_1_2_phantom_selection/uniform_initialization/run.py'
CONTEXT=P/'4_1_2_phantom_selection/context_anchors/context_anchors.py'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',required=True,choices=[*ENTRY,'uniform','context','context-replay','all'])
    p.add_argument('--device',default='cpu',choices=['cpu','mps','auto'],help='Main PRNN suites; phantom initialization and context use CPU.')
    p.add_argument('--output',type=Path,default=ROOT/'runs')
    a=p.parse_args();out=a.output.expanduser().resolve()
    reference=(ROOT/'results/reference').resolve()
    if out==reference or reference in out.parents:p.error('Choose an output outside results/reference.')
    experiments=['main','phantom','uniform','context','learning','scale','search-audit'] if a.experiment=='all' else [a.experiment]
    def run(script,*args):subprocess.run([sys.executable,str(script),*map(str,args)],cwd=ROOT,check=True)
    for experiment in experiments:
        if experiment in ENTRY:run(ENTRY[experiment],'--device',a.device,'--output',out)
        elif experiment=='uniform':run(UNIFORM,'--output',out/'uniform_initialization')
        elif experiment=='context':
            run(CONTEXT,'train','--output',out/'context_training')
            run(CONTEXT,'evaluate','--parameters',out/'context_training/parameters','--output',out/'context_evaluation')
        elif experiment=='context-replay':run(CONTEXT,'verify-reference','--output',out/'context_reference_check')

if __name__=='__main__':main()
