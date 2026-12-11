"""Check the code-and-numbers repository before upload; never prints secret values."""
from pathlib import Path
import argparse,json,re,subprocess
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
FORBIDDEN={'.tex','.bib','.bbl','.pdf','.png','.jpg','.jpeg','.gif','.svg','.eps','.mp4','.pt','.pth','.ckpt','.ipynb'}
ALLOWED={'.py','.md','.txt','.json','.csv','.npz'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tracked',action='store_true',help='Check the exact Git index to be uploaded.')
    a=p.parse_args()
    if a.tracked:
        names=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
        files=[ROOT/n for n in names if n]
    else:
        files=[f for f in ROOT.rglob('*') if f.is_file() and not any(x in f.relative_to(ROOT).parts for x in ['.git','__pycache__','.venv','runs'])]
    issues=[];numeric=0;total=0
    for f in files:
        rel=str(f.relative_to(ROOT));total+=f.stat().st_size
        if f.suffix.lower() in FORBIDDEN:issues.append((rel,'excluded artifact type'))
        elif f.suffix not in ALLOWED and f.name not in {'.gitignore','.gitattributes'}:issues.append((rel,'unexpected file type'))
        if f.suffix=='.npz':
            with np.load(f,allow_pickle=False) as arrays:
                for name in arrays.files:
                    assert arrays[name].dtype.kind in 'biufc', (rel,name,'non-numeric array')
            numeric+=1
        elif f.suffix in {'.py','.md','.txt','.json','.csv'}:
            text=f.read_text()
            if re.search(r'/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/',text):issues.append((rel,'machine-specific absolute path'))
            if re.search(r'gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----',text):issues.append((rel,'possible credential'))
    report={'passed':not issues,'files':len(files),'bytes':total,'numeric_npz_files':numeric,'issues':issues}
    print(json.dumps(report,indent=2))
    raise SystemExit(0 if not issues else 1)

if __name__=='__main__':main()
