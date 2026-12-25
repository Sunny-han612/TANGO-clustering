"""One-command offline runner. A fresh output directory is required."""
import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def main():
    root=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=root/'rerun')
    p.add_argument('--quick',action='store_true',help='Only the DS1 example')
    p.add_argument('--author',type=Path,help='Optional path of the authors’ repository')
    args=p.parse_args()
    out=args.out.expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        p.error('Please choose a new folder with --out. Existing results are retained.')
    if args.quick and args.author:
        p.error('The optional author comparison covers the eight main datasets.')
    t=time.perf_counter()
    def run(file,*flags):
        print('Running',file,flush=True)
        subprocess.run([sys.executable,'-B',str(root/'code'/file),'--out',str(out),*map(str,flags)],
                       check=True)
    with tempfile.TemporaryDirectory() as cache:
        os.environ['MPLCONFIGDIR']=cache
        run('experiment.py',*(['--quick'] if args.quick else []))
        if not args.quick:
            for program in ('analysis_tables.py','heart_check.py','control.py'):
                run(program)
            if args.author:
                subprocess.run([sys.executable,'-B',str(root/'code/check_author.py'),
                    str(args.author.resolve()),'--out',str(out/'author_check.csv')],check=True)
            run('verify.py')
            subprocess.run([sys.executable,'-B',str(root/'code/figures.py'),
                '--data',str(out),'--out',str(out/'figures')],check=True)
    print(f'Finished in {time.perf_counter()-t:.2f} s. Results: {out}')


if __name__ == '__main__':
    main()
