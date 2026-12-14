#!/usr/bin/env python3
"""Section 2, T_N = gamma_N. See README.md for batch and restart options."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import sqlite3

if sys.version_info<(3,10):
    raise SystemExit("Install 64-bit Python 3.10 or later.")

import opencl_gpu
import compute
import ordinates
import report
import validate

def args():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='mode',required=True)
    sub.add_parser('devices', help='List OpenCL GPUs.')
    for action,helptext in (('check','Check GPU against independent calculations and five reference intervals.'),
                            ('run','Compute both passes, write the four tables and draw two vector PDFs.'),
                            ('plot','Regenerate the report from an existing gamma_N all_samples.csv.')):
        q=sub.add_parser(action,help=helptext)
        q.add_argument('--zeros',type=Path,help='Optional original one-column zeros.txt.')
        if action!='plot':
            q.add_argument('--device',default='auto',help='GPU ID, auto, AMD, NVIDIA or part of the name.')
            q.add_argument('--recheck-zeros',action='store_true',help='Regenerate the 12 refined ordinates using mpmath.')
        if action=='check':
            q.add_argument('--json',type=Path,help='Save machine-readable test results.')
        if action=='run':
            q.add_argument('--through',type=int,default=1_000_000,choices=range(100000,1000001,100000),
                           help='Stop after this height interval. The default computes all ten.')
            q.add_argument('--segment',type=int,default=4194304,help='Integers per arithmetic block (default 4194304).')
            q.add_argument('--batch',type=int,default=512,help='Zeros per moment kernel (default 512).')
            q.add_argument('--out',type=Path,default=Path('results'),help='Checkpoint and output directory.')
        if action=='plot':
            q.add_argument('csv',type=Path)
            q.add_argument('--out',type=Path,default=Path('replotted'))
    return p.parse_args()

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def write_json(path,info):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def metadata(g):
    return {'device':g.info,'python':platform.python_version(),'platform':platform.system(),
            'utc':now(),'source_ordinates_sha256':ordinates.ZERO_HASH,'height_rule':'gamma_N inclusive'}

def save_report(rows,dest,info,nbins):
    stats=report.export(rows,dest)
    check=validate.check_tables(stats,nbins)
    info.update(samples=len(rows),full_grid=(len(rows)==len(ordinates.INDICES)),
                last_N=rows[-1]['N'],last_gamma=rows[-1]['T'],
                last_X20=rows[-1]['X_D20'],last_X4=rows[-1]['X_D4'],
                table_check=check,finished_utc=now(),
                samples_sha256=hashlib.sha256((dest/'all_samples.csv').read_bytes()).hexdigest())
    write_json(dest/'run.json',info)
    print(f"Wrote {len(rows):,} samples to {dest.resolve()}")
    if check['differences']:
        print('Table comparison differs. Inspect run.json. Computed values are preserved.',file=sys.stderr)
        return 2
    if nbins:
        print(f"Matched {check['compared_values']} published-format statistics at six decimals.")
    return 0

def main():
    opt=args()
    if opt.mode=='devices':
        opencl_gpu.show()
        return 0
    # Share the one-column input with the CUDA program, regardless of cwd.
    source=opt.zeros
    if source is None:
        shared=ordinates.HERE.parent/'zeros.txt'
        if shared.is_file():
            source=shared
        elif not (ordinates.HERE/'input/ordinates.f64.xz').is_file():
            raise FileNotFoundError("Place zeros.txt at the repository root or pass --zeros PATH. See opencl/README.md.")
    z=ordinates.read_zeros(source)
    all_s=ordinates.samples(z,getattr(opt,'recheck_zeros',False))
    if opt.mode=='plot':
        if opt.csv.resolve()==(opt.out/'all_samples.csv').resolve():
            raise ValueError('Choose a different output directory to preserve the input CSV.')
        rows=report.from_csv(opt.csv,all_s)
        n=sum(1 for k in range(1,11) if sum(float(s.height)<100000*k for s in all_s)<=len(rows))
        return save_report(rows,opt.out,{'mode':'replot only','source':opt.csv.name},n)
    with opencl_gpu.GPU(opt.device) as g:
        print(f"GPU {g.info['id']}  {g.info['name']}  OpenCL, double precision",flush=True)
        info=metadata(g)
        if opt.mode=='check':
            info['checks']=validate.check_gpu(g,z,all_s,extended=True)
            if opt.json: write_json(opt.json,info)
            print('All checks passed.')
            return 0
        if not (65536<=opt.segment<=16777216 and 1<=opt.batch<=4096):
            raise ValueError('Use --segment 65536..16777216 and --batch 1..4096.')
        selected=[s for s in all_s if float(s.height)<=opt.through]
        dest=opt.out/('paper' if opt.through==1000000 else f'through_{opt.through}')
        print(f"{len(selected):,} heights, N through {selected[-1].n:,}, arithmetic through {selected[-1].x20:,}.")
        print('Checking the device and numerical kernels before computing...',flush=True)
        info['preflight']=validate.check_gpu(g,z,all_s,extended=False)
        db=compute.connect(opt.out,g,all_s,opt.segment,opt.batch)
        try:
            print('Checkpoint:',opt.out.resolve()/'progress.sqlite3',flush=True)
            info.update(mode='direct OpenCL',through=opt.through,segment=opt.segment,batch=opt.batch,
                        code_and_grid_sha256=compute.fingerprint(all_s),refinements=12,
                        independent_refinement_recheck=opt.recheck_zeros,
                        euler_maclaurin_factor=2,bernoulli_terms=14,
                        initial_positions={k:compute.current(db,k)[0] for k in ('zeros','integers')})
            print('Starting positions:',info['initial_positions'],flush=True)
            compute.moment_sweep(db,g,z,selected,opt.batch)
            compute.arithmetic_sweep(db,g,all_s,selected,opt.segment)
            data=compute.retrieve(db,selected)
            info['checkpoint_seconds']={k:compute.current(db,k)[2] for k in ('zeros','integers')}
        finally:
            db.close()
        return save_report(report.rows_from_results(data),dest,info,opt.through//100000)

if __name__=='__main__':
    try: sys.exit(main())
    except KeyboardInterrupt:
        print('\nStopped. Repeat the command to continue from the last committed checkpoint.',file=sys.stderr)
        sys.exit(130)
    except (OSError,ValueError,RuntimeError,ArithmeticError,ImportError,sqlite3.Error) as e:
        print(f'Error: {e}',file=sys.stderr)
        sys.exit(1)
