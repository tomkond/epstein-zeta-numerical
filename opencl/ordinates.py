"""The fixed index set from Section 2. Cutoffs use decimal arithmetic."""
from dataclasses import dataclass
from decimal import Decimal as D, localcontext
from array import array
from fractions import Fraction
from pathlib import Path
from ctypes import c_double
import csv
import hashlib
import lzma
import math
import sys

HERE=Path(__file__).resolve().parent
ZERO_HASH='d21d9e3c832b95be580310ba3734cf2da2820f8ff535c6d4d5ef262076947de5'
INDICES=tuple(29+500*j for j in range(3495))+(1_747_145,)
PI=D("3.1415926535897932384626433832795028841971693993751058209749445923078164")
ERR=D("4e-9")

@dataclass(frozen=True)
class Sample:
    n: int
    height: str
    next_zero: float
    x20: int
    x4: int

def cutoff(t,d):
    with localcontext() as ctx:
        ctx.prec=62
        return int(d*t*t/(4*PI*PI))

def read_zeros(path=None):
    if sys.byteorder!='little': raise RuntimeError('A little-endian host is required.')
    raw=array('d')
    if path:
        with Path(path).open(encoding='utf-8-sig') as f:
            for line in f:
                value=line.partition('#')[0].strip()
                if value:
                    raw.append(float(value))
                    if len(raw)==INDICES[-1]+1: break
    else:
        raw.frombytes(lzma.decompress((HERE/'input/ordinates.f64.xz').read_bytes()))
    if len(raw)!=INDICES[-1]+1 or hashlib.sha256(raw).hexdigest()!=ZERO_HASH:
        raise ValueError('This reproducibility run requires the original first 1,747,146 ordinates. Check zeros.txt.')
    if raw[0]<=1 or any(x<=y for x,y in zip(raw[1:],raw)):
        raise ValueError('The included data must be strictly increasing.')
    return raw

def refine(t):
    # Optional independent regeneration of the 12 sensitive input ordinates.
    from mpmath import mp
    with mp.workdps(38):
        x,h=mp.mpf(str(t)),mp.mpf(str(ERR))
        if mp.siegelz(x-h)*mp.siegelz(x+h)>=0:
            raise ArithmeticError('No sign change at '+str(t))
        root=mp.findroot(mp.siegelz,(x-h,x+h),solver='secant')
        if abs(root-x)>h or abs(mp.siegelz(root))>mp.mpf('1e-24'):
            raise ArithmeticError('Unsafe refined ordinate')
        return D(mp.nstr(root,33))

def samples(raw,recheck=False):
    with (HERE/'input/refined.csv').open(encoding='utf-8',newline='') as f:
        extra={int(r['N']):(D(r['gamma_input']),D(r['gamma_refined'])) for r in csv.DictReader(f)}
    result=[]
    sensitive=set()
    with localcontext() as ctx:
        ctx.prec=62
        for n in INDICES:
            t=D(format(raw[n-1],'.17g'))
            if any(cutoff(t-ERR,d)!=cutoff(t+ERR,d) for d in (4,20)):
                sensitive.add(n)
                initial,z=extra[n]
                if abs(t-initial)>D('1e-10') or abs(z-t)>ERR:
                    raise ValueError(f'Inconsistent refinement at N={n}')
                if recheck and abs(refine(t)-z)>D('1e-22'):
                    raise ArithmeticError(f'Refinement mismatch at N={n}')
                t=z
                if any(cutoff(t-D('1e-20'),d)!=cutoff(t+D('1e-20'),d) for d in (4,20)):
                    raise ArithmeticError('Need more digits for the arithmetic cutoff')
            if not (raw[n-2]<float(t)<raw[n] and t<D(1000000)):
                raise ArithmeticError('Sampling index or neighboring zero is invalid')
            # The moment and both arithmetic sums use the same ordinate.
            raw[n-1]=float(t)
            result.append(Sample(n,str(t),raw[n],cutoff(t,20),cutoff(t,4)))
    if sensitive!=set(extra) or len(sensitive)!=12:
        raise ValueError('The list of sensitive ordinates has changed')
    if (result[-1].x20,result[-1].x4)!=(506605282325,101321056465):
        raise ArithmeticError('Unexpected final cutoffs')
    return result

def bernoulli():
    # Bernoulli coefficients B_2k/(2k)! computed in exact rational arithmetic.
    b=[Fraction(1)]
    for n in range(1,29):
        b.append(-sum(math.comb(n+1,k)*b[k] for k in range(n))/(n+1))
    return array('d',(b[n]/math.factorial(n) for n in range(2,29,2)))

class MomentPass:
    def __init__(self,gpu,raw,batch=512):
        from opencl_gpu import U
        if not (1<=batch<=4096): raise ValueError('Batch size must be 1..4096')
        self.gpu=gpu
        self.batch=batch
        self.length=len(raw)
        self.times=gpu.upload(raw)
        self.bern=gpu.upload(bernoulli())
        self.out=gpu.alloc(8*batch)
        k=5*max(16,math.ceil(2.5*raw[-1]/(2*math.pi))+1)
        self.tab=gpu.alloc(16*(k+1))
        gpu.launch('logs_and_roots',(k+127)//128,U(k),self.tab)

    def evaluate(self,start,count,multiple=2.0):
        """start is a zero-based array position. Output contains count squared moduli."""
        from opencl_gpu import U
        if not (0<=start and 1<=count<=self.batch and start+count<=self.length and 2<=multiple<=2.5):
            raise ValueError('Moment request outside the buffer')
        g=self.gpu
        g.launch('moments',count,self.times,U(start),c_double(multiple),self.tab,self.bern,self.out)
        vals=g.read(self.out,count)
        if not all(math.isfinite(x) and x>=0 for x in vals):
            raise ArithmeticError('Invalid squared modulus in GPU output')
        return vals

