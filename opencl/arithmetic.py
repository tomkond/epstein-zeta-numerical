"""One segmented prefix sweep. Segment boundaries include every proposed cutoff."""
import math
from array import array
from bisect import bisect_right
from opencl_gpu import U,L

LIMIT=506_605_282_325
SCALE=tuple(v/math.sqrt(2*math.sqrt(d)) for d in (20,4) for v in (-2.,1.))

def odd_primes(n):
    ok=bytearray([1])*(n+1)
    for p in range(2,math.isqrt(n)+1):
        if ok[p]:
            ok[p*p::p]=bytes(1+(n-p*p)//p)
    return array('I',(p for p in range(3,n+1,2) if ok[p]))

def character_class(p):
    u=(0,1,0,-1)[p%4]
    v=(0,1,-1,-1,1)[p%5]
    return 3*(u+1)+v+1

def prime_powers():
    """For A=1*chi_-20, B=chi_-4*chi_5 and C=1*chi_-4 tabulate
    both the local value and the strict prefix, in the order used in epstein.cl.
    """
    t=array('d')
    for u in (-1,0,1):
        for v in (-1,0,1):
            a,b,c=[],[],[]
            prefix=[0,0,0,0]
            for e in range(40):
                a.append(sum((u*v)**i for i in range(e+1)))
                b.append(sum(u**i*v**(e-i) for i in range(e+1)))
                c.append(sum(u**i for i in range(e+1)))
                def conv(f,g):
                    return sum(f[i]*g[e-i] for i in range(e+1))
                val=[conv(a,a),conv(a,b),conv(c,c),conv(b,b)]
                t.extend(val)
                t.extend(prefix)
                prefix=[p+x for p,x in zip(prefix,val)]
    assert character_class(2)==3
    return t

def add(acc,delta):
    """Four compensated prefix sums. Keep compensation across restarts."""
    for j,value in enumerate(delta):
        y=value-acc[j+4]
        updated=acc[j]+y
        acc[j+4]=(updated-acc[j])-y
        acc[j]=updated

def scaled(raw):
    return tuple(x*k for x,k in zip(raw,SCALE))

class Segments:
    def __init__(self,gpu,capacity,largest=LIMIT):
        if not (1<=capacity<=16_777_216 and 1<=largest<=LIMIT):
            raise ValueError('Segment size or arithmetic upper bound is out of range.')
        self.gpu=gpu
        self.capacity=capacity
        self.largest=largest
        p=self.p=odd_primes(max(127,math.isqrt(largest)))
        assert p[28]==113 and p[29]==127 and len(p)<65536
        self.primes=gpu.upload(p)
        self.classes=gpu.upload(array('I',map(character_class,p)))
        self.meta=gpu.upload(array('d',(x for v in p for x in (1/v,math.log(v)))))
        self.table=gpu.upload(prime_powers())
        self.dense=bisect_right(p,2048)
        jobs=array('I')
        self.job_stop=[0]
        for j,v in enumerate(p[:self.dense]):
            jobs.extend((chunk<<16)|j for chunk in range(1+(capacity-1)//(4096*v)))
            self.job_stop.append(len(jobs))
        self.jobs=gpu.upload(jobs)
        self.flags=gpu.alloc(4*capacity)
        self.slots=gpu.alloc(20*capacity)
        self.fault=gpu.alloc(4)
        self.part=gpu.alloc(32*((capacity+1023)//1024))
        self.total=gpu.alloc(32*128)
        gpu.clear(self.fault,4)

    def verify(self):
        if self.gpu.read(self.fault,1,'I')[0]:
            raise ArithmeticError("Prime slot overflow. Discard this run.")

    def block(self,lo,hi,last4):
        """Raw signed kernels on [lo,hi] inclusive. Apply SCALE once per output."""
        n=hi-lo+1
        if not (1<=lo<=hi<=self.largest and n<=self.capacity):
            raise ValueError((lo,hi))
        g=self.gpu
        stop=bisect_right(self.p,math.isqrt(hi))
        nsmall=min(stop,self.dense)
        g.clear(self.flags,4*n)
        g.launch('sieve_dense',self.job_stop[nsmall],L(lo),U(n),self.primes,
                 self.jobs,self.flags,self.slots)
        g.launch('sieve_sparse',(stop-nsmall+15)//16,L(lo),U(n),self.primes,
                 U(nsmall),U(stop),self.flags,self.slots)
        groups=(n+1023)//1024
        g.launch('terms',groups,L(lo),U(n),L(last4),self.flags,self.slots,
                 self.primes,self.classes,self.meta,self.table,self.part,self.fault)
        k=(groups+127)//128
        g.launch('finish_terms',k,U(groups),self.part,self.total)
        result=g.read(self.total,4*k)
        sums=tuple(math.fsum(result[j::4]) for j in range(4))
        if not all(map(math.isfinite,sums)):
            raise ArithmeticError(f"Nonfinite GPU sum at n={lo}")
        return sums

