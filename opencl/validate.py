"""Independent finite checks and regression comparisons, never production inputs."""
from array import array
import csv
import math
from arithmetic import Segments,add,scaled
from ordinates import HERE, MomentPass

def brute(d,end):
    """Enumerate lattice points and form both Dirichlet convolutions explicitly."""
    r=[0]*(end+1)
    for x in range(-math.isqrt(end),math.isqrt(end)+1):
        m=math.isqrt((end-x*x)//(d//4))
        for y in range(-m,m+1):
            r[x*x+(d//4)*y*y]+=1
    r[0]=0
    rr=[0]*(end+1)
    for i in range(1,end+1):
        if r[i]:
            for j in range(1,end//i+1):
                rr[i*j]+=r[i]*r[j]
    lam=[0.]*(end+1)
    for p in range(2,end+1):
        if any(p%k==0 for k in range(2,math.isqrt(p)+1)): continue
        v=p
        while v<=end:
            for j in range(1,end//v+1):
                lam[v*j]+=math.log(p)*rr[j]
            v*=p
    denom=math.sqrt(2*math.sqrt(d))
    def pair(n):
        osc=math.cos(math.pi/4-4*math.pi*math.sqrt(n/d))/(n**.25*denom)
        return (-2*lam[n]*osc,rr[n]*.5*math.log(n/d)*osc)
    return tuple(map(math.fsum,zip(*(pair(n) for n in range(1,end+1)))))

def check_gpu(gpu,raw,samples,extended=True):
    seg=Segments(gpu,4_194_304 if extended else 32768)
    direct=brute(20,25000)+brute(4,25000)
    acc=[0.]*8
    for i,j in [(1,1),(2,121),(122,1024),(1025,16128),(16129,25000)]:
        add(acc,seg.block(i,j,25000))
    actual=scaled(acc)
    err=max(abs(x-y) for x,y in zip(actual,direct))
    if err>1e-6: raise ArithmeticError(f'Direct lattice convolution discrepancy {err}')
    report={'direct_lattice_25000_max_absolute':err}
    print('Direct lattice check through n=25,000:',f'{err:.3g} max absolute error')
    # Test the 64-bit path and the largest possible number of large factors.
    n=149*181*229*241*269
    if n>=samples[-1].x20: raise ArithmeticError('Slot test outside supported range')
    singleton=scaled(seg.block(n,n,n))
    # All five primes have both characters +1. At each prime all four
    # products have local coefficient 4, so the Lambda term is r2 log(n)/4.
    for d,coeff,got in [(20,4**6,singleton[:2]),(4,16*4**5,singleton[2:])]:
        wave=math.cos(math.pi/4-(4*math.pi/math.sqrt(d))*math.sqrt(n))/(n**.25*math.sqrt(2*math.sqrt(d)))
        expected=(-.5*math.log(n)*coeff*wave,.5*math.log(n/d)*coeff*wave)
        if any(not math.isclose(x,y,rel_tol=1e-7,abs_tol=1e-7) for x,y in zip(expected,got)):
            raise ArithmeticError(('Five-factor test',d,expected,got))
    # Also test the nonzero local factor for a high power of 2.
    for n in (2**38,3**23,5**16):
        p=2 if n%2==0 else (3 if n%3==0 else 5)
        e=round(math.log(n,p))
        # Count representations at divisors p^j via the two primitive characters.
        u,v=(0,1,0,-1)[p%4],(0,1,-1,-1,1)[p%5]
        for d in (4,20):
            def r(k):
                if d==4: return 4*sum(u**j for j in range(k+1))
                return sum((u*v)**j+u**j*v**(k-j) for j in range(k+1))
            coeff=[sum(r(j)*r(k-j) for j in range(k+1)) for k in range(e+1)]
            wave=math.cos(math.pi/4-(4*math.pi/math.sqrt(d))*math.sqrt(n))/(n**.25*math.sqrt(2*math.sqrt(d)))
            expected=(-2*math.log(p)*sum(coeff[:-1])*wave,.5*math.log(n/d)*coeff[-1]*wave)
            values=scaled(seg.block(n,n,n))
            got=values[:2] if d==20 else values[2:]
            if any(not math.isclose(x,y,rel_tol=1e-7,abs_tol=1e-7) for x,y in zip(expected,got)):
                raise ArithmeticError((p,e,d,expected,got))
    m=MomentPass(gpu,raw)
    first=math.fsum(m.evaluate(0,29))
    if abs(first-1121.0247682145334)>1e-7:
        raise ArithmeticError('First cumulative moment failed')
    report['M29']=first
    subset=array('d',(raw[round(i*(samples[-1].n-1)/31)] for i in range(32)))
    check=MomentPass(gpu,subset)
    short,long=check.evaluate(0,32),check.evaluate(0,32,2.5)
    discrepancy=max(abs(x-y)/max(1.,abs(y)) for x,y in zip(short,long))
    report['longer_cutoff_max_scaled_32']=discrepancy
    print('Zero sum at N=29:',first,'   32 longer Euler-Maclaurin checks:',f'{discrepancy:.3g}')
    if discrepancy>1e-5: raise ArithmeticError('Euler-Maclaurin consistency failure')
    if extended:
        by_n={s.n:s for s in samples}
        checks=[]
        with (HERE/'tests/intervals.csv').open(encoding='utf-8',newline='') as f:
            for row in csv.DictReader(f):
                a,b=(by_n[int(row[key])] for key in ('N1','N2'))
                values=[math.fsum(m.evaluate(a.n,b.n-a.n))]
                for d in (20,4):
                    start,end=(a.x20,b.x20) if d==20 else (a.x4,b.x4)
                    sums=[0.]*8
                    for lo in range(start+1,end+1,seg.capacity):
                        add(sums,seg.block(lo,min(end,lo+seg.capacity-1),0 if d==20 else end))
                    values.extend(scaled(sums)[:2] if d==20 else scaled(sums)[2:])
                ref=[float(row[k]) for k in ('M_D20','S1_D20','S2_D20','S1_D4','S2_D4')]
                delta=[abs(p-q)/max(1,abs(q)) for p,q in zip(values,ref)]
                print(f'N={a.n} to {b.n}   max scaled difference {max(delta):.3g}',flush=True)
                if max(delta)>1e-6: raise ArithmeticError(('Interval mismatch',a.n,b.n,values,ref))
                checks.append(dict(first=a.n,last=b.n,max_scaled=max(delta)))
        report['intervals']=checks
    seg.verify()
    return report

def check_tables(stats,complete_bins):
    with (HERE/'tests/expected.csv').open(encoding='utf-8',newline='') as f:
        expected=list(csv.reader(f))[1:]
    diffs=[]
    if len(stats)<complete_bins: raise ValueError('Missing bands')
    for j in range(complete_bins):
        actual=list(map(str,stats[j][:3]))+[format(x,'.6f') for x in stats[j][3:]]
        for k,(x,y) in enumerate(zip(actual,expected[j],strict=True)):
            if x!=y: diffs.append(dict(band=j+1,field=k+1,actual=x,expected=y))
    return {'intervals':complete_bins,'compared_values':7*complete_bins,'differences':diffs}
