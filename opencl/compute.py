"""Restartable computation. The only numerical inputs are the ordinates."""
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import time
from arithmetic import Segments,add,scaled
from ordinates import HERE, MomentPass, ZERO_HASH

def fingerprint(all_samples):
    h=hashlib.sha256(ZERO_HASH.encode())
    for name in ('compute.py','opencl_gpu.py','epstein.cl','arithmetic.py','ordinates.py'):
        h.update((HERE/name).read_text(encoding='utf-8').encode())
    h.update(repr(all_samples).encode())
    return h.hexdigest()

def connect(out,gpu,all_samples,segment,batch):
    out.mkdir(exist_ok=True,parents=True)
    db=sqlite3.connect(out/'progress.sqlite3',timeout=3)
    db.execute('pragma locking_mode=EXCLUSIVE')
    db.execute('pragma synchronous=FULL')
    db.executescript('''
    CREATE TABLE IF NOT EXISTS config(id INTEGER PRIMARY KEY,digest TEXT,device TEXT,segment INTEGER,batch INTEGER);
    CREATE TABLE IF NOT EXISTS state(name TEXT PRIMARY KEY,position INTEGER,acc TEXT,seconds REAL);
    CREATE TABLE IF NOT EXISTS moment(n INTEGER PRIMARY KEY,value REAL);
    CREATE TABLE IF NOT EXISTS sums(d INTEGER,n INTEGER,x INTEGER,one REAL,two REAL,PRIMARY KEY(d,n));
    ''')
    spec=(fingerprint(all_samples),json.dumps(gpu.info,sort_keys=True),segment,batch)
    saved=db.execute('SELECT digest,device,segment,batch FROM config WHERE id=1').fetchone()
    if saved is not None and saved!=spec:
        db.close()
        raise RuntimeError('Incompatible checkpoint. Restore the original code, GPU and settings, or use a new --out folder.')
    with db:
        db.execute('INSERT OR IGNORE INTO config VALUES(1,?,?,?,?)',spec)
        for key in ('zeros','integers'):
            db.execute("INSERT OR IGNORE INTO state VALUES(?,0,?,0)",(key,json.dumps([0.0]*8)))
    return db

def current(db,key):
    pos,acc,secs=db.execute('SELECT position,acc,seconds FROM state WHERE name=?',(key,)).fetchone()
    return pos,json.loads(acc),secs

def persist(db,key,pos,target,acc,secs,run_time,advanced):
    db.execute('UPDATE state SET position=?,acc=?,seconds=? WHERE name=?',(pos,json.dumps(acc,allow_nan=False),secs,key))
    db.commit()
    rate=advanced/max(.0001,run_time)
    eta=(target-pos)/max(rate,.0001)/60
    print(f'{key:>9}  {pos:>15,} / {target:,}   {100*pos/target:6.2f}%'
          f'   {rate:,.0f}/s   ~{eta:.1f} min left in this pass',flush=True)

def moment_sweep(db,gpu,raw,selected,batch):
    pos,acc,secs=current(db,'zeros')
    target=selected[-1].n
    if pos>=target: return
    m=MomentPass(gpu,raw,batch)
    points={s.n for s in selected}
    start=last=time.perf_counter()
    first=pos
    while pos<target:
        values=m.evaluate(pos,min(batch,target-pos))
        for value in values:
            pos+=1
            y=value-acc[4]
            t=acc[0]+y
            acc[4]=(t-acc[0])-y
            acc[0]=t
            if pos in points:
                db.execute('INSERT INTO moment VALUES(?,?)',(pos,acc[0]))
        now=time.perf_counter()
        if now-last>=8 or pos==target:
            persist(db,'zeros',pos,target,acc,secs+now-start,now-start,pos-first)
            last=now

def arithmetic_sweep(db,gpu,all_samples,selected,segment):
    pos,acc,secs=current(db,'integers')
    target=selected[-1].x20
    if pos>=target: return
    # Capture D=-4 cutoffs even when they correspond to a later height.
    # This allows a prefix run to continue to the full paper run exactly once.
    events={}
    for s in all_samples:
        for d,x in ((20,s.x20),(4,s.x4)):
            if pos<x<=target:
                events.setdefault(x,[]).append((d,s.n))
    engine=Segments(gpu,segment,all_samples[-1].x20)
    last4=all_samples[-1].x4
    first=pos
    start=last=time.perf_counter()
    for x,pairs in sorted(events.items()):
        while pos<x:
            end=min(x,pos+segment)
            add(acc,engine.block(pos+1,end,last4))
            pos=end
            if pos==x:
                vals=scaled(acc)
                for d,n in pairs:
                    a,b=vals[:2] if d==20 else vals[2:]
                    db.execute('INSERT INTO sums VALUES(?,?,?,?,?)',(d,n,x,a,b))
            now=time.perf_counter()
            if now-last>=8 or pos==target:
                engine.verify()
                persist(db,'integers',pos,target,acc,secs+now-start,now-start,pos-first)
                last=now

def retrieve(db,selected):
    result=[]
    cursor=db.execute('''SELECT m.n,m.value,a.x,a.one,a.two,b.x,b.one,b.two FROM moment m
                JOIN sums a ON a.n=m.n AND a.d=20 JOIN sums b ON b.n=m.n AND b.d=4
                WHERE m.n<=? ORDER BY m.n''',(selected[-1].n,))
    for s,row in zip(selected,cursor):
        n,m,x,a,b,y,c,d=row
        if (n,x,y)!=(s.n,s.x20,s.x4) or not all(map(math.isfinite,(m,a,b,c,d))):
            raise ValueError(f'Bad checkpoint at N={s.n}')
        result.append((s,m,a,b,c,d))
    if len(result)!=len(selected): raise ValueError('The requested run is incomplete')
    return result

