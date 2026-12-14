"""Rebuild the four tables and two vector figures from raw gamma_N results."""
import csv
import math
import re
import zlib
from pathlib import Path
from ordinates import HERE,INDICES

COLS=('T,N,gamma_N,gamma_Nplus1,X_D20,M_D20,M_D20_check,S1_D20,S2_D20,'
      'S1plusS2_D20,MminusS1_D20,E_D20,M_D20_over_Tlog3,S1plusS2_D20_over_Tlog3,'
      'MminusS1_D20_over_Tlog3,S2_D20_over_Tlog3,E_D20_over_Tlog2,E_D20_over_Tlog,'
      'X_D4,S1_D4,S2_D4,S1_D4_over_Tlog3,S2_D4_over_Tlog3').split(',')
STATS='lower,upper,count,M20,S1plusS2_20,S1_20,S2_20,S1_4,S2_4,max_abs_E20'.split(',')
PDFS=('figure1_M_and_S1plusS2_over_Tlog3.pdf','figure4_error_over_Tlog2.pdf')
GROUPS=((3,4),(5,6),(7,8),(9,))
LABELS=('main_vs_both','S_1_vs_S_2','class_number_1','error_normalized')
LAYOUT=HERE/'layout'

def rows_from_results(results):
    rows=[]
    for s,m,a,b,c,d in results:
        t=float(s.height)
        l=math.log(t)
        u=t*l
        v=u*l
        w=v*l
        e=math.fsum((m,-a,-b))
        # The optional full second calculation of M is not performed.
        row=(s.height,s.n,s.height,s.next_zero,s.x20,m,'nan',a,b,a+b,m-a,e,
             m/w,(a+b)/w,(m-a)/w,b/w,e/v,e/u,s.x4,c,d,c/w,d/w)
        rows.append(dict(zip(COLS,row,strict=True)))
    return rows

def from_csv(file,plan):
    with file.open(encoding='utf-8-sig',newline='') as f:
        data=list(csv.DictReader(f))
    if not data or len(data)>len(plan): raise ValueError('Wrong number of samples')
    results=[]
    for s,r in zip(plan,data):
        if (int(r['N']),float(r['T']),float(r['gamma_N']),int(r['X_D20']),int(r['X_D4']))!=(
                s.n,float(s.height),float(s.height),s.x20,s.x4):
            raise ValueError(f'Expected an inclusive gamma_N sample at N={s.n}')
        values=[float(r[col]) for col in ('M_D20','S1_D20','S2_D20','S1_D4','S2_D4')]
        if not all(map(math.isfinite,values)): raise ValueError('Missing data')
        results.append((s,*values))
    return rows_from_results(results)

def statistics(rows):
    groups={}
    for r in rows:
        t=float(r['T'])
        w=t*math.log(t)**3
        key=int(t//100000)
        groups.setdefault(key,[]).append((r['M_D20']/w,r['S1plusS2_D20']/w,
            r['S1_D20']/w,r['S2_D20']/w,r['S1_D4']/w,r['S2_D4']/w,abs(r['E_D20_over_Tlog2'])))
    stats=[]
    for k,g in sorted(groups.items()):
        averages=[math.fsum(x[j] for x in g)/len(g) for j in range(6)]
        stats.append([100000*k,100000*(k+1),len(g),*averages,max(x[6] for x in g)])
    return stats

def save_csv(file,header,rows):
    with file.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def tables(stats,out,complete):
    template=(LAYOUT/'floats.tex.in').read_text(encoding='utf-8')
    parts=[]
    if not complete:
        parts.append('% Partial run. The last interval may be incomplete.')
    for j,(indices,label) in enumerate(zip(GROUPS,LABELS),1):
        block='\n'.join(f'{r[0]:,}--{r[1]:,} & '+' & '.join(f'{r[i]:.6f}' for i in indices)
                        +r' \\' for r in stats)
        template=template.replace('%ROWS'+str(j)+'%',block)
        parts.append('% \\label{tbl:'+label+'}\n'+block)
    (out/'table_rows.tex').write_text('\n\n'.join(parts)+'\n',encoding='utf-8')
    if complete:
        (out/'figures_and_tables.tex').write_text(template,encoding='utf-8')

def render_pdf(file,rows,fig):
    """The supplied blank pages carry the original axes, fonts, clipping
    rectangles and labels. Their last object is the page content stream.
    Replace just its two empty drawing slots. Earlier object offsets are fixed.
    """
    blank=(LAYOUT/('figure1-axes.pdf' if fig==0 else 'figure4-axes.pdf')).read_bytes()
    split=blank.rindex(b'/Filter /FlateDecode\n/Length ')+len(b'/Filter /FlateDecode\n/Length ')
    head=blank[:split]
    begin=blank.index(b'stream\n',split)+7
    end=blank.rindex(b'\nendstream\nendobj\nxref\n')
    stream=zlib.decompress(blank[begin:end])
    xref=blank[blank.rindex(b'\nxref\n')+1:blank.rindex(b'startxref\n')]
    if stream.count(b'%CURVE%')!=1 or stream.count(b'%POINTS%')!=int(fig==0):
        raise ValueError('Missing vector layout')
    x0,width=(54.68,396.09952) if fig==0 else (57.68,393.09952)
    # Fixed publication limits in T units. Keep early points in the series.
    xmin,xmax=-49894.90089681225,1049994.5583305212
    ymin,ymax=(.10489405611367261,.116) if fig==0 else (-.03,.03)
    def xy(row,column):
        return (x0+width*(float(row['T'])-xmin)/(xmax-xmin),
                35.18+213.29952*(row[column]-ymin)/(ymax-ymin))
    column='M_D20_over_Tlog3' if fig==0 else 'E_D20_over_Tlog2'
    trace=[]
    for j,row in enumerate(rows):
        x,y=xy(row,column)
        trace.append(f'{x:.9f} {y:.9f} '+('l' if j else 'm'))
    stream=stream.replace(b'%CURVE%','\n'.join(trace).encode('ascii'))
    if fig==0:
        marks=[]
        xlast=ylast=0.
        for r in rows[::77]:
            if not ymin<=r['S1plusS2_D20_over_Tlog3']<=ymax: continue
            x,y=xy(r,'S1plusS2_D20_over_Tlog3')
            marks.append(f'1 0 0 1 {x-xlast:.10f} {y-ylast:.10f} cm /M0 Do')
            xlast,ylast=x,y
        stream=stream.replace(b'%POINTS%','\n'.join(marks).encode('ascii'))
    data=zlib.compress(stream)
    before=head+str(len(data)).encode()+b'\n>>\nstream\n'+data+b'\nendstream\nendobj\n'
    file.write_bytes(before+xref+f'startxref\n{len(before)}\n%%EOF\n'.encode())

def export(rows,out):
    out.mkdir(parents=True,exist_ok=True)
    stats=statistics(rows)
    complete=len(rows)==len(INDICES)
    save_csv(out/'all_samples.csv',COLS,([r[k] for k in COLS] for r in rows))
    save_csv(out/'summary.csv',STATS,stats)
    tables(stats,out,complete)
    figs=out/'figures'
    figs.mkdir(exist_ok=True)
    for i,name in enumerate(PDFS):
        render_pdf(figs/name,rows,i)
    return stats
