"""Check all reported admission decisions and aggregate distinct graphs."""
from summarise import ROOT,sha,read,write
from collections import defaultdict
import csv, numpy as np
def main():
    assert __debug__
    d=ROOT/'stress'
    assert sha(d/'stress.csv')==read(d/'receipt.json')['csv_sha256']
    cases=defaultdict(dict);graphs=defaultdict(list)
    with (d/'stress.csv').open() as f:
        for row in csv.DictReader(f):
            k=tuple(row[x] for x in ['regime','population','endpoints','capacity','seed','budget'])
            rule=row['rule'];assert rule not in cases[k]
            cases[k][rule]=row
            assert int(row['feasible'])==int(bool(row['onebit_j']) and float(row['onebit_j'])<=float(row['budget']))
            assert int(row['possible_volume'])==int(int(row['endpoints'])*int(row['capacity'])>=30)
            if int(row['possible_volume'])==0:assert not int(row['feasible'])
            graphs[k[:-1]+(rule,)].append(row)
    assert len(cases)==5760 and all(set(t)=={'exact','greedy','random'} for t in cases.values())
    for t in cases.values():
        for row in t.values():
            assert int(row['feasible'])<=int(t['exact']['feasible'])
            if row['onebit_j']:assert float(row['onebit_j'])+1e-8>=float(t['exact']['onebit_j'])
    stats=defaultdict(list);byrule=defaultdict(list)
    for key,rows in graphs.items():
        assert {r['budget'] for r in rows}=={'10','12','16','24'}
        assert len({(r['onebit_j'],r['solver_ms'],r['peak_MiB']) for r in rows})==1
        row=rows[0];reg,n,m,c,s,rule=key
        if not int(row['possible_volume']):continue
        stats[reg,n,rule].append(row)
        byrule[reg,rule].extend(rows)
    a=[];b=[]
    for (reg,n,rule),rows in sorted(stats.items()):
        x=dict(regime=reg,population=n,rule=rule,graphs=len(rows))
        for field in ('solver_ms','peak_MiB','available','preference_peak'):
            vals=[float(t[field]) for t in rows]
            for p in (50,95):x[field+'_p'+str(p)]=np.percentile(vals,p)
        a.append(x)
    for (reg,rule),rows in sorted(byrule.items()):
        assert len(rows)==1760
        ok=[r for r in rows if r['onebit_j'] and r['budget']=='10']
        b.append(dict(regime=reg,rule=rule,graphs=len(rows)//4,finite=len(ok),checks=len(rows),
            admitted=sum(int(r['feasible']) for r in rows),
            gap_J=np.mean([float(t['excess_j']) for t in ok]),
            mean_peak_choice=np.mean([float(t['preference_peak']) for t in rows]),
            strained=sum(int(t['preference_peak'])>int(t['capacity']) for t in rows)//4))
    write(ROOT/'summaries/scale.csv',a);write(ROOT/'summaries/stress.csv',b)
    print('Verified 1440 graphs, 5760 paired checks and 17280 solver records.')
if __name__=='__main__':main()
