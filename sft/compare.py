"""Reject mismatched benchmark protocols; report paired metric changes."""
import argparse,csv
from pathlib import Path
from .common import read_json

def main():
    p=argparse.ArgumentParser(); p.add_argument('pre'); p.add_argument('post'); p.add_argument('--csv',default='comparison.csv'); a=p.parse_args()
    pre,post=read_json(a.pre),read_json(a.post)
    if pre['frozen_hash']!=post['frozen_hash'] or pre['contract']!=post['contract']: raise ValueError('Unmatched examples or evaluation protocol')
    rows=[]
    for suite,metrics in pre['results'].items():
        other=post['results'][suite]
        if metrics['n']!=other['n']: raise ValueError('Different sample counts')
        for key,v in metrics.items():
            if key in ('n','n_cases','n_expected_cases','samples_per_case','n_expected_samples','supervised_tokens') or key not in other: continue
            rows.append((suite,key,v,other[key],other[key]-v))
    with open(a.csv,'w') as f:
        w=csv.writer(f); w.writerow(['suite','metric','pre','post','delta']); w.writerows(rows)
    print(f'{"suite":12} {"metric":30} {"pre":>12} {"post":>12} {"delta":>12}')
    for s,k,v,p,d in rows: print(f'{s:12} {k:30} {v:12.4f} {p:12.4f} {d:+12.4f}')
if __name__=='__main__': main()
