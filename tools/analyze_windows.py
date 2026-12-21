"""python analyze_windows.py results.zip  # Kaggle ABCDE, Python 3.10+"""
from pathlib import Path
import zipfile,json,sys,csv
from collections import defaultdict,Counter
def save(path,rows):
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def analyze(z):
    def read(name):
        path,=[n for n in z.namelist() if n.split('/')[-1]==name]
        return z.open(path)
    summary=json.load(read('summary.json'))
    print('Baseline deviations:',summary['A_mismatch'])
    logs=defaultdict(list);pred={}
    for i in range(2):
        for r in map(json.loads,read(f'trace{i}.jsonl')):logs[r['qid'],r['mode']].append(r)
        for r in map(json.loads,read(f'pred{i}.jsonl')):
            k=r['qid'],r['mode'];assert k not in pred;pred[k]=r
    qids=sorted(set(u for u,m in pred))
    assert len(qids)==68 and len(pred)==340
    pairs=[];detail=[];counts=defaultdict(Counter)
    for u in qids:
        def sequence(m):return [x for l in logs[u,m] for x in l['new']]
        seq=sequence('A')
        assert len(set(seq))==len(seq)==100 and seq==sequence('B')[::-1]==sequence('C')
        assert sequence('D')==pred[u,'C']['selected']
        assert len(sequence('E'))==80 and set(sequence('E'))<=set(seq)
        gold={x for l in logs[u,'A'] for x in l['new_gold']}
        for m in 'ABCDE':
            windows=logs[u,m];p=pred[u,m];assert len(windows)==p['windows']
            last=[];first=set();drop=set()
            for i,l in enumerate(windows):
                assert l['window']==i+1 and l['carry']==(last if m in 'ABD' else [])
                last=l['selected']
                assert [dict(l['display'])[v] for v in l['output_labels']]==last
                first.update(set(l['new'])&set(last))
                drop.update(l['dropped'])
            selected=last if m in 'ABD' else [x for l in windows for x in l['selected']]
            assert selected==p['selected']
            seen=gold&set(sequence(m));kept=seen&set(selected)
            assert seen&drop==seen&first-kept
            d=dict(qid=u,mode=m,eligible=len(seen),miss_at_entry=len(seen-first),dropped_later=len(seen&drop),retained=len(kept),cut_at_20=len(kept-set(p['ranked'])),hit_after_fill=len(gold&set(p['ranked'])))
            counts[m].update({k:v for k,v in d.items() if type(v)==int})
            detail.append(d)
        for i,x in enumerate(seq):
            early,late=('A','B') if i<50 else ('B','A')
            pairs.append(dict(qid=u,id=x,gold=int(x in gold),pos_A=i+1,early_mode=early,early=int(x in pred[u,early]['selected']),late=int(x in pred[u,late]['selected'])))
    for m,c in counts.items():print(m,dict(c),summary[m])
    for g in (0,1):print('gold',g,'(early,late)',Counter((p['early'],p['late']) for p in pairs if p['gold']==g))
    save('window_fates.csv',detail);save('position_pairs.csv',pairs)
if __name__=='__main__':
    with zipfile.ZipFile(sys.argv[1]) as z:analyze(z)
