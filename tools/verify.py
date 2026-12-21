"""Python 3.10+. Rebuild reported metrics from logged groups and optional Kaggle predictions."""
import ast,csv,json,math,statistics,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1]/'results'
T=R/'three_arm'
s=json.loads((T/'summary.json').read_text())
def csvrows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def write(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
arms=['base','jev','gold']
rows=[]
for m in arms:
 a=s[m]
 for group,d in a.items():
  assert abs(d['AE']-100*d['hits']/d['n'])<1e-8
  rows.append(dict(model=m,group=group,**d))
 for conv in (True,False):
  sub=[d for g,d in a.items() if g!='all' and g.startswith('conv-')==conv]
  assert sum(d['n'] for d in sub)==533 and sum(d['hits'] for d in sub)==a['all']['hits']
  assert abs(sum(d['Recall']*d['n'] for d in sub)/533-a['all']['Recall'])<1e-8
 logs=(T/'kaggle.tsv').read_text().splitlines()
 result,=[x.split('RESULT '+m+' ')[1] for x in logs if 'RESULT '+m+' ' in x]
 assert ast.literal_eval(result)==a['all']
write(T/'groups.csv',rows)
comparisons=[]
for k,d in s.items():
 if '_vs_' not in k:continue
 a,b=k.split('_vs_');w,l=d['wins'],d['losses']
 p=min(1,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
 assert abs(p-d['exact_p'])<1e-10 and w-l==s[a]['all']['hits']-s[b]['all']['hits']
 comparisons.append(dict(pair=k,**d,delta_AE_pp=100*(w-l)/533))
write(T/'paired.csv',comparisons)
windows=[]
for line in (R/'window/kaggle.tsv').read_text().splitlines():
 x=line.split('\t',2)[2]
 if x.startswith('COMPLETE'):assert '340 baseline deviations []' in x
 else:windows.append(dict(mode=x[0],**ast.literal_eval(x[2:])))
assert [r['mode'] for r in windows]==list('ABCDE')
write(R/'window/modes.csv',windows)
for pool in ['rrf100','sag']:
 a=csvrows(R/'mixed'/('audit_'+pool+'.csv'))
 assert len(a)==68 and sum(int(r['ae']) for r in a)==49
 assert math.isclose(100*statistics.mean(float(r['recall']) for r in a),json.loads((R/'mixed'/f'locomo-{pool}-20.metrics.json').read_text())['selector'][1])
print('OK: 42 groups, 3 paired tests, 5 window modes, 136 Mixed predictions')
if len(sys.argv)>1:
 out=Path(sys.argv[1])
 qs={r['qid']:r for r in csvrows(R/'replay'/'selected.csv') if r['method']=='RRF' and r['split']=='test'}
 scores={}
 for m in arms:
  hits={}
  for part in (['base0','base1'] if m=='base' else [m]):
   for r in map(json.loads,(out/(part+'.jsonl')).open()):
    u=r['qid'];g=set(ast.literal_eval(qs[u]['gold']));rank=set(r['ranked'])
    assert u not in hits and len(rank)==20 and rank<=set(r['pool']) and len(set(r['pool']))==100
    hits[u]=(int(g<=rank),len(g&rank)/len(g))
  assert len(hits)==533
  for group,d in s[m].items():
   vals=[v for u,v in hits.items() if group in ('all',qs[u]['conv'],qs[u]['kind'])]
   assert len(vals)==d['n'] and sum(v[0] for v in vals)==d['hits'] and math.isclose(100*statistics.mean(v[1] for v in vals),d['Recall'])
  scores[m]=hits
 for x in comparisons:
  a,b=x['pair'].split('_vs_')
  assert sum(scores[a][u][0]>scores[b][u][0] for u in qs)==x['wins']
 print('OK: 1599 Kaggle predictions')
