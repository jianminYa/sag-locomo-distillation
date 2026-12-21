"""Python 3.10+ offline LoCoMo ranking replay. No model calls."""
import json,gzip,csv,hashlib,sys,zipfile,statistics
from collections import Counter
from pathlib import Path
src=Path('questions.gz')
if not src.exists():
 import urllib.request
 urllib.request.urlretrieve('https://raw.githubusercontent.com/xjmyang/sag-mem-reproduction/f6403c5468db27b7bcbb4dee6beb9af5b9c5812e/results/selector_data/locomo/questions.jsonl.gz',src)
assert hashlib.sha256(src.read_bytes()).hexdigest()=='c4138a8ec578e9f7b3caddca890157d8104fba13c90aecb9feee66c586b75e88'
Q=list(map(json.loads,gzip.open(src)))
def fill(a,b):return list(dict.fromkeys(a+b))[:20]
def export(name,rows):
 with open(name+'.csv','w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def run(q):
 r=q['rank']['rrf'];j=q['sag_real_top20'];c=set(r[:100]);g=set(q['gold'])
 assert r[:100]==q['pool']['rrf100']
 pred={'RRF':r[:20],'JEV':j}
 for k in [2,5,8,13,20]:
  pred['clip'+str(k)]=fill([x for x in j[:k] if x in c],r)
  pred['free'+str(k)]=fill(j[:k],r)
 for k in [1,2,3,5]:
  pred['new'+str(k)]=fill([x for x in j if x in c-set(r[:20])][:k],r)
 for method,ids in pred.items():
  s=set(ids);a=set(r[:20]);b=set(j)
  yield dict(split=q['split'],conv=q['conv'],qid=q['qid'],kind=q['type'],method=method,ae=int(g<=s),recall=len(g&s)/len(g),win_r=int(g<=s and not g<=a),loss_r=int(g<=a and not g<=s),win_j=int(g<=s and not g<=b),loss_j=int(g<=b and not g<=s),replaced=len(s-a),added_gold=len((s-a)&g),lost_gold=len((a-s)&g),gold_count=len(g),missing_rrf=len(g-a),missing_pool=len(g-c),gold=sorted(g),ranked=ids)
rows=[row for q in Q for row in run(q)]
export('per_question',rows)
stats=[]
for group in ['dev','test']+sorted({q['conv'] for q in Q if q['split']=='test'})+sorted({q['type'] for q in Q if q['split']=='test'}):
 sub=[x for x in rows if x['split']==group or (x['split']=='test' and group in [x['conv'],x['kind']])]
 for m in dict.fromkeys(x['method'] for x in sub):
  a=[x for x in sub if x['method']==m]
  t=dict(group=group,method=m,n=len(a),hits=sum(x['ae'] for x in a),AE=round(100*statistics.mean(x['ae'] for x in a),3),Recall=round(100*statistics.mean(x['recall'] for x in a),3))
  for col in ['win_r','loss_r','win_j','loss_j','replaced','added_gold','lost_gold']:t[col]=sum(x[col] for x in a)
  stats.append(t)
  if group=='test' or m=='clip13':print(*t.values())
export('summary',stats)
a=[x for x in rows if x['split']=='test' and x['method']=='RRF' and not x['ae']]
print('RRF misses by missing count and pool availability',Counter((x['missing_rrf'],x['missing_pool']==0) for x in a))
if len(sys.argv)>1:
 with zipfile.ZipFile(sys.argv[1]) as z:
  dev={q['qid']:q for q in Q if q['split']=='dev'}
  for pool in ['rrf100','sag']:
   name,=[n for n in z.namelist() if n.endswith('mixed/locomo-'+pool+'-20.jsonl')]
   preds=[json.loads(line) for line in z.open(name) if line.strip()]
   assert len(preds)==68 and {t['qid'] for t in preds}==set(dev)
   audit=[]
   for t in preds:
    q=dev[t['qid']];c=q['pool'][pool];r=q['rank']['rrf'];g=set(q['gold'])
    order=[x for x in r if x in c]+c
    selected=t['selected'];s=set(selected);f=set(fill([],order));a=set(t['ranked'])
    assert len(selected)==len(s)<=20 and s<=set(c) and t['ranked']==fill(selected,order) and len(a)==20
    audit.append(dict(qid=q['qid'],kind=q['type'],selected=len(s),backfill=20-len(s),direct_gold=len(g&s),fill_gold=len((g&a)-s),new_gold=sorted((g&a)-f),lost_gold=sorted((g&f)-a),pool_miss=sorted(g-set(c)),missed_in_pool=sorted((g&set(c))-a),change=len(a-f),ae=int(g<=a),recall=len(g&a)/len(g),fill_ae=int(g<=f),win=int(g<=a and not g<=f),loss=int(g<=f and not g<=a),windows=t['windows']))
   export('audit_'+pool,audit)
   print(pool,'Selection histogram',Counter(x['selected'] for x in audit))
   for key in ['selected','backfill','direct_gold','fill_gold','change','ae','recall','fill_ae','win','loss']:
    print(key,'total / mean',sum(x[key] for x in audit),statistics.mean(x[key] for x in audit))
