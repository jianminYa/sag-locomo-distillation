import gzip,json,zipfile,csv,collections
qs={q['qid']:q for q in map(json.loads,gzip.open('questions.gz')) if q['split']=='dev'}
z=zipfile.ZipFile('results.zip')
for p in ['rrf100','sag']:
 data=[]
 for t in map(json.loads,z.open(f'runs/medium/eval-dev/mixed/locomo-{p}-20.jsonl')):
  q=qs[t['qid']];r=q['rank']['rrf'];c=q['pool'][p];g=set(q['gold']);s=set(t['selected']);a=set(t['ranked']);f=set(list(dict.fromkeys([x for x in r if x in c]+c))[:20])
  d=dict(qid=t['qid'],kind=q['type'],gold=sorted(g),selected=t['selected'],baseline=sorted(f),added=sorted(a-f),removed=sorted(f-a),new_gold=sorted((a-f)&g),lost_gold=sorted((f-a)&g),direct_hits=len(s&g),fill_hits=len((a-s)&g),direct_ae=int(g<=s),baseline_ae=int(g<=f),final_ae=int(g<=a),windows=t['windows'],ranked=t['ranked'],miss_recoverable=sorted((g-f)&set(c)),missing_count=len(g-f),full_possible=int(g<=set(c)))
  data.append(d)
  if d['new_gold'] or d['lost_gold'] or len(s)>=10:print(p,t['qid'],g,t['selected'],d['new_gold'],d['lost_gold'],d['baseline_ae'],d['final_ae'],[r.index(i)+1 for i in g])
 with open('detail_'+p+'.csv','w',encoding='utf-8-sig',newline='') as h:
  w=csv.DictWriter(h,fieldnames=data[0]);w.writeheader();w.writerows(data)
 for typ in ['all','aggregation','temporal','singlemiss']:
  b=[d for d in data if typ=='all' or d['kind']==typ or (typ=='singlemiss' and d['missing_count']==1 and d['full_possible'])]
  print(p,typ,len(b),{k:sum(len(d[k]) if type(d[k])==list else d[k] for d in b) for k in ['gold','added','new_gold','lost_gold','direct_hits','fill_hits','direct_ae','baseline_ae','final_ae','miss_recoverable']},'zero',sum(d['direct_hits']==0 for d in b),'unchanged',sum(not d['added'] for d in b))
import random,ast
for p in ['rrf100','sag']:
 data=list(csv.DictReader(open('detail_'+p+'.csv',encoding='utf-8-sig')))
 counts=[[0]*4 for _ in range(4)]
 by=[]
 for d in data:
  q=qs[d['qid']]; c=list(q['pool'][p]);g=set(q['gold']);s=ast.literal_eval(d['selected'])
  rng=random.Random('42'+d['qid'])
  rng.shuffle(list(c));rng.shuffle(list(c));rng.shuffle(c)
  for i,x in enumerate(c):
   k=4*i//len(c);b=counts[k];b[0]+=1;b[1]+=x in s;b[2]+=x in g;b[3]+=x in g and x in s
   by.append(dict(qid=q['qid'],id=x,position=i+1,size=len(c),quartile=k+1,gold=int(x in g),selected=int(x in s)))
 with open('order_'+p+'.csv','w',encoding='utf-8-sig',newline='') as h:
  w=csv.DictWriter(h,fieldnames=by[0]);w.writeheader();w.writerows(by)
 print(p,counts)
 for n in [0,1,2,3,5,20]:
  hits=rec=add=loss=0
  for d in data:
   q=qs[d['qid']];c=q['pool'][p];g=set(q['gold']);s=ast.literal_eval(d['selected'])[:n]
   a=set(list(dict.fromkeys(s+[x for x in q['rank']['rrf'] if x in c]+c))[:20]);f=set(ast.literal_eval(d['baseline']))
   hits+=g<=a;rec+=len(g&a)/len(g);add+=len((g&a)-f);loss+=len((g&f)-a)
  print(n,hits,round(rec/.68,3),add,loss)
for p in ['rrf100','sag']:
 for seed in (42,41,43):
  cn=collections.Counter();qn=0
  for d in csv.DictReader(open('detail_'+p+'.csv',encoding='utf-8-sig')):
   s=ast.literal_eval(d['selected'])
   if len(s)!=2:continue
   c=list(qs[d['qid']]['pool'][p]);rng=random.Random(str(seed)+d['qid']);rng.shuffle(list(c));rng.shuffle(list(c));rng.shuffle(c)
   for x in s:cn[4*c.index(x)//len(c)]+=1
   qn+=all(c.index(x)>=len(c)/2 for x in s)
  print(p,seed,cn,qn)
