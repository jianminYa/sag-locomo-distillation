import gzip,json,statistics
a=[q for q in map(json.loads,gzip.open('questions.gz')) if q['split']=='test']
for m in ('rrf','teacher','system','upper'):
 hit=0;rec=[];seen=[];cover=0
 for q in a:
  g=set(q['gold']);r=q['pool']['rrf100'];t={**q['jev'][0],**q['jev'][1]};seen.append(sum(str(d) in t for d in r));cover+=g<={d for d in r if str(d) in t}
  s=set(dict(rrf=r[:20],teacher=sorted(r,key=lambda d:-t.get(str(d),-1))[:20],system=q['sag_real_top20'],upper=r)[m])
  hit+=g<=s;rec.append(len(s&g)/len(g))
 print(m,hit,hit*100/len(a),statistics.mean(rec)*100,statistics.mean(seen),cover)
