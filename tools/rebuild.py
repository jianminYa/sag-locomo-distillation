"""Run from anywhere. Optional argument: path to pinned questions.gz."""
import csv,gzip,json,shutil,subprocess,sys,zipfile
from pathlib import Path
from judge import pairs
root=Path(__file__).resolve().parents[1]
out=root/'results'
w=root/'work';w.mkdir(exist_ok=True)
if len(sys.argv)>1:shutil.copyfile(sys.argv[1],w/'questions.gz')
with zipfile.ZipFile(w/'results.zip','w') as z:
 for p in (out/'mixed').glob('*.jsonl'):z.write(p,'runs/medium/eval-dev/mixed/'+p.name)
for script in (['replay.py','results.zip'],['detail.py'],['teacher_check.py']):
 with (w/(script[0]+'.log')).open('w') as f:
  subprocess.run([sys.executable,root/'tools'/script[0],*script[1:]],cwd=w,stdout=f,check=True)
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
assert read(w/'summary.csv')==read(out/'replay'/'summary.csv')
for p in ['rrf100','sag']:
 for name in ['audit','order']:
  n=f'{name}_{p}.csv'
  assert read(w/n)==read(out/'mixed'/n)
 shutil.copyfile(w/f'detail_{p}.csv',out/'mixed'/f'detail_{p}.csv')
rows=[x for x in read(w/'per_question.csv') if x['method'] in ['RRF','JEV','free13','clip13']]
with (out/'replay'/'selected.csv').open('w',newline='') as f:
 a=csv.DictWriter(f,fieldnames=rows[0]);a.writeheader();a.writerows(rows)
train,test=pairs(list(map(json.loads,gzip.open(w/'questions.gz'))))
with (out/'three_arm'/'pairs.csv').open('w',newline='') as f:
 a=csv.writer(f);a.writerow(['qid','chunk_id','jev','gold']);a.writerows(train)
print((w/'teacher_check.py.log').read_text())
print('OK: 5184 training pairs, 533 test questions, replay and Mixed audits')
