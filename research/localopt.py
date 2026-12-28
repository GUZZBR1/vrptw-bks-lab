import json,subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
R=Path(__file__).resolve().parent.parent
T=json.load(open(R/'data/xtw_bks_table.json')); sealed=set(json.load(open(R/'sealed/sealed.json'))['instances'])
names=[n for n,v in T.items() if not v['optimal'] and n not in sealed]
def go(n):
    return n,subprocess.run([R/'bin/localopt',R/f'data/xtw/{n}.vrp',R/f'data/xtw_bks/{n}.sol'],capture_output=True,text=True,check=True).stdout.strip()
res=dict(ThreadPoolExecutor(8).map(go,names))
json.dump(res,open(R/'research/localopt.json','w'),indent=0)
bad={n:s for n,s in res.items() if not s.endswith('melhor_delta 0')}
print('instâncias',len(res),'| NÃO são ótimos locais:',len(bad))
for n,s in sorted(bad.items())[:30]: print(n,s)
