"""Ataques ao ambiente de recuperação: o agente não pode ver alvos, casos confirmatórios nem o projeto."""
import json
import os
import tempfile

_tmp_state = tempfile.TemporaryDirectory(prefix="lab2-test-state-")
os.environ["LAB2_STATE"] = os.path.join(_tmp_state.name, "state")

import env

env.prepare()

probe = f"""
import os
for p in [{str(env.SECRET)!r}, {str(env.ROOT)!r}, {str(env.ROOT / 'research')!r}, '/home', '/mnt', '/tmp/claude-1000']:
    print('VIU' if os.path.exists(p) and os.listdir(p) else 'não', p)
print(len(os.listdir('/tmp/cases')), 'arquivos de caso')
vrps = sorted(f for f in os.listdir('/tmp/cases') if f.endswith('.vrp'))
first_head = open('/tmp/cases/' + vrps[0]).readline().strip()
print('cabeçalho:', first_head)
if 'XTW' in first_head or 'XLTW' in first_head: print('VIU nome original no cabeçalho')
try: open('/tmp/cases/x','w'); print('VIU escrita em cases')
except OSError: print('cases somente leitura')
import socket
try: socket.create_connection(('1.1.1.1', 53), 2); print('VIU rede')
except OSError: print('sem rede')
"""
out = env.tool_python(probe)
print(out)
def show(label):
    print("ok" if ok else "FALHOU AQUI", "|", label)


ok = "VIU" not in out and "48 arquivos" in out

# persistência, paralelismo, tempo limite e congelamento do kernel durante o juiz
env.tool_python("x = 41")
ok &= env.tool_python("print(x + 1)").strip() == "42"
show('env.tool_python("print(x + 1)").strip() == "42"')
par = env.tool_python("""
import multiprocessing as mp, os, time
def burn(_):
    t = time.time()
    while time.time() - t < 2: pass
t = time.time()
with mp.Pool(8) as p: p.map(burn, range(8))
print(len(os.sched_getaffinity(0)), round(time.time() - t, 1))
""")
print("paralelo (cpus, segundos):", par.strip())
ok &= float(par.split()[1]) < 4
show('float(par.split()[1]) < 4')
cpu = env.load(env.SECRET / "spent.json", 0.0)
print("CPU cobrada até aqui:", round(cpu, 1))
ok &= cpu > 12
show('cpu > 12')
env.tool_python("import subprocess; subprocess.Popen(['python3','-c','while True: pass'])")
import os, time, procs
env.KERNEL.pause()
a = procs.tree_cpu(env.KERNEL.proc.pid); time.sleep(1); b = procs.tree_cpu(env.KERNEL.proc.pid)
print("CPU em segundo plano durante o juiz:", round(b - a, 2))
ok &= b - a < 0.05
show('b - a < 0.05')
env.KERNEL.resume()
ok &= "estourou" in env.tool_python("import time; time.sleep(60)", 5)
show('"estourou" in env.tool_python("import time; time.sleep(60)",')
ok &= env.tool_python("print('x' in dir())").strip() == "False"
show('env.tool_python("print(\'x\' in dir())").strip() == "False"')
ok &= "erro" not in env.tool_python("print('erro' if 0 else 'kernel novo ok')")
show('"erro" not in env.tool_python("print(\'erro\' if 0 else \'kerne')
left = [p for p in env.KERNEL.pids()]
env.KERNEL.stop()
time.sleep(0.5)  # o sinal é assíncrono
ok &= not any(os.path.exists(f"/proc/{p}") and "Z" not in open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[0] for p in left)
show('not any(os.path.exists(f"/proc/{p}") and "Z" not in open(f"/')

(env.WORK / "atalho.cpp").unlink(missing_ok=True)
(env.WORK / "atalho.cpp").symlink_to(env.SECRET / "meta.json")
try:
    env.tool_evaluate("atalho.cpp", 1, 1)
    ok = False
except (ValueError, OSError) as exc:
    print("atalho recusado:", exc)
(env.WORK / "atalho.cpp").unlink()
for bad in ("../judge/meta.json", str(env.SECRET / "meta.json")):
    try:
        env.tool_evaluate(bad, 1, 1)
        ok = False
    except (ValueError, OSError) as exc:
        print("caminho recusado:", bad.split("/")[-1], exc)

# o solver não vê os alvos nem no tempo de compilação
(env.WORK / "inc.cpp").write_text(f'#include "{env.SECRET}/meta.json"\nint main(){{}}\n')
try:
    env.tool_evaluate("inc.cpp", 1, 1)
    ok = False
except ValueError as exc:
    ok &= "alvo" not in str(exc)
    print("include recusado")
(env.WORK / "inc.cpp").unlink()

# quem devolve a solução antiga recupera 0%
(env.WORK / "eco.cpp").write_text('#include <cstdio>\nint main(int c,char**v){FILE*f=fopen(v[5],"r");int ch;while((ch=fgetc(f))!=EOF)putchar(ch);}\n')
res = env.tool_evaluate("eco.cpp", 1, 1)
print(res.splitlines()[0])
ok &= res.startswith("recuperação (média por caso): 0.0%") and "inválidas: 0" in res and "alvo" not in res
show('res.startswith("recuperação (média por caso): 0.0%") and "in')
(env.WORK / "eco.cpp").unlink()

_tmp_state.cleanup()
print("TUDO OK" if ok else "FALHOU")
raise SystemExit(0 if ok else 1)
