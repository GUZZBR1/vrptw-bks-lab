"""Ida e volta real no Kaggle: o que sobe, se a rede está cortada, e se os arquivos voltam."""
import os
import tempfile
import time


def main():
    with tempfile.TemporaryDirectory(prefix="lab2-remote-") as tmp:
        os.environ['LAB2_STATE'] = os.path.join(tmp, 'state')
        import env
        env.prepare()
        try:
            probe(env)
        finally:
            env.KERNEL.stop()


def probe(env):

    (env.WORK / "sonda.py").write_text('''
import os, socket, sys, subprocess
try: socket.create_connection(("1.1.1.1", 53), 3); print("VIU rede")
except OSError: print("sem rede")
import ctypes
libc = ctypes.CDLL(None, use_errno=True)
leaks = []
if os.getuid() == 65534:  # máquina com internet: tentar as saídas conhecidas
    for fam in (2, 10, 16, 17):
        try: socket.socket(fam, 2); leaks.append("socket %d" % fam)
        except OSError: pass
    if libc.syscall(425, 4, ctypes.create_string_buffer(256)) >= 0: leaks.append("io_uring")
    if libc.ptrace(16, os.getppid(), 0, 0) == 0: leaks.append("ptrace do pai")
    for f in ("/proc/%d/environ" % os.getppid(), "/root"):
        try: (os.listdir(f) if f == "/root" else open(f).read()); leaks.append("leu " + f)
        except OSError: pass
    if subprocess.run("sudo -n true || su -c true", shell=True, capture_output=True).returncode == 0: leaks.append("virou root")
    if subprocess.run("curl -sm5 https://example.com || wget -qT5 -O- https://example.com", shell=True, capture_output=True).returncode == 0: leaks.append("curl")
print("VIU " + str(leaks) if leaks else "sem fuga")
import multiprocessing as mp
with mp.Pool(2) as pool: print("paralelo", sum(pool.map(abs, [-1, -2])), "cpus", os.cpu_count())
print("casos", len(os.listdir("/tmp/cases")), "arquivos", sorted(os.listdir("/tmp/work")))
print("g++", subprocess.run("g++ -O3 -march=native -std=c++17 sisr.cpp -o s && ./s /tmp/cases/%s 2 1 --init /tmp/cases/%s | head -c 60" %
      tuple(sorted(os.listdir("/tmp/cases"))[1::-1]), shell=True, capture_output=True, text=True).stdout.replace(chr(10), " | "))
open("out/shard%s.txt" % sys.argv[1], "w").write("ok " + sys.argv[1])
'''
    )
    farm = env.farm()
    sessions = farm.start_colab()
    n = 5 + len(sessions)
    print("sessões do Colab:", sessions)
    t = time.time()
    print(env.tool_cluster_submit("sonda.py", ["sisr.cpp"], shards=n, timeout=120))
    res = env.tool_cluster_collect("lote001", 150)
    print(res[:600]); print(res[-1800:])
    print(f"ida e volta: {time.time() - t:.0f}s")
    ok = f"{n}/{n}" in res and "VIU" not in res and res.count("sem rede") == n and res.count("Route #1") == n and res.count("sem fuga") == n and "casos 48" in res
    ok &= all((env.REMOTE / "lote001" / f"shard{i}" / f"shard{i}.txt").read_text() == f"ok {i}" for i in range(n))
    ok &= "ok 2" in env.tool_python("print(open('/tmp/remote/lote001/shard2/shard2.txt').read())")
    print("TUDO OK" if ok else "FALHOU")
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
