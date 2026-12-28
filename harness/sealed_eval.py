#!/usr/bin/env python3
"""Avaliação final no holdout lacrado (critério fixado ANTES de ver os braços).
Entrega de cada braço = seu solver campeão. Do zero, 60 s, 2 sementes, 1 processo por núcleo físico, no sandbox.
Métrica: pareada por instância (soma das sementes), lexicográfica rotas/distância, teste de sinais contra A."""
import json, queue, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import safefs, sandbox, stats, verify
ROOT = Path(__file__).resolve().parent.parent

def source(arm):
    champ = ROOT / "arms" / arm / "results/champion.json"
    if not champ.exists():
        return ROOT / "core/sisr.cpp"
    return ROOT / "arms" / arm / "results/bin" / (json.loads(champ.read_text())["sha"][:16] + ".cpp")

def main():
    arms, limit, seeds = sys.argv[1:] or ["A", "A2", "B", "C"], 60, (9001, 9002)
    names = json.loads((ROOT / "sealed/sealed.json").read_text())["instances"]
    path = lambda n: next(p for f in ("xtw", "xltw_test") if (p := ROOT / f"data/{f}/{n}.vrp").exists())
    work = Path(tempfile.mkdtemp(prefix="sealed-"))
    bins, built = {}, {}
    for a in arms:
        src = source(a)
        key = verify.sha256(src)
        if key not in built:
            d = work / key[:16]; d.mkdir()
            shutil.copy(src, d / "solver.cpp")
            subprocess.run(sandbox.base() + ["--bind", str(d), "/tmp/job", "g++", "-O3", "-march=native",
                           "-std=c++17", "-o", "/tmp/job/solver", "/tmp/job/solver.cpp"], check=True)
            (work / f"{key[:16]}.bin").write_bytes(safefs.read_bytes(d, "solver"))
            (work / f"{key[:16]}.bin").chmod(0o755)
            built[key] = work / f"{key[:16]}.bin"
        bins[a] = built[key]
        print(a, "campeão:", src.relative_to(ROOT), key[:12], flush=True)
    cores = queue.Queue()
    for i in range(8):
        cores.put(2 * i)
    def job(t):
        binary, n, seed = t
        core = cores.get()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                shutil.copy(binary, f"{tmp}/solver"); shutil.copy(path(n), f"{tmp}/instance.vrp")
                r = subprocess.run(["taskset", "-c", str(core)] + sandbox.base() + ["--bind", tmp, "/tmp/job",
                                   "/tmp/job/solver", "/tmp/job/instance.vrp", str(limit), str(seed)],
                                   capture_output=True, text=True, timeout=limit + 60)
            ok, k, d, _ = verify.check(verify.read_instance(path(n)), verify.parse_solutions(r.stdout))
        except subprocess.TimeoutExpired:
            ok, k, d = False, 0, 0
        finally:
            cores.put(core)
        return (str(binary), n, seed), (k, d) if ok else (10**6, 10**12)
    jobs = [(b, n, s) for n in names for s in seeds for b in dict.fromkeys(bins.values())]
    with ThreadPoolExecutor(8) as ex:
        res = dict(ex.map(job, jobs))
    table = {a: {n: [res[str(bins[a]), n, s] for s in seeds] for n in names} for a in arms}
    (ROOT / "sealed/results.json").write_text(json.dumps(table))
    total = lambda a, n: (sum(k for k, _ in table[a][n]), sum(d for _, d in table[a][n]))
    base = arms[0]
    for a in arms:
        w = sum(total(a, n) < total(base, n) for n in names); l = sum(total(a, n) > total(base, n) for n in names)
        dk = sum(total(a, n)[0] - total(base, n)[0] for n in names) / (len(names) * len(seeds))
        same = [n for n in names if total(a, n)[0] == total(base, n)[0]]
        dd = sum(100 * (total(a, n)[1] / total(base, n)[1] - 1) for n in same) / max(1, len(same))
        print(f"{a:3s} vs {base}: {w}x{l} p={stats.sign_p(w, l):.3g}  rotas/instância {dk:+.2f}  distância com mesma frota {dd:+.2f}% ({len(same)} inst.)")

if __name__ == "__main__":
    main()
