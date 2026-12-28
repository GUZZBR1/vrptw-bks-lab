"""Árvore de processos e CPU gasta, lidas de fora dos sandboxes."""
import os
from pathlib import Path


def processes():
    out = {}
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                f = (p / "stat").read_text().rsplit(")", 1)[1].split()
            except OSError:
                continue
            out[int(p.name)] = (int(f[1]), sum(int(x) for x in f[11:15]))
    return out


def tree(root, procs):
    out, todo = [], [root]
    while todo:
        pid = todo.pop()
        if pid in procs:
            out.append(pid)
            todo += [c for c, (pp, _) in procs.items() if pp == pid]
    return out


def tree_cpu(root):
    procs = processes()
    return sum(procs[p][1] for p in tree(root, procs)) / os.sysconf("SC_CLK_TCK")


def physical_cpus():
    """Um CPU lógico por núcleo físico (dois processos no mesmo núcleo rodam ~33% mais devagar cada)."""
    seen = {}
    for c in sorted(os.sched_getaffinity(0)):
        topo = Path(f"/sys/devices/system/cpu/cpu{c}/topology")
        try:
            key = (topo / "physical_package_id").read_text() + (topo / "core_id").read_text()
        except OSError:
            key = str(c)
        seen.setdefault(key, []).append(c)
    return [v[0] for v in seen.values()], list(seen.values())
