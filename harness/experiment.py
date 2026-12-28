#!/usr/bin/env python3
"""Experimento de atribuição com o MESMO orçamento de CPU do juiz por braço, em sequência.
  A  SISR clássico em campanha, sem LLM        A2 decomposição (feita à mão) em campanha, sem LLM
  B  harness anterior com LLM                  C  harness com sonda, arquivo de candidatos e evidências
Uso: experiment.py A A2 B C   (variáveis: CORE_H, USD)"""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / ".venv/bin/python")
CORE_H, USD = float(os.environ.get("CORE_H", "1.5")), os.environ.get("USD", "8")

def campaign_arm():
    import lab
    while True:
        b = lab.judge("budget")
        left = (b["total_nucleo_h"] - b["gasto_nucleo_h"]) * 3600 / b["nucleos"]
        if left < 75:
            break
        print(lab.send(f"print(campaign(wall_seconds={min(600, left - 10)}, time_limit=60))"), flush=True)

def main():
    for arm in sys.argv[1:]:
        state = ROOT / "arms" / arm
        for d in ("workspace", "memory", "results"):
            (state / d).mkdir(parents=True, exist_ok=True)
        if arm in ("A", "A2"):
            (state / "workspace/solver.cpp").unlink(missing_ok=True)  # nunca escrever através de um atalho
            shutil.copy(ROOT / "core/sisr.cpp", state / "workspace/solver.cpp")
        if arm == "A2":  # o campeão deste braço é a decomposição
            import hashlib
            src = (ROOT / "workspace/solver_dec.cpp").read_bytes()
            sha = hashlib.sha256(src).hexdigest()
            (state / "results/bin").mkdir(exist_ok=True)
            (state / f"results/bin/{sha[:16]}.cpp").write_bytes(src)
            (state / "results/champion.json").write_text(json.dumps({"sha": sha, "from": "solver_dec.cpp"}))
        env = dict(os.environ, LAB_STATE=str(state), LAB_PROFILE="B" if arm == "B" else "C",
                   LAB_BUDGET_CORE_H=str(CORE_H))
        start = time.time()
        subprocess.run([PY, str(ROOT / "harness/lab.py"), "start"], env=env, check=True)
        try:
            if arm in ("A", "A2"):
                subprocess.run([PY, "-c", "import experiment; experiment.campaign_arm()"], env=env,
                               cwd=ROOT / "harness", check=True)
            else:
                system = ROOT / ("AGENT.md" if arm == "B" else "arms/C/AGENT.md")
                subprocess.run([PY, "-u", str(ROOT / "harness/agent.py"), "--hours", "1.0", "--max-usd", USD,
                                "--system", str(system)], env=env)
        finally:
            subprocess.run([PY, str(ROOT / "harness/lab.py"), "stop"], env=env)
        print(f"== braço {arm}: {(time.time() - start) / 60:.0f} min", flush=True)

if __name__ == "__main__":
    main()
