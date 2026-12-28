"""Roda o agente sobre o ambiente de recuperação, com teto de custo, de relógio e de CPU."""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import env

MAX_USD, MAX_S = 3.0, 75 * 60
TOOLS = ",".join("mcp__lab__" + t["name"] for t in env.TOOLS)


def main():
    config = {"mcpServers": {"lab": {"command": sys.executable, "args": [str(env.LAB / "env.py")]}}}
    log = env.SECRET / "agent.jsonl"
    cwd = tempfile.mkdtemp(prefix="agente-")
    start, cost, phase = time.time(), 0.0, 0
    farm = env.farm()
    print("sessões do Colab:", farm.start_colab(), flush=True)
    try:
        start = time.time()
        rounds(config, log, cwd, start, cost, phase)
    finally:
        farm.stop_colab()


def rounds(config, log, cwd, start, cost, phase):
    while (MAX_USD - cost > 0.4 and MAX_S - (time.time() - start) > 300
           and env.BUDGET - env.load(env.SECRET / "spent.json", 0.0) > 200):
        phase += 1
        notes = env.SECRET / "notes.md"
        prompt = (f"Sessão {phase}. Restam US$ {MAX_USD - cost:.2f}, {(MAX_S - (time.time() - start)) / 60:.0f} min de relógio.\n"
                  f"workspace: {sorted(p.name for p in env.WORK.iterdir())}\n"
                  f"notas anteriores:\n{notes.read_text() if notes.exists() else '(nenhuma)'}")
        cmd = ["claude", "-p", "--tools", "", "--strict-mcp-config", "--mcp-config", json.dumps(config), "--allowedTools", TOOLS,
               "--setting-sources", "", "--output-format", "stream-json", "--verbose", "--max-budget-usd", f"{MAX_USD - cost:.2f}",
               "--system-prompt", (env.LAB / "PROBLEMA.md").read_text()]
        result = {}
        with open(log, "a") as f:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=cwd,
                                    env=dict(__import__("os").environ, MCP_TOOL_TIMEOUT="1200000"))

            def _stop_proc():
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()

            killer = __import__("threading").Timer(MAX_S - (time.time() - start), _stop_proc)
            killer.start()
            proc.stdin.write(prompt)
            proc.stdin.close()
            for line in proc.stdout:
                f.write(line)
                f.flush()
                if line.startswith("{") and '"type":"result"' in line:
                    result = json.loads(line)
            proc.wait()
            killer.cancel()
        if not result:
            print("sessão sem resultado (custo da sessão não contabilizado); veja", log)
            break
        cost += result.get("total_cost_usd", 0) or 0
        print(f"--- sessão {phase}: acumulado US$ {cost:.2f} ({result.get('subtype')})\n{result.get('result', '')}", flush=True)
    cost_str = f"US$ {cost:.2f}" if result else f">= US$ {cost:.2f} (última sessão interrompida)"
    print(f"fim: {phase} sessões, {cost_str}, CPU {env.load(env.SECRET / 'spent.json', 0.0) / 3600:.2f} núcleo-h")


if __name__ == "__main__":
    main()
