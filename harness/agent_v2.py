"""Versão V2 de harness/agent.py: única diferença é a compatibilidade com Python 3.11 (ver docs/PROTOCOLO_V2.md).
O original (congelado) não compila em 3.11. Não executar sem aprovação: gasta modelo."""
"""Agente autônomo no desenho do Seal: LLM com ferramentas nativas sobre um kernel persistente.

    python harness/lab.py start
    python harness/agent.py --hours 1.5 --max-usd 15 [--model opus]

Cada fase é uma sessão nova (compactação por reinício): o modelo recebe o diário, o placar e a lista de
arquivos. Ao fim de uma fase há um turno de reflexão; se a fase não melhorou nada, a seguinte começa
com uma auditoria de estratégia. A LLM não tem nenhuma ferramenta além de `python` e `memory`.
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import lab
import safefs

ROOT = Path(__file__).resolve().parent.parent
STATE = lab.STATE
TOOLS = "mcp__lab__python,mcp__lab__memory"

REFLECT = """A fase acabou. Reflita brevemente, sem rodar experimentos:
(1) o que está PROVADO e por qual evidência do ledger? (2) o que é só hipótese?
(3) o que a próxima sessão precisa saber? Grave cada item durável com a ferramenta memory."""

AUDIT = """A fase anterior não melhorou nenhuma solução. Antes de agir, dê um passo atrás: que abordagens
ainda não foram tentadas? Onde a CPU foi gasta sem retorno? Escolha um caminho diferente."""


def ask(prompt, args, session, log):
    system = Path(args.system).read_text()
    config = {"mcpServers": {"lab": {"command": sys.executable, "args": [str(ROOT / "harness" / "mcp_server.py")],
                                   "env": {"LAB_STATE": str(STATE), "LAB_PROFILE": lab.PROFILE}}}}
    cmd = ["claude", "-p", "--tools", "", "--strict-mcp-config", "--mcp-config", json.dumps(config),
           "--allowedTools", TOOLS, "--setting-sources", "", "--output-format", "stream-json", "--verbose",
           "--system-prompt", system]
    if args.model:
        cmd += ["--model", args.model]
    if session:
        cmd += ["--resume", session]
    env = dict(__import__("os").environ, MCP_TOOL_TIMEOUT="2400000", MCP_TIMEOUT="60000")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, cwd=args.cwd, env=env)
    proc.stdin.write(prompt)
    proc.stdin.close()
    result = {}
    with open(log, "a", encoding="utf-8") as f:
        for line in proc.stdout:
            f.write(line)
            f.flush()
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "result":
                result = event
    proc.wait()
    if proc.returncode and not result:
        raise SystemExit(f"claude falhou; veja {log}")
    return result.get("session_id"), result.get("total_cost_usd", 0) or 0, result.get("result", "")


def progress():
    """Lido do ledger por este processo, fora do sandbox: o agente não informa o próprio progresso."""
    path = STATE / "results" / "ledger.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    return (sum(bool(e.get("improved_lab")) for e in rows), sum(bool(e.get("beats_public")) for e in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--max-usd", type=float, default=15.0)
    ap.add_argument("--model")
    ap.add_argument("--system", default=str(ROOT / "AGENT.md"))
    ap.add_argument("--goal", default="Avance o objetivo do laboratório.")
    args = ap.parse_args()
    args.cwd = tempfile.mkdtemp(prefix="agente-")
    log = STATE / "memory" / f"agent-{int(time.time())}.jsonl"
    end, cost, phase, stalled = time.time() + args.hours * 3600, 0.0, 0, False
    def cpu_left():
        b = lab.judge("budget")
        return b["total_nucleo_h"] - b["gasto_nucleo_h"]

    while time.time() < end - 120 and cost < args.max_usd and cpu_left() > 0.05:
        phase += 1
        before = progress()
        journal = STATE / "memory" / "DIGEST.md"
        state = (f"orçamento: {lab.judge('budget')}\ncampeão: {lab.judge('champion')}\n"
                 f"soluções melhores que a pública no ledger: {before[1]}\n"
                 f"workspace: {sorted(p.name for p in (STATE / 'workspace').iterdir())}")
        # V2: expressão extraída para variável (aspas reutilizadas dentro de f-string só valem a partir de 3.12)
        digest_text = (safefs.read_bytes(STATE / "memory", "DIGEST.md").decode()
                       if journal.exists() else "(diário vazio)")
        prompt = (f"{args.goal}\n\nFase {phase}. Restam {(end - time.time()) / 60:.0f} minutos de relógio.\n"
                  f"{state}\n{digest_text}\n"
                  + (AUDIT if stalled else ""))
        session, c, text = ask(prompt, args, None, log)
        print(f"--- fase {phase}: US$ {c:.2f}\n{text}", flush=True)
        if session:
            _, c_after, _ = ask(REFLECT, args, session, log)
            c = max(c, c_after)  # --resume devolve total_cost_usd cumulativo da sessão
        cost += c
        stalled = progress() == before
    print(f"fim: {phase} fases, US$ {cost:.2f}, transcrição em {log}")


if __name__ == "__main__":
    main()
