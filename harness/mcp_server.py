"""Ferramentas nativas para a LLM (MCP via stdio): `python` e `memory`, como no Seal.

Só repassa para o REPL em sandbox; não executa nada aqui. Cada resposta termina com o custo acumulado,
porque declarar os custos ao modelo foi um dos poucos ganhos mensuráveis na ablação do Seal.
"""
import json
import sys

import lab

TOOLS = [
    {"name": "python",
     "description": "Executa código no kernel Python persistente do laboratório (variáveis sobrevivem). "
                    "Aja de dentro do código: run/evaluate/compare/test_solver/campaign/submit.",
     "inputSchema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
    {"name": "memory",
     "description": "Acrescenta UMA descoberta durável ao diário, que é reapresentado em toda sessão nova.",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
]


def call(name, args):
    if name == "python":
        out = lab.send(args["code"])
    elif name == "memory":
        lab.judge("mem_note", args=[args["text"]])
        out = "registrado\n"
    else:
        raise ValueError(name)
    return (out or "(sem saída)\n") + "\n[custos] " + json.dumps(lab.judge("budget"))


def main():
    for line in sys.stdin:
        msg = json.loads(line)
        method, mid = msg.get("method"), msg.get("id")
        if mid is None:
            continue
        if method == "initialize":
            result = {"protocolVersion": msg["params"].get("protocolVersion", "2025-06-18"),
                      "capabilities": {"tools": {}}, "serverInfo": {"name": "lab", "version": "1"}}
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            try:
                text = call(msg["params"]["name"], msg["params"].get("arguments", {}))
                result = {"content": [{"type": "text", "text": text}]}
            except Exception as exc:
                result = {"content": [{"type": "text", "text": f"erro: {exc}"}], "isError": True}
        else:
            result = {}
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": result}), flush=True)


if __name__ == "__main__":
    main()
