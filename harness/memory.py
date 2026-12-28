"""Memória persistente entre sessões. Só o juiz escreve; o agente a vê somente para leitura.

Uma conclusão só é aceita se apontar para execuções que existem no ledger.
"""
import json
import time

NOTES_IN_DIGEST = 15  # o resto continua no diário, acessível por recall(); o resumo não cresce sem limite


class Memory:
    def __init__(self, folder, ledger):
        folder.mkdir(parents=True, exist_ok=True)
        self.journal = folder / "journal.jsonl"
        self.cells = folder / "cells.jsonl"
        self.digest_file = folder / "DIGEST.md"
        self.ledger = ledger

    def _events(self):
        if not self.journal.exists():
            return []
        return [json.loads(line) for line in self.journal.read_text(encoding="utf-8").splitlines()]

    def _add(self, **event):
        with open(self.journal, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(event, ts=round(time.time())), ensure_ascii=False) + "\n")
        self.digest_file.write_text(self.digest(), encoding="utf-8")

    def hypotheses(self):
        out = {}
        for e in self._events():
            if e["type"] == "hypothesis":
                out[e["id"]] = dict(e, status="aberta", note="", evidence=[])
            elif e["type"] == "conclusion" and e["id"] in out:
                out[e["id"]].update(status=e["status"], note=e["note"], evidence=e["evidence"])
        return out

    def hypothesis(self, text, prediction):
        """Registre ANTES de testar: o que acredita e qual medida a refutaria."""
        hid = f"H{len(self.hypotheses()) + 1}"
        self._add(type="hypothesis", id=hid, text=str(text)[:2000], prediction=str(prediction)[:1000])
        return hid

    def conclude(self, hid, status, evidence, note):
        if status not in ("confirmada", "refutada", "inconclusiva"):
            raise ValueError("status: confirmada | refutada | inconclusiva")
        if hid not in self.hypotheses():
            raise ValueError(f"hipótese inexistente: {hid}")
        ids = {e["id"] for e in self.ledger.entries()}
        missing = [i for i in evidence if i not in ids]
        if status != "inconclusiva" and (not evidence or missing):
            raise ValueError(f"evidência ausente do ledger: {missing or 'nenhuma'}")
        self._add(type="conclusion", id=hid, status=status, evidence=list(evidence), note=str(note)[:2000])

    def note(self, text):
        self._add(type="note", text=str(text)[:2000])

    def recall(self, query=""):
        return [e for e in self._events() if query.lower() in json.dumps(e, ensure_ascii=False).lower()]

    def digest(self):
        lines = ["# Memória do laboratório", "", "## Hipóteses"]
        for h in self.hypotheses().values():
            lines.append(f"- **{h['id']}** [{h['status']}] {h['text'][:300]}")
            if h["note"]:
                ev = h["evidence"]
                ref = f" (ledger {ev[0]}…{ev[-1]})" if ev else ""
                lines.append(f"  - {h['note'][:300]}{ref}")
        notes = [e["text"] for e in self._events() if e["type"] == "note"]
        older = len(notes) - NOTES_IN_DIGEST
        lines += ["", "## Notas"] + ([f"({older} notas mais antigas: memory.recall(termo))"] if older > 0 else [])
        lines += [f"- {t}" for t in notes[-NOTES_IN_DIGEST:]]
        return "\n".join(lines) + "\n"

    def log_cell(self, code, out, seconds):
        with open(self.cells, "a", encoding="utf-8") as f:
            row = dict(ts=round(time.time()), seconds=seconds, code=str(code)[:20000], out=str(out)[:8000])
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
