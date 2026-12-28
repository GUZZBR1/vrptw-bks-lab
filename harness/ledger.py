"""Registro somente de acréscimo, encadeado por hash: editar ou apagar uma linha quebra a cadeia."""
import hashlib
import json
import time


def _digest(prev, body):
    return hashlib.sha256((prev + json.dumps(body, sort_keys=True, ensure_ascii=False)).encode()).hexdigest()


class Ledger:
    def __init__(self, path):
        self.path = path
        self.count, self.head = 0, ""
        for e in self.entries():
            self.count, self.head = self.count + 1, e["hash"]

    def entries(self):
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    yield json.loads(line)

    def next_id(self):
        return self.count + 1

    def append(self, body):
        body = dict(body, ts=round(time.time(), 1))
        entry = dict(body, prev=self.head, hash=_digest(self.head, body))
        self.path.parent.mkdir(exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.count, self.head = self.count + 1, entry["hash"]

    def check(self):
        """Devolve (íntegro, nº de linhas, hash final)."""
        prev, n = "", 0
        for e in self.entries():
            body = {k: v for k, v in e.items() if k not in ("prev", "hash")}
            if e["prev"] != prev or e["hash"] != _digest(prev, body):
                return False, n, prev
            prev, n = e["hash"], n + 1
        return True, n, prev
