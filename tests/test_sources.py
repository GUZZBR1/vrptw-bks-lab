"""Todo fonte Python fora do congelado deve compilar na versão mínima suportada (3.11).

Pega erros de sintaxe que só aparecem ao importar ou executar o arquivo, como f-strings
com aspas reutilizadas (válidas só a partir do 3.12). harness/ fica de fora porque é congelado;
ver docs/REVISAO_2026-12-29.md.
"""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIRS = ("lab2", "tests", "research", "workspace")


class SourcesCompile(unittest.TestCase):
    def test_python_sources_compile(self):
        failures = []
        for d in DIRS:
            for path in sorted((ROOT / d).rglob("*.py")):
                if "__pycache__" in path.parts:
                    continue
                try:
                    compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
                except SyntaxError as exc:
                    failures.append(f"{path.relative_to(ROOT)}:{exc.lineno}: {exc.msg}")
        self.assertEqual(failures, [])


if __name__ == "__main__":
    unittest.main()
