"""Regras da CVRPLib que o solver sequencial precisa cumprir (offline, ~25 s)."""
import os
import shutil
import signal
import subprocess
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from harness import verify

ROOT = Path(__file__).resolve().parent.parent
INSTANCE = ROOT / "research/cases/XTW-n837-s0-0.vrp"


def blocks(text):
    """Soluções impressas, na ordem."""
    out, cur = [], []
    for line in text.splitlines():
        cur.append(line)
        if line.startswith("Cost: "):
            out.append(cur)
            cur = []
    return out, cur


@unittest.skipIf(shutil.which("g++") is None, "g++ indisponivel")
class ChampionSeq(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.binary = Path(cls.tmp.name) / "solver"
        subprocess.run(["bash", str(ROOT / "build.sh")], check=True, timeout=300,
                       env={**os.environ, "OUT": str(cls.binary)})

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def cmd(self, seconds, seed):
        return [str(self.binary), str(INSTANCE), str(seconds), str(seed)]

    def assertValid(self, block):
        inst = verify.read_instance(INSTANCE)
        ok, _, dist, why = verify.check(inst, verify.parse_solutions("\n".join(block)))
        self.assertTrue(ok, why)
        self.assertEqual(block[-1], f"Cost: {dist}")

    def test_same_trajectory_at_half_speed(self):
        core = min(os.sched_getaffinity(0))

        def run(seed):
            return subprocess.run(["taskset", "-c", str(core), *self.cmd(8, seed)], check=True,
                                  capture_output=True, text=True, timeout=30).stdout

        with ThreadPoolExecutor(2) as pool:  # dois processos no mesmo núcleo
            slow = list(pool.map(run, [5, 5]))
        fast = run(5)
        full, rest = blocks(fast)
        self.assertEqual(rest, [])
        self.assertGreaterEqual(len(full), 2)
        for text in slow:
            part, rest = blocks(text)
            self.assertEqual(rest, [])
            self.assertGreaterEqual(len(part), 2)
            # a última depende de quando o relógio parou; as anteriores têm de ser idênticas
            self.assertEqual(part[:-1], full[:len(part) - 1])
        for block in full:
            self.assertValid(block)
        self.assertNotEqual(blocks(run(6))[0][0], full[0])

    def test_respects_limit_and_single_thread(self):
        t = time.monotonic()
        p = subprocess.Popen(self.cmd(4, 1), stdout=subprocess.PIPE, text=True)
        time.sleep(1.5)
        self.assertEqual(len(os.listdir(f"/proc/{p.pid}/task")), 1)
        out = p.communicate(timeout=20)[0]
        self.assertLess(time.monotonic() - t, 4)
        self.assertEqual(p.returncode, 0)
        self.assertValid(blocks(out)[0][-1])

    def test_sigterm_prints_solution(self):
        p = subprocess.Popen(self.cmd(600, 1), stdout=subprocess.PIPE, text=True)
        time.sleep(2)
        p.send_signal(signal.SIGTERM)
        out = p.communicate(timeout=5)[0]
        self.assertValid(blocks(out)[0][-1])

    def test_requires_exactly_three_arguments(self):
        self.assertEqual(subprocess.run([str(self.binary), str(INSTANCE), "1"],
                                        capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
