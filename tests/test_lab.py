import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lab2'))
import env
import cluster
from persistence import save_json


class Lab(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.secret = self.root / 'judge'
        self.secret.mkdir()
        paths = patch.multiple(env, SECRET=self.secret, WORK=self.root)
        paths.start()
        self.addCleanup(paths.stop)
        self.meta = {str(i): dict(part='dev' if i < 24 else 'confirm', antigo=[2, 100], alvo=[2, 80])
                     for i in range(36)}
        save_json(self.secret / 'meta.json', self.meta)
        self.rows = [dict(case=str(i), seed=1, ok=True, k=2, d=90, wall=.5) for i in range(24)]

    def test_score(self):
        self.assertEqual(env.score(self.rows)[0], 50)
        self.rows[0].update(ok=False)
        self.rows[1].update(d=60)
        self.assertEqual(env.score(self.rows)[0], 50)
        for bad in ([], self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                env.score(bad)
        self.meta['0']['alvo'] = [2, 100]
        with self.assertRaises(ValueError):
            env.validate(self.meta)
        (self.secret / 'meta.json').unlink()
        with self.assertRaises(ValueError):
            env.metadata()

    def test_reservation_and_refund(self):
        (self.root / 'a.cpp').write_bytes(b'x')
        with patch.object(env, 'KERNEL') as kernel, patch.object(env, 'build'), patch.object(env, 'evaluate') as run:
            run.side_effect = RuntimeError('interrupted')
            with self.assertRaises(RuntimeError):
                env.tool_evaluate('a.cpp', 1, 1)
            kernel.resume.assert_called_once()
            self.assertEqual(env.load(self.secret / 'spent.json', 0), 144)
            run.side_effect = None
            run.return_value = self.rows
            env.tool_evaluate('a.cpp', 1, 1)
            self.assertEqual(env.load(self.secret / 'spent.json', 0), 156)

    def test_atomic_failure(self):
        with self.assertRaises(ValueError):
            save_json(self.secret / 'meta.json', [float('nan')])
        self.assertEqual(env.metadata(), self.meta)

    def test_replay(self):
        folder = env.ROOT / 'research/cases'
        name = next(folder.glob('*.old.sol')).name[:-8]
        inputs = []
        original = env.relabel

        def capture(_, case, tmp, rng):
            instance = original(folder, case, tmp, rng)
            inputs.append([(tmp / f).read_bytes() for f in ('instance.vrp', 'init.sol')])
            return instance

        with patch.object(env, 'metadata', return_value={name: {'part': 'dev'}}), \
                patch.object(env, 'relabel', capture), patch.object(env, 'jail', return_value=[]), \
                patch.object(env.sandbox, 'run', return_value=(0, '', '')):
            binary = self.secret / 'meta.json'  # copied but never executed
            rows = env.evaluate(b'', 'dev', 1, [1], binary=binary)
            replay = {(r['case'], r['seed']): r['permutation'] for r in rows}
            env.evaluate(b'', 'dev', 1, [1], binary=binary, replay=replay)
        self.assertEqual(inputs[0], inputs[1])

    def test_remote_recovery(self):
        farm = cluster.Cluster(self.root, self.root)
        def push(*args):
            self.assertEqual(len(farm.load()['tickets']['lote001']['shards']), 2)
            if 'worker-0' in (Path(args[3]) / 'kernel-metadata.json').read_text():
                raise subprocess.TimeoutExpired('mock', 1)
            return 'successfully pushed'
        with patch.object(farm, 'bundle', return_value=''), patch.object(farm, 'owner', return_value='abc'), patch.object(farm, 'cli', push):
            farm.submit(self.root, 'x', shards=2, timeout=30)
        farm = cluster.Cluster(self.root, self.root)
        shards = farm.load()['tickets']['lote001']['shards']
        self.assertEqual([s['status'] for s in shards], ['unknown', 'submitted'])
        def collect(*args):
            if args[1] == 'status':
                return 'KernelWorkerStatus.COMPLETE'
            result = dict(run=shards[1]['run'], seconds=5, cpus=4, code=0, stdout='ok', files={'x': 'YQ=='})
            (Path(args[-1]) / 'result.json').write_text(json.dumps(result))
        with patch.object(farm, 'cli', collect):
            farm.collect('lote001', 0)
            farm.collect('lote001', 0)
        self.assertEqual(farm.load()['spent'], 70)  # stale result + successful job
        self.assertEqual((farm.dir / 'lote001/shard1/x').read_bytes(), b'a')

    def test_bad_measurements(self):
        r = dict(code=0, seconds=1, cpus=4, stdout='', files={})
        for change in (dict(seconds=-1), dict(seconds=float('nan')), dict(cpus=True), dict(files={'x': '!'})):
            with self.assertRaises(ValueError):
                cluster.validate_result(r | change, None, 30)
