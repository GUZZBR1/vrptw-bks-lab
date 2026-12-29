import unittest
from harness import verify, stats


class Verification(unittest.TestCase):
    def test_routes(self):
        inst = dict(n=2, Q=2, xy=[(0, 0), (1, 0), (2, 0)], q=[0, 1, 1],
                    s=[0, 1, 1], tw=[(0, 7), (2, 2), (4, 4)])
        text = 'Route #1: 1 2\nCost 999\nRoute #1: 2'
        self.assertEqual(verify.check(inst, verify.parse_solutions(text)), (True, 1, 4, 'ok'))
        for routes in ([], [[]], [[1]], [[0]], [[3]], [[1], [1], [2]], [[2, 1]]):
            self.assertFalse(verify.check(inst, routes)[0])
        self.assertFalse(verify.check(inst | {'Q': 1}, [[1, 2]])[0])
        inst['tw'][0] = (0, 6)
        self.assertFalse(verify.check(inst, [[1, 2]])[0])

    def test_rounding(self):
        self.assertEqual(verify.dist((0, 0), (2, 1)), 2)
        self.assertEqual(verify.dist((0, 0), (2, 2)), 3)

    def test_sign_test(self):
        self.assertEqual(stats.sign_p(0, 0), 1)
        self.assertEqual(stats.sign_p(6, 0), 1/32)
        for block in (4, 8, 16):
            self.assertLessEqual(stats.type_one(32, block, stats.final_threshold(32, block)), .05)
