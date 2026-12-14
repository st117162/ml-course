"""Проверки разбиений, маски и оценки решений. Запуск из assignment-06."""
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_model

from autonomous import Transformer, complete, end, tokenize, weights
from compare import check_hybrid, diagnose, score
from learn import solution
from tasks import canonical, display, groups, steps, targets, actions
from model import parse


class Checks(unittest.TestCase):
    def test_splits(self):
        seen = set()
        for items in groups.values():
            current = set(map(canonical, items))
            self.assertTrue(current.isdisjoint(seen))
            seen.update(current)
            for e in items:
                self.assertEqual(parse(display(e)), e)
        self.assertEqual(len(groups["rules"]), 86)
        training = {tuple(row) for expr in groups["train"] for row in targets[expr]}
        self.assertEqual(training, {tuple(targets[a][0]) for a in actions})

    def test_reference(self):
        self.assertEqual(len(actions), 473)
        self.assertEqual(steps(parse("((10+8)/(6-3))"))[-1][-1], 6)
        with self.assertRaises(ZeroDivisionError):
            steps(parse("(1/(1-1))"))

    def test_score(self):
        e = groups["test"][0]
        truth = solution(e)
        self.assertEqual(score(truth, e)[0][1:3], [1, 1])
        self.assertEqual(score(truth[:-1], e)[1], "stop")
        self.assertEqual(score([truth[-2], end], e)[0][1:3], [1, 0])
        for i, kind in [(0, "operands"), (4, "arithmetic"), (3, "format")]:
            pred = truth.copy()
            pred[i] = (pred[i]+1) % 11
            self.assertEqual(score(pred, e)[1], kind)
        e = next(e for e in groups["train"] if isinstance(e[0], tuple)
                 and isinstance(e[2], tuple) and len(targets[e]) == 3 and targets[e][0] != targets[e][1])
        self.assertEqual(diagnose(e, targets[e][1]), ("order", 1))

    def test_hybrid(self):
        check_hybrid()

    def test_causal(self):
        torch.manual_seed(162)
        torch.set_num_threads(2)
        net = Transformer().eval()
        prompt = torch.tensor([tokenize("((10+8)/(6-3))?")])
        with torch.no_grad():
            torch.testing.assert_close(net(prompt)[:, :5], net(prompt[:, :5]))

    def test_no_solver(self):
        torch.set_num_threads(2)
        net = Transformer()
        load_model(net, str(weights))
        batch = [display(groups[key][0]) for key in ("rules", "test", "long", "beyond")]
        with patch("model.parse", side_effect=AssertionError), patch("model.generate", side_effect=AssertionError), \
                patch("tasks.rule", side_effect=AssertionError):
            self.assertEqual(complete(net, batch), [complete(net,[t])[0] for t in batch])


if __name__ == "__main__":
    unittest.main()
