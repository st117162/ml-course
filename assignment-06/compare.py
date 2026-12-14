"""Сравнение с эталоном только после завершения генерации."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch
from safetensors.torch import load_model

from autonomous import Transformer, complete, decode, end, index
from learn import solution
from tasks import build, canonical, display, groups, targets, examples


def signature(e):
    if isinstance(e, int):
        return "_"
    a, op, b = e
    return "(" + signature(a) + op + signature(b) + ")"


def depth(e):
    return 0 if isinstance(e, int) else 1 + max(depth(e[0]), depth(e[2]))


def error_kind(row, target):
    if (len(row) != 5 or row[0] > 10 or row[2] > 10 or row[4] > 10
            or row[1] not in range(11, 15) or row[3] != index["="]):
        return "format"
    if row[:3] != target[:3]:
        return "operands"
    return "arithmetic"


def score(pred, expr):
    gold = targets[expr]
    first = None
    matches = 0
    for i, row in enumerate(gold):
        actual = pred[5*i:5*i+5]
        if actual == row:
            matches += 1
        elif first is None:
            first = error_kind(actual, row)
    if first is None and pred != solution(expr):
        first = "stop"
    answer = pred[-2:] == [gold[-1][-1], end]
    return [1, int(answer), int(first is None), matches, len(gold)], first


def evaluate():
    torch.set_num_threads(2)
    net = Transformer()
    load_model(net, "autonomous.safetensors")
    keys = [set(map(canonical, g)) for g in groups.values()]
    assert sum(map(len, keys)) == len(set.union(*keys))
    known = set(map(signature, groups["train"]))
    errors = Counter()
    stats = defaultdict(lambda: [0]*5)
    results = json.loads((build / "learning.json").read_text())
    results["examples"] = [[s, decode(p)] for s,p in zip(examples,complete(net, examples))]
    for name in ["rules","valid","test","long"]:
        items = groups[name]
        guesses = []
        for i in range(0, len(items), 100):
            guesses.extend(complete(net, list(map(display, items[i:i+100]))))
        for expr, pred in zip(items, guesses):
            counts, error = score(pred, expr)
            labels = [name]
            if name in ("test","long"):
                labels += [f"n{len(targets[expr])}", f"d{depth(expr)}"]
            if name == "test":
                labels += [op for op in "+-*/" if op in display(expr)]
                labels += ["seen" if signature(expr) in known else "new"]
                if "/" not in display(expr):
                    labels.append("no_div")
                if error:
                    errors[error] += 1
                    if len(targets[expr]) == 2:
                        results.setdefault(error, [display(expr),decode(pred),decode(solution(expr))])
            for key in labels:
                stats[key] = [a+b for a,b in zip(stats[key],counts)]
    results.update(stats=stats, errors=errors)
    print(dict(stats), errors)
    Path("comparison.json").write_text(json.dumps(results,indent=2),encoding="utf8")


if __name__ == "__main__":
    evaluate()
