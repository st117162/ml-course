"""Сравнение с эталоном только после завершения генерации."""
from collections import Counter, defaultdict
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_model

from autonomous import Transformer, complete, decode, end, index, weights
from learn import solution
from tasks import build, display, groups, targets, examples, actions, steps
from model import Decoder, context, infer, parse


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


def next_actions(expr):
    if isinstance(expr, int):
        return []
    a, op, b = expr
    if isinstance(a, int) and isinstance(b, int):
        return [context(a, op, b)[:3]]
    return next_actions(a) + next_actions(b)


def replace_first(expr, value):
    a, op, b = expr
    if isinstance(a, tuple):
        return replace_first(a, value), op, b
    if isinstance(b, tuple):
        return a, op, replace_first(b, value)
    return value


def diagnose(expr, pred):
    # Только после генерации. До первого расхождения префикс совпадает с эталоном.
    rest = expr
    for i, row in enumerate(targets[expr]):
        actual = pred[5*i:5*i+5]
        if actual != row:
            kind = error_kind(actual, row)
            if kind == "operands" and actual[:3] in next_actions(rest):
                kind = "order"
            return kind, i+1
        rest = replace_first(rest, row[4])
    return "stop", len(targets[expr])+1


def check_hybrid():
    net = Decoder().eval()
    load_model(net, "model.safetensors")
    values = infer(net, [context(*action) for action in actions])
    assert values == [targets[e][0][-1] for e in actions]


def evaluate(extended):
    torch.set_num_threads(2)
    net = Transformer()
    load_model(net, str(weights) if extended else "autonomous.safetensors")
    check_hybrid()
    train = groups["train"] + (groups["extra"] + groups["extended"] if extended else [])
    known = set(map(signature, train))
    errors = Counter()
    stats = defaultdict(lambda: [0]*5)
    path = "extension.json" if extended else "learning.json"
    output = Path("extended.json" if extended else "comparison.json")
    # В чистой копии журнала в build ещё нет. Берём только сведения об обучении.
    journal = build / path
    saved = json.loads((journal if journal.exists() else output).read_text(encoding="utf8"))
    results = {key: saved[key] for key in ("log","seconds","repeated","params","repeats") if key in saved}
    details = {}
    if extended:
        results["bytes"] = weights.stat().st_size
        assert results["bytes"] < 25_000_000
    results["examples"] = [[s, decode(p)] for s,p in zip(examples,complete(net, examples))]
    names = ["rules","valid","test","long"]
    if extended:
        names += ["validation_long", "fresh", "beyond"]
    for name in names:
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
                    if extended:
                        error, step = diagnose(expr, pred)
                        case = [display(expr), decode(pred), decode(solution(expr)), step]
                        if error not in details or len(case[0]) < len(details[error][0]):
                            details[error] = case
                    errors[error] += 1
                    if not extended and len(targets[expr]) == 2:
                        results.setdefault(error, [display(expr),decode(pred),decode(solution(expr))])
            for key in labels:
                stats[key] = [a+b for a,b in zip(stats[key],counts)]
    if extended:
        results["details"] = details
        results["example_answers"] = [steps(parse(s))[-1][-1] for s in examples]
        chosen = max((r for r in results["log"] if len(r) == 4), key=lambda r: r[2]+r[3])
        assert chosen[2:] == [stats["valid"][2], stats["validation_long"][2]]
        results["chosen"] = chosen[0]
    assert sum(errors.values()) == stats["test"][0]-stats["test"][2]
    results.update(stats=stats, errors=errors)
    print(dict(stats), errors)
    output.write_text(json.dumps(results,indent=2),encoding="utf8")


if __name__ == "__main__":
    evaluate('--base' not in sys.argv)
