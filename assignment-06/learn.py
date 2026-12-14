"""Обучение на полных протоколах решения."""
import json
import sys
from time import perf_counter

import torch
from torch.nn.functional import cross_entropy
from torch.nn.utils.rnn import pad_sequence
from safetensors.torch import save_model

from autonomous import Transformer, complete, tokenize, index, end, pad
from vocabulary import corpus
from tasks import build, groups, targets, display, canonical


def solution(expr):
    return [v for row in targets[expr] for v in row] + [end]


def example(expr):
    prompt = tokenize(display(expr)) + [index["?"]]
    return torch.tensor(prompt + solution(expr)), len(prompt)


def update(batch, net, optimizer):
    seq = pad_sequence([row for row, _ in batch], batch_first=True, padding_value=pad)
    y = seq[:, 1:].clone()
    y[torch.arange(y.size(1))[None, :] < torch.tensor([n-1 for _, n in batch])[:, None]] = pad
    logits = net(seq[:, :-1])
    loss = cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=pad)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
    optimizer.step()
    return loss.item()


def assess(net, items):
    predictions = []
    for i in range(0, len(items), 100):
        predictions.extend(complete(net, list(map(display, items[i:i+100]))))
    return [i for i, (pred, e) in enumerate(zip(predictions, items)) if pred != solution(e)]


def train():
    checkpoint = build / "restart.pt"
    epoch, log, best, hard, elapsed = 0, [], -1, [], 0.
    if "--resume" in sys.argv:
        state = torch.load(checkpoint, weights_only=True)
        net.load_state_dict(state["net"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        epoch, log, best, hard, elapsed = state["progress"]
    start = perf_counter()
    simple = list(map(example, groups["simple"]))
    compound = list(map(example, groups["train"]))
    text = torch.tensor([index[t] for t in corpus.split()])
    limit = 110 if "--initial" in sys.argv else 115
    while epoch < limit:
        epoch += 1
        net.train()
        if epoch <= 20:
            loss = update([(text, 1)], net, optimizer)
        else:
            rows = simple.copy()
            if epoch > 60:
                rows += compound + [compound[i] for i in hard]
            if epoch in (21, 61, 91, 111):
                optimizer.param_groups[0]["lr"] = {21:.004, 61:.002, 91:.0008, 111:.00015}[epoch]
            order = torch.randperm(len(rows)).tolist()
            losses = [update([rows[j] for j in order[i:i+96]], net, optimizer) for i in range(0,len(rows),96)]
            loss = sum(losses) / len(losses)
        log.append([epoch, loss])
        if epoch % 5 == 0:
            if epoch >= 60:
                exact = len(groups["valid"]) - len(assess(net, groups["valid"]))
                log[-1].append(exact)
                if exact > best:
                    best = exact
                    save_model(net, "autonomous.safetensors")
            if epoch == 90:
                hard = assess(net, groups["train"][:512])
            seconds = elapsed + perf_counter() - start
            print(log[-1], round(seconds, 1), flush=True)
            torch.save(dict(net=net.state_dict(), optimizer=optimizer.state_dict(),
                            rng=torch.get_rng_state(), progress=(epoch, log, best, hard, seconds)),
                       build / "next.pt")
            (build / "next.pt").replace(checkpoint)
    info = dict(log=log, seconds=round(seconds, 1), repeated=len(hard),
                params=sum(p.numel() for p in net.parameters()))
    (build / "learning.json").write_text(json.dumps(info),encoding="utf8")


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.manual_seed(162)
    net = Transformer()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003)
    if "--pilot" in sys.argv:
        import psutil
        print(psutil.__version__)
        keys = [set(map(canonical, items)) for items in groups.values()]
        assert len(set.union(*keys)) == sum(map(len, keys))
        batch = list(map(example, groups["train"][:64]))
        start = perf_counter()
        losses = [update(batch, net, optimizer) for _ in range(20)]
        print(losses[0], losses[-1], perf_counter()-start, psutil.Process().memory_info().rss)
        assert losses[0] > losses[-1]
        a = batch[0][0][None, :]
        torch.testing.assert_close(net(a)[:, :6], net(a[:, :6]))
    else:
        train()
