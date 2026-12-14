"""Продолжение обучения на более длинных выражениях."""
import json
import sys
from time import perf_counter

import torch
from safetensors.torch import load_model, save_model

from autonomous import Transformer, weights
from learn import example, update, assess
from tasks import build, groups


def train():
    torch.manual_seed(1162)
    torch.set_num_threads(2)
    net = Transformer()
    load_model(net, "autonomous.safetensors")
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0006)
    items = groups["simple"] + groups["train"] + groups["extra"] + groups["extended"]
    rows = list(map(example, items))
    if "--pilot" in sys.argv:
        import psutil
        start = perf_counter()
        losses = [update(rows[-64:], net, optimizer) for _ in range(12)]
        print(losses[0], losses[-1], perf_counter()-start, psutil.Process().memory_info().rss)
        assert losses[-1] < losses[0]
        return

    weights.parent.mkdir(exist_ok=True)
    checkpoint = build / "extend.pt"
    log, errors, elapsed, best = [], [], 0., -1
    if "--resume" in sys.argv:
        state = torch.load(checkpoint, weights_only=True)
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        log, errors, elapsed, best = state["progress"]
    start = perf_counter()
    for epoch in range(len(log)+1, 21):
        net.train()
        if epoch in (11, 17):
            optimizer.param_groups[0]["lr"] = .0003 if epoch == 11 else .0001
        # Сходные длины в пакете сокращают затраты на заполнение.
        order = list(range(len(rows))) + errors
        order = [order[i] for i in torch.randperm(len(order)).tolist()]
        order.sort(key=lambda i: len(rows[i][0]))
        batches = [order[j:j+96] for j in range(0,len(order),96)]
        losses = [update([rows[j] for j in batches[k]], net, optimizer)
                  for k in torch.randperm(len(batches)).tolist()]
        record = [epoch, sum(losses)/len(losses)]
        log.append(record)
        if epoch == 10:
            offset = len(items) - len(groups["extended"]) - len(groups["extra"])
            ids = list(range(len(items)-640, len(items))) + list(range(offset, offset+320))
            subset = [items[i] for i in ids]
            errors = [ids[i] for i in assess(net, subset)]
        if epoch % 5 == 0:
            short, long = [len(groups[key])-len(assess(net, groups[key]))
                           for key in ("valid", "validation_long")]
            record.extend([short, long])
            if short + long > best:
                best = short + long
                save_model(net, str(weights))
        seconds = elapsed + perf_counter()-start
        print(record, round(seconds,1), flush=True)
        torch.save(dict(model=net.state_dict(), optimizer=optimizer.state_dict(),
                        rng=torch.get_rng_state(), progress=(log,errors,seconds,best)),
                   build / "extend-next.pt")
        (build / "extend-next.pt").replace(checkpoint)
    data = dict(log=log, seconds=round(seconds,1), repeats=len(errors))
    (build / "extension.json").write_text(json.dumps(data),encoding="utf8")


if __name__ == "__main__":
    train()
