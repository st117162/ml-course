from collections import Counter
from copy import deepcopy
from pathlib import Path
import json
import random
from time import perf_counter
import torch
from torch.nn.functional import cross_entropy
from safetensors.torch import save_model
from model import Decoder, context, display, generate, infer, parse
from vocabulary import corpus, vocab

from tasks import actions, groups, targets, examples, steps, original_state

seed = 162
random.setstate(original_state)
torch.manual_seed(seed)
torch.set_num_threads(2)

net=Decoder()
optimizer=torch.optim.AdamW(net.parameters(),lr=.003)
log=[]
started=perf_counter()


def train(rows,epochs,stage):
    matrix=torch.tensor(rows)
    net.train()
    for _ in range(epochs):
        total=0
        for idx in torch.randperm(len(matrix)).split(128):
            batch=matrix[idx]
            loss=cross_entropy(net(batch[:,:4]),batch[:,4])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            optimizer.step()
            total+=loss.item()*len(idx)
        log.append([stage,total/len(matrix)])


def evaluate(items):
    net.eval()
    # Кэширование одинаковых запросов к модели без доступа к ответам.
    table=dict(zip(actions,infer(net,[context(*a) for a in actions])))
    failures=[]
    full=0
    for expr in items:
        trace=[]
        try:
            answer=generate(expr,lambda a,op,b:table[a,op,b],trace)
        except ZeroDivisionError:
            answer=None
        correct=targets[expr]
        if answer!=correct[-1][-1]:
            failures.append((expr,trace,answer,correct[-1][-1]))
        if [int(t.split("=")[1]) for t in trace]==[row[-1] for row in correct]:
            full+=1
    return [len(items)-len(failures),full,len(items)],failures


text=[vocab[t] for t in corpus.split()]
train([text[i:i+5] for i in range(len(text)-4)],20,"text")
simple=[targets[e][0] for e in groups["simple"]]
train(simple,40,"simple")
composite=[row for e in groups["train"] for row in targets[e]]
train(composite,5,"sft")
initial=deepcopy(net.state_dict())
before,wrong=evaluate(groups["train"])
valid,_=evaluate(groups["valid"])
print(before,valid,flush=True)
hard=[row for expr,*_ in wrong for row in targets[expr]]
state=torch.get_rng_state()
optimizer=torch.optim.AdamW(net.parameters(),lr=.0008)
best_score=valid[:2]
chosen=initial
curve=[valid[0]]
for epoch in range(15):
    train(composite+hard,1,"repeat")
    score,_=evaluate(groups["valid"])
    curve.append(score[0])
    if score[:2]>best_score:
        chosen=deepcopy(net.state_dict())
        best_score=score[:2]
    if score[1]==score[2]:
        break
torch.set_rng_state(state)
net.load_state_dict(initial)
optimizer=torch.optim.AdamW(net.parameters(),lr=.0008)
train(composite+random.choices(composite,k=len(hard)),len(curve)-1,"control")
control=deepcopy(net.state_dict())
elapsed=perf_counter()-started
data=dict(params=sum(p.numel() for p in net.parameters()),time=round(elapsed,2),
          errors=len(wrong),curve=curve,log=log,rows=[],counts=[],tokens=len(text),steps=len(composite))
for label,weights in [("SFT",initial),("Контроль",control),("Повтор",chosen)]:
    net.load_state_dict(weights)
    for key in ["valid","rules","test","long"]:
        score,failures=evaluate(groups[key])
        data["rows"].append([label,key,*map(str,score)])
        if failures and key=="test" and label=="SFT":
            expr,trace,answer,target=failures[0]
            data["failure"]=[display(expr),", ".join(trace),str(answer),str(target)]
        if key=="test":
            missed=Counter(len(targets[e]) for e,*_ in failures)
            counts=Counter(len(targets[e]) for e in groups[key])
            data["counts"].append([1-missed[i]/counts[i] for i in range(2,7)])
save_model(net,"model.safetensors")
assert Path("model.safetensors").stat().st_size<25_000_000
data["examples"]=[]
for text in examples:
    trace=[]
    expr=parse(text)
    pred=generate(expr,lambda a,op,b:infer(net,[context(a,op,b)])[0],trace)
    data["examples"].append([text,str(pred),str(steps(expr)[-1][-1])])
print(data["rows"],data.get("failure"),data["examples"],flush=True)
Path("hybrid.json").write_text(json.dumps(data,ensure_ascii=False)+"\n",encoding="utf8")
