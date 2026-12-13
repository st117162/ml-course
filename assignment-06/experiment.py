from collections import Counter
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import json
import random
from time import perf_counter
import torch
from torch.nn.functional import cross_entropy
from safetensors.torch import save_model
from model import Decoder, context, corpus, display, generate, infer, parse, vocab

seed = 162
random.seed(seed)
torch.manual_seed(seed)
torch.set_num_threads(2)
build = Path("build")
build.mkdir(exist_ok=True)


def rule(a,op,b):
    if op=="+":
        return (a+b)%11
    if op=="-":
        return (a-b)%11
    if op=="*":
        return (a*b)%11
    return a*pow(b,-1,11)%11


def reference(expr):
    # Независимая проверка через точную дробь и перебор классов вычетов.
    if isinstance(expr,int):
        return Fraction(expr)
    left,op,right=expr
    a,b=reference(left),reference(right)
    if op=="/":
        return a/b
    return {"+":a+b,"-":a-b,"*":a*b}[op]


def steps(expr):
    result=[]
    def record(a,op,b):
        value=rule(a,op,b)
        result.append(context(a,op,b)+[value])
        return value
    answer=generate(expr,record,[])
    fraction=reference(expr)
    assert [i for i in range(11) if (fraction.denominator*i-fraction.numerator)%11==0]==[answer]
    return result


def canonical(expr):
    if isinstance(expr,int):
        return str(expr)
    left,op,right=expr
    if op in "+*":
        def collect(node):
            if isinstance(node,tuple) and node[1]==op:
                return collect(node[0])+collect(node[2])
            return [canonical(node)]
        return "("+op.join(sorted(collect(expr)))+")"
    return f"({canonical(left)}{op}{canonical(right)})"


def sample(n):
    if n==0:
        return random.randrange(11)
    k=random.randrange(n)
    return sample(k),random.choice("+-*/"),sample(n-1-k)


seen=set()
def dataset(count,low,high):
    items=[]
    while len(items)<count:
        expr=sample(random.randint(low,high))
        key=canonical(expr)
        if key in seen:
            continue
        try:
            steps(expr)
        except ZeroDivisionError:
            continue
        seen.add(key)
        items.append(expr)
    return items


actions=[(a,op,b) for op in "+-*/" for a in range(11) for b in range(11) if op!="/" or b]
keys=sorted(set(map(canonical,actions)))
reserved=set(random.sample(keys,65))-set(map(canonical,[(7,"-",3),(4,"+",5),(8,"/",2),(4,"*",2)]))
examples=Path("examples.txt").read_text(encoding="utf8").splitlines()
seen.update(canonical(parse(text)) for text in examples)
groups={"simple":[e for e in actions if canonical(e) not in reserved],
        "rules":[e for e in actions if canonical(e) in reserved],
        "train":dataset(4000,2,6),"valid":dataset(500,2,6),"test":dataset(1000,2,6),
        "long":dataset(500,7,10)}
(build/"splits.json").write_text(json.dumps({k:list(map(display,v)) for k,v in groups.items()}))
targets={expr:steps(expr) for group in groups.values() for expr in group}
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
(build/"training.json").write_text(json.dumps(data),encoding="utf8")
