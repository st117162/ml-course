from fractions import Fraction
from pathlib import Path
import json
import random
from model import context, display, generate, parse
from vocabulary import tokens

random.seed(162)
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
    for a, op, b, _, value in result:
        # Каждый промежуточный шаг проверяем независимо от модульного деления.
        x = reference((a, tokens[op], b))
        assert (value*x.denominator - x.numerator) % 11 == 0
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
original_state = random.getstate()
random.seed(1162)
groups.update(extra=dataset(1600, 2, 6), extended=dataset(3200, 7, 10),
              validation_long=dataset(250, 7, 10), fresh=dataset(500, 2, 6),
              beyond=dataset(300, 11, 12))
random.setstate(original_state)
keys_by_group = [set(map(canonical, items)) for items in groups.values()]
assert len(set.union(*keys_by_group)) == sum(map(len, keys_by_group))
assert not any(canonical(parse(t)) in set.union(*keys_by_group) for t in examples)
(build/"splits.json").write_text(json.dumps({k:list(map(display,v)) for k,v in groups.items()}))
targets={expr:steps(expr) for group in groups.values() for expr in group}
