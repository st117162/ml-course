import re
import torch
from torch import nn

corpus = """Вычисления ведутся по модулю 11 . Каждый остаток лежит от 0 до 10 .
Сначала найди два числа внутри скобок . Замени их действие одним остатком .
Сложение + объединяет числа . Вычитание - прибавляет противоположное число .
Умножение * даёт остаток произведения . Деление / означает умножение на обратный элемент .
На 0 делить нельзя . Обратный элемент при умножении даёт 1 .
Если результат отрицательный , прибавь 11 . Повторяй замену до одного числа .
Сначала вычисли ( 7 - 3 ) = 4 . Затем ( 4 + 5 ) = 9 .
Для деления ( 8 / 2 ) = 4 проверка ( 4 * 2 ) = 8 ."""
tokens = [str(i) for i in range(11)] + list("+-*/=")
tokens += sorted(set(corpus.split()) - set(tokens))
vocab = {token:i for i,token in enumerate(tokens)}


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(len(tokens),64)
        self.position = nn.Embedding(4,64)
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(
            64,4,192,dropout=0.,activation="gelu",batch_first=True,norm_first=True)
            for _ in range(2)])
        self.head = nn.Sequential(nn.LayerNorm(64),nn.Linear(64,len(tokens)))
        self.register_buffer("mask",torch.triu(torch.ones(4,4,dtype=torch.bool),1))

    def forward(self, ids):
        hidden = self.embedding(ids) + self.position(torch.arange(4))
        for block in self.blocks:
            hidden = block(hidden,src_mask=self.mask)
        return self.head(hidden[:,-1])


def context(left,op,right):
    return [left,vocab[op],right,vocab["="]]


def parse(text):
    # Грамматика задаёт порядок подстановок. Числа генерирует декодер.
    parts = re.findall(r"\d+|[()+*/-]",text)
    if "".join(parts) != "".join(text.split()):
        raise ValueError("Недопустимый символ")
    stack = []
    for token in parts:
        if token==")":
            if len(stack)<4 or stack[-4]!="(" or stack[-2] not in list("+-*/"):
                raise ValueError("Нужны скобки вокруг каждого действия")
            _, left, op, right = stack[-4:]
            if isinstance(left,str) or isinstance(right,str):
                raise ValueError("Ожидался операнд")
            stack[-4:]=[(left,op,right)]
        elif token.isdigit():
            if int(token)>10:
                raise ValueError("Введите остатки от 0 до 10")
            stack.append(int(token))
        else:
            stack.append(token)
    if len(stack)!=1 or not isinstance(stack[0],tuple):
        raise ValueError("Ожидается одно выражение в полных скобках")
    return stack[0]


def display(expr):
    if isinstance(expr,int):
        return str(expr)
    a,op,b=expr
    return f"({display(a)}{op}{display(b)})"


def generate(expr, predict, trace):
    if isinstance(expr,int):
        return expr
    a,op,b=expr
    left = generate(a,predict,trace)
    right = generate(b,predict,trace)
    if op=="/" and right==0:
        raise ZeroDivisionError("Делитель равен нулю в сгенерированном шаге")
    value = predict(left,op,right)
    trace.append(f"({left}{op}{right})={value}")
    return value


@torch.no_grad()
def infer(net,rows):
    return net(torch.tensor(rows))[:,:11].argmax(1).tolist()


if __name__ == "__main__":
    import sys
    from safetensors.torch import load_model
    torch.set_num_threads(1)
    net = Decoder().eval()
    load_model(net,"model.safetensors")
    for text in sys.argv[1:] or open("examples.txt",encoding="utf8").read().splitlines():
        trace = []
        answer = generate(parse(text),lambda a,op,b:infer(net,[context(a,op,b)])[0],trace)
        print(text," -> ","; ".join(trace)," -> ",answer)
