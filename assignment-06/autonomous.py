"""Авторегрессионный вывод из исходной строки. Грамматика при выводе не используется."""
import re
import sys
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_model

from vocabulary import tokens

weights = Path("standalone/model.safetensors")
alphabet = tokens + ["?", ";", "<end>", "<pad>"]
index = {symbol: i for i, symbol in enumerate(alphabet)}
end = index["<end>"]
pad = index["<pad>"]


def tokenize(text):
    return [index[s] for s in re.findall(r"10|\S", text)]


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(alphabet), 64)
        self.pos = nn.Embedding(128, 64)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(64, 4, 160, dropout=0., activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(3)
        ])
        self.output = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, len(alphabet)))
        self.register_buffer("mask", torch.triu(torch.ones(128,128,dtype=torch.bool),1))

    def forward(self, seq):
        length = seq.size(1)
        h = self.emb(seq) + self.pos(torch.arange(length)) * .35
        for layer in self.layers:
            h = layer(h, src_mask=self.mask[:length, :length])
        return self.output(h)


@torch.no_grad()
def complete(net, texts):
    net.eval()
    prompts = [tokenize(text) + [index["?"]] for text in texts]
    if not prompts or max(map(len, prompts)) > 58:
        raise ValueError("Ожидаются непустой пакет и не более 57 токенов на выражение")
    lengths = torch.tensor(list(map(len, prompts)))
    seq = torch.full((len(texts),128), pad)
    for row, prompt in enumerate(prompts):
        seq[row,:len(prompt)] = torch.tensor(prompt)
    active = torch.arange(len(texts))
    for _ in range(70):
        if not len(active):
            break
        positions = lengths[active]
        logits = net(seq[active,:positions.max()])
        symbols = logits[torch.arange(len(active)),positions-1].argmax(1)
        seq[active,positions] = symbols
        lengths[active] += 1
        active = active[(symbols != end) & (positions < 127)]
    return [row[len(prompt):length] for row,prompt,length in zip(seq.tolist(),prompts,lengths.tolist())]


def decode(ids):
    symbols = [alphabet[i] for i in ids if i != end]
    return "; ".join("".join(symbols[j:j+5]) for j in range(0,len(symbols),5))


if __name__ == "__main__":
    torch.set_num_threads(2)
    model = Transformer()
    load_model(model, str(weights))
    inputs = sys.argv[1:] or Path("examples.txt").read_text(encoding="utf8").splitlines()
    for question, result in zip(inputs, complete(model, inputs)):
        print(question, "->", decode(result), "" if result[-1] == end else "[нет конца]")
