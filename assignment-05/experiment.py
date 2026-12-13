from copy import deepcopy
from time import perf_counter, process_time
from pathlib import Path
import numpy as np
import psutil
import torch
from scipy.linalg import solve_banded
from torch import nn

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
seed = 162
rng = torch.Generator().manual_seed(seed)
freq = torch.arange(1, 7) * torch.pi
grid = torch.linspace(0, 1, 64)
sensors = torch.linspace(0, 1, 32)
coeff = torch.randn(300, 6, generator=rng) / torch.arange(1, 7)
coeff[250:, 2:] *= 4
assert len(torch.unique(coeff,dim=0)) == 300


def field(c, x, solution=False):
    weights = c / freq.square() if solution else c
    return weights @ torch.sin(x[:, None] * freq).T


def finite_difference(c):
    bands = np.tile(np.array([-1., 2., -1.])[:, None], (1, 62))
    rhs = field(c, grid[1:-1]).numpy().T / 63**2
    return torch.tensor(np.pad(solve_banded((1, 1), bands, rhs).T, ((0, 0), (1, 1))))


class DeepONet(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch = nn.Sequential(nn.Linear(32, 24, bias=False), nn.Linear(24, 12, bias=False))
        self.trunk = nn.Linear(6, 12, bias=False)

    def forward(self, loads, x):
        return self.branch(loads) @ self.trunk(torch.sin(x[:, None] * freq)).T / 10


def residual(net, c, x):
    # Каждая координата связана только со своей нагрузкой.
    x = x.detach().requires_grad_()
    basis = net.trunk(torch.sin(x[:, None] * freq))
    pred = (net.branch(field(c, sensors)) * basis).sum(1) / 10
    first = torch.autograd.grad(pred.sum(), x, create_graph=True)[0]
    second = torch.autograd.grad(first.sum(), x, create_graph=True)[0]
    return -second - (c * torch.sin(x[:, None] * freq)).sum(1)


def relative(pred, exact):
    return (pred-exact).norm(dim=1) / exact.norm(dim=1)


def fit(n, weight, epochs=60, pilot=False):
    torch.manual_seed(seed)
    net = DeepONet()
    optimizer = torch.optim.Adam(net.parameters(), lr=.004)
    validation = slice(160, 164 if pilot else 200)
    best = float("inf")
    history = []
    start, cpu = perf_counter(), process_time()
    for epoch in range(epochs):
        for ids in torch.randperm(n).chunk(4):
            x = torch.rand(64)
            c = coeff[torch.randint(n, (64,))]
            loss = (net(inputs[ids], grid)-targets[ids]).square().mean()*100
            if weight:
                loss = loss + weight * residual(net,c,x).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            mse = (net(inputs[:200],grid)-targets).square().mean(1)
            val = mse[validation].mean().item()
            history.append([mse[:n].mean().item(), val])
        if val < best:
            best, checkpoint, saved = val, epoch, deepcopy(net.state_dict())
        if epoch-checkpoint >= 12:
            break
    net.load_state_dict(saved)
    return net, np.array(history), checkpoint+1, perf_counter()-start, process_time()-cpu


if __name__ == "__main__":
    Path("build").mkdir(exist_ok=True)
    inputs = field(coeff, sensors)
    targets = finite_difference(coeff[:200])
    pilot = fit(16, .01, 3, True)
    assert np.isfinite(pilot[1]).all()
    print("Pilot completed", pilot[1][-1], flush=True)
    test = coeff[200:]
    exact = field(test,grid,True)
    started = perf_counter()
    control = finite_difference(test)
    out = dict(control_time=perf_counter()-started, control=relative(control,exact).numpy(),
               exact=exact.numpy(), loads=field(test,grid).numpy(), grid=grid.numpy(),
               pilot=pilot[1], params=sum(p.numel() for p in pilot[0].parameters()))
    assert out["control"].max()<.01
    for n in [40,160]:
        for weight in [0,.01,.1,1]:
            net, hist, epoch, elapsed, cpu = fit(n,weight)
            pred = net(inputs[200:],grid).detach()
            assert pred[:,[0,-1]].abs().max()<1e-10
            points = (torch.arange(63)+.5)/63
            defect = residual(net,test.repeat_interleave(63,dim=0),points.repeat(100)).detach().reshape(100,63)
            key = f"{n}_{weight}"
            out[key] = relative(pred,exact).numpy()
            out[key+"_res"] = defect.abs().mean(1).numpy()
            out[key+"_pred"] = pred.numpy()
            out[key+"_history"] = hist
            out[key+"_stats"] = [epoch,elapsed,cpu]
            print(key, out[key][:50].mean(),out[key][50:].mean(),out[key+"_res"][50:].mean())
    out["memory"] = psutil.Process().memory_info()._asdict().get("peak_wset",psutil.Process().memory_info().rss)/2**20
    np.savez("build/results.npz",**out)
