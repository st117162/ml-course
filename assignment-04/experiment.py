from copy import deepcopy
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import csv
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

start = perf_counter()
output = Path("build")
output.mkdir(exist_ok=True)
with ZipFile("data/signals.zip") as archive:
    state = np.loadtxt(archive.open("profile.txt"))[:,1]
    features = []
    means = {}
    for channel in ["PS1","PS2","FS1","FS2","EPS1"]:
        signal = np.loadtxt(archive.open(channel+".txt"))
        assert len(signal)==2205 and np.isfinite(signal).all()
        means[channel] = signal.mean(axis=1)
        features.extend([means[channel],signal.std(axis=1),signal.min(axis=1),signal.max(axis=1)])
x = np.column_stack(features)
levels = [100,90,80,73]
y = np.array([levels.index(value) for value in state])
pool, test = train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=162)
train, valid = train_test_split(pool,test_size=.25,stratify=y[pool],random_state=162)
hydraulic = (means["PS1"]-means["PS2"])*means["FS1"]/0.6
inputs = [StandardScaler().fit(matrix[train]).transform(matrix)
          for matrix in (x,np.column_stack([x,hydraulic]))]


def norms(net, a, b):
    # Градиент средней перекрёстной энтропии по матрицам весов на всей обучающей части.
    layers = [a]
    for weights, bias in zip(net.coefs_[:-1],net.intercepts_[:-1]):
        z = layers[-1]@weights+bias
        layers.append(np.maximum(z,0) if net.activation=="relu" else np.tanh(z))
    delta = (net.predict_proba(a)-np.eye(4)[b])/len(b)
    grad = []
    for i in reversed(range(len(layers))):
        grad.append(np.linalg.norm(layers[i].T@delta))
        derivative = (layers[i]>0) if net.activation=="relu" else 1-layers[i]**2
        delta = (delta@net.coefs_[i].T)*derivative
    return np.linalg.norm(grad),np.linalg.norm([np.linalg.norm(w) for w in net.coefs_])


def fit(seed=162,width=32,depth=2,activation="relu",solver="adam",lr=.01,batch=64,alpha=.0001,physics=False):
    a = inputs[int(physics)]
    net = MLPClassifier(hidden_layer_sizes=(width,)*depth,activation=activation,solver=solver,
                        learning_rate_init=lr,batch_size=batch,alpha=alpha,random_state=seed,shuffle=False)
    rng = np.random.default_rng(seed)
    history = []
    best = np.inf
    clock = perf_counter()
    for epoch in range(1,101):
        idx = rng.permutation(train)
        net.partial_fit(a[idx],y[idx],classes=np.arange(4))
        loss = log_loss(y[valid],net.predict_proba(a[valid]))
        history.append([log_loss(y[train],net.predict_proba(a[train])),loss,*norms(net,a[train],y[train])])
        if loss < best - 1e-5:
            best, saved, checkpoint = loss,deepcopy(net),epoch
        if epoch-checkpoint>=12:
            break
    elapsed = perf_counter()-clock
    pred = saved.predict(a[valid])
    count = sum(w.size for w in saved.coefs_+saved.intercepts_)
    return dict(params=count, stop=epoch, epoch=checkpoint, time=elapsed,
                f1=f1_score(y[valid],pred,average="macro"),near=np.mean(abs(pred-y[valid])==1),
                history=np.array(history),prob=saved.predict_proba(a[test]))


settings = {"base":{}}
for key, values in {"width":[8,16,64,128],"depth":[1,3,4],"activation":["tanh"],
                    "lr":[.0001,.001,.1],"batch":[16,256],"alpha":[0,.1,1],"solver":["sgd"]}.items():
    for value in values:
        settings[f"{key}={value}"] = {key:value}
runs = {name:fit(**opts) for name,opts in settings.items()}
winner = max(runs,key=lambda key:runs[key]["f1"])
print(winner,flush=True)
final = [runs[winner]]+[fit(seed=seed,**settings[winner]) for seed in range(163,167)]
prior = [fit(seed=seed,physics=True,**settings[winner]) for seed in range(162,167)]
results = {"winner":winner,"test":y[test],"ps":x[:,1],"flow":x[:,9],"state":y}


def evaluate(name,prob,validation,elapsed):
    pred = prob.argmax(axis=1)
    results[name] = prob
    results[name+"_metrics"] = [validation,elapsed,balanced_accuracy_score(y[test],pred),
        f1_score(y[test],pred,average="macro"),roc_auc_score(y[test],prob,multi_class="ovr"),
        np.mean(abs(pred-y[test])==1)]


for name,model in [("Logit",LogisticRegression(max_iter=1500)),("Boost",HistGradientBoostingClassifier(
        random_state=162,early_stopping=False))]:
    clock = perf_counter()
    model.fit(inputs[0][train],y[train])
    elapsed = perf_counter()-clock
    evaluate(name,model.predict_proba(inputs[0][test]),f1_score(y[valid],model.predict(inputs[0][valid]),average="macro"),elapsed)
for name,group in [("MLP",final),("Prior",prior)]:
    for i,run in enumerate(group):
        evaluate(name+str(i),run["prob"],run["f1"],run["time"])
        results[name+str(i)+"_history"] = run["history"]
        results[name+str(i)+"_stop"] = [run["params"],run["stop"],run["epoch"]]
with (output/"runs.csv").open("w",newline="") as stream:
    writer=csv.writer(stream)
    writer.writerow(["setting","params","stop","best","seconds","validation_f1","adjacent"])
    for name,run in runs.items():
        writer.writerow([name,*[run[k] for k in ("params","stop","epoch","time","f1","near")]])
        results[name+"_curve"]=run["history"]

rng = np.random.default_rng(162)
u = rng.uniform(-np.pi,np.pi,(1200,1))
target = np.sin(u[:,0])
for trial in range(11):
    key = "sin" if trial==0 else "shuffle"+str(trial)
    response = target if trial==0 else rng.permutation(target)
    net = MLPRegressor(hidden_layer_sizes=(32,32),activation="tanh",random_state=162,batch_size=64,learning_rate_init=.01)
    best = np.inf
    for epoch in range(100):
        net.partial_fit(u[:800],response[:800])
        mse = np.mean((net.predict(u[800:1000])-response[800:1000])**2)
        if mse<best:
            best,saved,checkpoint=mse,deepcopy(net),epoch
        if epoch-checkpoint>=12:
            break
    results[key]=[np.mean((saved.predict(u[1000:])-response[1000:])**2),
                  np.mean((response[1000:]-response[:800].mean())**2)]
results["shuffle"]=np.mean([results["shuffle"+str(i)] for i in range(1,11)],axis=0)
results["elapsed"]=perf_counter()-start
np.savez_compressed(output/"runs.npz",**results)


