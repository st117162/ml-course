import csv
import sys
import subprocess
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc
sys.path.insert(0, str(Path.cwd().parent))
from reporting import plt, save, compile_report

if "--render" not in sys.argv:
    subprocess.run([sys.executable,"experiment.py"],check=True)
r = np.load("build/runs.npz")
with open("build/runs.csv") as stream:
    rows = list(csv.reader(stream))[1:]
winner = str(r["winner"])
truth = r["test"]
labels = ["100","90","80","73"]
data = {"winner":winner,"elapsed":round(float(r["elapsed"]),1),"runs":[],"scores":[],"final":[]}
for row in rows:
    data["runs"].append(row[:4]+[f"{float(x):.4f}" for x in row[4:]])
for name in ["sin","shuffle"]:
    data[name]=[f"{v:.5f}" for v in r[name]]
for name in ["Logit","Boost","MLP","Prior"]:
    values = [r[name+"_metrics"]] if name in ("Logit","Boost") else [r[name+str(i)+"_metrics"] for i in range(5)]
    data["scores"].append([name,*[f"{v:.4f}" for v in np.mean(values,axis=0)]])
    if len(values)>1:
        for i,value in enumerate(values):
            data["final"].append([name,str(162+i),*map(str,r[name+str(i)+"_stop"]),
                                  *[f"{v:.4f}" for v in value[:4]]])

fig,axes = plt.subplots(2,2,figsize=(7,5),layout="constrained")
for i in range(5):
    h = r[f"MLP{i}_history"]
    for ax,curve,title in zip(axes.flat,h.T,["Обучение","Проверка","Норма градиента","Норма весов"]):
        ax.plot(np.arange(1,len(h)+1),curve,label=str(i+162))
        ax.plot(len(h),curve[-1],"kx",ms=4)
        ax.set(xlabel="Эпоха",ylabel=title)
for ax in axes[0]:
    ax.set_yscale("log")
axes[0,0].legend(fontsize=6)
save("learning")
fig,axes = plt.subplots(4,2,figsize=(7,8),layout="constrained")
for ax,key in zip(axes.flat,["width","depth","activation","lr","batch","alpha","solver","params"]):
    selected=[row for row in rows if row[0]=="base" or row[0].startswith(key+"=")
              or (key=="params" and row[0].startswith(("depth","width")))]
    if key=="params":
        ax.scatter([int(row[1]) for row in selected],[float(row[5]) for row in selected])
    else:
        ax.bar([row[0].split("=")[-1] for row in selected],[float(row[5]) for row in selected])
    ax.set(xlabel=key,ylabel="Макро-F1")
    ax.tick_params(labelsize=7)
save("settings")
fig,axes = plt.subplots(1,2,figsize=(7,2.9),layout="constrained")
prob = r["MLP0"]
cm = confusion_matrix(truth,prob.argmax(axis=1))
data["cm"]=cm.tolist()
norm = cm/cm.sum(axis=1,keepdims=True)
axes[0].imshow(norm,cmap="Blues",alpha=.55)
for (i,j),val in np.ndenumerate(norm):
    axes[0].text(j,i,f"{val:.3f}",ha="center",va="center",fontsize=8)
axes[0].set(xticks=range(4),xticklabels=labels,yticks=range(4),yticklabels=labels,
            xlabel="Прогноз, %",ylabel="Состояние, %")
for i,label in enumerate(labels):
    mask = r["state"]==i
    axes[1].scatter(r["ps"][mask],r["flow"][mask],s=3,label=label+" %",alpha=.6)
axes[1].set(xlabel="СКО давления PS1, бар",ylabel="СКО расхода FS1, л/мин")
axes[1].legend(fontsize=7)
save("physical")
fig,axes = plt.subplots(1,2,figsize=(7,2.8),layout="constrained")
for i,label in enumerate(labels):
    fpr,tpr,_ = roc_curve(truth==i,prob[:,i])
    axes[0].plot(fpr,tpr,label=f"{label}%: {auc(fpr,tpr):.4f}")
axes[0].set(xlabel="Доля ложных тревог",ylabel="Полнота")
axes[0].legend(fontsize=7)
for name in ["base","lr=0.0001","lr=0.1","solver=sgd"]:
    axes[1].plot(r[name+"_curve"][:,1],label=name)
axes[1].set(xlabel="Индекс эпохи",ylabel="Проверочная потеря",yscale="log")
axes[1].legend(fontsize=7)
save("roc")
compile_report(4,14,"Диагностика клапана гидравлического стенда",data)
