from pathlib import Path
import sys
import subprocess
import numpy as np
from sklearn import metrics as m
sys.path.insert(0, str(Path.cwd().parent))
from reporting import plt, save, compile_report

if "--render" not in sys.argv:
    subprocess.run([sys.executable, "experiment.py"], check=True)
r = np.load("results.npz")
names = ["Dummy", "Logit", "kNN", "SVM", "Tree", "Forest", "Boost"]
winner = str(r["winner"])
truth = r["truth"]
threshold = float(r["threshold"])
data = {"winner": winner, "threshold": round(threshold, 4), "scores": [], "matrix": [],
        "sizes": [], "scales": [], "grid": []}


def fmt(values):
    return [f"{v:.4f}" for v in values]


fig, axes = plt.subplots(1, 2, figsize=(7, 2.7), layout="constrained")
axes[0].bar(["Сигнал", "Фон"], r["counts"])
axes[0].set_ylabel("Число событий")
for k, label in enumerate(["Фон", "Сигнал"]):
    axes[1].hist(r[winner][truth == k], bins=40, density=True, alpha=.65, label=label)
axes[1].axvline(threshold, color="black", ls="--")
axes[1].set(xlabel="Оценка сигнала", ylabel="Плотность")
axes[1].legend()
save("classes")
fig, axes = plt.subplots(2, 2, figsize=(7, 5), layout="constrained")
for ax, key, label in zip(axes[0], ["max_depth", "min_samples_leaf"], ["Глубина", "Минимум в листе"]):
    x, train, val = r[key].T
    ax.plot(x, train, "o-", label="Обучение")
    ax.plot(x, val, "s-", label="Проверка")
    ax.set(xlabel=label, ylabel="1 − ROC-AUC")
    ax.legend()
x, mean, std = r["forest"].T
axes[1,0].errorbar(x, mean, yerr=std, fmt="o-", capsize=4)
axes[1,0].set(xlabel="Деревья в лесу", ylabel="1 − ROC-AUC")
for rate in ["0.05", "0.2"]:
    axes[1,1].plot(range(1,121),r[rate],label=rate)
axes[1,1].legend(title="Шаг")
axes[1,1].set(xlabel="Итерации бустинга", ylabel="1 − ROC-AUC")
save("complexity")

fig, axes = plt.subplots(1,2,figsize=(7,2.8),layout="constrained")
cv = np.array([r[n+"_cv"] for n in names])
axes[0].barh(names, cv.mean(1), xerr=cv.std(1), capsize=3)
axes[0].set_xlabel("ROC-AUC на трёх блоках")
grid = r["Tree_grid"].reshape(3,3)
axes[1].imshow(grid, cmap="Blues", alpha=.6)
axes[1].set(xticks=range(3), xticklabels=[5,30,100], yticks=range(3), yticklabels=[5,9,15],
            xlabel="Минимум в листе", ylabel="Глубина")
for (i,j), value in np.ndenumerate(grid):
    axes[1].text(j,i,f"{value:.4f}",ha="center",va="center")
save("cv")
for name in ["Tree","Forest"]:
    data["scales"].append([name,*fmt(r[name+"_scale"])])
for name in ["Forest","Boost"]:
    for index, score in enumerate(r[name+"_grid"]):
        data["grid"].append([name,format(index,"03b"),*fmt([score])])
for name in ["SVM","Forest","Boost"]:
    for size, auc, seconds in r[name+"_size"]:
        data["sizes"].append([name, str(int(size)),*fmt([auc,seconds])])

fig, (roc, pr) = plt.subplots(1,2,figsize=(7,3.2),layout="constrained")
for name in names:
    scores = r[name]
    cutoff = threshold if name == winner else (0 if name == "SVM" else .5)
    pred = scores >= cutoff
    tpr_x, tpr, _ = m.roc_curve(truth,scores)
    precision, recall, _ = m.precision_recall_curve(truth,scores)
    auc = m.roc_auc_score(truth,scores)
    area = m.auc(recall,precision)
    roc.plot(tpr_x,tpr,label=f"{name} {auc:.3f}")
    pr.plot(recall,precision,label=f"{name} {area:.3f}")
    data["scores"].append([name,*fmt([r[name+"_cv"].mean(),m.accuracy_score(truth,pred),
        m.balanced_accuracy_score(truth,pred),m.precision_score(truth,pred,zero_division=0),
        m.recall_score(truth,pred),m.f1_score(truth,pred),auc,area])])
    matrix = m.confusion_matrix(truth,pred)
    data["matrix"].append([name,*map(str,matrix.ravel())])
    if name == winner:
        data["best"] = data["scores"][-1]
        data["errors"] = data["matrix"][-1]
        norm = matrix/matrix.sum(axis=1,keepdims=True)
roc.set(xlabel="Доля ложных срабатываний",ylabel="Полнота")
pr.set(xlabel="Полнота",ylabel="Точность")
for ax in [roc,pr]:
    ax.legend(fontsize=7,loc="lower left")
save("roc")
fig, axes = plt.subplots(1,3,figsize=(7,2.5),layout="constrained")
t, p, re, f = r["thresholds"].T
for values,label in [(p,"Точность"),(re,"Полнота"),(f,"F1")]:
    axes[0].plot(t,values,label=label)
axes[0].axvline(threshold,color="black",ls="--")
axes[0].legend(fontsize=7)
axes[0].set_xlabel("Порог")
axes[1].imshow(norm,cmap="Blues",alpha=.5)
for (i,j),value in np.ndenumerate(norm):
    axes[1].text(j,i,f"{value:.3f}",ha="center",va="center")
axes[1].set(xticks=[0,1],yticks=[0,1],xlabel="Прогноз",ylabel="Истинный класс")
idx = np.argsort(r["importance"])[-6:]
axes[2].barh([str(i+1) for i in idx],r["importance"][idx])
axes[2].set(xlabel="Падение AUC",ylabel="Номер признака")
save("decision")
compile_report(2,11,"Идентификация нейтрино в эксперименте MiniBooNE",data)
