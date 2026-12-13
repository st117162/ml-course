from pathlib import Path
import subprocess
import sys
import numpy as np
sys.path.insert(0, str(Path.cwd().parent))
from reporting import plt, save, compile_report

if "--render" not in sys.argv:
    subprocess.run([sys.executable,"experiment.py"],check=True)
r = np.load("build/results.npz")
data = {"rows":[], "memory":round(float(r["memory"])), "params":int(r["params"]),
        "fd":f"{r['control'].mean():.6f}", "ms":round(float(r["control_time"])*1000,3)}
weights = [0,.01,.1,1]
fig, axes = plt.subplots(2,4,figsize=(7,4),layout="constrained",sharey=True)
for i,n in enumerate([40,160]):
    for j,w in enumerate(weights):
        key = f"{n}_{w}"
        history = r[key+"_history"]
        epoch,elapsed,cpu = r[key+"_stats"]
        metrics = [values.mean() for suffix in ("","_res") for values in np.split(r[key+suffix],2)]
        data["rows"].append([str(n),str(w),f"{int(epoch)}/{len(history)}",f"{cpu:.3f}",
                             *[f"{v:.5f}" for v in metrics]])
        ax = axes[i,j]
        ax.semilogy(np.arange(1,len(history)+1),history)
        ax.axvline(epoch,color="green",ls=":")
        ax.axvline(len(history),color="black",ls="--")
        ax.set(title=f"N={n}, λ={w}",xlabel="Эпоха")
    axes[i,0].set_ylabel("MSE")
save("curves")
fig, axes = plt.subplots(1,2,figsize=(7,2.8),layout="constrained")
for ax,suffix,title in zip(axes,["","_res"],["Относительная L2","Средняя |невязка|"]):
    for n in [40,160]:
        for sample,label,style in [(slice(50),"обычные","o-"),(slice(50,None),"перенос","s--")]:
            ax.semilogy([str(w) for w in weights],[r[f"{n}_{w}"+suffix][sample].mean() for w in weights],
                        style,label=f"{n}, {label}")
    ax.set(xlabel="Вес физики λ",ylabel=title)
    ax.legend(fontsize=7)
save("weights")
fig, axes = plt.subplots(2,2,figsize=(7,4.5),layout="constrained")
cases = []
for row,index in enumerate(np.argsort(r["160_0.01"][50:])[-2:]+50):
    axes[row,0].plot(r["grid"],r["loads"][index])
    axes[row,0].set(xlabel="x",ylabel="Нагрузка f",title=f"Пример {row+1}")
    for key,label,style in [("exact","Точно","-"),("160_0_pred","Без невязки","--"),("160_0.01_pred","λ=0,01",":")]:
        axes[row,1].plot(r["grid"],r[key][index],style,label=label)
    axes[row,1].set(xlabel="x",ylabel="Решение u")
    axes[row,1].legend(fontsize=7)
    cases.append([str(index-49),f"{r['160_0'][index]:.5f}",f"{r['160_0.01'][index]:.5f}",
                  f"{abs(r['exact'][index]).max():.4f}"])
data["cases"] = cases
save("cases")
compile_report(5,14,"Оператор Пуассона для семейства нагрузок",data)
