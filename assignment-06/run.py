import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path.cwd().parent))
from reporting import plt, save, compile_report

if "--render" not in sys.argv:
    subprocess.run([sys.executable,"experiment.py"],check=True)
    subprocess.run([sys.executable,"learn.py"],check=True)
    subprocess.run([sys.executable,"compare.py"],check=True)
d=json.loads(Path("build/training.json").read_text(encoding="utf8"))
d["bytes"]=Path("model.safetensors").stat().st_size
fig,axes=plt.subplots(1,2,figsize=(7,2.8),layout="constrained")
for stage,label in [("text","Текст"),("simple","Правила"),("sft","Выражения")]:
    losses=[v for name,v in d["log"] if name==stage]
    axes[0].semilogy(range(1,len(losses)+1),losses,".-",label=label)
axes[0].set(xlabel="Эпоха внутри этапа",ylabel="Перекрёстная энтропия")
for values,label,style in zip(d["counts"],["SFT","Контроль","Повтор"],["o-","s-","x--"]):
    axes[1].plot(range(2,7),values,style,label=label)
axes[1].set(xlabel="Число операций",ylabel="Доля точных ответов",xticks=range(2,7))
for ax in axes:
    ax.legend(fontsize=7)
save("accuracy")
a = json.loads(Path("comparison.json").read_text(encoding="utf8"))
d["auto"] = a
stats = a["stats"]
a["chosen"] = max((r for r in a["log"] if len(r)==3), key=lambda r:r[2])
a["before"] = a["log"][89][2]
a["after"] = a["log"][-1][2]
a["rows"] = []
for key, name in zip(["rules","test","long","seen","new","+","-","*","/","no_div"],
                     ["Одно действие","Основной","Длинные","Знакомая схема","Новая схема",
                      "Сложение","Вычитание","Умножение","Деление","Без деления"]):
    total, answer, exact, steps, count = stats[key]
    a["rows"].append([name,str(total),str(answer),str(exact),f"{steps}/{count}"])
fig, axes = plt.subplots(1,2,figsize=(7,3),layout="constrained")
for ax, prefix, label in zip(axes, "nd", ["Число операций","Глубина скобок"]):
    xs = [x for x in range(2,11) if prefix+str(x) in stats]
    rows = [stats[prefix+str(x)] for x in xs]
    for j,k,legend,style in [(1,0,"Ответ","o-"),(2,0,"Вся цепочка","s--"),(3,4,"Шаги","x:")]:
        ax.plot(xs,[r[j]/r[k] for r in rows],style,label=legend)
    ax.set(xlabel=label,xticks=xs,ylim=(-.03,1.03))
    ax.legend(fontsize=8)
axes[0].set_ylabel("Доля совпадений")
save("generation")
compile_report(6,6,"Вычисление выражений по модулю 11",d)
