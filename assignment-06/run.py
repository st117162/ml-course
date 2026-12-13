import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path.cwd().parent))
from reporting import plt, save, compile_report

if "--render" not in sys.argv:
    subprocess.run([sys.executable,"experiment.py"],check=True)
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
compile_report(6,6,"Вычисление выражений по модулю 11",d)
