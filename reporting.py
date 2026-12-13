from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import typst

build = Path("build")
build.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def save(name):
    plt.savefig(build / (name + ".png"), dpi=200, bbox_inches="tight")
    plt.close()


def compile_report(number, variant, title, data):
    (build / "values.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    layout = Path("../layout.typ").read_text(encoding="utf-8-sig")
    header = f'#let title = "{title}"\n#let number = {number}\n#let variant = {variant}\n'
    body = Path("report.typ").read_text(encoding="utf8")
    source = header + layout + '\n#let d = json("values.json")\n' + body
    (build / "main.typ").write_text(source, encoding="utf8")
    typst.compile("build/main.typ", output="report.pdf", root=str(Path.cwd()))
