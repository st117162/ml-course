import csv
import json
from pathlib import Path

import sys
from weighting import compare

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler

ROOT = Path(__file__).resolve().parent
SEED = 162
raw = np.loadtxt(ROOT / "data/ccpp.csv", delimiter=",", skiprows=1)
data = np.unique(raw, axis=0)
X, y = data[:, :4], data[:, 4]
cut = np.quantile(X[:, 0], .9)
hot = np.flatnonzero(X[:, 0] >= cut)
train, test = train_test_split(np.flatnonzero(X[:, 0] < cut), random_state=SEED, test_size=.2)
cv = KFold(5, shuffle=True, random_state=SEED)


def centered(x):
    return x - [20, 55, 1010, 70]


def physical(x):
    t, v, p, h = centered(x).T
    return np.column_stack((t, v, p, h, t*t, t*v))


def quadratic(estimator):
    return make_pipeline(FunctionTransformer(centered), PolynomialFeatures(2, include_bias=False),
                         StandardScaler(), estimator)


def metrics(actual, pred):
    return (mean_absolute_error(actual, pred), root_mean_squared_error(actual, pred), r2_score(actual, pred))


models = {"Среднее": DummyRegressor(), "МНК": LinearRegression(),
          "Физическая": make_pipeline(FunctionTransformer(physical), LinearRegression()),
          "Полином": quadratic(LinearRegression())}
for alpha in (.001, .01, .1, 1, 10):
    for name, reg in [("Ridge", Ridge(alpha=alpha)), ("Lasso", Lasso(alpha=alpha, max_iter=50000)),
                      ("ElasticNet", ElasticNet(alpha=alpha, l1_ratio=.5, max_iter=50000))]:
        models[f"{name} {alpha:g}"] = quadratic(reg)

scores = {}
for name, model in models.items():
    oof = cross_val_predict(model, X[train], y[train], cv=cv)
    scores[name] = metrics(y[train], oof)
winner = min(scores, key=lambda k: scores[k][1])
for model in models.values():
    model.fit(X[train], y[train])
best = models[winner]
p = best.predict(X[test])
residual = y[test] - p


def slope(model, x):
    delta = np.array([.05, 0, 0, 0])
    return (model.predict(x + delta) - model.predict(x - delta)) / .1



def rounded(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


results = ROOT / "results"
results.mkdir(exist_ok=True)
parts = {"train": train, "test": test, "hot": hot}
all_scores = {}
with (results / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream)
    writer.writerow(["model", "split", "mae_mw", "rmse_mw", "r2"])
    for name, model in models.items():
        values = {label: metrics(y[idx], model.predict(X[idx])) for label, idx in parts.items()}
        values["cv"] = scores[name]
        all_scores[name] = values
        for label, row in values.items():
            writer.writerow([name, label, *row])

families = ["Среднее", "МНК", "Физическая", "Полином"]
for family in ["Ridge", "Lasso", "ElasticNet"]:
    candidates = [name for name in models if name.startswith(family + " ")]
    families.append(min(candidates, key=lambda name: scores[name][1]))

rng = np.random.default_rng(SEED)
coefs = []
for _ in range(150):
    idx = rng.choice(train, len(train))
    fit = clone(models["Физическая"]).fit(X[idx], y[idx])
    coefs.append(fit[-1].coef_)
intervals = np.quantile(coefs, [.025, .5, .975], axis=0).T

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": "#242424", "axes.edgecolor": "#777777",
                     "svg.fonttype": "none"})
blue, red = "#365d78", "#97462f"
fig, ax = plt.subplots(figsize=(6.0, 2.45), layout="constrained")
for method, marker in [("Ridge","o"), ("Lasso","s"), ("ElasticNet","^")]:
    path = [(float(n.split()[1]), v[1]) for n,v in scores.items() if n.startswith(method+" ")]
    ax.semilogx(*zip(*path), marker=marker, label=method, markersize=4)
ax.set(xlabel="Коэффициент регуляризации α", ylabel="RMSE на проверке, МВт")
ax.legend(frameon=False)
fig.savefig(results / "regularization.svg")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(6.35, 2.8), layout="constrained")
for idx, color, label in [(test,blue,"Обычный тест"),(hot,red,"Жаркий режим")]:
    pred = best.predict(X[idx])
    axes[0].scatter(y[idx], pred, s=3, color=color, alpha=.42, linewidth=0, label=label)
    axes[1].scatter(X[idx,0], y[idx]-pred, s=3, color=color, alpha=.30, linewidth=0)
    groups = np.array_split(np.argsort(X[idx,0]), 8)
    axes[1].plot([X[idx[g],0].mean() for g in groups],
                 [(y[idx]-pred)[g].mean() for g in groups], color=color, marker="o", ms=3)
bounds = [y.min(), y.max()]
axes[0].plot(bounds,bounds,color="black",lw=.8)
axes[0].set(xlabel="Измеренная мощность, МВт", ylabel="Прогноз, МВт")
axes[0].legend(frameon=False,markerscale=2)
axes[1].axhline(0,color="black",lw=.8)
axes[1].set(xlabel="Температура, °C", ylabel="Измерение минус прогноз, МВт")
fig.savefig(results / "diagnostics.svg")
plt.close(fig)

data_report = {
    "winner": winner.replace(".", ","),
    "cut": rounded(cut), "hot_bias": rounded((y[hot]-best.predict(X[hot])).mean()),
    "bias": rounded(residual.mean()), "corr_p": rounded(np.corrcoef(p,residual)[0,1],3),
    "corr_t": rounded(np.corrcoef(X[test,0],residual)[0,1],3),
    "mae": rounded(all_scores[winner]["test"][0]), "hot_mae": rounded(all_scores[winner]["hot"][0]),
    "hot_r2": rounded(all_scores[winner]["hot"][2],3),
    "counts": [str(len(x)) for x in (raw, data, train, test, hot)],
    "slopes": [[rounded(np.median(s)), rounded(s.min()), rounded(s.max()), str(sum(s>0))]
               for s in [slope(best,X[test]), slope(best,X[hot])]],
    "bootstrap": [[rounded(v,4) for v in intervals[i]] for i in [0,4,5]],
    "rmse": [[name.replace(".", ",")] + [rounded(all_scores[name][k][1],3) for k in ["train","cv","test","hot"]]
             for name in families],
    "metrics": [[name.replace(".", ",")] + [" / ".join(rounded(v,3) for v in all_scores[name][k])
                for k in ["train","cv","test","hot"]] for name in families],
    "tv_corr": rounded(np.corrcoef(X[train,0],X[train,1])[0,1]),
    "simple": rounded(np.polyfit(X[train,0],y[train],1)[0]), "adjusted": rounded(models["МНК"].coef_[0]),
}
data_report.update(compare(X, y, train, test, hot, models, metrics, slope, results))
(results / "report.json").write_text(json.dumps(data_report,ensure_ascii=False,indent=2),encoding="utf-8")
sys.path.insert(0, str(ROOT.parent))
from reporting import compile_report

compile_report(1, 6, "Прогноз мощности парогазовой установки", data_report)
