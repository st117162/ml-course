"""Сравнение температурных весов на исходном разбиении."""
import csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import root_mean_squared_error


def weights(temp, scheme, strength):
    z = (temp - temp.min()) / np.ptp(temp)
    if scheme == "Ступень":
        z = (temp >= np.quantile(temp, .8)).astype(float)
    if scheme == "Степень":
        z = z**4
    raw = 1 + (strength - 1)*z
    return raw / raw.mean()


def compare(x, y, train, test, hot, models, metrics, slope, results):
    assert len(np.unique(np.r_[train, test, hot])) == len(x)
    t = x[:, 0]
    assert max(t[train]) < min(t[hot])
    schemes = [("Равные", 1)] + [(s, k) for s in ("Линейные", "Степень", "Ступень") for k in (3, 10)]
    folds = []
    for q in (.7, .8, .9):
        limit, upper = np.quantile(t[train], [q, q+.1])
        fit = train[t[train] < limit]
        valid = train[(t[train] >= limit) & (t[train] < upper if q < .9 else True)]
        assert t[fit].max() < t[valid].min()
        folds.append((fit, valid))

    def fit_model(name, ids, scheme):
        pipeline = clone(models[name])
        w = weights(t[ids], *scheme)
        assert np.isclose(w.mean(), 1) and np.all(w > 0)
        argument = pipeline.steps[-1][0] + "__sample_weight"
        return pipeline.fit(x[ids], y[ids], **{argument:w})

    def validation(name, scheme):
        errors = []
        for fit, valid in folds:
            model = fit_model(name, fit, scheme)
            errors.append(root_mean_squared_error(y[valid], model.predict(x[valid])))
        return np.mean(errors)

    names = ["Lasso 0.01", "Физическая"]
    scores = {name:[validation(name,s) for s in schemes] for name in names}
    # Среди взвешенных вариантов выбор завершён до расчёта метрик на тестах.
    choices = {name:1 + int(np.argmin(scores[name][1:])) for name in names}
    bins = {"Тест":test, "Жара":hot, "Вместе":np.r_[test,hot],
            "Ниже 10":test[t[test]<10], "10–20":test[(t[test]>=10)&(t[test]<20)],
            "20–29,25":test[t[test]>=20], "29,25–32":hot[t[hot]<32], "От 32":hot[t[hot]>=32]}
    rows, summary, ranges = [], [], []
    for name in names:
        for i,scheme in enumerate(schemes):
            model = fit_model(name, train, scheme)
            if i == 0:
                np.testing.assert_allclose(model.predict(x),models[name].predict(x),atol=1e-6)
            values = {}
            for label,ids in bins.items():
                pred = model.predict(x[ids])
                values[label] = metrics(y[ids],pred)
                sensitivity = slope(model,x[ids])
                rows.append([name,*scheme,scores[name][i],i==choices[name],label,len(ids),
                             *values[label],np.mean(y[ids]-pred),sensitivity.min(),sensitivity.max()])
            if name == names[0]:
                summary.append([scheme[0],str(scheme[1]),f"{scores[name][i]:.3f}",
                                *[f"{values[k][1]:.3f}" for k in ("Тест","Жара","Вместе")],
                                f"{values['Жара'][2]:.3f}"])
            if i in (0,choices[name]):
                for label in bins:
                    if name == names[0] or label in ("Тест","Жара","Вместе"):
                        ranges.append([name.split()[0],str(i),label,*[f"{v:.4f}" for v in values[label]]])
    with (results/"weights.csv").open("w",encoding="utf8",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model","scheme","strength","validation_rmse","selected","range","n",
                         "mae","rmse","r2","mean_residual","min_slope","max_slope"])
        writer.writerows(rows)
    fig,axes = plt.subplots(1,2,figsize=(7,2.8),layout="constrained")
    for ids,label in [(train,"Обучение"),(test,"Тест"),(hot,"Жара")]:
        for ax,col,title in zip(axes,[t,y],["Температура, °C","Мощность, МВт"]):
            ax.hist(col[ids],bins=22,density=True,histtype="step",label=label)
            ax.set(xlabel=title,ylabel="Плотность")
            ax.legend(fontsize=7)
    fig.savefig(results/"distributions.png",dpi=200)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7,2.7),layout="constrained")
    for ax,label in zip(axes,["Тест","Жара"]):
        for name in names:
            selected=[r for r in rows if r[0]==name and r[5]==label]
            ax.plot(range(7),[r[8] for r in selected],"o-",label=name)
        ax.set(xlabel="Схема",ylabel="RMSE, МВт",title=label,xticks=range(7),
               xticklabels=["0","Л3","Л10","С3","С10","П3","П10"])
        ax.legend(fontsize=7)
    fig.savefig(results/"weight_effect.png",dpi=200)
    plt.close(fig)
    return {"summary":summary,"ranges":ranges,"choices":list(choices.values()),
            "stats":[[str(len(ids)),*[f"{v:.2f}" for v in (min(t[ids]),np.median(t[ids]),max(t[ids]),
                    y[ids].mean(),y[ids].std())]] for ids in (train,test,hot)]}
