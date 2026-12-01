from pathlib import Path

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


def triple(values):
    return " / ".join(f"{v:.3f}" for v in values)


lines = ["""# Прогноз мощности парогазовой установки

Задание 1 · вариант 6 · st117162

## Данные и гипотезы

UCI Combined Cycle Power Plant содержит часовые средние измерения установки при полной нагрузке за 2006–2011 годы. Цель PE — чистая электрическая мощность (МВт). На входе AT — температура воздуха (°C), V — вакуум на выходе паровой турбины (см рт. ст.), AP — атмосферное давление (мбар), RH — относительная влажность (%). Пять листов исходной книги содержат перестановки одной выборки. В CSV включён только первый лист.

1. При прочих равных частная производная мощности по температуре отрицательна: при нагреве снижается плотность входного воздуха газовой турбины.
2. Температурная чувствительность зависит от режима паровой турбины. Проверка — устойчивость знака коэффициента AT×V в модели с взаимодействием. Наблюдательные данные позволяют оценить связь, но для причинного вывода нужен контролируемый эксперимент.

## Методика""",
f"Из {len(raw)} строк удалены {len(raw)-len(data)} точных повторов. Верхний дециль AT (от {cut:.2f} °C, {len(hot)} строк) целиком оставлен для проверки переноса. Остальные наблюдения случайно разделены на обучение ({len(train)}) и интерполяционный тест ({len(test)}). Выбор модели и α — по минимуму RMSE пятиблочных вневыборочных прогнозов на обучении, seed {SEED}. Это оценка подбора, независимую оценку даёт тест.",
"""МНК использует четыре исходных признака. Физическая модель добавляет квадрат температуры и произведение температуры на вакуум, чтобы допустить кривизну и изменение наклона при смене режима. Полный полином включает все квадраты и парные произведения. Перед перемножением вычитаются фиксированные опорные значения (20 °C, 55 см рт. ст., 1010 мбар, 70%). Стандартизация регуляризованных моделей выполняется внутри каждого обучающего блока. Для ElasticNet доля L1 равна 0,5.

## Качество моделей

В каждой ячейке приведены MAE (МВт), RMSE (МВт) и R². Меньшие значения первых двух и большее значение R² соответствуют лучшему прогнозу.

| Модель | Обучение | CV | Тест | Жаркий режим |
|---|---|---|---|"""]
for name, model in models.items():
    values = [metrics(y[train], model.predict(X[train])), scores[name],
              metrics(y[test], model.predict(X[test])), metrics(y[hot], model.predict(X[hot]))]
    lines.append("| " + " | ".join([name] + [triple(v) for v in values]) + " |")
lines.append(f"""\nПо CV выбрана модель **{winner}**. RMSE на обучении и CV равны {root_mean_squared_error(y[train], best.predict(X[train])):.2f} и {scores[winner][1]:.2f} МВт. Разрыв мал по сравнению с ошибкой модели среднего ({scores['Среднее'][1]:.2f} МВт на CV), для которой характерно недообучение. При переносе RMSE меняется с {root_mean_squared_error(y[test], p):.2f} до {root_mean_squared_error(y[hot], best.predict(X[hot])):.2f} МВт. Узкий диапазон мощности в жарком режиме меняет знаменатель R², поэтому сравнение опирается на ошибку в МВт.

![Диагностика модели](diagnostics.png)

## Остатки и физическая интерпретация

Остаток равен измерению минус прогноз. В интерполяционном тесте средний остаток {np.mean(residual):+.2f} МВт. Корреляция остатка с прогнозом {np.corrcoef(p,residual)[0,1]:+.3f}, с AT {np.corrcoef(X[test,0],residual)[0,1]:+.3f}. На графиках оранжевая линия показывает средний остаток в десяти равнонаполненных группах и позволяет увидеть локальное смещение, которое пропускает корреляция.""")
for label, idx in [("Интерполяция", test), ("Жаркий режим", hot)]:
    s = slope(best, X[idx])
    lines.append(f"\n{label}. При фиксированных V, AP, RH медианная производная по AT равна {np.median(s):+.2f} МВт/°C, диапазон от {s.min():+.2f} до {s.max():+.2f}. Положительный наклон у {sum(s>0)} из {len(s)} наблюдений. Такие точки противоречат первой гипотезе и требуют осторожности при физической интерпретации.")
rng = np.random.default_rng(SEED)
coefs = []
for _ in range(150):
    idx = rng.choice(train, len(train))
    fit = clone(models["Физическая"]).fit(X[idx], y[idx])
    coefs.append(fit[-1].coef_)
lines.append("\n## Устойчивость коэффициентов\n\n150 бутстрэп-выборок обучения. В таблице — медиана, интервал между 2,5-м и 97,5-м процентилями и доля положительных оценок. Коэффициент AT задаёт наклон при AT = 20 °C и V = 55 см рт. ст.\n\n| Член | Медиана | Интервал | Доля > 0 |\n|---|---:|---|---:|")
for i, label in [(0,"AT, МВт/°C"), (4,"AT², МВт/°C²"), (5,"AT×V, МВт/(°C·см рт. ст.)")]:
    vals = np.array(coefs)[:,i]
    lo, mid, hi = np.quantile(vals, [.025,.5,.975])
    lines.append(f"| {label} | {mid:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {(vals>0).mean():.3f} |")
q = np.quantile(np.array(coefs)[:,5],[.025,.975])
verdict = "поддерживает" if q.prod()>0 else "не позволяет подтвердить"
lines.append(f"\nБутстрэп {verdict} гипотезу о взаимодействии AT и V в данной спецификации. Корреляция AT и V на обучении {np.corrcoef(X[train,0],X[train,1])[0,1]:.2f}. Наклон простой регрессии только по AT равен {np.polyfit(X[train,0],y[train],1)[0]:+.2f} МВт/°C, а при контроле трёх остальных признаков в МНК он равен {models['МНК'].coef_[0]:+.2f}. Часть общей изменчивости распределяется между коррелированными признаками. Бутстрэп по строкам предполагает независимость наблюдений; временные метки в таблице отсутствуют.")
lines.append("\n[Условие](https://ckpeiika.github.io/pages/ml-assignments.html#variant-6) · [Данные UCI, P. Tüfekci и H. Kaya, CC BY 4.0](https://doi.org/10.24432/C5002N) · [Исследование P. Tüfekci (2014)](https://doi.org/10.1016/j.ijepes.2014.02.027)")
(ROOT / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
fig, axes = plt.subplots(2,2,figsize=(11,8),layout="constrained")
a,b,c,d = axes.flat
a.scatter(y[test],p,s=5,alpha=.25)
a.plot([y[test].min(), y[test].max()],[y[test].min(), y[test].max()],color="black")
a.set(xlabel="Измерение, МВт", ylabel="Прогноз, МВт")
for ax, x, label in [(b,p,"Прогноз, МВт"),(c,X[test,0],"Температура, °C")]:
    ax.scatter(x,residual,s=5,alpha=.2)
    groups=np.array_split(np.argsort(x),10)
    ax.axhline(0,color="black",lw=1)
    ax.plot([x[g].mean() for g in groups],[residual[g].mean() for g in groups],"o-",color="darkorange")
    ax.set(xlabel=label,ylabel="Остаток, МВт")
for method in ["Ridge","Lasso","ElasticNet"]:
    grid=[(float(n.split()[1]),v[1]) for n,v in scores.items() if n.startswith(method+" ")]
    d.semilogx(*zip(*grid),"o-",label=method)
d.set(xlabel="Коэффициент регуляризации α",ylabel="RMSE на CV, МВт")
d.legend()
fig.savefig(ROOT/"diagnostics.png",dpi=140)
