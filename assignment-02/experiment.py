import time
from zipfile import ZipFile
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_recall_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

seed = 162
with ZipFile("data/mini.zip") as archive, archive.open("MiniBooNE_PID.txt") as source:
    signal, background = map(int, source.readline().split())
    x = np.loadtxt(source)
y = (np.arange(signal + background) < signal).astype(int)
assert x.shape == (len(y), 50) and np.isfinite(x).all()
print(signal, background, x.min(), (x == -999).sum(), flush=True)


def split(indices, count):
    return train_test_split(indices, test_size=count, stratify=y[indices], random_state=seed)


pool, test = split(np.arange(len(y)), 26000)
_, sample = split(pool, 10000)
train, valid = split(sample, 2000)
a, b = x[train], y[train]
v, w = x[valid], y[valid]
cv = StratifiedKFold(3, shuffle=True, random_state=seed)
forest = RandomForestClassifier(random_state=seed, n_jobs=3)
boost = HistGradientBoostingClassifier(random_state=seed, early_stopping=False)
tree = DecisionTreeClassifier(random_state=seed)
models = {
    "Dummy": DummyClassifier(strategy="prior"),
    "Logit": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500)),
    "kNN": make_pipeline(StandardScaler(), KNeighborsClassifier(15)),
    "SVM": make_pipeline(StandardScaler(), SVC(C=5)),
    "Tree": tree, "Forest": forest, "Boost": boost,
}


def score(model, features):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[:, 1]
    return model.decision_function(features)


def error(model, features, labels):
    return 1 - roc_auc_score(labels, score(model, features))


out = dict(counts=[signal, background])
for parameter, values in [("max_depth", [2, 4, 7, 10, 15, 25, 50]),
                          ("min_samples_leaf", [1, 3, 8, 20, 50, 100, 300])]:
    curve = []
    for value in values:
        model = DecisionTreeClassifier(random_state=seed, **{parameter: value}).fit(a, b)
        curve.append([value, error(model, a, b), error(model, v, w)])
    out[parameter] = curve

errors = []
sizes = [1, 5, 15, 40, 80]
for state in range(5):
    model = RandomForestClassifier(warm_start=True, random_state=state, n_jobs=3)
    row = []
    for size in sizes:
        model.set_params(n_estimators=size).fit(a, b)
        row.append(error(model, v, w))
    errors.append(row)
out["forest"] = np.column_stack((sizes, np.mean(errors, axis=0), np.std(errors, axis=0)))
for rate in [.05, .2]:
    model = HistGradientBoostingClassifier(learning_rate=rate, max_iter=120,
                                          random_state=seed, early_stopping=False).fit(a, b)
    out[str(rate)] = [1-roc_auc_score(w, p[:, 1]) for p in model.staged_predict_proba(v)]

grids = {"Tree": dict(max_depth=[5, 9, 15], min_samples_leaf=[5, 30, 100]),
         "Forest": dict(max_depth=[10, None], max_features=["sqrt", .4], n_estimators=[30, 80]),
         "Boost": dict(learning_rate=[.05, .2], max_iter=[50, 120], max_leaf_nodes=[10, 31])}
for name, params in grids.items():
    search = GridSearchCV(models[name], params, scoring="roc_auc", cv=cv).fit(a, b)
    models[name] = search.best_estimator_
    out[name + "_grid"] = search.cv_results_["mean_test_score"]
    out[name + "_params"] = str(search.best_params_)
    print(name, search.best_params_, flush=True)

for name, model in models.items():
    values = cross_val_score(model, a, b, cv=cv, scoring="roc_auc")
    out[name + "_cv"] = values
    if name in ("SVM", "Forest", "Boost"):
        curve = []
        for count in [1000, 2500, 5000, 8000]:
            idx = train if count == 8000 else split(train, count)[1]
            start = time.perf_counter()
            model.fit(x[idx], y[idx])
            elapsed = time.perf_counter() - start
            curve.append([count, 1-error(model, v, w), elapsed])
        out[name + "_size"] = curve
    else:
        model.fit(a, b)
    if name in ("Tree", "Forest"):
        scaled = make_pipeline(StandardScaler(), type(model)(**model.get_params())).fit(a, b)
        out[name + "_scale"] = [1-error(model, v, w), 1-error(scaled, v, w)]

winner = max(models, key=lambda k: np.mean(out[k + "_cv"]))
out["winner"] = winner
best = models[winner]
precision, recall, thresholds = precision_recall_curve(w, score(best, v))
f1 = 2*precision*recall / np.maximum(precision+recall, 1e-12)
out["thresholds"] = np.column_stack((thresholds, precision[:-1], recall[:-1], f1[:-1]))
out["threshold"] = thresholds[np.argmax(f1[:-1])]
out["importance"] = permutation_importance(best, v, w, scoring="roc_auc", n_repeats=3,
                                           random_state=seed).importances_mean
out["truth"] = y[test]
for name, model in models.items():
    out[name] = score(model, x[test])
np.savez_compressed("results.npz", **out)
