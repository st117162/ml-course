import sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path.cwd().parent))
from reporting import plt, save, compile_report

rng = np.random.default_rng(162)
with ZipFile("data/uci.zip") as archive:
    with archive.open("train.csv") as source:
        names = source.readline().decode().strip().replace('"','').split(",")[:-1]
        raw = np.loadtxt(source, delimiter=",")
assert raw.shape == (21263,82) and np.isfinite(raw).all()
x, temp = raw[:,:-1], raw[:,-1]
_, first = np.unique(x,axis=0,return_index=True)
idx = rng.permutation(first)[:10000]
train, test = idx[:8000], idx[8000:]
subset = [1+10*i+j for i in range(8) for j in (0,1,4,6,8)]
data = {"unique":len(first),"constant":int(sum(np.ptp(x,axis=0)==0)), "pca":[], "fa":[], "clusters":[]}


def rd(value):
    return f"{value:.3f}"


fig, axes = plt.subplots(2,2,figsize=(7,5),layout="constrained")
for columns, fit, hold in [(subset,train[:1600],test[:400]), (list(range(81)),train,test)]:
    a, b = x[fit][:,columns], x[hold][:,columns]
    scaler = StandardScaler().fit(a)
    z, check = scaler.transform(a), scaler.transform(b)
    for scaled in [False,True]:
        source, target = (z,check) if scaled else (a,b)
        model = PCA(svd_solver="full").fit(source)
        ratio = model.explained_variance_ratio_
        label = str(len(columns))+(" Z" if scaled else " C")
        sizes = [1,2,5,10,20,35]
        losses = []
        for count in sizes:
            coords = model.transform(target)
            coords[:,count:] = 0
            fitted = model.inverse_transform(coords)
            if not scaled:
                fitted = scaler.transform(fitted)
            losses.append(np.sqrt(np.mean((check-fitted)**2)))
        data["pca"].append([label,rd(ratio[0]),str(np.searchsorted(ratio.cumsum(),.9)+1),*map(rd,losses)])
        for ax, values in zip(axes.flat,[ratio,ratio.cumsum(),model.explained_variance_,losses]):
            ax.plot(sizes if values is losses else np.arange(1,len(values)+1), values,label=label)
    if len(columns)==40:
        reduced = model
        factors = []
        for k in [2,3,5]:
            fa = FactorAnalysis(n_components=k,svd_method="lapack",max_iter=3000).fit(z)
            factors.append(fa)
            data["fa"].append([str(k),rd(fa.score(z)),rd(fa.score(check)),
                               *map(rd,[fa.noise_variance_.min(),fa.noise_variance_.max()])])
for ax,label in zip(axes.flat,["Доля дисперсии","Накопленная доля","Собственное значение","RMSE в шкале Z"]):
    ax.set(xlabel="Номер или число компонент",ylabel=label)
    ax.legend(fontsize=7)
axes[1,0].set_yscale("log")
save("spectrum")
fig, axes = plt.subplots(1,3,figsize=(7,6),layout="constrained",sharey=True)
for ax, matrix,title in zip(axes,[reduced.components_[:5],fa.components_,np.array([f.noise_variance_ for f in factors])],
                            ["PCA","FA","Шум FA"]):
    image = ax.imshow(matrix.T,aspect="auto",cmap="coolwarm",vmin=-1 if title!="Шум FA" else 0,vmax=1)
    ax.set(xticks=range(len(matrix)),xticklabels=[2,3,5] if title=="Шум FA" else range(1,6),title=title)
    fig.colorbar(image,ax=ax,orientation="horizontal",fraction=.05)
axes[0].set_yticks(range(40),[names[i] for i in subset],fontsize=6.8)
save("loads")
data["top"] = [names[subset[np.argmax(abs(row))]] for row in (reduced.components_[0],fa.components_[0])]
data["extreme"] = int(np.any(abs(z)>5,axis=1).sum())
proj = model.transform(check)
corr = np.corrcoef(proj.T,temp[test])[-1,:-1]
data["corr"] = [rd(v) for v in corr[:5]]
data["peak"] = int(np.argmax(abs(corr))+1)
fig,axes = plt.subplots(1,3,figsize=(7,2.7),layout="constrained")
dots = axes[0].scatter(*proj[:,:2].T,c=temp[test],s=3)
fig.colorbar(dots,ax=axes[0],label="Температура, К")
axes[0].set(xlabel="PC1",ylabel="PC2")
for i,ax in enumerate(axes[1:]):
    ax.scatter(proj[:,i],temp[test],s=3,alpha=.25)
    ax.set(xlabel=f"PC{i+1}",ylabel="Температура, К")
save("temperature")

points = model.transform(z[:1000])[:,:5]
parts = [rng.choice(1000,800,replace=False) for _ in range(4)]
labels = {}
for method in ["KMeans","Ward"]:
    for k in range(2,7):
        algo = KMeans(k,n_init=10,random_state=162) if method=="KMeans" else AgglomerativeClustering(k)
        groups = algo.fit_predict(points)
        stability = np.mean([adjusted_rand_score(groups[p],algo.fit_predict(points[p])) for p in parts])
        sil = silhouette_score(points,groups)
        data["clusters"].append([method,str(k),rd(sil),rd(davies_bouldin_score(points,groups)),
                                 rd(stability),"/".join(map(str,np.bincount(groups)))])
        if k==3:
            labels[method] = groups
distances = np.sort(NearestNeighbors(n_neighbors=10).fit(points).kneighbors(points)[0][:,-1])
data["density"] = []
for q in [.6,.75,.9]:
    eps = np.quantile(distances,q)
    groups = DBSCAN(eps=eps,min_samples=10).fit_predict(points)
    mask = groups>=0
    counts = np.bincount(groups[mask])
    values = ["—","—"]
    if 1<len(counts)<mask.sum() and mask.mean()>.1:
        values = [rd(f(points[mask],groups[mask])) for f in (silhouette_score,davies_bouldin_score)]
    data["density"].append([rd(eps),rd(1-mask.mean()),*values,"/".join(map(str,counts))])
    if q==.75:
        labels["DBSCAN"]=groups
fig,axes = plt.subplots(1,2,figsize=(7,2.4),layout="constrained")
axes[0].plot(distances)
axes[0].set(xlabel="Ранг точки",ylabel="Расстояние до соседа 10")
ward = AgglomerativeClustering(distance_threshold=0,n_clusters=None).fit(points)
axes[1].plot(ward.distances_)
axes[1].set(xlabel="Шаг слияния",ylabel="Расстояние Уорда")
save("distances")
fig,axes = plt.subplots(1,3,figsize=(7,2.6),layout="constrained",sharey=True)
for ax,(name,g) in zip(axes,labels.items()):
    for label in np.unique(g):
        ax.scatter(*points[g==label,:2].T,s=4,color="gray" if label==-1 else None)
    ax.set(xlabel="PC1",title=name)
axes[0].set_ylabel("PC2")
save("groups")
compile_report(3,6,"Независимость дескрипторов сверхпроводников",data)
