"""Etap 2: weryfikacja, adaptacja scenariusza publikacji i badanie rozwojowe.

python etap2.py                 # pełna procedura etapu 2
python etap2.py --check-only    # tylko niezależne sprawdzenia
Źródło definicji: Breunig i in. (2000), DOI 10.1145/342009.335388.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import platform
import time
import importlib.metadata as metadata
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import average_precision_score
from eksperyment_lof import oblicz_lof

BASE=Path(__file__).resolve().parent
CONFIG={
    'stage':'etap2_rozwojowy','stage_date':'2026-11-23','seeds':[0,1,2,3,4], 'k':[5,10,20,40,80],
    'budget':20,'distance':'euclidean','scaling':'none; equal feature units',
    'adaptacja':{'n_background':[400,100],'centers':[[-3,0],[3,0]],
                 'std':[0.8,0.2],'anomalies':[[0,3],[3,0.8]]},
    'maskowanie':{'n_background':400,'center':[0,0],'std':0.55,
                  'm':30,'anomaly_center':[4,0],'anomaly_std':0.08},
    'prediction_before_runs':{
        'maskowanie':'k=10: sąsiedzi anomalii głównie w grupie, LOF bliski 1; '
                     'k=40: sąsiedztwo wychodzi poza grupę, oczekiwany wzrost LOF i recall@20. '
                     'Brak założenia monotoniczności dla wszystkich k.',
        'adaptacja':'LOF może wyżej ocenić punkt odstający od gęstej grupy niż ranking odległości. '
                    'Nie gwarantujemy przewagi dla obu punktów i wszystkich losowań.'},
    'terminal_seeds_not_used':list(range(100,120)),
    'ties':'LOF: all boundary ties included; ranking: score descending, ID ascending',
    'ap':'threshold-grouped non-interpolated average precision; sklearn cross-check',
    'status':'adaptacja własna; brak potwierdzenia akceptacji prowadzącego'
}

def save_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')

def save_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def order(scores):
    return np.lexsort((np.arange(len(scores)),-np.asarray(scores)))

def ap_score(y,scores):
    """AP = suma (przyrost recall na progu) * precision na progu.

    Remisy oceniane wspólnie na końcu danego progu, bez faworyzowania ID.
    """
    y=np.asarray(y); scores=np.asarray(scores); idx=order(scores)
    labels=y[idx]; s=scores[idx]; tp=np.cumsum(labels)
    end=np.r_[np.flatnonzero(np.diff(s)!=0),len(s)-1]
    recall=tp[end]/y.sum();precision=tp[end]/(end+1)
    return float(np.sum(np.diff(np.r_[0,recall])*precision))

def evaluate(y,scores,budget):
    idx=order(scores); selected=idx[:budget]; tp=int(y[selected].sum())
    return {'AP':ap_score(y,scores),'recall20':tp/int(y.sum()),
            'precision20':tp/budget,'TP20':tp,'FP20':budget-tp,'FN20':int(y.sum())-tp}

def generate(scenario,seed):
    rng=np.random.default_rng(seed)
    if scenario=='adaptacja':
        c=CONFIG[scenario]
        X=np.vstack([rng.normal(center,std,(n,2)) for n,center,std in
                     zip(c['n_background'],c['centers'],c['std'])]+[c['anomalies']])
        y=np.r_[np.zeros(500,dtype=int),[1,1]]
    else:
        c=CONFIG[scenario]
        X=np.vstack([rng.normal(c['center'],c['std'],(c['n_background'],2)),
                     rng.normal(c['anomaly_center'],c['anomaly_std'],(c['m'],2))])
        y=np.r_[np.zeros(c['n_background'],dtype=int),np.ones(c['m'],dtype=int)]
    return X,y

def reference_lof(X,k):
    """Niezależny, wolny rachunek pętlowy (inne operacje niż implementacja NumPy)."""
    X=X.tolist();n=len(X)
    D=[[sum((a-b)**2 for a,b in zip(X[i],X[j]))**0.5 if i!=j else float('inf')
        for j in range(n)] for i in range(n)]
    kd=[sorted(row)[k-1] for row in D]
    N=[[j for j in range(n) if D[i][j]<=kd[i]] for i in range(n)]
    lrd=[len(N[i])/sum(max(D[i][j],kd[j]) for j in N[i]) for i in range(n)]
    return [sum(lrd[j] for j in N[i])/len(N[i])/lrd[i] for i in range(n)]

def verify():
    checks=[]
    X=np.array([[0.],[1.],[3.],[10.]])
    out=oblicz_lof(X,2)
    np.testing.assert_allclose(out['lof'],[11/12,6/5,11/12,44/15])
    np.testing.assert_allclose(out['lrd'],[.4,1/3,.4,.125])
    np.testing.assert_allclose(out['lof'],reference_lof(X,2))
    checks.append({'test':'4 punkty; wzory i niezależne pętle','status':'OK'})
    T=np.array([[0.],[1.],[-1.],[3.]])
    tied=oblicz_lof(T,1)
    assert len(tied['sasiedzi'][0])==2
    np.testing.assert_allclose(tied['lof'],reference_lof(T,1))
    checks.append({'test':'remis na granicy; dwóch sąsiadów dla k=1','status':'OK'})
    rng=np.random.default_rng(2026); R=rng.normal(size=(60,2))
    for k in [5,10,20]:
        ours=oblicz_lof(R,k)['lof'];lib=LocalOutlierFactor(n_neighbors=k).fit(R)
        delta=float(np.max(np.abs(ours+lib.negative_outlier_factor_)))
        np.testing.assert_allclose(ours,-lib.negative_outlier_factor_,rtol=1e-7,atol=1e-7)
        np.testing.assert_allclose(ours,oblicz_lof(R*7+19,k)['lof'],rtol=1e-10,atol=1e-10)
        checks.append({'test':f'scikit-learn i jednolita skala/przesunięcie, k={k}',
                       'status':'OK','max_abs_error':delta})
    for labels,scores in [([1,0,1],[3.,2.,1.]),([1,0,1,0],[1.,1.,.5,.5])]:
        np.testing.assert_allclose(ap_score(labels,scores),average_precision_score(labels,scores))
    np.testing.assert_allclose(ap_score([1,0,1],[3,2,1]),5/6)
    assert evaluate(np.array([1,0,1]),np.array([3,2,1]),2)['TP20']==1
    checks.append({'test':'AP ręcznie=5/6, AP z remisami vs sklearn, recall','status':'OK'})
    for invalid in [0,4]:
        try:oblicz_lof(X,invalid)
        except ValueError:pass
        else:raise AssertionError('brak walidacji k')
    try:oblicz_lof(np.array([[0.],[0.],[1.]]),1)
    except ValueError:pass
    else:raise AssertionError('brak odrzucenia duplikatów')
    checks.append({'test':'odrzucanie błędnego k i identycznych punktów','status':'OK'})
    return checks

def plot_scatter(X,y,result,k,scenario,path):
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),sharex=True,sharey=True)
    for ax,method in zip(axes,['LOF','kNN-distance']):
        s=result[method];top=order(s)[:20]
        ax.scatter(*X[y==0].T,s=9,c='#487D9B',alpha=.6,label='tło')
        ax.scatter(*X[y==1].T,s=27,c='#D66036',marker='x',label='anomalia generatora')
        ax.scatter(*X[top].T,s=55,facecolors='none',edgecolors='black',linewidths=.7,label='top 20')
        ax.set_title(f'{method}, k={k}');ax.set_xlabel('x');ax.grid(alpha=.15)
        if scenario=='adaptacja':
            for j in np.flatnonzero(y):ax.annotate(f' ID {j+1}',X[j],fontsize=8)
    axes[0].set_ylabel('y');axes[1].legend(loc='best',fontsize=8)
    fig.suptitle(f'{scenario.capitalize()}, seed=0; kolor oznacza etykietę, obwódka wskazanie')
    fig.tight_layout();fig.savefig(path,dpi=180);plt.close(fig)

def run(out):
    out.mkdir(parents=True,exist_ok=True);(out/'surowe').mkdir(exist_ok=True);(out/'wykresy').mkdir(exist_ok=True)
    # Protokół i przewidywania zapisujemy przed wykonaniem eksperymentów.
    save_json(out/'konfiguracja.json',CONFIG)
    checks=verify();save_json(out/'weryfikacja.json',checks)
    metrics=[];point_rows=[];anomaly_ranks=[];audit=[]
    start=time.perf_counter()
    for scenario in ['adaptacja','maskowanie']:
        for seed in CONFIG['seeds']:
            X,y=generate(scenario,seed)
            np.savez_compressed(out/'surowe'/f'{scenario}_seed{seed}.npz',X=X,y=y)
            for k in CONFIG['k']:
                calc=oblicz_lof(X,k)
                scores={'LOF':calc['lof'],'kNN-distance':calc['k_distance']}
                for method,s in scores.items():
                    met=evaluate(y,s,CONFIG['budget']);sk=average_precision_score(y,s)
                    np.testing.assert_allclose(met['AP'],sk,rtol=1e-12,atol=1e-12)
                    metrics.append({'scenario':scenario,'seed':seed,'k':k,'method':method,
                                    **met,'median_anomaly':float(np.median(s[y==1])),
                                    'median_background':float(np.median(s[y==0]))})
                    rank=np.empty(len(s),dtype=int);rank[order(s)]=np.arange(1,len(s)+1)
                    for i in range(len(s)):
                        point_rows.append({'scenario':scenario,'seed':seed,'k':k,'method':method,
                                           'id':i+1,'x':X[i,0],'y':X[i,1],'anomaly':int(y[i]),
                                           'score':s[i],'rank':int(rank[i]),'top20':int(rank[i]<=20)})
                    if scenario=='adaptacja':
                        for i in np.flatnonzero(y):
                            anomaly_ranks.append({'seed':seed,'k':k,'method':method,'id':i+1,
                                                  'x':X[i,0],'y':X[i,1],'score':s[i],'rank':int(rank[i])})
                for i in range(len(X)):
                    js=calc['sasiedzi'][i]
                    audit.append({'scenario':scenario,'seed':seed,'k':k,'id':i+1,'anomaly':int(y[i]),
                                  'k_distance':calc['k_distance'][i],
                                  'n_neighbors':int(calc['liczba_sasiadow'][i]),
                                  'mean_reach':calc['srednia_reach'][i],'lrd':calc['lrd'][i],
                                  'mean_neighbor_lrd':calc['srednia_lrd_sasiadow'][i],
                                  'LOF':calc['lof'][i],'anomaly_neighbor_share':float(y[js].mean()),
                                  'neighbor_ids':' '.join(str(j+1) for j in js)})
                lib=LocalOutlierFactor(n_neighbors=k).fit(X)
                np.testing.assert_allclose(calc['lof'],-lib.negative_outlier_factor_,rtol=1e-7,atol=1e-7)
                if seed==0 and k in [10,40]:
                    plot_scatter(X,y,scores,k,scenario,out/'wykresy'/f'{scenario}_seed0_k{k}.png')
    save_csv(out/'metryki_powtorzenia.csv',metrics)
    save_csv(out/'surowe'/'oceny_punktow.csv',point_rows)
    save_csv(out/'surowe'/'obliczenia_lof.csv',audit)
    save_csv(out/'rangi_anomalii_adaptacja.csv',anomaly_ranks)
    summaries=[]
    for scenario in ['adaptacja','maskowanie']:
        for k in CONFIG['k']:
            for method in ['LOF','kNN-distance']:
                subset=[r for r in metrics if (r['scenario'],r['k'],r['method'])==(scenario,k,method)]
                row={'scenario':scenario,'k':k,'method':method,'n_seeds':len(subset)}
                for metric in ['AP','recall20','precision20','TP20','FP20','FN20','median_anomaly','median_background']:
                    vals=[r[metric] for r in subset]
                    row[metric+'_mean']=float(np.mean(vals));row[metric+'_sd']=float(np.std(vals,ddof=1))
                summaries.append(row)
    save_csv(out/'podsumowanie.csv',summaries)
    for scenario in ['adaptacja','maskowanie']:
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for method,color in [('LOF','#007F86'),('kNN-distance','#C7602D')]:
            rows=[r for r in summaries if r['scenario']==scenario and r['method']==method]
            for ax,metric in zip(axes,['AP','recall20']):
                ax.errorbar([r['k'] for r in rows],[r[metric+'_mean'] for r in rows],
                            yerr=[r[metric+'_sd'] for r in rows],marker='o',capsize=3,label=method,color=color)
                ax.set_xlabel('Liczba sąsiadów k');ax.set_ylabel('AP' if metric=='AP' else 'Recall@20')
                ax.set_ylim(-.04,1.04);ax.grid(alpha=.2)
        axes[1].legend();fig.suptitle(f'{scenario.capitalize()}: średnia i odchylenie standardowe, 5 ziaren')
        fig.tight_layout();fig.savefig(out/'wykresy'/f'{scenario}_metryki.png',dpi=180);plt.close(fig)
    # Mechanizm maskowania: etykiety służą tu do diagnostyki, nigdy do obliczania LOF.
    mechanism=[]
    for k in CONFIG['k']:
        rows=[r for r in audit if r['scenario']=='maskowanie' and r['anomaly']==1 and r['k']==k]
        mechanism.append({'k':k,'anomaly_neighbor_share_mean':float(np.mean([r['anomaly_neighbor_share'] for r in rows]))})
    save_csv(out/'mechanizm_maskowania.csv',mechanism)
    fig,ax=plt.subplots(figsize=(7,4));ax.plot([r['k'] for r in mechanism],[r['anomaly_neighbor_share_mean'] for r in mechanism],'o-',color='#007F86')
    ax.set(xlabel='Liczba sąsiadów k',ylabel='Udział anomalii w sąsiedztwie anomalii',ylim=(0,1.05),
           title='Skład sąsiedztwa: 30 anomalii, 5 ziaren');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'wykresy'/'mechanizm_maskowania.png',dpi=180);plt.close(fig)
    # Przeliczenie starej próby, bez nadpisania wyników etapu 1.
    from eksperyment_lof import wykonaj_probe
    old=wykonaj_probe();oldy=np.array(old['etykiety']);comparison=[]
    for k in [10,40]:
        s=np.array(old['szczegoly'][str(k)]['lof'])
        comparison.append({'seed':42,'k':k,**evaluate(oldy,s,20),
                           'recall30_history':float(oldy[order(s)[:30]].sum()/oldy.sum())})
    save_csv(out/'porownanie_z_etapem1.csv',comparison)
    env={name:metadata.version(name) for name in ['numpy','matplotlib','scikit-learn','scipy']}
    save_json(out/'srodowisko.json',{'python':platform.python_version(),'platform':platform.platform(),
                                 'packages':env,'elapsed_seconds':time.perf_counter()-start,
                                 'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                 'experiment_count':len(metrics),'data_sets':10,
                                 'all_50_lof_runs_match_sklearn':True})
    manifest={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest_sha256.json'}
    save_json(out/'manifest_sha256.json',manifest)
    print(json.dumps({'out':str(out),'comparisons':len(metrics),'checks':len(checks),
                      'maskowanie':[r for r in summaries if r['scenario']=='maskowanie' and r['k'] in [10,40]]},ensure_ascii=False,indent=2))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=BASE/'wyniki'/'etap-2')
    parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
    if args.check_only:print(json.dumps(verify(),ensure_ascii=False,indent=2))
    else:run(args.out)

if __name__=='__main__':main()
