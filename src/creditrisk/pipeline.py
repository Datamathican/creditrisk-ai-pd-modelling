import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from .data import FEATURES, simulate, split
from .woe import WOEEncoder
from .metrics import evaluate, stability


def run(config, output, explain=True):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    seed = config['seed']; threshold = config['threshold']
    df = simulate(config['n'], seed)
    train, cal, test = split(df, config['train_months'], config['calibration_months'])
    X, y = train[FEATURES], train.default_12m
    C, cy = cal[FEATURES], cal.default_12m
    T, ty = test[FEATURES], test.default_12m
    # Predeclared models; calibration cohort split into selection and calibration sub-cohorts.
    # Both are retrospective and disjoint, but not separated by a maturity gap: this is
    # a frozen development exercise, not sequential retraining between those sub-cohorts.
    mid = sorted(cal.month.unique())[len(cal.month.unique())//2]
    select = cal.month < mid; fitcal = ~select
    models = {"woe_logistic": Pipeline([('woe',WOEEncoder()),('model',LogisticRegression(max_iter=1000))]),
              "random_forest": Pipeline([('impute',SimpleImputer()),('model',RandomForestClassifier(n_estimators=120,min_samples_leaf=20,random_state=seed,n_jobs=1))]),
              "xgboost": XGBClassifier(n_estimators=100,max_depth=3,learning_rate=.05,random_state=seed,n_jobs=1),
              "lightgbm": LGBMClassifier(n_estimators=100,num_leaves=15,learning_rate=.05,random_state=seed,n_jobs=1,verbosity=-1)}
    selection = {}; test_results = {}; predictions = {}
    for name,model in models.items():
        model.fit(X,y)
        selection[name] = evaluate(cy[select],model.predict_proba(C[select])[:,1],threshold)
    champion = max(selection,key=lambda k: selection[k]['roc_auc'])
    for name,model in models.items():
        predictions[name] = model.predict_proba(T)[:,1]
        test_results[name] = evaluate(ty,predictions[name],threshold)
    model = models[champion]
    def logodds(p):
        p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p)).reshape(-1,1)
    # Platt-style sigmoid calibration on independent development sub-cohort.
    calibrator = LogisticRegression(C=1e4).fit(logodds(model.predict_proba(C[fitcal])[:,1]),cy[fitcal])
    calibrated = calibrator.predict_proba(logodds(predictions[champion]))[:,1]
    woe=models['woe_logistic'].named_steps['woe']
    pd.concat([v.assign(feature=k) for k,v in woe.tables_.items()]).to_csv(output/'woe_bins.csv',index=False)
    # Illustrative scorecard: score 600 at good:bad odds 50:1; 20 points to double odds.
    factor=20/np.log(2); offset=600-factor*np.log(50)
    lr=models['woe_logistic'].named_steps['model']
    rows=[]
    for i,c in enumerate(FEATURES):
        for b,w in woe.mapping_[c].items(): rows.append({'feature':c,'bin':int(b),'woe':float(w),'points':float(-factor*lr.coef_[0,i]*w)})
    pd.DataFrame(rows).to_csv(output/'scorecard_points.csv',index=False)
    results={'configuration':config,'cohorts':{k:{'n':len(v),'months':[int(v.month.min()),int(v.month.max())],'event_rate':float(v.default_12m.mean())} for k,v in [('train',train),('development',cal),('test',test)]},
             'selection_metrics':selection,'champion':champion,'test_metrics':test_results,'champion_calibrated':evaluate(ty,calibrated,threshold),
             'iv':woe.iv_,'scorecard_base_points':float(offset-factor*lr.intercept_[0]),
             'psi':stability(model.predict_proba(X)[:,1],predictions[champion]),'csi':{c:stability(X[c],T[c]) for c in FEATURES}}
    if explain:
        import shap
        # Explain the XGBoost challenger on bounded held-out rows, regardless of champion.
        sample=T.iloc[:min(150,len(T))]
        values=shap.TreeExplainer(models['xgboost'])(sample)
        imp=np.abs(values.values).mean(axis=0)
        pd.DataFrame({'feature':FEATURES,'mean_abs_shap':imp}).sort_values('mean_abs_shap',ascending=False).to_csv(output/'shap_importance.csv',index=False)
        shap.plots.bar(values,show=False); plt.tight_layout(); plt.savefig(output/'shap_importance.png',dpi=150,bbox_inches='tight'); plt.close('all')
    fig,ax=plt.subplots(1,2,figsize=(11,4.3))
    for name,p in predictions.items():
        fpr,tpr,_=roc_curve(ty,p); ax[0].plot(fpr,tpr,label=f'{name} ({test_results[name]["roc_auc"]:.3f})')
    ax[0].plot([0,1],[0,1],'--',color='grey'); ax[0].set(xlabel='False positive rate',ylabel='True positive rate',title='Held-out ROC'); ax[0].legend(fontsize=8)
    for name,p in [('Raw champion',predictions[champion]),('Calibrated champion',calibrated)]:
        obs,est=calibration_curve(ty,p,n_bins=8,strategy='quantile'); ax[1].plot(est,obs,'o-',label=name)
    ax[1].plot([0,1],[0,1],'--',color='grey'); ax[1].set(xlabel='Mean predicted probability',ylabel='Observed event rate',title='Held-out calibration'); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(output/'validation.png',dpi=160); plt.close(fig)
    pd.DataFrame({'applicant_id':test.applicant_id,'month':test.month,'default_12m':ty,'raw_pd':predictions[champion],'calibrated_pd':calibrated}).to_csv(output/'test_predictions.csv',index=False)
    (output/'metrics.json').write_text(json.dumps(results,indent=2)+'\n')
    return results
