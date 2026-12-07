#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EXPERIMENT 4: Unified SINGLE/DOUBLE perovskite geometry, development-only baselines.
This script is for the USER to run. It is NOT run while preparing the deliverable.
Input must contain only 11344 DEV records; sealed test labels are not accepted.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURES={
    'UNIFIED_3R':['rA_ion_A','rB_eff_A','rX_ion_A'],
    'UNIFIED_3R_DIFF':['rA_ion_A','rB_eff_A','rX_ion_A','delta_rB_A'],
    'UNIFIED_3R_DIFF2':['rA_ion_A','rB_eff_A','rX_ion_A','delta_rB_squared_A2'],
    'UNIFIED_3R_TYPE_INTERCEPT':['rA_ion_A','rB_eff_A','rX_ion_A','is_double'],
    'SEPARATE_3R':['rA_ion_A','rB_eff_A','rX_ion_A'],
}

def scores(a,p):
    a=np.asarray(a,float);p=np.asarray(p,float)
    return {'n':len(a),'R2':float(r2_score(a,p)) if len(a)>=2 else np.nan,
            'MAE_A':float(mean_absolute_error(a,p)),
            'RMSE_A':float(np.sqrt(mean_squared_error(a,p))),
            'MARE_pct':float(np.mean(np.abs(a-p)/np.abs(a))*100),
            'bias_pred_minus_actual_A':float(np.mean(p-a))}

def group_scores(df,cols,model,pred):
    out=[]
    for key,grp in df.groupby(cols,dropna=False,sort=True):
        if not isinstance(key,tuple):key=(key,)
        ids=grp.index.values
        if len(ids)<2:continue
        row={k:v for k,v in zip(cols,key)}
        row['model']=model
        row.update(scores(grp['LC_pc_A'],pred[ids]))
        out.append(row)
    return out

def coeff_row(model,fold,group,lr,features,kind):
    row={'model':model,'fold':fold,'train_group':group,'fit_kind':kind,'intercept_A':float(lr.intercept_)}
    row.update({f'coef_{f}':float(v) for f,v in zip(features,lr.coef_)})
    return row

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',default='UNIFIED_DEV_11344.csv')
    ap.add_argument('--out',default='EXPERIMENT4_USER_RESULTS')
    args=ap.parse_args()
    path=Path(args.input)
    df=pd.read_csv(path,encoding='utf-8-sig',dtype={'unified_uid':str,'formula':str})
    expected={'structure_type','split','cv_fold','LC_pc_A','rA_ion_A','rB_eff_A','rX_ion_A','delta_rB_A','delta_rB_squared_A2'}
    if not expected.issubset(df.columns):raise ValueError('Missing columns: '+str(expected-set(df.columns)))
    if len(df)!=11344 or not (df['split']=='DEV').all():
        raise ValueError('SEALED/TEST rows are forbidden; load only UNIFIED_DEV_11344.csv')
    if df['unified_uid'].duplicated().any():raise ValueError('Duplicate UID')
    if set(df['cv_fold'].astype(int))!=set(range(5)):raise ValueError('Invalid original CV fold identifiers')
    if df[['LC_pc_A','rA_ion_A','rB_eff_A','rX_ion_A','delta_rB_A','delta_rB_squared_A2']].isna().any().any():
        raise ValueError('Missing target or radius inputs')
    if (df['LC_pc_A']<=0).any():raise ValueError('Nonphysical LC')
    if not (df['structure_type'].isin(['SINGLE','DOUBLE'])).all():raise ValueError('Unrecognized structure type')
    if not (np.abs(df.loc[df.structure_type=='SINGLE','delta_rB_A'])<1e-9).all():
        raise ValueError('Single perovskites must have mismatch zero')
    if not np.allclose(df['rB_eff_A'],(df['rB_ion_A']+df['rBprime_ion_A'])/2,atol=1e-7):
        raise ValueError('B/Bprime symmetry feature check failed')
    if not np.allclose(df['delta_rB_A'],np.abs(df['rB_ion_A']-df['rBprime_ion_A']),atol=1e-7):
        raise ValueError('B mismatch feature check failed')
    # Use the FIRST-ROUND fold registry unchanged. No new split is created.
    df=df.reset_index(drop=True)
    df['is_double']=(df['structure_type']=='DOUBLE').astype(int)
    y=df['LC_pc_A'].to_numpy(float)
    folds=df['cv_fold'].astype(int).to_numpy()
    result_dir=Path(args.out);result_dir.mkdir(parents=True,exist_ok=True)
    preds={name:np.full(len(df),np.nan) for name in FEATURES}
    fold_metrics=[];fold_coeff=[]
    for f in range(5):
        tr=(folds!=f);va=(folds==f)
        for name,features in FEATURES.items():
            if name=='SEPARATE_3R':
                for group in ('SINGLE','DOUBLE'):
                    tr2=tr & (df['structure_type'].to_numpy()==group)
                    va2=va & (df['structure_type'].to_numpy()==group)
                    model=LinearRegression().fit(df.loc[tr2,features].to_numpy(float),y[tr2])
                    preds[name][va2]=model.predict(df.loc[va2,features].to_numpy(float))
                    fold_coeff.append(coeff_row(name,f,group,model,features,'OOF_FOLD'))
                    fold_metrics.append({'fold':f,'model':name,'structure_type':group,**scores(y[va2],preds[name][va2])})
            else:
                model=LinearRegression().fit(df.loc[tr,features].to_numpy(float),y[tr])
                preds[name][va]=model.predict(df.loc[va,features].to_numpy(float))
                fold_coeff.append(coeff_row(name,f,'BOTH',model,features,'OOF_FOLD'))
                fold_metrics.append({'fold':f,'model':name,'structure_type':'BOTH',**scores(y[va],preds[name][va])})
    overall=[];by_type=[];by_x=[];by_type_x=[];by_source=[];by_type_source=[]
    export=df.copy()
    for name,p in preds.items():
        if not np.isfinite(p).all():raise ValueError('Incomplete OOF predictions for '+name)
        overall.append({'model':name,**scores(y,p)})
        by_type += group_scores(df,['structure_type'],name,p)
        by_x += group_scores(df,['X'],name,p)
        by_type_x += group_scores(df,['structure_type','X'],name,p)
        by_source += group_scores(df,['source'],name,p)
        by_type_source += group_scores(df,['structure_type','source'],name,p)
        export[name+'_oof_pred_A']=p
        export[name+'_oof_residual_actual_minus_pred_A']=y-p
        export[name+'_oof_ARE_pct']=np.abs(y-p)/np.abs(y)*100
    # Final equations are fitted on DEV only, and are NOT independent performance estimates.
    full_coeff=[]
    for name,features in FEATURES.items():
        if name=='SEPARATE_3R':
            for group in ('SINGLE','DOUBLE'):
                mask=(df['structure_type']==group).to_numpy()
                lr=LinearRegression().fit(df.loc[mask,features].to_numpy(float),y[mask])
                full_coeff.append(coeff_row(name,'DEV_ALL',group,lr,features,'DEV_FULL_FIT_NOT_HOLDOUT_METRIC'))
        else:
            lr=LinearRegression().fit(df[features].to_numpy(float),y)
            full_coeff.append(coeff_row(name,'DEV_ALL','BOTH',lr,features,'DEV_FULL_FIT_NOT_HOLDOUT_METRIC'))
    def save(frame,filename):pd.DataFrame(frame).to_csv(result_dir/filename,index=False,encoding='utf-8-sig')
    save(overall,'01_OOF_OVERALL.csv')
    save(by_type,'02_OOF_BY_STRUCTURE.csv')
    save(by_x,'03_OOF_BY_ANION.csv')
    save(by_type_x,'04_OOF_BY_STRUCTURE_AND_ANION.csv')
    save(by_source,'05_OOF_BY_SOURCE.csv')
    save(by_type_source,'06_OOF_BY_STRUCTURE_AND_SOURCE.csv')
    save(fold_coeff,'07_OOF_FOLD_COEFFICIENTS.csv')
    save(fold_metrics,'08_OOF_FOLD_METRICS.csv')
    export.to_csv(result_dir/'09_EVERY_DEV_MATERIAL_OOF_PREDICTIONS.csv',index=False,encoding='utf-8-sig')
    save(full_coeff,'10_DEV_ONLY_FINAL_EQUATION_COEFFICIENTS.csv')
    pair=export[['unified_uid','structure_type','X','source','LC_pc_A','cv_fold','UNIFIED_3R_oof_ARE_pct','UNIFIED_3R_DIFF_oof_ARE_pct','UNIFIED_3R_DIFF2_oof_ARE_pct','UNIFIED_3R_TYPE_INTERCEPT_oof_ARE_pct','SEPARATE_3R_oof_ARE_pct']].copy()
    pair['improvement_MAE_from_diff_vs_3R_A']=np.abs(y-preds['UNIFIED_3R'])-np.abs(y-preds['UNIFIED_3R_DIFF'])
    pair.to_csv(result_dir/'11_PAIRED_PER_MATERIAL_COMPARISONS.csv',index=False,encoding='utf-8-sig')
    summary={'input':str(path),'records':len(df),'sealed_test_used':False,
        'single_dev':int((df.structure_type=='SINGLE').sum()),'double_dev':int((df.structure_type=='DOUBLE').sum()),
        'fold_counts':{str(f):int(np.sum(folds==f)) for f in range(5)},
        'models':list(FEATURES),'cv':'reuse first-round original fold IDs',
        'note':'Do not cite DEV_ALL fit metrics as OOF metrics. No holdout labels are present.'}
    (result_dir/'00_RUN_METADATA.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    # Generate plots for future manuscript figures; no plotting is performed when package is built.
    try:
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(6.5,4.8))
        for group,marker in [('SINGLE','o'),('DOUBLE','^')]:
            m=(df.structure_type==group).to_numpy()
            ax.scatter(y[m],preds['UNIFIED_3R'][m],s=10,alpha=.25,marker=marker,label=group)
        lo=min(y.min(),preds['UNIFIED_3R'].min());hi=max(y.max(),preds['UNIFIED_3R'].max())
        ax.plot([lo,hi],[lo,hi],'--',color='black',lw=1)
        ax.set(xlabel='DFT pseudocubic LC (Å)',ylabel='OOF predicted LC (Å)',title='Unified 3-radius LR · OOF')
        ax.legend();fig.tight_layout()
        fig.savefig(result_dir/'FIG01_unified_3R_oof_parity.png',dpi=300)
        fig.savefig(result_dir/'FIG01_unified_3R_oof_parity.pdf');plt.close(fig)
        fig,ax=plt.subplots(figsize=(6.5,4.3))
        rows=pd.DataFrame(by_type_x)
        order=['O','F','Cl','Br','I','N','S','Se']
        width=.36;xi=np.arange(len(order))
        for shift,typ in [(-width/2,'SINGLE'),(width/2,'DOUBLE')]:
            vals=[]
            for x in order:
                o=rows.loc[(rows['model']=='UNIFIED_3R')&(rows['structure_type']==typ)&(rows['X']==x),'MARE_pct']
                vals.append(float(o.iloc[0]) if len(o) else 0)
            ax.bar(xi+shift,vals,width,label=typ)
        ax.set_xticks(xi,order);ax.set(ylabel='OOF MARE (%)',title='Unified model by anion and structure')
        ax.legend();fig.tight_layout()
        fig.savefig(result_dir/'FIG02_unified_by_X.png',dpi=300)
        fig.savefig(result_dir/'FIG02_unified_by_X.pdf');plt.close(fig)
    except ImportError:
        print('matplotlib not installed; CSV outputs remain complete')
    print('\nDEVELOPMENT OOF RESULTS — NOT SEALED TEST RESULTS')
    print(pd.DataFrame(overall).to_string(index=False))
    print('\nBy structure:')
    print(pd.DataFrame(by_type).to_string(index=False))
    print('\nWrote:',result_dir.resolve())

if __name__=='__main__':main()
