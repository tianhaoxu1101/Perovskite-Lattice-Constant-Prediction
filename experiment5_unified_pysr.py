#!/usr/bin/env python3
# coding: utf-8
"""
Experiment 5: Single/Double perovskite LC symbolic regression, DEV only.

No sealed records are present in the input. The package author did not execute
any PySR/ML training. Run yourself in Colab or locally.

Modes:
  pilot : original fold 0 only. Output is fold-0 validation, NOT full OOF.
  cv    : original folds 0..4. Independent PySR search INSIDE each training fold.
  final : fit final equation on all DEV, only AFTER choosing track using CV.

The selection of equations in each PySR search uses only that fold's training
subset. No out-of-fold label is provided to PySR or used to select a Pareto row.
Avoid reusing CV scores as independent estimates after extensive model tuning.
"""
import argparse
import json
import os
import platform
import sys
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Import PySR only when starting an actual symbolic search; validation and CLI
# help can be used before the Julia environment is initialized.

FEATURES = {
    'SR3': ['rA', 'rBeff', 'rX'],
    'SR4': ['rA', 'rBeff', 'rX', 'dB'],
    # Optional geometrically motivated reparameterization; no new information.
    'SR_GEOMETRY': ['aA', 'aB', 'dB'],
}
META_COLUMNS = ['unified_uid','structure_type','formula','A','B','B_prime','X',
                'source','method','cubic_evidence','ion_grade','cv_fold',
                'rA_ion_A','rB_eff_A','rX_ion_A','delta_rB_A','LC_pc_A']


def scores(y, p):
    y=np.asarray(y, dtype=float).reshape(-1)
    p=np.asarray(p, dtype=float).reshape(-1)
    if len(y)!=len(p) or len(y)==0 or not np.isfinite(p).all():
        raise ValueError('Invalid metric input or non-finite prediction')
    mae=np.abs(y-p)
    return {
        'n':int(len(y)),
        'R2':float(r2_score(y,p)) if len(y)>1 else None,
        'MAE_A':float(mae.mean()),
        'RMSE_A':float(np.sqrt(np.mean((y-p)**2))),
        'MARE_pct':float(np.mean(mae / np.abs(y)) * 100),
        'bias_pred_minus_actual_A':float(np.mean(p-y)),
        'ARE_over_5pct_fraction':float(np.mean((mae / np.abs(y))>0.05))
    }


def load_dev(path):
    df=pd.read_csv(path, encoding='utf-8-sig', dtype={'unified_uid':str,'formula':str})
    required=set(META_COLUMNS)|{'split','rB_ion_A','rBprime_ion_A'}
    if not required.issubset(df.columns):
        raise ValueError('Missing required columns: '+str(sorted(required-set(df.columns))))
    if len(df)!=11344 or (df['split']!='DEV').any():
        raise ValueError('SAFETY STOP: only 11,344 DEV rows are permitted; sealed labels forbidden')
    if df['unified_uid'].isna().any() or df['unified_uid'].duplicated().any():
        raise ValueError('Duplicate or empty unified_uid')
    if not df['structure_type'].isin(['SINGLE','DOUBLE']).all():
        raise ValueError('Invalid structure_type')
    if set(df['cv_fold'].astype(int).unique()) != set(range(5)):
        raise ValueError('Original 5-fold identifiers must be 0,1,2,3,4')
    num=['LC_pc_A','rA_ion_A','rB_eff_A','rX_ion_A',
         'delta_rB_A','rB_ion_A','rBprime_ion_A']
    for col in num:
        df[col]=pd.to_numeric(df[col],errors='raise')
    if not np.isfinite(df[num].to_numpy(float)).all():
        raise ValueError('Missing or nonfinite LC or ionic radii')
    if (df[['LC_pc_A','rA_ion_A','rB_eff_A','rX_ion_A']]<=0).any().any():
        raise ValueError('Nonpositive LC or radius')
    if not np.allclose(df['rB_eff_A'],(df['rB_ion_A']+df['rBprime_ion_A'])/2,atol=1e-7):
        raise ValueError('rB_eff does not match B and Bprime arithmetic mean')
    if not np.allclose(df['delta_rB_A'],np.abs(df['rB_ion_A']-df['rBprime_ion_A']),atol=1e-7):
        raise ValueError('delta_rB not equal to absolute radius mismatch')
    sm=df['structure_type']=='SINGLE'
    if not np.isclose(df.loc[sm,'delta_rB_A'],0,atol=1e-9).all():
        raise ValueError('SINGLE delta_rB must equal 0')
    assert (df['structure_type']=='SINGLE').sum()==5289
    assert (df['structure_type']=='DOUBLE').sum()==6055
    df=df.reset_index(drop=True)
    # Human-readable names for SymPy, avoid ambiguous or unsafe symbols.
    df['rA']=df['rA_ion_A']
    df['rBeff']=df['rB_eff_A']
    df['rX']=df['rX_ion_A']
    df['dB']=df['delta_rB_A']
    df['dB2']=df['dB']**2
    df['aA']=np.sqrt(2.0)*(df['rA']+df['rX'])
    df['aB']=2.0*(df['rBeff']+df['rX'])
    return df


def run_lr_oof(df, folds, out):
    """Exact-fold LR controls; no PySR training."""
    y=df.LC_pc_A.to_numpy(float)
    feats={
        'LR_UNIFIED_3R':['rA','rBeff','rX'],
        'LR_UNIFIED_3R_DIFF':['rA','rBeff','rX','dB'],
        'LR_UNIFIED_3R_DIFF2':['rA','rBeff','rX','dB2'],
        'LR_SHARED_SLOPES_TYPE_INTERCEPT':['rA','rBeff','rX','is_double'],
        'LR_SEPARATE_3R':['rA','rBeff','rX'],
    }
    df=df.copy()
    df['is_double']=(df.structure_type=='DOUBLE').astype(float)
    preds={k:np.full(len(df),np.nan) for k in feats}
    fold_rows=[]
    for f in folds:
        train=(df.cv_fold!=f).to_numpy()
        valid=(df.cv_fold==f).to_numpy()
        for name,cols in feats.items():
            if name=='LR_SEPARATE_3R':
                for typ in ['SINGLE','DOUBLE']:
                    tr=train & (df.structure_type==typ).to_numpy()
                    va=valid & (df.structure_type==typ).to_numpy()
                    lr=LinearRegression().fit(df.loc[tr,cols],y[tr])
                    preds[name][va]=lr.predict(df.loc[va,cols])
            else:
                lr=LinearRegression().fit(df.loc[train,cols],y[train])
                preds[name][valid]=lr.predict(df.loc[valid,cols])
            fold_rows.append({'model':name,'fold':f,'type':'OOF_LR_FOLD',
                              **scores(y[valid],preds[name][valid])})
    pd.DataFrame(fold_rows).to_csv(out/'01_LR_FOLD_METRICS.csv',index=False,encoding='utf-8-sig')
    return preds


def pysr_params(args, output_directory, run_id):
    operators=['+','-','*'] if args.operator_mode=='poly' else ['+','-','*','/']
    kwargs=dict(
        niterations=args.iterations,
        binary_operators=operators,
        unary_operators=[],
        maxsize=args.maxsize,
        populations=args.populations,
        population_size=args.population_size,
        model_selection='best',
        parsimony=args.parsimony,
        batching=True,
        batch_size=args.batch_size,
        random_state=args.seed,
        deterministic=args.deterministic,
        parallelism='serial' if args.deterministic else 'multithreading',
        progress=False,
        verbosity=1,
        warm_start=False,
        output_directory=str(output_directory),
        run_id=run_id,
    )
    if args.operator_mode=='ratio':
        kwargs['constraints']={'/':(-1,5)}
    return kwargs


def compact_equations(frame):
    # Do not serialize lambda_format, JAX/torch callables or other objects as CSV.
    wanted=[c for c in ['complexity','loss','score','equation','sympy_format'] if c in frame.columns]
    q=frame[wanted].copy()
    if 'sympy_format' in q.columns:q['sympy_format']=q['sympy_format'].astype(str)
    return q


def save_model_equations(model, track, f, out):
    q=compact_equations(model.equations_)
    q.insert(0,'track',track)
    q.insert(1,'fold',str(f))
    q.to_csv(out/f'PARETO_{track}_{f}.csv',index=False,encoding='utf-8-sig')
    best=model.get_best()
    expr=str(model.sympy())
    latex=str(model.latex())
    try:
        from sympy import sympify,Symbol
        e=sympify(expr)
        involves_delta=bool(Symbol('dB') in e.free_symbols)
    except Exception:
        involves_delta=('dB' in expr)
    return dict(track=track,fold=str(f),
                selected_equation=str(best.get('equation','')),
                sympy=expr,latex=latex,
                complexity=int(best.get('complexity',-1)),
                training_loss=float(best.get('loss',np.nan)),
                uses_dB=bool(involves_delta),
                operator_mode=('polynomial' if '/' not in str(model.binary_operators) else 'check_run_config'))


def make_group_tables(df,predictions,out,mode,folds):
    rows_by_type=[];rows_by_x=[];rows_by_source=[];rows_by_type_x=[];overall=[]
    yi=df.LC_pc_A.to_numpy(float)
    eligible=df.cv_fold.isin(folds).to_numpy()
    for model,p in predictions.items():
        valid=eligible & np.isfinite(p)
        if not np.array_equal(valid,eligible):
            raise RuntimeError('Missing one or more predictions for '+model)
        overall.append({'model':model,'validation_kind':'FOLD0_ONLY' if mode=='pilot' else 'OOF_5FOLD',
                        **scores(yi[valid],p[valid])})
        tmp=df.loc[valid,['structure_type','X','source','LC_pc_A']].copy()
        tmp['pred']=p[valid]
        for cols,target in [(['structure_type'],rows_by_type),(['X'],rows_by_x),
                            (['source'],rows_by_source),(['structure_type','X'],rows_by_type_x)]:
            for keys,g in tmp.groupby(cols,dropna=False,sort=True):
                if not isinstance(keys,tuple):keys=(keys,)
                target.append(dict(model=model,**dict(zip(cols,keys)),**scores(g.LC_pc_A,g.pred)))
    pd.DataFrame(overall).to_csv(out/'02_MODEL_SUMMARY.csv',index=False,encoding='utf-8-sig')
    for filename,rows in [('03_BY_STRUCTURE.csv',rows_by_type),('04_BY_X.csv',rows_by_x),
                          ('05_BY_SOURCE.csv',rows_by_source),('06_BY_TYPE_X.csv',rows_by_type_x)]:
        pd.DataFrame(rows).to_csv(out/filename,index=False,encoding='utf-8-sig')
    return pd.DataFrame(overall)


def write_predictions(df, predictions, folds,out):
    eligible=df.cv_fold.isin(folds)
    out_df=df.loc[eligible,META_COLUMNS].copy()
    # single, double, X, source, original fold and LC are retained for plotting.
    for model,p in predictions.items():
        pr=p[eligible.to_numpy()]
        y=out_df.LC_pc_A.to_numpy(float)
        out_df[f'{model}_pred_A']=pr
        out_df[f'{model}_residual_A']=y-pr
        out_df[f'{model}_ARE_pct']=np.abs(y-pr)/np.abs(y)*100
    out_df.to_csv(out/'07_PER_MATERIAL_PREDICTIONS.csv',index=False,encoding='utf-8-sig')


def produce_plots(df,predictions,folds,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sel=df.cv_fold.isin(folds).to_numpy()
    y=df.LC_pc_A.to_numpy(float)[sel]
    if not predictions:return
    for name,p in predictions.items():
        pp=p[sel]
        fig,ax=plt.subplots(figsize=(5.5,5.0))
        for typ,mark in [('SINGLE','o'),('DOUBLE','^')]:
            mm=(df.structure_type.to_numpy()[sel]==typ)
            ax.scatter(y[mm],pp[mm],s=9,alpha=.2,marker=mark,label=typ)
        lo=min(y.min(),pp.min());hi=max(y.max(),pp.max())
        ax.plot([lo,hi],[lo,hi],'k--',lw=.8)
        ax.set_xlabel('Reference pseudocubic LC (Å)')
        ax.set_ylabel('Prediction (Å)')
        ax.set_title(name+' | '+('fold 0 only' if len(folds)==1 else '5-fold OOF'))
        ax.legend()
        fig.tight_layout()
        for ext in ['png','pdf','tiff']:
            fig.savefig(out/f'FIG_parity_{name}.{ext}',dpi=240)
        plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',default='INPUT/UNIFIED_DEV_11344.csv')
    ap.add_argument('--out',default='EXPERIMENT5_USER_RESULTS')
    ap.add_argument('--mode',choices=['pilot','cv','final'],default='pilot')
    ap.add_argument('--tracks',default='SR3,SR4',help='SR3,SR4,SR_GEOMETRY')
    ap.add_argument('--operator-mode',choices=['poly','ratio'],default='poly')
    ap.add_argument('--iterations',type=int,default=60)
    ap.add_argument('--maxsize',type=int,default=18)
    ap.add_argument('--populations',type=int,default=6)
    ap.add_argument('--population-size',type=int,default=27)
    ap.add_argument('--batch-size',type=int,default=256)
    ap.add_argument('--parsimony',type=float,default=0.002)
    ap.add_argument('--seed',type=int,default=20261030)
    ap.add_argument('--deterministic',action='store_true',help='Serial Julia execution with fixed seed')
    ap.add_argument('--plots',action='store_true')
    args=ap.parse_args()
    tracks=[s.strip() for s in args.tracks.split(',') if s.strip()]
    if not tracks or len(set(tracks))!=len(tracks) or not set(tracks).issubset(FEATURES):
        ap.error('tracks must be unique names from '+str(list(FEATURES)))
    if args.mode=='final' and len(tracks)!=1:
        ap.error('final mode requires exactly one PRESELECTED track')
    if args.iterations<1 or args.maxsize<5 or args.populations<1 or args.batch_size<8:
        ap.error('invalid positive search parameters')
    df=load_dev(Path(args.input))
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    json_obj={'mode':args.mode,'input':str(args.input),'n_dev':len(df),
        'single_dev':5289,'double_dev':6055,'sealed_labels_used':False,
        'folds':'original 0..4 from Experiment4','args':vars(args),
        'date_utc':datetime.now(timezone.utc).isoformat(),
        'python':sys.version,'platform':platform.platform(),
        'caution':'Pilot is only fold 0; final is in-sample DEV fit. Neither is a sealed TEST evaluation.'}
    (out/'00_PROTOCOL.json').write_text(json.dumps(json_obj,ensure_ascii=False,indent=2),encoding='utf-8')
    # Import backend ONLY when user actually runs the script.
    from pysr import PySRRegressor
    import pysr
    json_obj['pysr_version']=getattr(pysr,'__version__','unknown')
    (out/'00_PROTOCOL.json').write_text(json.dumps(json_obj,ensure_ascii=False,indent=2),encoding='utf-8')
    y=df.LC_pc_A.to_numpy(float)
    if args.mode=='final':
        track=tracks[0]
        seed=args.seed+907
        args.seed=seed
        print('FULL DEV FIT ONLY (11,344 rows): not independent model accuracy!')
        model=PySRRegressor(**pysr_params(args,out/'PYSR_RAW',f'FINAL_{track}'))
        model.fit(df[FEATURES[track]],y)
        info=save_model_equations(model,track,'FINAL',out)
        pd.DataFrame([info]).to_csv(out/'08_FINAL_DEV_FORMULA.csv',index=False,encoding='utf-8-sig')
        # Only train-in-sample diagnostics, explicitly labeled.
        p=np.asarray(model.predict(df[FEATURES[track]]),dtype=float).reshape(-1)
        pd.DataFrame([{'label':'IN_SAMPLE_TRAIN_ONLY',**scores(y,p)}]).to_csv(
            out/'09_FINAL_DEV_TRAIN_FIT_NOT_OOF.csv',index=False,encoding='utf-8-sig')
        print('\nDEV final fitted formula:',info['sympy'])
        print('The above is NOT a held-out test score.')
        return
    folds=[0] if args.mode=='pilot' else list(range(5))
    preds=run_lr_oof(df,folds,out)
    base_seed=args.seed
    chosen=[]
    fold_metrics=[]
    for t in tracks:
        pr=np.full(len(df),np.nan)
        for fold in folds:
            train=(df.cv_fold!=fold).to_numpy()
            valid=(df.cv_fold==fold).to_numpy()
            # Each search is independent. Selection uses ONLY training fold data.
            args.seed=base_seed+fold*100+list(FEATURES).index(t)*10
            run_id=f'{t}_fold{fold}'
            print(f'\nSTART {run_id} | train={sum(train)} val={sum(valid)}; search only on train')
            model=PySRRegressor(**pysr_params(args,out/'PYSR_RAW',run_id))
            model.fit(df.loc[train,FEATURES[t]],y[train])
            fold_pred=np.asarray(model.predict(df.loc[valid,FEATURES[t]]),dtype=float).reshape(-1)
            if not np.isfinite(fold_pred).all():
                raise RuntimeError(f'{run_id}: selected formula gives nonfinite validation predictions. '
                                   'Do NOT silently replace it with another formula chosen by validation score.')
            pr[valid]=fold_pred
            selected=save_model_equations(model,t,fold,out)
            chosen.append(selected)
            fold_metrics.append({'track':t,'fold':fold,'type':'OUT_OF_FOLD',
                                 **scores(y[valid],fold_pred)})
            # Save progress so interrupted sessions retain completed results.
            part=df.loc[valid,META_COLUMNS].copy()
            part[f'{t}_pred_A']=fold_pred
            part.to_csv(out/f'PARTIAL_{t}_fold{fold}.csv',index=False,encoding='utf-8-sig')
            print('SELECTED FORMULA:',selected['sympy'])
            print('FOLD METRICS:',fold_metrics[-1])
        preds[t]=pr
    pd.DataFrame(chosen).to_csv(out/'08_SR_SELECTED_EQUATIONS_BY_FOLD.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(fold_metrics).to_csv(out/'09_SR_FOLD_METRICS.csv',index=False,encoding='utf-8-sig')
    overall=make_group_tables(df,preds,out,args.mode,folds)
    write_predictions(df,preds,folds,out)
    if args.plots:produce_plots(df,preds,folds,out)
    print('\nResults summary ('+('PILOT FOLD 0 ONLY' if args.mode=='pilot' else '5-FOLD DEV OOF')+')')
    print(overall[['model','n','R2','MAE_A','RMSE_A','MARE_pct']].to_string(index=False))
    print('ALL RESULTS:',out.resolve())
    print('No sealed/TEST data or labels were accessed.')

if __name__=='__main__':
    main()
