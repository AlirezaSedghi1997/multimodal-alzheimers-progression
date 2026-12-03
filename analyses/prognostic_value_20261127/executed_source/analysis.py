"""Reproduce the A4 manuscript amendment; only group-level results are written."""
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sksurv
from scipy.stats import norm
from sksurv.metrics import concordance_index_ipcw, cumulative_dynamic_auc, integrated_brier_score
from sksurv.nonparametric import CensoringDistributionEstimator, kaplan_meier_estimator
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = ROOT / 'manuscript-workspace/geroscience_revision_v5_20261014/analysis'
sys.path[:0] = [str(ROOT), str(PRIOR)]
import selected_analyses as parent
from scripts.xyz_fusion_v1.audit import RAW, _table
from scripts.xyz_fusion_v1.pipeline import partition
from scripts.xyz_fusion_v1.statistics import check_curves, outcome
from scripts.xyz_fusion_v2.models import curves, fit_model
from scripts.xyz_fusion_v2.protocol import CLINICAL

DEST = HERE / 'tables'
SEED = 20261126
HASHES = {}


def bind(path):
    path = Path(path)
    HASHES[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def save(name, value):
    path = DEST / name
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def read(path):
    return parent.load(bind(path))


def step(kmt, surv, grid):
    return np.r_[1., surv][np.searchsorted(kmt, grid, side='right')]


def interval(x, family=1):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return np.quantile(x, [.025/family, 1-.025/family]).tolist() if len(x) else None


def arm_arrays(arm):
    loss, tr, te = parent.fold_arrays(arm)
    p = check_curves(arm['curves'], len(te), parent.GRID)
    check = integrated_brier_score(tr, te, p, parent.GRID)
    np.testing.assert_allclose(loss.mean(), check, rtol=0, atol=1e-10)
    km = step(*kaplan_meier_estimator(tr['event'], tr['time']), parent.GRID)
    null = dict(arm, curves=np.broadcast_to(km, p.shape))
    null_loss = parent.fold_arrays(null)[0]
    risk, y, w, _ = parent.calibration_arrays(arm)
    return loss, null_loss, risk, y, w, tr, te


def link_cfi(frame):
    form = _table(bind(RAW / 'Raw Data/cfi.csv'))
    visits = _table(bind(RAW / 'Derived Data/SV.csv'))
    score = form.query("SUBSTUDY == 'A4' and VISCODE == 1 and DONE == 'Yes'")[
        ['patient_hash','CFIPTTOTAL']].copy()
    score['cfi'] = pd.to_numeric(score.pop('CFIPTTOTAL'), errors='coerce')
    score = score.dropna().drop_duplicates()
    score = score.loc[~score.patient_hash.duplicated(keep=False) & score.cfi.between(0, 15)]
    # The form does not carry an instrument-specific day. Verify both the source
    # visit start and the used assessment date when present. Reject ambiguous visits.
    cols = ['SVSTDTC_DAYS_T0','SVUSEDTC_DAYS_T0']
    day = visits.query("SUBSTUDY == 'A4' and VISITCD == 1")[['patient_hash', *cols]].copy()
    day[cols] = day[cols].apply(pd.to_numeric, errors='coerce')
    day = day.dropna(subset=cols[:1]).drop_duplicates()
    day = day[~day.patient_hash.duplicated(keep=False)]
    z = frame.merge(score, on='patient_hash', validate='1:1').merge(day, on='patient_hash', validate='1:1')
    for c in cols:
        lag = z.landmark_days_t0 - z[c]
        z = z.loc[lag.isna() | lag.between(0,183)].copy()
    return z


def link_volumes(frame):
    v = _table(bind(RAW / 'External Data/imaging_volumetric_mri.csv'))
    roi = sorted(c[4:] for c in v if c.startswith('Left') and 'Right'+c[4:] in v)
    assert len(roi) >= 15
    cols = [side+r for r in roi for side in ['Left','Right']]
    v = v.loc[v.VISCODE.eq(4), ['patient_hash','Date_DAYS_T0','IntraCranialVolume',*cols]].copy()
    v = v.rename(columns={'Date_DAYS_T0':'mri_day'}).drop_duplicates()
    v = v[~v.duplicated(['patient_hash','mri_day'],keep=False)]
    m = frame.merge(v, on=['patient_hash','mri_day'], validate='one_to_one')
    features = []
    for name in roi:
        l, r = m['Left'+name], m['Right'+name]
        col = 'volume_'+name
        m[col] = ((l+r)/m.IntraCranialVolume).where((l>=0)&(r>=0)&(m.IntraCranialVolume>0))
        m[col] = m[col].where(m[col].between(0,1,inclusive='left'))
        features.append(col)
    return m.dropna(subset=features,how='any').copy(), features


def training_loss(train, test, surv):
    # Where an inner fold has no early follow-up the Brier loss is still defined:
    # every subject known event-free at a time contributes its weighted squared risk.
    tr = outcome(train)
    t = test.time_days.to_numpy()
    p = check_curves(surv, len(test), parent.GRID)
    km = CensoringDistributionEstimator().fit(tr)
    assert tr['time'].max() > parent.GRID[-1] and (t > parent.GRID[-1]).any()
    losses = np.zeros_like(p)
    for j, h in enumerate(parent.GRID):
        a = test.event.astype(bool).to_numpy() & (t<=h)
        b = t>h
        if a.any():
            g = km.predict_proba(t[a])
            assert np.min(g)>0
            losses[a,j] = p[a,j]**2/g
        g = km.predict_proba(np.array([h]))[0]
        assert g>0
        losses[b,j] = (1-p[b,j])**2/g
    return np.trapezoid(losses.mean(axis=0), x=parent.GRID)/np.ptp(parent.GRID)


def nested(frame, features, splits):
    cells, evidence = [], []
    for f,s in enumerate(splits):
        train = frame.loc[frame.patient_hash.isin(s['train'])].reset_index(drop=True)
        test = frame.loc[frame.patient_hash.isin(s['test'])].reset_index(drop=True)
        assert len(train)+len(test)==len(frame) and set(train.patient_hash).isdisjoint(test.patient_hash)
        inner = partition(train,3,SEED+f)
        assert sorted(np.concatenate([v for _,v in inner])) == list(range(len(train)))
        arms = {}
        record = {}
        for k, cols in features.items():
            scores = {}
            for a in (.1,1.,10.):
                part = []
                for t,v in inner:
                    assert not set(t) & set(v)
                    fitted = fit_model(train.iloc[t],cols,'cox_ridge',a,parent.CONFIG,SEED+f)
                    part.append(training_loss(train.iloc[t],train.iloc[v],curves(fitted,train.iloc[v],cols,parent.GRID)))
                scores[a] = (np.mean(part),np.std(part,ddof=1)/np.sqrt(3))
            opt = min(scores,key=lambda a:scores[a][0])
            alpha = max(a for a in scores if scores[a][0]<=sum(scores[opt]))
            model=fit_model(train,cols,'cox_ridge',alpha,parent.CONFIG,SEED+f)
            arms[k]={'subjects':test.patient_hash.tolist(),'event':test.event.astype(int).tolist(),
                     'time':test.time_days.tolist(),'curves':curves(model,test,cols,parent.GRID),
                     'censor_train':{'event':train.event.astype(int).tolist(),'time':train.time_days.tolist()}}
            record[k]={'alpha':alpha,'training_n':len(train),'test_n':len(test),'inner_mean_ibs':{str(a):float(v[0]) for a,v in scores.items()}}
        cells.append({'fold':f,'arms':arms,'train_subjects':train.patient_hash.tolist(),'test_subjects':test.patient_hash.tolist()})
        evidence.append(record)
    return cells,evidence


def paired(label,cells,base,extra,frame,expected, family):
    ids, rows, lengths, auc_base, auc_extra, unc_base, unc_extra = [],[],[],[],[],[],[]
    concordance_draws = np.zeros(10000)
    crng = np.random.default_rng(SEED+2)
    h=parent.GRID[-1]
    for f,c in enumerate(cells):
        a,b=c['arms'][base],c['arms'][extra]
        assert set(c.get('train_subjects',[])).isdisjoint(a['subjects'])
        assert c['fold']==f
        for key in ('subjects','time','event','censor_train'):
            assert a[key]==b[key], (label,key,f)
        la,nul,ra,y,w,tr,te=arm_arrays(a)
        lb,_,rb,_,_,_,_=arm_arrays(b)
        idx=frame.set_index('patient_hash').loc[a['subjects']]
        np.testing.assert_array_equal(idx.event,a['event'])
        np.testing.assert_allclose(idx.time_days,a['time'])
        rr=pd.DataFrame({'la':la,'lb':lb,'null':nul,'ra':ra,'rb':rb,'event':a['event'],'time':a['time'],
                         'case':y,'w':w,'fold':f,'active':idx.treatment_active.to_numpy()})
        rows.append(rr)
        ids.extend(a['subjects'])
        lengths.append(len(y))
        for risk,au,un in [(ra,auc_base,unc_base),(rb,auc_extra,unc_extra)]:
            au.append(float(cumulative_dynamic_auc(tr,te,risk,[h])[0][0]))
            un.append(float(concordance_index_ipcw(tr,te,risk,tau=h)[0]))
        if family==2:
            ma,den=parent.concordance_matrices(tr,te,ra,h)
            mb,db=parent.concordance_matrices(tr,te,rb,h)
            assert np.array_equal(den,db)
            for off in range(0,len(concordance_draws),250):
                weight=crng.multinomial(len(te),np.full(len(te),1/len(te)),250).astype(float)
                concordance_draws[off:off+250]+=len(te)*parent.ratio_quadratic(weight,mb-ma,den)
    assert len(set(ids))==len(ids) and (expected is None or set(ids)==expected)
    df=pd.concat(rows,ignore_index=True)
    ibs=df[['la','lb','null']].mean()
    thresholds=np.arange(1,7)/20
    decision=[]
    matrix=[df.la-df.lb,df['null']]
    for t in thresholds:
        utility=df.w*(df.case-(1-df.case)*t/(1-t))
        a=utility*(df.ra>=t); b=utility*(df.rb>=t)
        decision.append({'threshold':t,'none_per100':0.,'all_per100':100*utility.mean(),
            'ref_per100':100*a.mean(),'aug_per100':100*b.mean(),'delta_per100':100*(b-a).mean(),
            'flagged_base':int((df.ra>=t).sum()),'flagged_added':int((df.rb>=t).sum())})
        matrix.append(100*(b-a))
    arr=np.array(matrix).T
    rng=np.random.default_rng(SEED)
    draws=[]
    for _ in range(80):
        m=np.concatenate([rng.multinomial(n,np.full(n,1/n),size=250) for n in lengths],axis=1)
        draws.append(m@arr/len(df))
    draws=np.concatenate(draws)
    ipa=100*draws[:,0]/draws[:,1]
    assert np.isfinite(ipa).all()
    for j,rr in enumerate(decision):
        rr['delta_pointwise_ci95']=interval(draws[:,2+j])
        rr['delta_gridwise_ci95']=interval(draws[:,2+j],6)
        rr['net_referrals_avoided_equivalent_per100']=rr['delta_per100']*(1-rr['threshold'])/rr['threshold']
    result={'n':len(df),'events3':int(df.case.sum()),'early_censored':int(df.w.eq(0).sum()),
            'max_weight':float(df.w.max()),'at_risk':int((df.time>=h).sum()),
            'ibs':[ibs.la,ibs.lb],'null_ibs':ibs['null'],'delta_ibs':ibs.lb-ibs.la,
            'delta_ipa_points':100*(ibs.la-ibs.lb)/ibs['null'],'ipa_ci95':interval(ipa),'ipa_family_ci95':interval(ipa,family),
            'family_size':family,'uno':[np.average(x,weights=lengths) for x in (unc_base,unc_extra)],
            'auc3':[np.average(x,weights=lengths) for x in (auc_base,auc_extra)],
            'decision':decision}
    if family==2:
        result['delta_uno_family_ci95']=interval(concordance_draws/len(df),2)
        result['valid_concordance_draws']=int(np.isfinite(concordance_draws).sum())
    return result,df


def ranked_groups(df, fraction=None, tertile=None):
    selected=np.zeros(len(df),bool)
    for _,sub in df.groupby('fold'):
        # Exact capacity within each validation batch. Fail if the cut splits a tie.
        order=sub.sort_values('risk',ascending=False,kind='stable')
        risk=order.risk.to_numpy()
        if fraction is None:
            blocks=np.array_split(np.arange(len(order)),3)
            ix=blocks[tertile]
        else:
            ix=np.arange(int(np.ceil(len(order)*fraction)))
        for pos in [ix[0],ix[-1]+1]:
            if 0<pos<len(risk) and risk[pos-1]==risk[pos]:
                raise ValueError('tied risks span a capacity boundary')
        selected[order.index[ix]]=True
    return selected


def km_draws(df,selected,counts,h):
    sub=df.loc[selected]
    t=sub.time.to_numpy()
    times=np.sort(sub.loc[sub.event.astype(bool)&(sub.time<=h),'time'].unique())
    if not len(times):
        return np.where((counts[:,selected]@(t>=h).astype(float))>0,0.,np.nan)
    risk=(t[:,None]>=times)
    event=sub.event.astype(bool).to_numpy()[:,None]&(t[:,None]==times)
    c=counts[:,selected]
    den=c@risk
    num=c@event
    hazards=np.divide(num,den,out=np.zeros_like(num,dtype=float),where=den>0)
    result=1-np.prod(1-hazards,axis=1)
    result[(c@(t>=h).astype(float)==0)&(result<1)]=np.nan
    return result


def enrichment(df):
    horizon=parent.GRID[-1]
    d=4*(norm.ppf(.975)+norm.ppf(.80))**2/np.log(.70)**2
    output={'illustrative_required_events_ceiling':int(np.ceil(d)),'scenarios':[],'tertiles':[]}
    for group,tab in [('trial_mix',df),('placebo',df[df.active==0])]:
        tab=tab.reset_index(drop=True)
        rng=np.random.default_rng(SEED+1)
        blocks=[v.index.to_numpy() for _,v in tab.groupby('fold')]
        counts=np.ones((4001,len(tab)),float)
        for ix in blocks:
            counts[1:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=4000)
        options=[(f,None) for f in [1.,.5,1/3,.25]]
        if group=='trial_mix': options += [(None,k) for k in range(3)]
        for f,k in options:
            rr={'group':group,'fraction':f,'tertile_descending':k+1 if k is not None else None}
            risks=[]
            reselected=[]
            for name,key in [('ref','ra'),('aug','rb')]:
                sub=tab.assign(risk=tab[key])
                sel=ranked_groups(sub,f,k)
                val=km_draws(tab,sel,counts,horizon)
                point=val[0]; draws=val[1:]
                km_t,km_s=kaplan_meier_estimator(tab.event[sel].astype(bool),tab.time[sel])
                np.testing.assert_allclose(point,1-step(km_t,km_s,[horizon])[0],atol=1e-12)
                rr[name]={'n':int(sel.sum()),'events3':int(tab.case[sel].sum()),'km3':point,
                          'km_ci95':interval(draws),'mean_predicted':float(tab[key][sel].mean()),
                          'screened_per_enrolled':len(tab)/sel.sum()}
                if group=='placebo' and point>0:
                    treated=1-(1-point)**.70
                    rr[name]['illustrative_randomized_n']=int(2*np.ceil(np.ceil(d)/(point+treated)))
                    rr[name]['illustrative_eligible_screened_n']=int(np.ceil(rr[name]['illustrative_randomized_n']*len(tab)/sel.sum()))
                risks.append(val)
                if f is not None and f!=1.:
                    # Reselect the exact quota in every resample; duplicated copies
                    # of a participant have the same outcome and prediction.
                    selected_counts = np.zeros_like(counts)
                    for ix in blocks:
                        order=ix[np.argsort(-sub.risk.to_numpy()[ix],kind='stable')]
                        freq=counts[:,order]
                        kmax=int(np.ceil(f*len(ix)))
                        selected_counts[:,order]=np.minimum(freq,np.maximum(0,kmax-(np.cumsum(freq,axis=1)-freq)))
                    rx=km_draws(tab,np.ones(len(tab),bool),selected_counts,horizon)
                    np.testing.assert_allclose(rx[0],point,atol=1e-12)
                    reselected.append(rx)
            diff=risks[1]-risks[0]
            rr['delta_km_percentage_points']=100*diff[0]
            rr['delta_km_pointwise_ci95']=interval(100*diff[1:])
            rr['valid_bootstrap']=int(np.isfinite(diff[1:]).sum())
            if reselected:
                dx=100*(reselected[1]-reselected[0])[1:]
                rr['reselected_delta_km_pointwise_ci95']=interval(dx)
                rr['reselected_delta_km_six_scenarios_ci95']=interval(dx,6)
            output['tertiles' if k is not None else 'scenarios'].append(rr)
    return output


def main():
    parent.setup(ROOT)
    bind(ROOT/'results/xyz_fusion_v2/private/contract.json')
    sup,job,unit=parent.SUP,parent.JOB,parent.UNIT
    frame=pd.read_parquet(bind(sup/'private_analysis_frame.parquet'))
    tau=pd.read_parquet(bind(sup/'private_tau_frame.parquet'))
    splits=read(job/'splits.json')
    mri,pet=[read(job/(k+'_ensemble_cells.json')) for k in ['mri','pet']]
    tc,tr=[[read(job/f'tau_{k}_o{i}_evaluation.json') for i in range(5)] for k in ['cox_ridge','rsf']]
    tm=[read(unit/f'tau_fold{i}_evaluation.json') for i in range(5)]
    spec=[('amyloid',mri,'clinical','clinical_amyloid',frame),
          ('mri_image',mri,'clinical_amyloid','clinical_mri_amyloid',frame),
          ('amyloid_image',pet,'clinical_mri_amyloid','clinical_mri_amyloid_pet',frame[frame.fbp_image_eligible.astype(bool)]),
          ('plasma',mri,'blood_clinical_amyloid','blood_clinical_amyloid_blood',frame[frame.blood_log_ptau217.notna()]),
          ('tau_cox',tc,'clinical_amyloid','clinical_amyloid_tau',tau),
          ('tau_forest',tr,'clinical_amyloid','clinical_amyloid_tau',tau),('tau_mri',tm,'base','plus_tau',tau)]
    results={}
    benchmark={}
    for k,c,a,b,t in spec:
        res,rows=paired(k,c,a,b,t,set(t.patient_hash),len(spec))
        if k in ('amyloid','mri_image'):
            benchmark[k]=rows
        results[k]=res
    prior=read(PRIOR/'results/tau_bootstrap.json')['models']
    for name,old in [('tau_cox','cox'),('tau_forest','rsf'),('tau_mri','mri')]:
        np.testing.assert_allclose(results[name]['delta_ibs'],prior[old]['delta_ibs'],atol=1e-12)
        np.testing.assert_allclose(np.diff(results[name]['uno'])[0],prior[old]['delta_uno'],atol=1e-12)
    replay=read(PRIOR/'results/table2_precision.json')['models']
    for name,track,a,b in [('amyloid','mri','clinical','clinical_amyloid'),('mri_image','mri','clinical_amyloid','clinical_mri_amyloid'),('amyloid_image','pet','clinical_mri_amyloid','clinical_mri_amyloid_pet'),('plasma','mri','blood_clinical_amyloid','blood_clinical_amyloid_blood')]:
        np.testing.assert_allclose(results[name]['ibs'],[replay[track+':'+arm]['ibs'] for arm in [a,b]],atol=1e-12)
        np.testing.assert_allclose(results[name]['null_ibs'],replay[track+':'+a]['null_ibs'],atol=1e-12)
    save('frozen_contrasts.json',results)
    ra,rm=benchmark['amyloid'],benchmark['mri_image']
    assert ra[['time','event','fold','null','lb']].equals(rm[['time','event','fold','null','la']].set_axis(['time','event','fold','null','lb'],axis=1))
    assert all(c['arms']['clinical']['subjects']==c['arms']['clinical_mri_amyloid']['subjects'] for c in mri)
    delta=(rm.la-rm.lb)-(ra.la-ra.lb)
    lens=rm.groupby('fold').size().to_list()
    rng=np.random.default_rng(SEED)
    contrast=np.stack([delta,rm['null']],axis=1)
    pairs=[]
    for _ in range(80):
        w=np.concatenate([rng.multinomial(n,np.full(n,1/n),250) for n in lens],axis=1)
        v=w@contrast
        pairs.extend(100*v[:,0]/v[:,1])
    save('empirical_benchmark.json',{'difference_of_ipa_increments_mri_minus_centiloid_points':100*delta.mean()/rm['null'].mean(),'conditional_ci95':interval(pairs),'n':len(rm),'label':'descriptive observed comparator, not a clinical margin'})
    enhanced=link_cfi(tau)
    panel,regions=link_volumes(frame)
    baseline=CLINICAL+['amyloid_centiloid']
    cfi_base=[x for x in baseline if x!='treatment_active']+['cfi']
    diagnostics={}
    for name,t,cols,adds in [('anatomy_panel',panel,baseline,regions),('screening_tau',enhanced,cfi_base,['tau_temporal'])]:
        cells,record=nested(t,{'ref':cols,'aug':cols+adds},splits)
        rec,df=paired(name,cells,'ref','aug',t,set(t.patient_hash),2)
        rec.update(features=cols,added_features=adds,fit_log=record)
        diagnostics[name]=rec
        if name=='screening_tau':
            save('research_enrichment.json',enrichment(df))
            rec['cfi_visit_days_before_landmark']=(t.landmark_days_t0-t.SVSTDTC_DAYS_T0).quantile([0,.5,1]).to_list()
    save('new_comparisons.json',diagnostics)
    for p in [__file__,HERE/'ANALYSIS_PLAN.md',PRIOR/'selected_analyses.py',ROOT/'scripts/xyz_fusion_v1/report.py',ROOT/'scripts/xyz_fusion_v1/statistics.py',ROOT/'scripts/xyz_fusion_v2/models.py',ROOT/'scripts/xyz_fusion_v1/pipeline.py']:
        bind(p)
    save('analysis_receipt.json',{'status':'EXECUTED_INTERNAL_POST_HOC','seed':SEED,'python':platform.python_version(),
         'numpy':np.__version__,'pandas':pd.__version__,'scikit_survival':sksurv.__version__,'grid':parent.GRID.tolist(),
         'ibs_draws':20000,'capacity_draws':4000,'files':{p.replace(str(ROOT),'PROJECT').replace(str(RAW),'A4_CLINICAL'):sha for p,sha in HASHES.items()},
         'outcome_data_sent_externally':False,'external_validation':False})
    print('Verified results:',{k:(v['n'],v['events3']) for k,v in (results|diagnostics).items()},flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
