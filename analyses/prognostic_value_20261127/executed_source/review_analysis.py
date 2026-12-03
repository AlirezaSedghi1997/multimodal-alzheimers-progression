"""Reporting-only re-evaluation of fixed A4 prediction contrasts; no CNN training."""
import json,sys,hashlib,warnings,platform
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import logit,expit
from threadpoolctl import threadpool_limits
import analysis as a
from sksurv.metrics import concordance_index_ipcw
R=Path(__file__).resolve().parent
O=R/'tables/review';O.mkdir(exist_ok=True,parents=True)
P=R/'private';P.mkdir(exist_ok=True)
SEED=20261127;B=20000;CB=2000
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    def conv(v):
        if isinstance(v,np.ndarray):return conv(v.tolist())
        if isinstance(v,np.generic):return conv(v.item())
        if isinstance(v,float) and not np.isfinite(v):return None
        if isinstance(v,dict):return {str(k):conv(z) for k,z in v.items()}
        if isinstance(v,(list,tuple)):return [conv(z) for z in v]
        return v
    p=Path(p);tmp=p.with_suffix('.partial');tmp.write_text(json.dumps(conv(x),indent=2,allow_nan=False),encoding='utf8');tmp.replace(p)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def intervals(v):return {str(k):a.interval(v,k) for k in (1,9,18)}
def descriptive(frame,tau):
    sets={'full':frame,'pet':frame[frame.fbp_image_eligible.astype(bool)],'plasma':frame[frame.blood_log_ptau217.notna()],'tau':tau}
    out={};comp={}
    cont=['age','education_years','baseline_pacc_raw','baseline_mmscore','amyloid_centiloid']
    binary=['sex_binary','apoe4_carrier','treatment_active']
    for name,d in sets.items():
        n=len(d);out[name]={'n':n,'events3':int((d.event.astype(bool)&d.time_days.le(a.parent.GRID[-1])).sum()),'events_full':int(d.event.sum()),'continuous':{},'binary':{}}
        for c in cont:out[name]['continuous'][c]={'mean':d[c].mean(),'sd':d[c].std(),'n':int(d[c].notna().sum())}
        for c in binary:out[name]['binary'][c]={'ones':int(d[c].sum()),'n':int(d[c].notna().sum())}
        if name=='full':continue
        other=frame[~frame.patient_hash.isin(d.patient_hash)];comp[name]={'included':len(d),'not_in_subset':len(other),'smd':{}}
        for c in cont:
            scale=np.sqrt((d[c].var()+other[c].var())/2);comp[name]['smd'][c]=(d[c].mean()-other[c].mean())/scale
        for c in binary:
            p,q=d[c].mean(),other[c].mean();comp[name]['smd'][c]=(p-q)/np.sqrt((p*(1-p)+q*(1-q))/2)
    write(O/'baseline.json',out);write(O/'selection.json',comp)
def perf(cells,lo,hi,key,old):
    rec=[];lengths=[len(c['arms'][lo]['subjects']) for c in cells];n=sum(lengths)
    samples=np.zeros((B,5));point=np.zeros(5);valid=np.ones(B,bool)
    rng=np.random.default_rng(SEED);fail={}
    for f,c in enumerate(cells):
        av,bv=c['arms'][lo],c['arms'][hi]
        for field in ('subjects','event','time','censor_train'):assert av[field]==bv[field],(key,field)
        la,nul,ra,y,w,tr,te=a.arm_arrays(av);lb,_,rb,*_=a.arm_arrays(bv)
        ma,den=a.parent.concordance_matrices(tr,te,ra,a.parent.GRID[-1]);mb,db=a.parent.concordance_matrices(tr,te,rb,a.parent.GRID[-1]);np.testing.assert_array_equal(den,db)
        local=np.empty((B,5));v=np.column_stack((la,lb,nul))
        for start in range(0,B,250):
            ct=rng.multinomial(len(te),np.full(len(te),1/len(te)),250).astype(float)
            ca=a.parent.ratio_quadratic(ct,ma,den);cb=a.parent.ratio_quadratic(ct,mb,den)
            local[start:start+250,:3]=ct@v/n
            local[start:start+250,3]=ca*len(te)/n;local[start:start+250,4]=cb*len(te)/n
            if start==0:
                for k in range(3):
                    idx=np.repeat(np.arange(len(te)),ct[k].astype(int))
                    try:np.testing.assert_allclose(ca[k],concordance_index_ipcw(tr,te[idx],ra[idx],tau=a.parent.GRID[-1])[0],atol=1e-12)
                    except ValueError:assert np.isnan(ca[k])
        fail[f]=int((~np.isfinite(local[:,3:]).all(axis=1)).sum());samples+=local;valid&=np.isfinite(local).all(axis=1)
        cc=[concordance_index_ipcw(tr,te,r,tau=a.parent.GRID[-1])[0] for r in (ra,rb)]
        point+=np.r_[v.mean(axis=0),cc]*len(te)/n
        rec.append({'fold':f+1,'n':len(te),'events3':int(y.sum()),'events_full':int(te['event'].sum()),'train_n':len(tr),'train_events_full':int(tr['event'].sum())})
    np.testing.assert_allclose(point[:2],old['ibs'],atol=1e-12);np.testing.assert_allclose(point[3:],old['uno'],atol=1e-12)
    out={'n':n,'events3':sum(v['events3'] for v in rec),'folds':rec,'ibs':point[:2],'uno':point[3:],'null_ibs':point[2],
      'delta_ibs':point[1]-point[0],'delta_uno':point[4]-point[3],'delta_ipa_points':100*(point[0]-point[1])/point[2],
      'delta_ibs_intervals':intervals(samples[:,1]-samples[:,0]),'delta_uno_intervals':intervals(samples[:,4]-samples[:,3]),
      'delta_ipa_intervals':intervals(100*(samples[:,0]-samples[:,1])/samples[:,2]),
      'valid_ibs_draws':B,'valid_uno_draws':int(valid.sum()),'undefined_uno_by_fold':fail,'seed':SEED,
      'ibs_ci95':[a.interval(samples[:,j]) for j in (0,1)],'uno_ci95':[a.interval(samples[:,j]) for j in (3,4)]}
    np.testing.assert_allclose(out['delta_ipa_points'],old['delta_ipa_points'],atol=1e-9)
    write(O/(key+'_performance.json'),out);return out
def cal(cells,arm,key):
    aa=[a.parent.calibration_arrays(c['arms'][arm]) for c in cells];lens=[len(z[0]) for z in aa]
    r,y,w=[np.concatenate([z[i] for z in aa]) for i in range(3)];lg=logit(r)
    pars=a.parent.logistic_calibration(lg,y,w);citl=a.parent.logistic_calibration(lg,y,w,True)
    assert pars is not None and citl is not None
    import statsmodels.api as sm
    fitted=sm.GLM(y,np.c_[np.ones(len(y)),lg],family=sm.families.Binomial(),freq_weights=w).fit()
    np.testing.assert_allclose(pars,fitted.params,atol=1e-7)
    order=np.argsort(r,kind='stable');bins=np.array_split(order,3);grid=np.linspace(*np.quantile(r[w>0],[.025,.975]),61)
    gen=np.random.default_rng(SEED+21);bst=[];obs=[];cur=[]
    for i in range(CB):
        ct=np.concatenate([gen.multinomial(n,np.full(n,1/n)) for n in lens]);ww=ct*w
        fit=a.parent.logistic_calibration(lg,y,ww);offset=a.parent.logistic_calibration(lg,y,ww,True)
        if fit is None or offset is None:continue
        bst.append([*fit,offset[0],(ww@y)/(ww@r)]);cur.append(expit(fit[0]+fit[1]*logit(grid)))
        obs.append([np.sum(ww[ix]*y[ix])/ww[ix].sum() if ww[ix].sum()>0 else np.nan for ix in bins])
    bs=np.array(bst);obs=np.array(obs);cur=np.array(cur)
    folds=[]
    for f,(rr,yy,ww,te) in enumerate(aa):
        pp=a.parent.logistic_calibration(logit(rr),yy,ww);cc=a.parent.logistic_calibration(logit(rr),yy,ww,True)
        folds.append({'fold':f+1,'n':len(rr),'events3':int(yy.sum()),'joint_intercept_slope':pp,'citl':cc[0] if cc else None,'oe':float(ww@yy/(ww@rr))})
    binned=[{'n':len(ix),'mean_risk':np.average(r[ix],weights=w[ix]),'observed':np.average(y[ix],weights=w[ix]),'observed_ci95':a.interval(obs[:,j])} for j,ix in enumerate(bins)]
    out={'n':len(r),'joint_intercept':pars[0],'slope':pars[1],'citl':citl[0],'oe':float(w@y/(w@r)),
       'ci95':{name:a.interval(bs[:,i]) for i,name in enumerate(['joint_intercept','slope','citl','oe'])},'valid_bootstrap':len(bst),'requested_bootstrap':CB,
       'folds':folds,'bins':binned,'curve':{'risk':grid,'observed':expit(pars[0]+pars[1]*logit(grid)),'low':np.quantile(cur,.025,axis=0),'high':np.quantile(cur,.975,axis=0)},
       'histogram':{'edges':np.linspace(0,1,21),'counts':np.histogram(r,bins=np.linspace(0,1,21))[0]},'not_recalibrated_for_evaluation':True}
    write(O/(key+'_calibration.json'),out)
def main():
    a.parent.setup(a.ROOT);sup,job,unit=a.parent.SUP,a.parent.JOB,a.parent.UNIT
    frame=pd.read_parquet(a.bind(sup/'private_analysis_frame.parquet'));tau=pd.read_parquet(a.bind(sup/'private_tau_frame.parquet'))
    splits=a.read(job/'splits.json');mri,pet=[a.read(job/(k+'_ensemble_cells.json')) for k in ['mri','pet']]
    tc,tr=[[a.read(job/f'tau_{k}_o{i}_evaluation.json') for i in range(5)] for k in ['cox_ridge','rsf']];tm=[a.read(unit/f'tau_fold{i}_evaluation.json') for i in range(5)]
    descriptive(frame,tau)
    specs=[('amyloid',mri,'clinical','clinical_amyloid'),('mri_image',mri,'clinical_amyloid','clinical_mri_amyloid'),('amyloid_image',pet,'clinical_mri_amyloid','clinical_mri_amyloid_pet'),('plasma',mri,'blood_clinical_amyloid','blood_clinical_amyloid_blood'),('tau_cox',tc,'clinical_amyloid','clinical_amyloid_tau'),('tau_forest',tr,'clinical_amyloid','clinical_amyloid_tau'),('tau_mri',tm,'base','plus_tau')]
    base=a.CLINICAL+['amyloid_centiloid'];enhanced=a.link_cfi(tau);panel,regions=a.link_volumes(frame)
    orig=read(R/'tables/frozen_contrasts.json')|read(R/'tables/new_comparisons.json')
    for name,ff,cols,added in [('anatomy_panel',panel,base,regions),('screening_tau',enhanced,[c for c in base if c!='treatment_active']+['cfi'],['tau_temporal'])]:
        path=P/(name+'_replayed_cells.json')
        if path.exists():cells=read(path)['cells']
        else:
            print('Reconstructing unchanged tabular predictions',name,flush=True);cells,record=a.nested(ff,{'ref':cols,'aug':cols+added},splits);write(path,{'cells':cells,'fit_log':record})
        specs.append((name,cells,'ref','aug'))
    for key,cells,b,ex in specs:
        if not (O/(key+'_performance.json')).exists():perf(cells,b,ex,key,orig[key])
        for name,arm in [('reference',b),('augmented',ex)]:
            if not (O/(key+'_'+name+'_calibration.json')).exists():cal(cells,arm,key+'_'+name)
        print('COMMITTED',key,flush=True)
    # Inspect changes around the fixed-capacity boundary, without fitting or reselecting anything.
    key,cells,b,ex=specs[-1];r=[]
    for f,c in enumerate(cells):
        ar,br=c['arms'][b],c['arms'][ex];n=len(ar['subjects']);nsel=int(np.ceil(n*.5));ra=1-np.array(ar['curves'])[:,-1];rb=1-np.array(br['curves'])[:,-1]
        sa=np.zeros(n,bool);sb=sa.copy();sa[np.argsort(-ra,kind='stable')[:nsel]]=True;sb[np.argsort(-rb,kind='stable')[:nsel]]=True
        e=np.array(ar['event'],bool)&(np.array(ar['time'])<=a.parent.GRID[-1]);r.append({'fold':f+1,'selected_each':nsel,'selected_both':int((sa&sb).sum()),'only_reference':int((sa&~sb).sum()),'only_tau':int((sb&~sa).sum()),'events_both':int((e&sa&sb).sum()),'events_reference_only':int((e&sa&~sb).sum()),'events_tau_only':int((e&sb&~sa).sum())})
    write(O/'capacity_overlap.json',{'folds':r,'totals':{k:sum(v[k] for v in r) for k in r[0] if k!='fold'}})
    write(O/'receipt.json',{'status':'POST_HOC_REPORTING_REEVALUATION_COMPLETED','families':[1,9,18],'performance_draws':B,'calibration_draws':CB,'seed':SEED,'python':platform.python_version(),'no_cnn_training':True,'aggregate_replay_checks':'original IBS, Uno C, IPA for every contrast within 1e-9','script_sha256':sha(__file__),'inputs':a.HASHES,'full_development_uncertainty_not_estimated':True})
if __name__=='__main__':
    with threadpool_limits(limits=3):main()
