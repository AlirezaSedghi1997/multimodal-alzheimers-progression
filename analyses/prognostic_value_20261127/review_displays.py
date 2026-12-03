"""Deterministic vector and raster displays from verified aggregate results."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
R=Path(__file__).resolve().parent;F=R/'figures';F.mkdir(exist_ok=True)
def load(p):return json.loads(p.read_text(encoding='utf8'))
KEYS=['amyloid','mri_image','anatomy_panel','amyloid_image','plasma','tau_cox','tau_forest','tau_mri','screening_tau']
LABELS=['Amyloid\nClinical reference','MRI features\nClinical + amyloid','Regional MRI\nClinical + amyloid','Amyloid-image features\nClinical + amyloid + MRI','Plasma p-tau217\nClinical + amyloid','Entorhinal tau (Cox)\nClinical + amyloid','Entorhinal tau (forest)\nClinical + amyloid','Entorhinal tau\nClinical + amyloid + MRI','Entorhinal tau\nCFI-based clinical + amyloid']
D={k:load(R/f'tables/review/{k}_performance.json') for k in KEYS}
OLD=load(R/'tables/frozen_contrasts.json')|load(R/'tables/new_comparisons.json');EN=load(R/'tables/research_enrichment.json')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':'black','axes.labelcolor':'black','axes.titlecolor':'black','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
BLUE='#24566b';ORANGE='#9a5620'
def save(fig,name):
    for ext in ('svg','pdf','png','tiff'):
        fig.savefig(F/f'{name}.{ext}',dpi=600 if ext=='tiff' else 210,bbox_inches='tight',facecolor='white',**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {}))
    plt.close(fig)
def box(ax,x,y,text,w=.80,h=.08,size=8.8):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=.012',facecolor='white',edgecolor='.3',lw=.8,transform=ax.transAxes))
    ax.text(x,y,text,ha='center',va='center',fontsize=size,transform=ax.transAxes)
def arrow(ax,x,y,xx,yy):ax.annotate('',(xx,yy),(x,y),xycoords='axes fraction',arrowprops={'arrowstyle':'->','color':'.2','lw':.9})
def figures():
    fig,axs=plt.subplots(1,2,figsize=(8.3,5.5));fig.subplots_adjust(wspace=.12,left=.01,right=.99,top=.93,bottom=.02)
    for ax in axs:ax.axis('off')
    a,b=axs;a.set_title('A  Participants and overlapping subsets',loc='left',fontsize=10)
    for y,t in [(.91,'A4 source cohort\nn = 1,169'),(.72,'Qualifying follow-up\nn = 1,106'),(.50,'Dated linkage and baseline eligibility\nn = 1,080'),(.28,'MRI analysis: n = 1,059\n104 events by 3 years; 239 in full follow-up')]:box(a,.5,y,t,h=.10,size=8.6)
    for y,yy in [(.86,.77),(.67,.55),(.45,.33)]:arrow(a,.5,y,.5,yy)
    for y,t in [(.81,'63: no qualifying follow-up'),(.61,'20: linkage; 3: baseline CDR;\n1: no later visit; 2: scan timing'),(.39,'21: MRI quality checks')]:a.text(.52,y,t,va='center',fontsize=7.4,transform=a.transAxes)
    box(a,.5,.09,'Volumes 1,053 | Plasma 696\nAmyloid images 544 | Entorhinal tau 358',h=.13,size=8.5);arrow(a,.5,.23,.5,.16)
    b.set_title('B  One outer fold: no participant overlap',loc='left',fontsize=10)
    box(b,.5,.90,'Five outer folds; held-out test n = 211–212',h=.10,size=8.6)
    arrow(b,.5,.85,.5,.78);box(b,.5,.71,'Outer training n = 847–848\nThree component splits × three seeds',h=.13)
    box(b,.26,.49,'Expert pool\nn = 564–566\n80:20 selection\nthen full-pool refit',w=.43,h=.23,size=8.2)
    box(b,.75,.49,'Disjoint head pool\nn = 282–283\nLocked expert\nthen ridge-Cox head',w=.43,h=.23,size=8.2)
    arrow(b,.38,.64,.26,.61);arrow(b,.65,.64,.75,.61);arrow(b,.49,.49,.52,.49)
    box(b,.5,.24,'Keep each expert with its own head\nAverage nine held-out survival curves',h=.13,size=8.7);arrow(b,.75,.37,.55,.31)
    b.text(.5,.075,'Schematic counts shown for MRI.\nTest outcomes do not enter fitting or tuning.\nHistorical development remains post hoc.',ha='center',fontsize=8.4,transform=b.transAxes)
    save(fig,'Figure_1')
    fig,axs=plt.subplots(1,2,figsize=(8.6,6.6),sharey=True);fig.subplots_adjust(left=.35,right=.98,wspace=.18,bottom=.14,top=.92)
    for a,metric,title in zip(axs,['ipa','uno'],['A  Probability accuracy','B  Risk ranking']):
        for y,k in enumerate(KEYS):
            p=D[k]['delta_ipa_points' if metric=='ipa' else 'delta_uno'];intervals=D[k]['delta_'+metric+'_intervals'];lo,hi=intervals['18'];a.plot([lo,hi],[y,y],color='.70',lw=3.7,solid_capstyle='butt')
            lo,hi=intervals['9'];a.errorbar(p,y,xerr=[[p-lo],[hi-p]],fmt='o',color=BLUE,ms=4,capsize=2.5,lw=1.2)
        a.axvline(0,c='.35',ls='--',lw=.8);a.set_title(title,loc='left',fontsize=10);a.grid(axis='x',alpha=.14)
    axs[0].set_yticks(range(9),LABELS,fontsize=8.3);axs[0].invert_yaxis();axs[0].set_xlabel('Change in IPA (percentage points)');axs[1].set_xlabel('Change in Uno concordance')
    fig.text(.36,.025,'Each label names the added measure, then its reference.\nBlue: nine comparisons; grey: eighteen across both metrics.\nPositive values favor addition. Conditional intervals; no retraining.',fontsize=8.0)
    save(fig,'Figure_2')
    fig,axs=plt.subplots(2,2,figsize=(8.1,6.8));fig.subplots_adjust(left=.08,right=.97,bottom=.08,top=.95,wspace=.25,hspace=.35)
    for ax,(key,title) in zip(axs.flat,[('mri_image','A  Learned MRI; n = 1,059'),('anatomy_panel','B  Regional MRI; n = 1,053'),('tau_cox','C  Tabular entorhinal tau; n = 358'),('screening_tau','D  Treatment-blind tau; n = 358')]):
        maximum=0;max_observed=0
        for arm,col,style in [('reference',BLUE,'-'),('augmented',ORANGE,'--')]:
            d=load(R/f'tables/review/{key}_{arm}_calibration.json');c=d['curve'];x=np.array(c['risk'])*100;maximum=max(maximum,max(x));max_observed=max(max_observed,max(c['high'])*100);ax.plot(x,100*np.array(c['observed']),style,c=col,label=arm.capitalize());ax.fill_between(x,100*np.array(c['low']),100*np.array(c['high']),color=col,alpha=.10)
            for r in d['bins']:ax.plot(100*r['mean_risk'],100*r['observed'],'o' if arm=='reference' else '^',ms=3.5,c=col)
        upper=min(100,int(np.ceil(maximum/10))*10);ax.plot([0,upper],[0,upper],':',c='.3',lw=.9);ax.set_xlim(0,upper);ax.set_ylim(0,min(100,int(np.ceil(max_observed/10))*10));ax.set_title(title,loc='left',fontsize=9.5);ax.set_xlabel('Predicted 3-year risk (%)');ax.set_ylabel('Observed risk (%)');ax.legend(frameon=False,fontsize=7.7,loc='upper left')
        ins=ax.inset_axes([.57,.07,.38,.21]);ins.spines[['top','right']].set_visible(False)
        for arm,col in [('reference',BLUE),('augmented',ORANGE)]:
            d=load(R/f'tables/review/{key}_{arm}_calibration.json');h=d['histogram'];ins.stairs(h['counts'],np.array(h['edges'])*100,color=col,lw=.9)
        ins.set_xlim(0,100);ins.set_xticks([0,50,100]);ins.tick_params(labelsize=6);ins.set_title('Full risk distribution',fontsize=6.6)
    save(fig,'Figure_3')
    fig,axs=plt.subplots(2,2,figsize=(8.2,6.3));fig.subplots_adjust(left=.09,right=.98,bottom=.10,top=.94,hspace=.40,wspace=.25)
    rows=OLD['screening_tau']['decision'];x=np.array([r['threshold'] for r in rows])*100
    for fld,label,col,sty in [('ref_per100','Reference',BLUE,'o-'),('aug_per100','Reference + tau',ORANGE,'s--'),('all_per100','Invite all','.45',':'),('none_per100','Invite none','.2','-.')]:axs[0,0].plot(x,[r[fld] for r in rows],sty,color=col,label=label,ms=3)
    axs[0,0].legend(frameon=False,fontsize=8);axs[0,0].set_ylabel('Net benefit per 100')
    vals=np.array([r['delta_per100'] for r in rows]);ci=np.array([r['delta_gridwise_ci95'] for r in rows]);axs[0,1].errorbar(x,vals,yerr=[vals-ci[:,0],ci[:,1]-vals],fmt='o',color=ORANGE,capsize=3);axs[0,1].axhline(0,c='.4',lw=.8,ls='--');axs[0,1].set_ylabel('Tau minus reference per 100')
    for a,t in zip(axs[0],['A  Research-invitation decision curves','B  Six-threshold-adjusted increment']):a.set_title(t,fontsize=9,loc='left');a.set_xlabel('Risk threshold (%)');a.set_xticks(x)
    for a,group,title in [(axs[1,0],'trial_mix','C  Equal-capacity yield: trial mix'),(axs[1,1],'placebo','D  Equal-capacity yield: placebo')]:
        rr=[s for s in EN['scenarios'] if s['group']==group and s['fraction']!=1];rr.sort(key=lambda z:-z['fraction'])
        for j,s in enumerate(rr):
            p=s['delta_km_percentage_points'];lo,hi=s['reselected_delta_km_six_scenarios_ci95'];a.plot([j,j],[lo,hi],color='.7',lw=4)
            lo,hi=s['reselected_delta_km_pointwise_ci95'];a.errorbar(j,p,yerr=[[p-lo],[hi-p]],color=BLUE,fmt='o',capsize=3)
        a.axhline(0,c='.4',ls='--',lw=.8);a.set_xticks(range(3),['Half','One third','One quarter']);a.set_ylabel('Δ selected risk (percentage points)');a.set_title(title,loc='left',fontsize=9);a.set_xlabel('Available invitation capacity')
    save(fig,'Figure_4')
    graphical_abstract()
    fig,axs=plt.subplots(1,2,figsize=(8,3.6));fig.subplots_adjust(left=.08,right=.98,bottom=.16,top=.86,wspace=.25)
    for ax,arm,col in zip(axs,['ref','aug'],[BLUE,ORANGE]):
        rr=[s[arm] for s in EN['tertiles']];p=np.array([s['km3'] for s in rr])*100;ci=np.array([s['km_ci95'] for s in rr])*100
        ax.errorbar(range(3),p,yerr=[p-ci[:,0],ci[:,1]-p],fmt='o',color=col,capsize=3);ax.set_xticks(range(3),['High','Middle','Low']);ax.set_ylim(0,45);ax.set_ylabel('Observed 3-year risk (%)');ax.set_title('Reference' if arm=='ref' else 'Reference + tau',loc='left',fontsize=10);ax.set_xlabel('Within-fold predicted-risk tertile')
    save(fig,'Figure_S1')

def graphical_abstract():
    from graphical_abstract_design import build
    save(build(),'Graphical_abstract')
if __name__=='__main__':figures()
