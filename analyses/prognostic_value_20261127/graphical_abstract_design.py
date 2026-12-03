"""Editable graphical abstract from aggregate results; no synthetic medical imagery."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Ellipse, Rectangle

R = Path(__file__).resolve().parent
NAVY, BLUE, TEAL, AMBER = '#162C46', '#3267BF', '#087F8C', '#A9620C'
MUTED, LINE = '#546579', '#9BAFC3'


def build():
    mri = json.loads((R/'tables/review/mri_image_performance.json').read_text())
    tau = json.loads((R/'tables/review/screening_tau_performance.json').read_text())
    assert mri['n'] == 1059 and tau['n'] == 358
    fig, ax = plt.subplots(figsize=(8.8, 6.0))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    plt.rcParams.update({'pdf.fonttype':42, 'svg.fonttype':'none'})
    ax.add_patch(Rectangle((0,0),1,1,facecolor='#F5F8FC',edgecolor='none'))

    def label(x,y,t,size=10,color=NAVY,weight='normal',ha='center',va='center'):
        return ax.text(x,y,t,ha=ha,va=va,fontsize=size,color=color,weight=weight,
                       fontfamily='DejaVu Sans',linespacing=1.28,zorder=10)

    def card(x,y,w,h,tint='#FFFFFF',edge='#DFE7EF'):
        ax.add_patch(FancyBboxPatch((x+.002,y-.003),w,h,boxstyle='round,pad=.009,rounding_size=.014',
                                   facecolor='#E8EEF5',edgecolor='none',zorder=1))
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.009,rounding_size=.014',
                                   facecolor=tint,edgecolor=edge,lw=.8,zorder=2))

    def arrow(a,b,color=LINE,lw=1.4):
        ax.annotate('',b,a,arrowprops={'arrowstyle':'-|>','color':color,'lw':lw,
                                     'mutation_scale':11,'shrinkA':0,'shrinkB':0},zorder=3)

    label(.5,.968,"MRI and tau PET in preclinical Alzheimer’s disease",15.5,weight='bold')
    label(.5,.923,'What does another measurement add to risk prediction?',11,color=MUTED)
    stages=[(.035,'01','A4 COHORT','1,059 participants\nAmyloid-positive\nCognitively unimpaired'),
            (.365,'02','ADDED MEASUREMENTS','Clinical assessment + amyloid\nThen add MRI\nor a biomarker'),
            (.695,'03','MATCHED COMPARISONS','Same people and folds\nConfirmed progression\nby 3 years')]
    for x,num,title,body in stages:
        card(x,.672,.27,.188)
        ax.add_patch(Circle((x+.028,.827),.014,color=TEAL,zorder=4))
        label(x+.028,.827,num,7,color='white',weight='bold')
        label(x+.052,.827,title,8.5,color=TEAL,weight='bold',ha='left')
        label(x+.135,.742,body,9.3)
    arrow((.317,.765),(.351,.765),TEAL);arrow((.647,.765),(.681,.765),TEAL)
    label(.5,.634,'Three checks of added value',10.8,weight='bold')
    ax.plot([.83,.83,.17],[.661,.602,.602],color=LINE,lw=1.3,zorder=1)
    for x in (.17,.5,.83):arrow((x,.602),(x,.565))

    for x,c,tint in [(.035,BLUE,'#EDF3FF'),(.365,TEAL,'#EAF7F6'),(.695,AMBER,'#FFF5E7')]:
        card(x,.23,.27,.32,tint,edge=c)
    # Conceptual icons, not measured anatomical locations or clinical images.
    for radius in (.020,.011):
        ax.add_patch(Ellipse((.17,.515),radius*2,radius*2*8.8/6,fill=False,edgecolor=BLUE,lw=1.4,zorder=5))
    ax.add_patch(Circle((.17,.515),.0035,color=BLUE,zorder=5))
    for dx,h in [(-.022,.016),(-.003,.027),(.016,.039)]:
        ax.add_patch(Rectangle((.5+dx,.494),.011,h,facecolor=TEAL,edgecolor='none',zorder=5))
    ax.add_patch(FancyBboxPatch((.805,.493),.05,.043,boxstyle='round,pad=.002',facecolor='none',edgecolor=AMBER,lw=1.4,zorder=5))
    ax.plot([.805,.83,.855],[.532,.510,.532],color=AMBER,lw=1.2,zorder=5)
    label(.17,.469,'Probability accuracy',10.1,color=BLUE,weight='bold')
    label(.5,.469,'Risk ranking',10.4,color=TEAL,weight='bold')
    label(.83,.469,'Research invitations',10.1,color=AMBER,weight='bold')
    label(.17,.419,'Learned MRI',10)
    val=f"{mri['delta_ipa_points']:+.2f}".replace('-','−')
    lo,hi=mri['delta_ipa_intervals']['9']
    label(.17,.365,val,23,color=BLUE,weight='bold')
    label(.17,.319,'ΔIPA points',9.4,color=MUTED)
    label(.17,.281,f'({lo:+.2f} to {hi:+.2f})'.replace('-','−'),9.6)
    label(.17,.247,'Little gain in the tested pipeline',8.2,color=MUTED)
    label(.5,.419,'Entorhinal tau',10)
    label(.5,.364,f"{tau['uno'][0]:.3f} → {tau['uno'][1]:.3f}*",15.3,color=TEAL,weight='bold')
    label(.5,.319,'Concordance · n = 358',9.4,color=MUTED)
    label(.5,.268,'Model-dependent\nranking information',9.5)
    label(.83,.419,'Higher event yield',10)
    label(.83,.365,'Not established',12.4,color=AMBER,weight='bold')
    label(.83,.296,'at equal follow-up\ncapacity',10,color=MUTED)

    for x in (.17,.5,.83):ax.plot([x,x],[.219,.19],color=LINE,lw=1.3,zorder=1)
    ax.plot([.17,.83],[.19,.19],color=LINE,lw=1.3,zorder=1)
    arrow((.5,.19),(.5,.159))
    ax.add_patch(FancyBboxPatch((.035,.089),.93,.061,boxstyle='round,pad=.008,rounding_size=.012',facecolor=NAVY,edgecolor='none'))
    label(.5,.12,'Better risk ranking did not establish better decision value.',11,color='white',weight='bold')
    label(.5,.051,'*Reference included subjective concerns; broader correction weakened tau evidence.',7.8,color=MUTED)
    label(.5,.026,'Conditional intervals. Post-hoc internal evidence; not a clinical recommendation.',8.1,color=MUTED)
    return fig


if __name__=='__main__':
    from review_displays import save
    save(build(),'Graphical_abstract')
