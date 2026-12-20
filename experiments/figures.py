"""Scientific figures using measured tables only. Run after report and timing."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from experiments.study import OUT

FIG = OUT.parent/'figures'
INK, GREEN, RED, PALE, GOLD = '#132F44','#00776F','#BE4C36','#D9E3EA','#B17708'
NAMES = {'combined':'GF-AFM', 'sift':'SIFT', 'orb':'ORB', 'low_contrast':'Sensitive SIFT',
         'magsac':'SIFT + MAGSAC', 'sensitive_magsac':'Sensitive SIFT + MAGSAC',
         'original':'Original GF-AFM', 'parent':'Parent matcher', 'exhaustive':'Exhaustive',
         'proposal_mixed':'Four-term score', 'clahe':'CLAHE', 'gamma':'Gamma',
         'sharpen':'Sharpening', 'denoise':'Denoising'}
plt.rcParams.update({'font.size':11,'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':PALE,
                     'axes.spines.top':False,'axes.spines.right':False,'ytick.color':INK,
                     'xtick.color':INK,'axes.titlecolor':INK,'font.family':'DejaVu Sans'})


def finish(fig, name, title, note):
    fig.text(.035,.934,title,size=19,weight='bold')
    fig.text(.035,.036,note,size=10,color='#425D6B')
    fig.savefig(FIG/f'{name}.png',dpi=150,facecolor='white')
    plt.close(fig)


def performance():
    data = pd.read_csv(OUT/'test_summary.csv').query("condition=='degraded'").set_index('method')
    speed = pd.read_csv(OUT/'timing.csv').query('threads==1').set_index('method')
    names = ['combined','parent','original','exhaustive','proposal_mixed','sensitive_magsac',
             'magsac','low_contrast','sift','orb']
    fig,(left,right) = plt.subplots(1,2,figsize=(13,7),gridspec_kw={'width_ratios':[1.32,1]})
    fig.subplots_adjust(left=.215,right=.94,bottom=.17,top=.80,wspace=.24)
    y = np.arange(len(names))
    running = np.zeros(len(names))
    for field,color,label in [('success',GREEN,'Correct'),('wrong',RED,'Wrong'),('rejected',PALE,'Rejected')]:
        rates = data.loc[names,field].to_numpy()
        left.barh(y,rates,left=running,color=color,label=label,height=.68)
        running += rates
    left.set_yticks(y,[NAMES[k] for k in names])
    left.xaxis.set_major_formatter(PercentFormatter(1))
    left.set_xlim(0,1)
    left.legend(loc='lower left',bbox_to_anchor=(-.03,1.01),frameon=False,ncol=3,fontsize=10)
    left.set_xlabel('Balanced outcome rate')
    times = speed.loc[names,'mean_ms'].to_numpy()
    right.barh(y,times,color=[GREEN]+[INK]*(len(names)-1),height=.60)
    for i,t in enumerate(times):
        right.text(t+max(times)*.025,i,f'{t:,.0f}',va='center',fontsize=10)
    right.set_xlim(0,max(times)*1.23)
    right.set_yticks([])
    right.set_xlabel('Mean of per-input median times (ms)')
    right.set_title('Single-thread CPU time',loc='left',pad=13,weight='bold')
    for axis in (left,right):
        axis.invert_yaxis()
        axis.spines['left'].set_visible(False)
        axis.tick_params(axis='y',length=0,pad=10)
    finish(fig,'comparison','Registration outcomes and runtime on the reused benchmark',
           'SUIRD v1.0, 35 pairs. Each family and level has equal weight. Timing uses 15 inputs from different groups, three trials each.')


def severity():
    df = pd.read_csv(OUT/'test_level.csv')
    fig,axes = plt.subplots(1,4,figsize=(14,5.8),sharey=True)
    fig.subplots_adjust(left=.08,right=.97,top=.73,bottom=.20,wspace=.16)
    for ax,(family,title) in zip(axes,[('blur','Motion blur'),('darkness','Low light'),
                                      ('noise','Noise'),('combined','Combined')]):
        for name,color,marker in [('sift','#798992','^'),('sensitive_magsac',GOLD,'s'),
                                  ('exhaustive',INK,'x'),('combined',GREEN,'o')]:
            rows = df[(df.method==name)&(df.family==family)].sort_values('level')
            ax.plot(rows.level,rows.success,label=NAMES[name],color=color,marker=marker,
                    linewidth=2.3 if name=='combined' else 1.5,linestyle='--' if name=='exhaustive' else '-')
        ax.set_xticks(range(1,6))
        ax.set_xlabel('Severity')
        ax.set_title(title,loc='left',weight='bold')
        ax.set_ylim(-.04,1.04)
        ax.grid(axis='y',color=PALE)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.065,.90),
               frameon=False,ncol=4)
    finish(fig,'severity','How degradation changes registration success',
           'One degraded frame per pair. Success requires at least 90% of positive checkpoints within 5 px. Rejections count as failures.')


def differences():
    names = {'sift':'Standard SIFT','sensitive_magsac':'Sensitive SIFT + MAGSAC','exhaustive':'Exhaustive',
             'parent':'Parent matcher','original':'Original GF-AFM','fixed_order':'Fixed order',
             'no_merge':'No fusion','no_early_stop':'Always run five stages',
             'no_enhancement':'No enhancement','no_rejection':'No acceptance gate',
             'proposal_mixed':'Four-term score','alternate_estimator':'RANSAC'}
    fig,axes = plt.subplots(1,2,figsize=(13,7.6),sharey=True)
    fig.subplots_adjust(left=.23,right=.95,bottom=.16,top=.82,wspace=.17)
    for ax,split,title in zip(axes,['test','confirmation'],['35 reused pairs','10 new pairs']):
        df = pd.read_csv(OUT/f'{split}_contrasts.csv').query("metric=='success'").set_index('method')
        for i,name in enumerate(names):
            d,lo,hi = 100*df.loc[name,['delta','low','high']].astype(float)
            color = GREEN if lo>0 else RED if hi<0 else INK
            ax.plot([lo,hi],[i,i],lw=2,color=color)
            ax.scatter(d,i,s=38,color=color,zorder=3)
        ax.axvline(0,color='#81939D',ls='--',lw=1)
        ax.set_title(title,loc='left',weight='bold',pad=10)
        ax.set_yticks(range(len(names)),names.values())
        ax.set_xlabel('Success difference (percentage points)')
        ax.grid(axis='y',color='#EDF1F3')
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y',length=0,pad=10)
    axes[0].invert_yaxis()
    finish(fig,'differences','GF-AFM success minus each comparison method',
           'Points show paired differences. Lines show 95% scene-group bootstrap intervals. Component comparisons are exploratory.')


if __name__=='__main__':
    FIG.mkdir(exist_ok=True,parents=True)
    performance()
    severity()
    differences()
