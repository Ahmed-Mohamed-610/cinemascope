"""Export a real, data-driven evaluation exhibit, not an app mock-up."""
import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def render_evidence(ev, synthetic=False):
    bg='#101a2b';fg='#e4ecfa';accent='#e6bd74';soft='#92a8c6'
    fig=plt.figure(figsize=(12,7),facecolor=bg,dpi=140)
    fig.text(.065,.91,'CINEMASCOPE   /   MODEL VALIDATION',color=accent,fontsize=13,fontweight='bold')
    fig.text(.065,.82,'Rating prediction on unseen ratings',color=fg,fontsize=25,fontweight='bold')
    fig.text(.065,.76,f"{ev['train_count']:,} TRAIN RATINGS   ·   {ev['test_count']:,} HELD OUT   ·   {ev['users']:,} VIEWERS",color=soft,fontsize=12)
    ax=fig.add_axes([.23,.22,.67,.46]);ax.set_facecolor(bg)
    labels=[x['Model'] for x in ev['models']]; rmse=[x['RMSE'] for x in ev['models']]; mae=[x['MAE'] for x in ev['models']]; y=np.arange(len(labels)); h=.32
    ax.barh(y-h/2,rmse,height=h,color='#799ed4',label='RMSE');ax.barh(y+h/2,mae,height=h,color=accent,label='MAE')
    for i,v in enumerate(rmse):ax.text(v+.012,i-h/2,f'{v:.4f}',color=fg,va='center',fontsize=11,fontweight='bold')
    for i,v in enumerate(mae):ax.text(v+.012,i+h/2,f'{v:.4f}',color=fg,va='center',fontsize=11,fontweight='bold')
    ax.set_yticks(y,labels,color=fg,fontsize=11.4); ax.invert_yaxis();ax.set_xlim(0,1.25);ax.set_xlabel('Rating error (lower is better)',color=soft,fontsize=11,labelpad=9)
    ax.tick_params(axis='x',colors=soft);ax.tick_params(axis='y',length=0);ax.grid(axis='x',color='#25374f',alpha=.7);ax.set_axisbelow(True)
    for spine in ax.spines.values():spine.set_visible(False)
    handles,labels=ax.get_legend_handles_labels();fig.legend(handles,labels,loc='lower right',bbox_to_anchor=(.9,.72),frameon=False,labelcolor=fg,ncol=2)
    fig.text(.065,.10,'Per-viewer chronological ~80/20 holdout · Includes cold-item ratings · Fixed models without retuning.',color=soft,fontsize=10)
    fig.text(.065,.055,('Synthetic fixture evaluation, NOT real-data metrics.' if synthetic else 'Evaluation output from configured movie ratings.')+' Rating error is not recommendation precision.',color=soft,fontsize=9.5)
    buf=io.BytesIO();fig.savefig(buf,format='png',facecolor=bg);plt.close(fig);return buf.getvalue()
