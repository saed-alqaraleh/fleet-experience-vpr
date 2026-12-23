"""Generate the numerical overview from the preserved replay records."""
from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
ROOT=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=ROOT/'outputs/replay.png');args=ap.parse_args()
    control=pd.read_csv(ROOT/'results/verification/P36_control_per_drive.csv')
    a=pd.read_csv(ROOT/'results/core/D3_replay_summary.csv')
    ds=['hog','resnet101'];names=['HOG','ResNet-101']; colors=['#326B85','#E69F40']
    fig,axes=plt.subplots(1,2,figsize=(11.2,4.6),layout='constrained')
    for i,(d,name) in enumerate(zip(ds,names)):
        g=control[control.descriptor==d]; y=[100*g.recall_anchor_only.mean(),100*g.recall_anchor_plus_1_recent.mean()]
        for j,v in enumerate(y):
            axes[0].bar(i*3+j,v,color=colors[j],width=.8);axes[0].text(i*3+j,v+2,f'{v:.2f}%',ha='center',fontsize=10)
        b=a[(a.descriptor==d)&(a.rule=='L4')&(a.cohort=='primary_4_12')].set_index('policy')
        for j,pol in enumerate(['M1','M1-C2-R-age']):
            v=b.loc[pol,'total_wall_s'];axes[1].bar(i*3+j,v,color=colors[j],width=.8);axes[1].text(i*3+j,v+8,f'{v:.1f}',ha='center',fontsize=10)
    for ax,title,ylab,lim in zip(axes,['Verification with fixed positions','Chronological matching computation'],['Recall at 99% empirical precision (%)','Cumulative matching time (s)'],[110,390]):
        ax.set_title(title,weight='bold',fontsize=12);ax.set_ylabel(ylab);ax.set_xticks([.5,3.5],names);ax.set_ylim(0,lim);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].legend(handles=[Patch(color=colors[0],label='April anchor'),Patch(color=colors[1],label='Anchor + recent witness')],loc='upper left',frameon=False,fontsize=9)
    axes[1].legend(handles=[Patch(color=colors[0],label='Retain all'),Patch(color=colors[1],label='Two-drive store')],loc='upper left',frameon=False,fontsize=9)
    args.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(args.output,dpi=180,bbox_inches='tight')
if __name__=='__main__':main()
