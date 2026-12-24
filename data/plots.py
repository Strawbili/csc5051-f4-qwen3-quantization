"""Regenerate the vector plots from results.json, independently of the TeX build."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np

BASE=Path(__file__).resolve().parent
D=json.loads((BASE/'results.json').read_text())
OUT=BASE.parent/'figures'
OUT.mkdir(exist_ok=True)
ink='#1c2c40'
gray='#50667b'
grid='#d8e0e7'
bf='#315e97'
gpt='#08766c'
awq='#c45617'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'text.color':ink,'axes.labelcolor':ink,
                     'xtick.color':gray,'ytick.color':gray,'axes.edgecolor':grid,'axes.linewidth':.55,
                     'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,
                     'ytick.major.size':0,'xtick.labelsize':7,'ytick.labelsize':7.2})
def save(fig,name):
    fig.canvas.draw()
    bb=fig.bbox
    for el in fig.findobj(matplotlib.text.Text):
        if el.get_visible() and el.get_text():
            box=el.get_window_extent(fig.canvas.get_renderer())
            if box.width and box.height:
                assert box.x0>=-.6 and box.x1<bb.width+1 and box.y0>=-.6 and box.y1<bb.height+1,(name,el.get_text(),box)
    fig.savefig(OUT/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)

def title(ax,label):
    ax.set_title(label,fontsize=8.1,pad=5,color=ink,fontweight='bold')
def bars():
    fig,axes=plt.subplots(1,2,figsize=(5.5,2.14))
    fig.subplots_adjust(left=.162,right=.992,top=.747,bottom=.121,wspace=.095)
    names=D['workloads']
    y=np.arange(len(names))[::-1]
    for index,(ax,metric,label) in enumerate(zip(axes,['allocated_pct','throughput_pct'],['Peak tensor memory (%)','Output throughput (%)'])):
        ax.set_xlim(-73,19)
        ax.set_ylim(-.51,4.51)
        ax.set_xticks([-60,-40,-20,0])
        ax.set_yticks(y,names if not index else ['']*len(y))
        ax.tick_params(axis='y',labelcolor=ink)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color=grid,lw=.55)
        ax.axvline(0,lw=.8,c=gray)
        ax.axhline(2.5,color=grid,lw=.7)
        for model,col,offset in [('GPTQ',gpt,.20),('AWQ',awq,-.20)]:
            z=[float(D['changes_vs_BF16'][t][model][metric]) for t in names]
            ax.barh(y+offset,z,height=.32,color=col,zorder=2)
            for yi,v in zip(y+offset,z):
                ax.text(v+np.sign(v)*1.3,yi,f'{v:+.1f}'.replace('-','−'),va='center',
                        ha='right' if v<0 else 'left',color=ink,fontsize=6.75)
        title(ax,label)
    fig.legend(handles=[Patch(color=gpt,label='GPTQ'),Patch(color=awq,label='AWQ')],loc='upper center',
               frameon=False,ncol=2,handlelength=1.55,borderaxespad=.16)
    save(fig,'F02_resources')

def sensitivity():
    fig,axes=plt.subplots(1,4,figsize=(5.5,1.93))
    fig.subplots_adjust(left=.075,right=.991,top=.728,bottom=.139,wspace=.154)
    labels=['UUID retrieval','Multi-query','Tracking','Frequent words']
    lines=[('BF16',bf,'o','solid'),('GPTQ',gpt,'s','dashed'),('AWQ',awq,'^','dotted')]
    for j,(ax,sub) in enumerate(zip(axes,labels)):
        ax.set_xlim(-.18,2.18)
        ax.set_ylim(-4,105)
        ax.set_xticks([0,1,2],['8K','32K','128K'])
        ax.set_yticks([0,25,50,75,100])
        ax.tick_params(axis='y',labelleft=(j==0))
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.65,color=grid)
        title(ax,sub)
        for i,(model,col,marker,style) in enumerate(lines):
            y=[float(D['ruler_pct'][length][sub][i]) for length in ['8K','32K','128K']]
            ax.plot([0,1,2],y,color=col,ls=style,marker=marker,lw=1.4,ms=[5.2,3.9,3.25][i],
                    mec=col,mew=.85,mfc='white' if i<2 else col,label=model)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',borderaxespad=.15,
               frameon=False,ncol=3,handlelength=2.3)
    save(fig,'F03_ruler')


def cache_quantization():
    with (BASE / 'kv_cache_128k.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    colors = [bf, gpt, '#604695', awq]
    labels = ['BF16', 'INT8 (original)', 'INT8 (Triton)', 'INT4']
    y = np.arange(len(rows))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.62), gridspec_kw={'width_ratios': [1, 1.08, 1.1]})
    fig.subplots_adjust(left=.175, right=.993, top=.83, bottom=.16, wspace=.26)
    score, memory, timing = axes

    for ax, panel, limits, ticks in zip(
        axes, ['RULER score (%)', 'GPU memory (GiB)', 'Time (s/batch)'],
        [(0, 58), (0, 59), (0, 184)], [[0, 20, 40], [0, 20, 40], [0, 50, 100, 150]],
        strict=True,
    ):
        ax.set_xlim(*limits)
        ax.set_xticks(ticks)
        ax.set_yticks(y, labels if ax is score else [''] * len(rows))
        ax.set_ylim(-.54, len(rows) - .46)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color=grid, lw=.55)
        title(ax, panel)

    for yi, color, row in zip(y, colors, rows, strict=True):
        quality = float(row['overall_pct'])
        kv = float(row['mean_kv_after_prefill_gib'])
        peak = float(row['peak_allocated_gib'])
        prefill = float(row['mean_prefill_s'])
        decode = float(row['mean_decode_s'])
        total = prefill + decode
        score.barh(yi, quality, height=.56, color=color)
        score.text(quality+1.6, yi, f'{quality:.1f}', va='center', fontsize=6.7)
        memory.barh(yi+.16, kv, height=.26, color=color)
        memory.barh(yi-.16, peak, height=.26, color='white', edgecolor=color, lw=.85)
        for ypos, value in ((yi+.16, kv), (yi-.16, peak)):
            memory.text(value+1.6, ypos, f'{value:.1f}', va='center', fontsize=6.2)
        timing.barh(yi, prefill, height=.56, color=color)
        timing.barh(yi, decode, left=prefill, height=.56, color=color, alpha=.36)
        timing.text(total+3.2, yi, f'{total:.1f}', va='center', fontsize=6.7)
    save(fig, 'F05_kv_cache')


if __name__=='__main__':
    bars()
    sensitivity()
    cache_quantization()
