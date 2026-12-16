# Per-dataset copy of toy_moons/plot_w2_poster.py: same layout, fonts, colours; panel samples are base.py's 'y' (noise seed 5).
# Usage: python3 plot_w2_poster.py DATASET  -> {DATASET}_w2.png (300 dpi) and .pdf. Axis window: [-2.6,2.6]^2 for every method.
import sys, os, json, torch, matplotlib as mpl; mpl.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
DS=sys.argv[1]
D='/usr/local/texlive/2024/texmf-dist/fonts/opentype/public/ebgaramond/'
for f in ['EBGaramond-Regular.otf','EBGaramond-Italic.otf','EBGaramond-SemiBold.otf']: fm.fontManager.addfont(D+f)
mpl.rcParams.update({'font.family':'EB Garamond','mathtext.fontset':'cm'})
NAVY='#273067'; CTL='#B85400'; REF='#5A5F70'
NAME={'euler100':'Reference','ours':'Ours','euler4':'Euler','dpmpp':'DPM-Solver++','ipndm':'iPNDM','gits':'GITS','ld3':'LD3','amed':'AMED','gs':'GS','gas':'GAS','dss':'DSS','bezier':'BézierFlow'}
rows={'diffusion':['euler100','ours','euler4','dpmpp','ipndm','gits','ld3','amed','gs','gas'],'flow':['euler100','ours','euler4','dpmpp','ipndm','dss','bezier']}
XL=YL=(-2.6,2.6)
W=json.load(open(f'{DS}/w2_results.json'))
fig,ax=plt.subplots(2,10,figsize=(26,7.6))
for r,(mdl,ms) in enumerate(rows.items()):
    for c in range(10):
        a=ax[r,c]; a.axis('off')
        if c>=len(ms): continue
        m=ms[c]; col=REF if m=='euler100' else CTL if m=='ours' else NAVY
        bold='semibold' if m=='ours' else 'normal'
        a.set_xlim(*XL); a.set_ylim(*YL); a.set_aspect('equal')
        a.set_title(NAME[m],fontsize=24,color=col,fontweight=bold,pad=30)
        if W[mdl][m].get('failed'):
            a.text(0.5,1.0,'failed',transform=a.transAxes,ha='center',va='bottom',fontsize=22,color=col); continue
        y=torch.load(f'{DS}/out/{mdl}_{m}.pt')['y'].numpy()
        a.scatter(y[:,0],y[:,1],s=2.4,c=col,lw=0,alpha=0.75)
        a.text(0.5,1.0,r'$W_2 = %.2f$'%W[mdl][m]['w2_data']['mean'],transform=a.transAxes,ha='center',va='bottom',fontsize=22,color=col)
    ax[r,0].text(-0.13,0.5,f'{mdl} model',transform=ax[r,0].transAxes,rotation=90,va='center',ha='center',fontsize=24)
fig.tight_layout(h_pad=1.2,w_pad=0.4); fig.savefig(f'{DS}_w2.png',dpi=300); fig.savefig(f'{DS}_w2.pdf'); print('ok',DS)
