import json, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13})
r=json.load(open('resx_bch63.json'))['dec']
ink,bit,chk,msg,err,mut='#16213A','#0F766E','#3F3AA6','#C77D00','#B83227','#8A93A5'
lines=[('BP','BP, 5 iterations (paper baseline)',err,'-','o'),
       ('Neural BP, paper weights','Neural BP, paper weights (18,130 learned)',chk,'-','s'),
       ('BP, one scaling factor','BP with one scaling factor',chk,':','^'),
       ('Normalized MS, 6-bit','Normalized min-sum, one factor, 6-bit',msg,'--','D'),
       ('Neural MS, paper weights, 6-bit','Neural min-sum, paper weights, 6-bit',bit,'-','o')]
fig,ax=plt.subplots(figsize=(7.4,5.0),dpi=200)
for k,lab,c,ls,mk in lines:
    xs=sorted(float(s) for s in r[k]); ys=[r[k][str(x)]['ber'] for x in xs]
    ax.semilogy(xs,ys,ls=ls,marker=mk,color=c,lw=2,ms=5,label=lab)
ax.set_xlabel('Eb/N0 (dB)'); ax.set_ylabel('Bit error rate'); ax.set_xlim(4,7); ax.set_ylim(3e-5,5e-2)
ax.grid(True,which='both',color='#E3E7EE',lw=0.8); ax.axhline(1e-3,color=mut,lw=1,ls='-',zorder=0)
ax.annotate('',xy=(5.72,1e-3),xytext=(6.63,1e-3),arrowprops=dict(arrowstyle='<->',color=ink,lw=1.4))
ax.text(6.17,1.25e-3,'≈ 0.9 dB',ha='center',color=ink,fontsize=12,fontweight='bold')
for s in ax.spines.values(): s.set_color('#C5CDD9')
ax.legend(frameon=False,fontsize=10.5,loc='lower left')
ax.set_title('BCH (63,45), 5 iterations, random codewords, paired noise',fontsize=12.5,color=ink,loc='left')
fig.tight_layout(); fig.savefig('ber_bch63.png'); print('ok')
