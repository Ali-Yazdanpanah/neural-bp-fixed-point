import json, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12})
r=json.load(open('sweep_bch63.json'))
ink,bit,msg,err,mut='#16213A','#0F766E','#C77D00','#B83227','#8A93A5'
fig,ax=plt.subplots(figsize=(4.8,2.9),dpi=220)
for name,c,mk,lab in [('Normalized MS',msg,'D','Normalized min-sum'),('Neural MS, paper weights',bit,'o','Neural min-sum')]:
    d=r['fixed'][name]; bs=sorted(int(b) for b in d)
    ax.semilogy(bs,[d[str(b)]['ber'] for b in bs],color=c,marker=mk,lw=2,ms=5,label=lab)
    ax.axhline(r['float'][name],color=c,lw=1,ls=':')
ax.axhline(r['float']['BP'],color=err,lw=1.4,ls='--'); ax.text(8,r['float']['BP']*1.12,'BP (float)',color=err,ha='right',fontsize=10.5)
ax.text(4.05,r['float']['Normalized MS']*0.80,'dotted: floating point',color=mut,fontsize=9.5,va='top')
ax.set_xticks([4,5,6,7,8]); ax.set_xlabel('Message bits'); ax.set_ylabel('BER at 6 dB')
ax.set_ylim(4e-4,3.5e-3); ax.grid(True,which='both',color='#E3E7EE',lw=0.7)
for s in ax.spines.values(): s.set_color('#C5CDD9')
ax.legend(frameon=False,fontsize=10,loc='upper right',bbox_to_anchor=(1,0.86))
fig.tight_layout(); fig.savefig('sweep_bch63.png'); print('ok')
