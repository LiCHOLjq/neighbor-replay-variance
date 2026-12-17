"""Generate the four manuscript figures from study/results. Run from the study directory."""
from pathlib import Path
import csv,json,math,itertools,sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
import numpy as np
from scipy.stats import t as student

P=Path("results")
out=Path("figures")
out.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'ps.fonttype':42,'font.size':8.5,
'axes.labelsize':8.5,'axes.spines.top':False,'axes.spines.right':False,
'axes.titlesize':9,'axes.titleweight':'bold','axes.axisbelow':True,
'axes.edgecolor':'#708391','axes.linewidth':.7,'xtick.major.size':3,'ytick.major.size':3})
blue='#005F88'
red='#BB4709'
green='#087364'
ink='#1D3143'
muted='#536670'
grid='#DCE5E8'
def save(f,num):
    f.savefig(out/f'Fig{num}.pdf',bbox_inches='tight',pad_inches=.04,metadata={'Author':'','Title':'','CreationDate':None})
    if '--eps' in sys.argv:
        eps=Path('eps')
        eps.mkdir(exist_ok=True)
        f.savefig(eps/f'Fig{num}.eps',bbox_inches='tight',pad_inches=.04)
    plt.close(f)

f,ax=plt.subplots(figsize=(6.15,2.42))
ax.set_xlim(0,12);ax.set_ylim(0,5);ax.axis('off')
def txt(x,y,s,**kw):
    ax.text(x,y,s,va='center',ha=kw.pop('ha','left'),color=kw.pop('color',ink),**kw)
txt(.02,4.68,'a   One vertex, two roles',fontweight='bold',fontsize=9)
txt(6.33,4.68,'b   Two orders, one replay',fontweight='bold',fontsize=9)
ax.plot([6,6],[.08,4.95],color=grid)
for a,b in [((.6,3.6),(2.65,2.8)),((.6,2),(2.65,2.8)),((2.65,2.8),(4.96,2.8))]:
    ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',lw=1.3,color=muted,shrinkA=12,shrinkB=11))
for x,y,s,c in [(.6,3.6,'−1',muted),(.6,2,'+1',muted),(2.65,2.8,'u',blue),(4.96,2.8,'r',green)]:
    ax.add_patch(Circle((x,y),.39,color=c))
    txt(x,y,s,ha='center',color='white',fontsize=9,fontweight='bold')
txt(2.65,3.65,'also a root',color=blue,ha='center')
txt(4.96,3.65,'target',color=green,ha='center')
txt(.08,1.02,r'Root $u$ reads one leaf')
txt(.08,.33,r'Root $r$ needs both leaves at $u$')
for y,lab,seq in [(3.51,'A','uxv'),(2.15,'B','uyv')]:
    txt(6.44,y,lab,fontweight='bold')
    for i,s in enumerate(seq):
        x=7.56+i*1.36
        ax.add_patch(FancyBboxPatch((x-.53,y-.47),1.06,.94,boxstyle="round,pad=.02,rounding_size=.10",fc=['#E4F3F0','#FFEEE0','#EEF2F6'][i],ec=[green,red,muted][i],lw=.9))
        txt(x,y,s,ha='center',fontweight='bold',color=[green,red,muted][i],fontsize=10)
txt(6.4,1.02,r'$k=1$   Same ID',color=green)
txt(6.4,.33,r'$k=2$   Different sets',color=red)
save(f,1)

f,(ax,bx)=plt.subplots(1,2,figsize=(6.05,2.48),gridspec_kw={'wspace':.51})
ax.set_title('a   Rank pairs by score sum',loc='left',pad=10)
ax.set_xlim(-.42,1.42);ax.set_ylim(-.55,5.92);ax.axis('off')
pairs=list(itertools.combinations(range(4),2))
def order(v):return sorted(pairs,key=lambda p:v[p[0]]+v[p[1]])
a,b=order([0,1,2,4]),order([0,2,3,4])
for x,z in [(0,'A'),(1,'B')]:ax.text(x,5.8,z,ha='center',va='center',weight='bold',color=ink)
for i,v in enumerate(a):
    j=b.index(v)
    col=red if i!=j else blue
    ax.plot([.19,.81],[5-i,5-j],lw=1.6,color=col,linestyle='--' if i>j else '-')
    for x,y in [(0,5-i),(1,5-j)]:ax.text(x,y,'{%d, %d}'%(v[0]+1,v[1]+1),ha='center',va='center',color=col)
bx.set_title('b   Minimum excess',loc='left',pad=10)
w=np.arange(17)
bx.plot(w,np.minimum(2/3,w/12),lw=2,color=blue)
bx.plot([8,8],[0,2/3],'--',color=red);bx.scatter([8],[2/3],marker='s',c=red,zorder=5)
bx.set(xticks=[0,4,8,12,16],yticks=[0,1/3,2/3],yticklabels=['0','1/3','2/3'],xlim=(0,16),ylim=(0,.76),xlabel=r'Weight ratio $w_2/w_1$',ylabel=r'$\Delta/w_1$')
bx.grid(axis='y',color=grid)
bx.text(8.6,.56,'Switch at 8',color=red,fontsize=8)
save(f,2)

with (P/'frontiers.csv').open() as file:R=list(csv.DictReader(file))
A=[r for r in R if r['direction']=='in' and r['score']=='log' and r['k2']=='2']
B=[r for r in A if r['r1']==r['r2']=='1']
f,(ax,bx)=plt.subplots(1,2,figsize=(6.18,2.54),gridspec_kw={'wspace':.55})
ax.set_title('a   Excess at full replay',loc='left',pad=9)
for g,c,ls in zip(['CollegeMsg','Email-Eu','MathOverflow'],[blue,green,red],['-','--','-.']):
    d=np.array([float(r['gap']) for r in B if r['graph']==g])
    x=np.geomspace(1e-5,.5,220)
    ax.step(x,[100*(d>v).mean() for v in x],color=c,ls=ls,lw=1.6,label=g)
ax.set(xscale='log',ylim=(0,102),xlim=(1e-5,.5),xticks=[1e-5,1e-3,1e-1],xlabel='Absolute excess threshold',ylabel='Vertices above threshold (%)')
ax.legend(loc='lower left',frameon=False,fontsize=7.4,handlelength=2)
ax.grid(axis='y',color=grid)
bx.set_title('b   Size of the gap',loc='left',pad=9)
for i,(low,hi) in enumerate(((2,10),(11,30),(31,100),(101,10000))):
    sub=[z for z in B if low<=max(int(z['a']),int(z['b']))<=hi]
    y=100*sum(float(z['gap']) for z in sub)/sum(float(z['sep']) for z in sub)
    bx.barh(3-i,y,color=blue,height=.52)
    bx.text(y+.08,3-i,f'{y:.2f}',va='center',fontsize=7.5)
bx.set(xlim=(0,6.05),xticks=[0,2,4,6],yticks=[3,2,1,0],yticklabels=['2–10','11–30','31–100','>100'],xlabel='Excess / separate sum (%)',ylabel='Larger degree')
bx.grid(axis='x',color=grid)
save(f,3)

T=json.loads((P/'twolayer.json').read_text())
f,axs=plt.subplots(1,2,figsize=(6.23,2.48),sharey=True,gridspec_kw={'wspace':.19})
for ax,fan,name in zip(axs,([1,2],[2,1]),('a','b')):
    for role,col,m,lab in [('r',blue,'o','Root r'),('u',red,'^','Root u')]:
        vals=sorted(t['paired_variance']-t['independent_variance'] for t in T['changes'] if t['role']==role and t['fanouts']==fan)
        ax.plot(range(1,30),vals,color=col,marker=m,markersize=3,linewidth=.9,label=lab,markerfacecolor='white')
    ax.set_yscale('symlog',linthresh=.001)
    ax.axhline(0,color=ink,lw=.8)
    ax.set(xlim=(0,30),xticks=[1,8,15,22,29],xlabel='Rank within role')
    ax.set_title(name+'   Fanouts '+str(fan),loc='left',pad=8)
    ax.grid(axis='y',color=grid)
axs[0].set_ylabel('Paired minus independent variance')
axs[0].legend(frameon=False,loc='upper left',fontsize=7.5)
save(f,4)

native=np.load(P/'native_flags.npz')['native'].astype(float)
blocks=(native[...,1]-native[...,0]).reshape(2,2,12,32,-1).mean(axis=(2,4))*100
print('Native event shifts (pp), half widths',blocks.mean(axis=2),blocks.std(axis=2,ddof=1)*student.ppf(.975,31)/np.sqrt(32))
