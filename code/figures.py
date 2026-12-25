"""Draw all report figures from per-trial files, without recomputing the fits."""
from analysis_tables import read
from experiment import ROOT, np, argparse, Path
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator

INK='#132f47'; TEAL='#007876'; BLUE='#3574ae'; GOLD='#ce5c2d'; GRAY='#64778a'
PAL=[TEAL,GOLD,BLUE,'#a74775','#7060b1','#8b7026','#3a8950','#445162','#9d623c']
plt.rcParams.update({'font.size':9.5,'axes.labelcolor':INK,'text.color':INK,'axes.edgecolor':'#afbfca',
 'xtick.color':GRAY,'ytick.color':GRAY,'axes.spines.top':False,'axes.spines.right':False,
 'axes.titleweight':'bold','axes.titlesize':10,'pdf.fonttype':42,'axes.linewidth':.65,
 'xtick.labelsize':8.5,'ytick.labelsize':8.5,'font.family':'DejaVu Sans'})


def palette(y,z):
    good=y!=-1
    vals,ref=np.unique(y[good],return_inverse=True)
    _,pr=np.unique(z,return_inverse=True)
    counts=np.zeros((len(vals),pr.max()+1))
    np.add.at(counts,(ref,pr[good]),1)
    rows,cols=linear_sum_assignment(-counts)
    mapping={j:i for i,j in zip(rows,cols)}
    for j in range(counts.shape[1]):
        if j not in mapping:
            mapping[j]=len(mapping)
    return np.array([PAL[mapping[j]%len(PAL)] if ok else '#b9bdc6' for j,ok in zip(pr,good)])


def save(fig,out,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.03,metadata={'CreationDate':None})
    plt.close(fig)


def dots(ax,z,key,size=4):
    x,y=z['X'],z['y']
    ax.scatter(*x.T,c=palette(y,z[key]),s=size,lw=0)
    ax.set_aspect('equal',adjustable='datalim')
    ax.set_xticks([]);ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.margins(.055)


def covers(data,out):
    f,axs=plt.subplots(1,3,figsize=(7.4,2.28))
    for i,ax in zip([1,3,4],axs):
        z=np.load(data/f'DS{i}.npz')
        dots(ax,z,'Known',8 if i==1 else 4.2)
    f.subplots_adjust(wspace=.04,left=0,right=1,top=1,bottom=0)
    save(f,out,'cover')
    z=np.load(data/'DS1.npz')
    f,axs=plt.subplots(1,3,figsize=(7.4,2.48))
    X=z['X']
    for j,ax in enumerate(axs):
        if j==0:
            ax.scatter(*X.T,c=z['density'],cmap='viridis',s=9,lw=0)
        elif j==1:
            ax.scatter(*X.T,c='#687a8e',s=4,lw=0)
            raw=z['raw_parent']; kept=z['parent']
            for mask,color,w in [(raw==kept,TEAL,.64),(raw!=kept,GOLD,1.5)]:
                ax.add_collection(LineCollection(np.stack([X[mask],X[raw[mask]]],axis=1),colors=color,lw=w))
            ax.scatter(*X[z['centers']].T,s=37,marker='*',lw=.35,edgecolors='white',color=GOLD,zorder=5)
        else:
            dots(ax,z,'Known',9)
        ax.set_aspect('equal',adjustable='datalim')
        ax.axis('off')
        ax.set_title(['Density','Dependencies','Partition'][j],loc='center',pad=1)
    f.subplots_adjust(wspace=.045,left=0,right=1,top=.9,bottom=.02)
    save(f,out,'process')


def grid(data,out):
    f,axs=plt.subplots(4,5,figsize=(8.4,6.78))
    for i,row in enumerate(axs):
        z=np.load(data/f'DS{i+1}.npz')
        for j,(ax,key,title) in enumerate(zip(row,['y','KMeans','Known','Gap','Gap4'],
                        ['Labels','K-means','TANGO','Gap','Gap4'])):
            dots(ax,z,key,[4.5,5.5,1.95,2.6][i])
            if not i:ax.set_title(title,pad=7,fontsize=11.5)
            if not j:ax.set_ylabel(f'DS{i+1}',rotation=90,labelpad=3,fontweight='bold',fontsize=11)
            if j>=3:
                ax.text(.5,-.045,'K = '+str(len(set(z[key]))),ha='center',transform=ax.transAxes,
                        fontweight='bold',fontsize=9.8,
                        color=TEAL if len(set(z[key]))==len(set(z['y'])-{-1}) else GOLD)
    f.subplots_adjust(left=.04,right=.995,top=.95,bottom=.045,hspace=.22,wspace=.055)
    save(f,out,'partitions')


def gap(data,out):
    rows=read(data,'spectrum')
    f,axs=plt.subplots(1,2,figsize=(7.5,2.4))
    for ds,ax in zip(['DS2','DS4'],axs):
        for p,c,m in [('1',TEAL,'o'),('4',GOLD,'s')]:
            a=[r for r in rows if r['dataset']==ds and r['power']==p
               and r['gap'] and int(r['index'])>=2]
            x=[int(r['index']) for r in a]
            y=[float(r['gap']) for r in a]
            j=int(np.argmax(y))
            ax.plot(x,y,marker=m,ms=4,label='Gap' if p=='1' else 'Gap4',color=c,lw=1.4)
            ax.scatter(x[j],y[j],s=76,facecolor='none',edgecolor=c,zorder=4,lw=1.15)
        ax.set_ylim(bottom=0);ax.margins(y=.18);ax.set_xticks(x);ax.grid(axis='y',alpha=.25)
        ax.set_title(ds,loc='left',pad=5)
        ax.set_xlabel('Candidate cluster count $q$')
        ax.legend(frameon=False,loc='upper right',fontsize=8)
    axs[0].set_ylabel('Eigengap')
    f.subplots_adjust(wspace=.28)
    save(f,out,'gaps')


def stress(data,out):
    f,axs=plt.subplots(1,2,figsize=(7.5,2.58))
    nr=read(data,'neighbors'); noise=read(data,'noise_summary')
    for t,c,m in [('Known',INK,'^'),('Gap',TEAL,'o'),('Gap4',GOLD,'s')]:
        xx=sorted(set(int(r['k']) for r in nr))
        yy=[np.mean([float(r['ARI']) for r in nr if int(r['k'])==k and r['method']==t]) for k in xx]
        axs[0].plot(xx,yy,marker=m,label=t,color=c,ms=4)
        yy=[float(r['ARI']) for r in noise if r['method']==t]
        axs[1].plot([1,3,5],yy,marker=m,label=t,color=c,ms=4)
    for ax in axs:ax.grid(axis='y',alpha=.25)
    axs[0].set_xticks(xx);axs[1].set_xticks([1,3,5]);axs[1].set_xlim(.6,5.4)
    axs[0].set_xlabel('Neighborhood size $k$');axs[1].set_xlabel('Relative noise (%)')
    axs[0].set_ylabel('Mean ARI (%)')
    axs[0].set_ylim(25,68);axs[1].set_ylim(40,90)
    axs[0].set_title('Eight datasets',loc='left');axs[1].set_title('DS1–DS4',loc='left')
    f.legend(*axs[0].get_legend_handles_labels(),frameon=False,ncol=3,loc='lower center',bbox_to_anchor=(.5,-.23))
    f.subplots_adjust(wspace=.28)
    save(f,out,'stress')


def control_plot(data,out):
    from control import sample
    f,axs=plt.subplots(1,3,figsize=(7.4,2.15))
    for s,ax in zip([.08,.18,.32],axs):
        X,y=sample(5,3500,s)
        ax.scatter(*X.T,c=palette(y,y),s=6,lw=0)
        ax.set_title(r'$\sigma='+str(s)+'$',pad=1)
        ax.set_aspect('equal')
        ax.set_xlim(-1.63,1.71);ax.set_ylim(-1.66,1.66);ax.axis('off')
    f.subplots_adjust(left=0,right=1,top=.88,bottom=.015,wspace=.025)
    save(f,out,'polygon')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,default=ROOT/'rerun')
    ap.add_argument('--out',type=Path,default=ROOT/'rerun'/'figures')
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    for draw in (covers,grid,gap,stress,control_plot):
        draw(a.data,a.out)
