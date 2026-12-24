from base import *
from codebook import *
import csv,re
from scipy.ndimage import uniform_filter1d
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
segments=[
 (22.766,21.25,1001,.22,['EVEN IF HUMANITY','DIES OUT,']),
 (137.337,21.25,1001,.22,['IND WILL CARRY','ON THEIR LOVE','AND CREATE','THE FUTURE.']),
 (216.876,21.64,1057,.18,['THE MACHINES','THEY LEFT BEH'])]
def measure(a,b,h,pan):
 x=np.array([L,R])[:,a*fs:b*fs]
 y=x*np.exp(-2j*np.pi*h*np.arange(x.shape[1])/fs)
 l,r=signal.fftconvolve(y,np.hanning(246)[None,:]/123,mode='same',axes=1)[:,::6]
 ref=l-pan*r
 smooth=lambda v:uniform_filter1d(v,501)
 z=r-smooth(r*ref.conj())/(smooth(abs(ref)**2)+.000018)*ref
 return np.arange(len(z))/1000+a,abs(r),abs(z)
def corr(u,v):return np.corrcoef(u,v)[0,1]
fig,axes=plt.subplots(8,1,figsize=(16,14))
fig.subplots_adjust(top=.92,bottom=.05,left=.048,right=.98,hspace=.48)
fig.text(.047,.963,'breath of stella    /    Morse timing',fontsize=21,weight='bold',color='#142c40')
fig.text(.048,.94,'Seconds from track start      |      Gray   right channel      /      Teal   stereo residual      /      Orange   candidate timing      /      Red   check by context',fontsize=12)
rows=[];j=0
for start,s,h,pan,lines in segments:
 text=' '.join(lines)
 bits=np.array(list(encode(text)),int)
 a=int(start)-1;b=int(start+len(bits)/s)+2
 t,r,z=measure(a,b,h,pan)
 u=start+(np.arange(len(bits))+.5)/s
 v=np.interp(u,t,z)
 print(start,len(bits),start+len(bits)/s,'raw / residual r',round(corr(bits,np.interp(u,t,r)),3),round(corr(bits,v),3),'on/off median',np.round([np.median(v[bits==k]) for k in [1,0]],4))
 def decode(x):
  inv={v:k for k,v in M.items()}
  return ' '.join(''.join(inv.get(c.replace('111','-').replace('1','.').replace('0',''),'?') if '11' not in c.replace('111','-') else '?' for c in re.split('0{3,}',w)) for w in re.split('0{7,}',x.strip('0')))
 print('threshold only',decode(''.join(map(str,(v>(.017 if h==1001 else .027)).astype(int)))))
 from dp import blind
 from analysis import estimate
 tones=estimate(start,s,h,len(v),pan,.001)[1]
 amp=.034 if h==1001 else .052
 print("timing DP",blind(v,amp,tones))
 k=0
 for line in lines:
  ax=axes[j];j+=1
  lo=start+k/s-.16;hi=lo+len(encode(line))/s+.32
  clip=(t>lo)&(t<hi)
  scale=.082 if h==1001 else .094
  ax.plot(t[clip],np.minimum(r[clip],scale),color='#bec6ce',lw=1)
  ax.plot(t[clip],np.minimum(z[clip],scale),color='#007873',lw=1.25)
  for word in line.split():
   sub=slice(k,k+len(encode(word)))
   print(word,blind(v[sub],amp,tones[:,sub]))
   if start==137.337:
    from lexicon import rank
    rank(word,v[sub],amp,tones[:,sub])
   for c in word:
    m=encode(c);x=start+k/s
    flag=word in ['IND','WILL','LOVE'] or c in ',.'
    ax.text(x+len(m)/s/2,scale*1.23,c,ha='center',color='#b63022' if flag else '#142c40',weight='bold',fontsize=12)
    for g in re.finditer('1+',m):
     ax.broken_barh([(x+g.start()/s,len(g.group())/s)],(scale*1.04,scale*.11),facecolor='#ea9025')
    rows.append([word,c,M[c],round(x,4),round(x+len(m)/s,4),int(flag),' '.join('%.4f'%q for q in v[k:k+len(m)]),m])
    k+=len(m)+4
   k+=4
  ax.set(xlim=(lo,hi),ylim=(0,scale*1.47),yticks=[0,.04,.08])
  ax.xaxis.set_major_locator(MultipleLocator(.5 if hi-lo>4 else .25))
  ax.grid(alpha=.18);ax.spines[:].set_visible(False);ax.tick_params(length=0,labelsize=9)
 assert k-8==len(bits)
fig.savefig('timing.png',dpi=145)
with open('letters.csv','w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(['word','letter','morse','start_s','end_s','review','measured_cell_amplitudes','candidate_cells']);w.writerows(rows)
