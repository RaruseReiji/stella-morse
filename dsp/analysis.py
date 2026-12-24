from base import *
from codebook import *
from scipy.ndimage import uniform_filter1d as avg
def estimate(start,s,h,N,pan=.22,reg=.00012):
 a=int(start)-1
 x=np.array([L,R])[:,a*fs:(int(start+N/s)+2)*fs]
 y=x*np.exp(-2j*np.pi*h*np.arange(x.shape[1])/fs)
 z=signal.fftconvolve(y,np.hanning(180)[None,:]/90,mode='same',axes=1)[:,::6]
 t=start+np.arange(N)/s
 out=[]
 for n in (1,3):
  d=np.arange(-60,1000*n/s+61,10)
  k=np.round((t-a)*1000).astype(int)
  A=z[:,np.arange(200,len(z[0])-250,5)[:,None]+d.astype(int)].transpose(1,0,2).reshape(-1,2*len(d))
  C=avg(A[:,:,None]*A[:,None,:].conj(),231,axis=0)[(k-200)//5]+np.eye(A.shape[1])*reg
  g=np.clip(.5+np.minimum(d,n*1000/s-d)/17,0,1)*np.exp(-.002j*d)
  g=np.r_[g*pan,g]
  w=np.linalg.solve(C,np.tile(g,(len(t),1))[:,:,None])[:,:,0].conj()
  Y=z[:,k[:,None]+d.astype(int)].transpose(1,0,2).reshape(N,-1)
  v=abs((w*Y).sum(1)/(w@g))
  out.append(v)
 return t,np.array(out)
if __name__=='__main__':
 for start,w in [(137.337,'IND WILL CARRY ON THEIR LOVE AND CREATE THE FUTURE.'),(22.766,'EVEN IF HUMANITY DIES OUT,')]:
  p=encode(w)
  t,y=estimate(start,21.25,1001,len(p))
  for i in range(0,len(t),35):
   print('%7.3f'%t[i],p[i:i+35].replace('0',' '),*[''.join(' .:+*#@'[min(6,int(v/.005))] for v in q[i:i+35]) for q in y])
