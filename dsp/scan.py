from base import *
for x in [R-.4*L]:
 f,t,p=signal.stft(x,fs,nperseg=240,noverlap=216,nfft=600)
 v=abs(p)
 for a in range(0,231,5):
  d=np.abs(np.diff(v[:,a*250:(a+8)*250:2],axis=1))
  q=np.abs(np.fft.rfft(d,2000,axis=1))
  score=q[:,333:353].max(1)/(q[:,280:420].mean(1)+.0001)
  k=signal.find_peaks(score,distance=5)[0]
  print(a, ' '.join('%d/%.1f/%.2f'%(f[i],score[i],(333+q[i,333:353].argmax())/16) for i in sorted(k,key=lambda i:-score[i])[:3]))
