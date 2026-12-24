from codebook import *
import numpy as np
def blind(v,amp,tones=None):
 # Optimize legal letters and 4/8-unit gaps. No language model.
 dp={0:(0,'')}
 for i in range(len(v)):
  if i not in dp:continue
  score,prefix=dp[i]
  for char in M:
   bits=np.array(list(encode(char)),int)
   j=i+len(bits)
   if j>len(v):continue
   val=score+np.dot(bits,np.clip(v[i:j]/amp-.5,-.5,.5))
   if tones is not None:
    import re
    val=0.22*(val-score)+score
    for g in re.finditer('1+',encode(char)):
     n=len(g.group())
     val+=(tones[n//2,i+g.start()]/amp-(.45 if n==1 else .41))*n**.6
   for gap in ([0] if j==len(v) else [g for g in (4,8) if j+g<len(v)]):
    if val>dp.get(j+gap,(-1e6,''))[0]:
     dp[j+gap]=(val,prefix+char+(' ' if gap==8 else ''))
 return dp[len(v)][1]
