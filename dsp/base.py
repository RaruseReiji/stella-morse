import os,subprocess,numpy as np
from scipy import signal
fs=6000
def read():
 return np.frombuffer(subprocess.check_output(['ffmpeg','-loglevel','error','-i',os.environ['STELLA'],'-vn','-ar',str(fs),'-f','f32le','-']),'<f4').reshape(-1,2).T
L,R=read()
def db(x):return 20*np.log10(abs(x)+1e-10)
