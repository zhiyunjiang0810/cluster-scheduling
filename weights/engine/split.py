"""Split each stream into four blocks, keeping simultaneous arrivals together."""
import struct,shutil
from pathlib import Path
import numpy as np

def prepare(t,binpath,meta,tree,out):
 out.mkdir(exist_ok=True,parents=True)
 h=Path(binpath).read_bytes();k=12+4*struct.unpack_from('<i',h,8)[0]
 n=struct.unpack_from('<i',h,k)[0]; k+=4
 tr=Path(str(binpath)+'.train').read_bytes()
 m=Path(meta).read_bytes()
 q=4+28*struct.unpack_from('<i',m)[0]
 assert len(m)==q+n*32,(len(m),q,n)
 assert len(tr)==16+8*n and len(h)==k+24*n
 a=np.frombuffer(h,offset=k,dtype='<f8,<f8,<i4,<i4')
 assert np.all(np.diff(a['f0'])>=0)
 cuts=[0]
 for j in (1,2,3):
  i=n*j//4
  while i<n and a[i]['f0']==a[i-1]['f0']:i+=1
  cuts.append(i)
 cuts.append(n)
 for b,(lo,hi) in enumerate(zip(cuts,cuts[1:]),1):
  name=t+'_'+str(b)
  (out/(name+'.bin')).write_bytes(h[:k-4]+struct.pack('<i',hi-lo)+h[k+lo*24:k+hi*24])
  (out/(name+'.bin.train')).write_bytes(tr[:16]+tr[16+lo*8:16+hi*8])
  (out/(name+'.meta')).write_bytes(m[:q]+m[q+lo*32:q+hi*32])
  (out/'lgb').mkdir(exist_ok=True)
  shutil.copyfile(tree,out/'lgb'/(name+'.bin'))
 return cuts
