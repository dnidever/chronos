#!/usr/bin/env python
"""Model-mismatch cases: clusters simulated from MIST v1.2, fitted with PARSEC
(and a MIST->MIST control), in DECam bands.  1500 members + 300 field stars,
no binaries, g<=22.  Band sets (identical stars): cmd2=g,i  griz  ugriz."""
import numpy as np
rng = np.random.default_rng(20261229)
rows = []
for i in range(100):
    la,mh,av,mu = rng.uniform(9.6,10.12),rng.uniform(-2.0,0.25),rng.uniform(0,1.0),rng.uniform(12.0,16.0)
    for bs in ['cmd2','griz','ugriz']:
        rows.append(('mist2parsec',la,mh,av,mu,bs,3000+i))
    rows.append(('mist2mist',la,mh,av,mu,'ugriz',3000+i))
with open('cases.txt','w') as f:
    f.write('# id kind logage metal av distmod bandset seed\n')
    for j,r in enumerate(rows):
        f.write('%05d %s %.4f %.4f %.4f %.4f %s %d\n' % ((j,)+r))
print(len(rows))
