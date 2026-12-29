#!/usr/bin/env python
"""Write cases.txt: one synthetic-cluster test per line.

Kinds
  perfect  : no binaries, 1500 members + 300 field stars
  binaries : same draws as 'perfect' but 30% unresolved binaries (fit ignores them)
  nstars   : no binaries, member count 200/500/1500/5000
Each simulated catalog has five bands (Gaia G,BP,RP + 2MASS J,Ks) and is fitted
with three band sets on the identical stars:
  cmd2  = G,RP  (a single CMD)
  gaia3 = G,BP,RP
  all5  = G,BP,RP,J,Ks
"""
import numpy as np
rng = np.random.default_rng(20261228)
BANDSETS = ['cmd2','gaia3','all5']
rows = []
def draw():
    """
    Draw random cluster parameters.

    Returns
    -------
    pars : tuple of float
       (log age, [M/H], A_V, distance modulus), uniform in
       [9.6, 10.15], [-2.1, 0.2], [0, 1] and [11, 14.5].
    """
    return (rng.uniform(9.6,10.15),rng.uniform(-2.1,0.2),rng.uniform(0.0,1.0),rng.uniform(11.0,14.5))
ndraw = 100
draws = [draw() for i in range(ndraw)]
for i,(la,mh,av,mu) in enumerate(draws):
    for kind,binfrac in [('perfect',0.0),('binaries',0.3)]:
        for bs in BANDSETS:
            rows.append((kind,la,mh,av,mu,1500,300,binfrac,bs,1000+i))
for i,(la,mh,av,mu) in enumerate(draws):
    nst = [200,500,1500,5000][i%4]
    rows.append(('nstars',la,mh,av,mu,nst,int(0.2*nst),0.0,'all5',5000+i))
with open('cases.txt','w') as f:
    f.write('# id kind logage metal av distmod nstars nfield binfrac bandset seed\n')
    for j,r in enumerate(rows):
        f.write('%05d %s %.4f %.4f %.4f %.4f %d %d %.2f %s %d\n' % ((j,)+r))
print(len(rows),'cases')
