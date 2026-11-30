"""Meshes on a curved support surface for the resolution slide.
The support is z(u,v) on the unit square. For K = 1..6 the mesh is an (K+1)x(K+1) grid of vertices on the surface
(plus the foot F of the novel concept, so the mesh always passes through F). Stores the mesh height under T."""
import json
import numpy as np
from scipy.spatial import Delaunay
Z=lambda u,v: 0.40-1.35*((u-0.5)**2+(v-0.5)**2)
F=(0.72,0.60)
def level(K):
    n=K+1; g=np.linspace(0,1,n+1); P=[[x,y] for y in g for x in g]
    if min(np.hypot(p[0]-F[0],p[1]-F[1]) for p in P)>1e-6: P.append(list(F))
    P=np.array(P); return P, Delaunay(P)
def mesh_z(P,tri,q):
    s=int(tri.find_simplex(q)); T=tri.transform[s]; b=T[:2].dot(np.array(q)-T[2]); w=np.append(b,1-b.sum())
    return float(sum(w[i]*Z(*P[tri.simplices[s][i]]) for i in range(3)))
best=None
for uT in np.arange(0.22,0.42,0.01):
    for vT in np.arange(0.18,0.42,0.01):
        errs=[]
        for K in range(1,7):
            P,tri=level(K); errs.append(Z(uT,vT)-mesh_z(P,tri,(uT,vT)))
        if all(errs[i+1]<errs[i]*0.9 for i in range(5)) and errs[0]>0.1:
            sc=errs[1]+errs[2]+errs[3]
            if best is None or sc>best[0]: best=(sc,uT,vT,errs)
sc,uT,vT,errs=best; print('T',round(uT,2),round(vT,2),'errors',[round(e,4) for e in errs])
L=[]
for K in range(1,7):
    P,tri=level(K); L.append(dict(pts=[[round(float(x),4),round(float(y),4)] for x,y in P],tris=tri.simplices.tolist(),zT=round(mesh_z(P,tri,(uT,vT)),5)))
open('meshdata.js','w').write('const MESH='+json.dumps(dict(T=[round(float(uT),3),round(float(vT),3)],F=list(F),A=0.40,B=1.35,levels=L),separators=(',',':'))+';\n')
