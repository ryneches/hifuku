import sys, numpy as np, numba
numba.set_num_threads(8)
import evaluate as ev
from quartet import quartet_columns
survey, pts = ev.load_cloud(); L = ev.alignment_lengths(survey)
sel = ev.stratified(pts, 60, seed=0)
taxa = ev.all_taxa([p.tree for p in sel]); Q = ev.sample_quartets(taxa, 4096, salt=0)
xs=[]; per_gene={}
for p in sel:
    _, c, _ = quartet_columns(p.tree, Q); x = c*L[p.gene]; xs.append(x); per_gene.setdefault(p.gene,[]).append(x)
x=np.concatenate(xs)
for thr in (0.5, 1, 3, 5, 10):
    print(f"x < {thr:>4}: {np.mean(x<thr):.3f}")
print("x == 0 (unresolved):", np.mean(x==0).round(4))
for g in sorted(per_gene):
    xg=np.concatenate(per_gene[g]); print(f"{g:16s} L={L[g]:5d}  x<3: {np.mean(xg<3):.3f}  median x {np.median(xg):.1f}")
# share of d^2 from pairs of quartets of the same type (pure length differences)
P = ev.tree_distributions([p.tree for p in sel], [L[p.gene] for p in sel], Q)
topo = P.argmax(axis=2); resolved = P.max(axis=2) > 1/3 + 1e-12
H = ev.entropies_bits(P)
rng=np.random.default_rng(0); n=len(sel); same_tot=0; diff_tot=0; unres_tot=0
for _ in range(20000):
    i,j=rng.choice(n,2,replace=False)
    M=0.5*(P[i]+P[j]); hm=-np.where(M>0,M*np.log2(np.where(M>0,M,1)),0).sum(1)
    v=np.maximum(hm-0.5*(H[i]+H[j]),0)
    both=resolved[i]&resolved[j]; same=both&(topo[i]==topo[j]); diff=both&(topo[i]!=topo[j])
    same_tot+=v[same].sum(); diff_tot+=v[diff].sum(); unres_tot+=v[~both].sum()
tot=same_tot+diff_tot+unres_tot
print(f"share of d^2: same type (length only) {same_tot/tot:.4f}, different type {diff_tot/tot:.4f}, one unresolved {unres_tot/tot:.4f}")
