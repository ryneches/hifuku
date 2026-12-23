import sys, time, numpy as np, numba
numba.set_num_threads(8)
import evaluate as ev
t=time.time(); survey, pts = ev.load_cloud(); L = ev.alignment_lengths(survey)
print("load", round(time.time()-t,1), "s", L)
sel = ev.stratified(pts, 10, seed=0); trees=[p.tree for p in sel]
taxa = ev.all_taxa(trees); Q = ev.sample_quartets(taxa, 4096, salt=0)
t=time.time(); P = ev.tree_distributions(trees, [L[p.gene] for p in sel], Q); print("dists", round(time.time()-t,2))
t=time.time(); DQ = ev.quartet_matrix(P); print("DQ", round(time.time()-t,2))
t=time.time(); DB = ev.branch_score_matrix(trees); print("DB", round(time.time()-t,2))
iu=np.triu_indices(len(trees),1)
print("DQ range", DQ[iu].min(), np.median(DQ[iu]), DQ[iu].max())
print("DB range", DB[iu].min(), np.median(DB[iu]), DB[iu].max())
print("corr", np.corrcoef(DQ[iu], DB[iu])[0,1])
