import sys, time, json, copy, numpy as np, numba
from runs import new_run
numba.set_num_threads(8)
import evaluate as ev
from hifuku.ordination import mds, faithfulness, intrinsic_dimension
from hifuku.fidelity import mst_extension
from sklearn.metrics import silhouette_score
survey, pts = ev.load_cloud(); L = ev.alignment_lengths(survey)
sel = ev.stratified(pts, 60, seed=0); trees=[p.tree for p in sel]; genes=np.array([p.gene for p in sel])
Ls=[L[g] for g in genes]
taxa = ev.all_taxa(trees); Q = ev.sample_quartets(taxa, 4096, salt=0)
t=time.time(); P = ev.tree_distributions(trees, Ls, Q); tp=time.time()-t
t=time.time(); DQ = ev.quartet_matrix(P); tq=time.time()-t
t=time.time(); DB = ev.branch_score_matrix(trees); tb=time.time()-t
n=len(trees); iu=np.triu_indices(n,1)
# label-permuted null
rng=np.random.default_rng(1)
def permuted(tree):
    t2=copy.deepcopy(tree); k=tree.n_leaves; perm=rng.permutation(k)
    t2.global_leaf_indices=tree.global_leaf_indices.copy(); t2.global_leaf_indices[:k]=tree.global_leaf_indices[:k][perm]
    t2.names=list(tree.names); 
    for i in range(k): t2.names[i]=tree.names[perm[i]]
    return t2
m=200; idx=rng.choice(n,size=m,replace=False)
null_trees=[permuted(trees[i]) for i in idx]
Pn=ev.tree_distributions(null_trees,[Ls[i] for i in idx],Q)
DQn=ev.quartet_matrix(np.concatenate([P[idx],Pn]))[:m,m:]
DBn=ev.branch_score_matrix([trees[i] for i in idx]+null_trees)[:m,m:]
nullQ=DQn[np.arange(m)!=np.arange(m)[:,None]] if False else DQn[~np.eye(m,dtype=bool)]
nullB=DBn[~np.eye(m,dtype=bool)]
out={"n":n,"N":len(Q),"time_dist_s":tp,"time_DQ_s":tq,"time_DB_s":tb}
for name,D,null in (("quartet",DQ,nullQ),("branch",DB,nullB)):
    d=D[iu]; thr=np.percentile(null,5)
    X=mds(D,dim=2)
    V=mds(D,dim=n-1)
    f=faithfulness(D,X,k=15)
    within=np.median(d[genes[iu[0]]==genes[iu[1]]]); between=np.median(d[genes[iu[0]]!=genes[iu[1]]])
    out[name]={"q05_q50_q95":np.percentile(d,[5,50,95]).tolist(),
      "null_q05_q50":np.percentile(null,[5,50]).tolist(),
      "frac_pairs_at_null":float(np.mean(d>=thr)),
      "median_over_null_median":float(np.median(d)/np.median(null)),
      "trust":f.trustworthiness,"cont":f.continuity,
      "mst_ext":float(mst_extension(V,X)),
      "intrinsic_dim":float(intrinsic_dimension(D)),
      "silhouette_gene":float(silhouette_score(D,genes,metric="precomputed")),
      "within_gene_median":float(within),"between_gene_median":float(between)}
out["corr_pearson"]=float(np.corrcoef(DQ[iu],DB[iu])[0,1])
from scipy.stats import spearmanr; out["corr_spearman"]=float(spearmanr(DQ[iu],DB[iu]).statistic)
np.savez(new_run("compare_count_form") / "compare_count_form.npz",DQ=DQ,DB=DB,genes=genes)
print(json.dumps(out,indent=1))
