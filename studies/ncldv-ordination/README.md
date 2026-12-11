# *Nucleocytoviricota* ordination

The ten *Nucleocytoviricota* marker genes, each surveyed on a chart it
anchors, merged into one file for the ordination map of their elites. The
variants differ in their charts and in the occupancy floor of their
neighbor-joining trees, which measures what a poorly resolved anchor tree
does to the surveys and the map. `notebooks/ordination.py` reads the
results.

## Steps

`build.py` runs one step, the survey, into a new folder,
`results_survey/<UTC time>-<variant>/` (with `-s<seed>` for a seed other
than 0). The folder holds the run file of each chart that carries a gene
(`chart<i>.h5`), the merged file (`ncldv_ordination.h5`), and `launch.txt`,
which records the commit and the settings. The alignments are a named run
of the core step of `ncldv-markers`. The header of `build.py` gives the
settings and the variants.

```
python studies/ncldv-ordination/build.py --variant all-anchors
```

The step needs a CUDA device and takes hours.

## Manifest of the runs

The runs are not shipped. They were made before the study had its own
folder, and were moved into `results_survey/` from `surveys/ncldv-ordination/`
on the machine that made them, each with its launch log as `launch.log`.
Their records are of survey schema 15, which this build does not read; they
are to be made again. The example-data tests check them on a machine that
holds them.

The title of the block is the folder, by its path from the root of the
repository. Each line gives a file, by its path in that folder, and each of
its runs as `label:genes`, with the genes that the run surveys separated by
commas.

```manifest-runs title="studies/ncldv-ordination/results_survey"
20261206T174900Z-all-anchors/chart0.h5  capsid+primase+tf2s:capsid,primase
20261206T174900Z-all-anchors/chart1.h5  capsid-polinto+rnapol2+vltf3:capsid-polinto,vltf3
20261206T174900Z-all-anchors/chart2.h5  dnapol+pATPase-polinto+rnapol2:dnapol,pATPase-polinto,rnapol2
20261206T174900Z-all-anchors/chart3.h5  pATPase+rnapol1+tf2s:pATPase,rnapol1,tf2s
20261206T174900Z-all-anchors/ncldv_ordination.h5  capsid+primase+tf2s:capsid,primase capsid-polinto+rnapol2+vltf3:capsid-polinto,vltf3 dnapol+pATPase-polinto+rnapol2:dnapol,pATPase-polinto,rnapol2 pATPase+rnapol1+tf2s:pATPase,rnapol1,tf2s
20261206T191525Z-no-primase-anchor/chart0.h5  capsid+tf2s+vltf3:capsid
20261206T191525Z-no-primase-anchor/chart1.h5  capsid-polinto+tf2s+vltf3:capsid-polinto,primase,vltf3
20261206T191525Z-no-primase-anchor/chart2.h5  dnapol+pATPase-polinto+rnapol2:dnapol,pATPase-polinto,rnapol2
20261206T191525Z-no-primase-anchor/chart3.h5  pATPase+rnapol1+tf2s:pATPase,rnapol1,tf2s
20261206T191525Z-no-primase-anchor/ncldv_ordination.h5  capsid+tf2s+vltf3:capsid capsid-polinto+tf2s+vltf3:capsid-polinto,primase,vltf3 dnapol+pATPase-polinto+rnapol2:dnapol,pATPase-polinto,rnapol2 pATPase+rnapol1+tf2s:pATPase,rnapol1,tf2s
20261206T202323Z-occupancy-0.8/chart0.h5  capsid+pATPase-polinto+tf2s:capsid
20261206T202323Z-occupancy-0.8/chart1.h5  capsid-polinto+primase+vltf3:capsid-polinto,primase,vltf3
20261206T202323Z-occupancy-0.8/chart2.h5  dnapol+pATPase+rnapol2:dnapol,pATPase,rnapol2
20261206T202323Z-occupancy-0.8/chart3.h5  pATPase-polinto+rnapol1+tf2s:pATPase-polinto,rnapol1,tf2s
20261206T202323Z-occupancy-0.8/ncldv_ordination.h5  capsid+pATPase-polinto+tf2s:capsid capsid-polinto+primase+vltf3:capsid-polinto,primase,vltf3 dnapol+pATPase+rnapol2:dnapol,pATPase,rnapol2 pATPase-polinto+rnapol1+tf2s:pATPase-polinto,rnapol1,tf2s
20261206T211253Z-all-anchors-s1/chart0.h5  capsid+primase+tf2s:capsid,primase
20261206T211253Z-all-anchors-s1/chart1.h5  capsid-polinto+rnapol2+vltf3:capsid-polinto,vltf3
20261206T211253Z-all-anchors-s1/ncldv_ordination.h5  capsid+primase+tf2s:capsid,primase capsid-polinto+rnapol2+vltf3:capsid-polinto,vltf3
20261206T221139Z-no-primase-anchor-s1/chart0.h5  capsid+tf2s+vltf3:capsid
20261206T221139Z-no-primase-anchor-s1/chart1.h5  capsid-polinto+tf2s+vltf3:capsid-polinto,primase,vltf3
20261206T221139Z-no-primase-anchor-s1/ncldv_ordination.h5  capsid+tf2s+vltf3:capsid capsid-polinto+tf2s+vltf3:capsid-polinto,primase,vltf3
20261206T230101Z-all-anchors-s2/chart0.h5  capsid+primase+tf2s:capsid,primase
20261206T230101Z-all-anchors-s2/chart1.h5  capsid-polinto+rnapol2+vltf3:capsid-polinto,vltf3
20261206T230101Z-all-anchors-s2/ncldv_ordination.h5  capsid+primase+tf2s:capsid,primase capsid-polinto+rnapol2+vltf3:capsid-polinto,vltf3
20261207T000056Z-no-primase-anchor-s2/chart0.h5  capsid+tf2s+vltf3:capsid
20261207T000056Z-no-primase-anchor-s2/chart1.h5  capsid-polinto+tf2s+vltf3:capsid-polinto,primase,vltf3
20261207T000056Z-no-primase-anchor-s2/ncldv_ordination.h5  capsid+tf2s+vltf3:capsid capsid-polinto+tf2s+vltf3:capsid-polinto,primase,vltf3
20261207T010128Z-all-anchors-s3/chart0.h5  capsid+primase+tf2s:capsid,primase
20261207T010128Z-all-anchors-s3/chart1.h5  capsid-polinto+rnapol2+vltf3:capsid-polinto,vltf3
20261207T010128Z-all-anchors-s3/ncldv_ordination.h5  capsid+primase+tf2s:capsid,primase capsid-polinto+rnapol2+vltf3:capsid-polinto,vltf3
20261207T020009Z-no-primase-anchor-s3/chart0.h5  capsid+tf2s+vltf3:capsid
20261207T020009Z-no-primase-anchor-s3/chart1.h5  capsid-polinto+tf2s+vltf3:capsid-polinto,primase,vltf3
20261207T020009Z-no-primase-anchor-s3/ncldv_ordination.h5  capsid+tf2s+vltf3:capsid capsid-polinto+tf2s+vltf3:capsid-polinto,primase,vltf3
20261207T024423Z-all-anchors-s4/chart0.h5  capsid+primase+tf2s:capsid,primase
20261207T024423Z-all-anchors-s4/chart1.h5  capsid-polinto+rnapol2+vltf3:capsid-polinto,vltf3
20261207T024423Z-all-anchors-s4/ncldv_ordination.h5  capsid+primase+tf2s:capsid,primase capsid-polinto+rnapol2+vltf3:capsid-polinto,vltf3
20261207T033959Z-no-primase-anchor-s4/chart0.h5  capsid+tf2s+vltf3:capsid
20261207T033959Z-no-primase-anchor-s4/chart1.h5  capsid-polinto+tf2s+vltf3:capsid-polinto,primase,vltf3
20261207T033959Z-no-primase-anchor-s4/ncldv_ordination.h5  capsid+tf2s+vltf3:capsid capsid-polinto+tf2s+vltf3:capsid-polinto,primase,vltf3
```
