# Nucleocytoviricota marker alignments

The ten marker protein alignments at the top of this folder, and `core/`, are
the inputs of the *Nucleocytoviricota* example surveys distributed with
hifuku. The tests of hifuku do not read them; they read copies in
`datasets/fixtures/ncldv_markers/`.

## Manifests of the example surveys

The surveys made from these alignments live in `surveys/`, which the
repository does not hold. `tests/test_example_data.py` checks each survey that
a machine holds against its manifest here, with `pytest --datasets -m
datasets`: the folder holds exactly the files listed, and each file holds
exactly the runs and genes listed.

A `manifest-segments` block names a folder by its path from the root of the
repository. Each line gives a
file, the gene it surveys, and the segments of its runs: `L1-L<k>` are the runs
labeled `<file stem>-L1` to `<file stem>-L<k>`, and a token such as `P1` is the
run labeled `<file stem>-P1`.

```manifest-segments surveys/move-mix/explore-20261124T041851Z
capsid-polinto__m0-s0.h5  capsid-polinto  L1-L21 P1 P2 P3 P4 P5 P6
capsid-polinto__m0-s1.h5  capsid-polinto  L1-L24 P1 P2 P3 P4 P5 P6
capsid-polinto__m0-s2.h5  capsid-polinto  L1-L24 P1 P2 P3 P4 P5 P6
capsid-polinto__m0-s3.h5  capsid-polinto  L1-L20 P1 P2 P3 P4 P5 P6
capsid-polinto__m0-s4.h5  capsid-polinto  L1-L21 P1 P2 P3 P4 P5 P6
capsid-polinto__m1-s0.h5  capsid-polinto  L1-L24 P1 P2 P3 P4 P5 P6
capsid-polinto__m1-s1.h5  capsid-polinto  L1-L24 P1 P2 P3 P4 P5 P6
capsid-polinto__m1-s2.h5  capsid-polinto  L1-L18 P1 P2 P3 P4 P5 P6
capsid-polinto__m1-s3.h5  capsid-polinto  L1-L23 P1 P2 P3 P4 P5 P6
capsid-polinto__m1-s4.h5  capsid-polinto  L1-L24 P1 P2 P3 P4 P5 P6
capsid-polinto__m2-s0.h5  capsid-polinto  L1-L15 P1 P2 P3 P4 P5 P6
capsid-polinto__m2-s1.h5  capsid-polinto  L1-L24 P1 P2 P3 P4 P5 P6
capsid-polinto__m2-s2.h5  capsid-polinto  L1-L16 P1 P2 P3 P4 P5 P6
capsid-polinto__m2-s3.h5  capsid-polinto  L1-L23 P1 P2 P3 P4 P5 P6
capsid-polinto__m2-s4.h5  capsid-polinto  L1-L15 P1 P2 P3 P4 P5 P6
capsid-polinto__m3-s0.h5  capsid-polinto  L1-L24 P1 P2 P3 P4 P5 P6
capsid-polinto__m3-s1.h5  capsid-polinto  L1-L24 P1 P2 P3 P4 P5 P6
capsid-polinto__m3-s2.h5  capsid-polinto  L1-L24 P1 P2 P3 P4 P5 P6
capsid-polinto__m3-s3.h5  capsid-polinto  L1-L21 P1 P2 P3 P4 P5 P6
capsid-polinto__m3-s4.h5  capsid-polinto  L1-L24 P1 P2 P3 P4 P5 P6
capsid-polinto__m4-s0.h5  capsid-polinto  L1-L24 P1 P2 P3 P4 P5 P6
capsid-polinto__m4-s1.h5  capsid-polinto  L1-L24 P1 P2 P3 P4 P5 P6
capsid-polinto__m4-s2.h5  capsid-polinto  L1-L24 P1 P2 P3 P4 P5 P6
capsid-polinto__m4-s3.h5  capsid-polinto  L1-L24 P1 P2 P3 P4 P5 P6
capsid-polinto__m4-s4.h5  capsid-polinto  L1-L24 P1 P2 P3 P4 P5 P6
primase__m0-s0.h5  primase  L1-L11 P1 P2 P3 P4 P5 P6
primase__m0-s1.h5  primase  L1-L21 P1 P2 P3 P4 P5 P6
primase__m0-s2.h5  primase  L1-L24 P1 P2 P3 P4 P5 P6
primase__m0-s3.h5  primase  L1-L8 P1 P2 P3 P4 P5 P6
primase__m0-s4.h5  primase  L1-L13 P1 P2 P3 P4 P5 P6
primase__m1-s0.h5  primase  L1-L10 P1 P2 P3 P4 P5 P6
primase__m1-s1.h5  primase  L1-L16 P1 P2 P3 P4 P5 P6
primase__m1-s2.h5  primase  L1-L24 P1 P2 P3 P4 P5 P6
primase__m1-s3.h5  primase  L1-L13 P1 P2 P3 P4 P5 P6
primase__m1-s4.h5  primase  L1-L24 P1 P2 P3 P4 P5 P6
primase__m2-s0.h5  primase  L1-L24 P1 P2 P3 P4 P5 P6
primase__m2-s1.h5  primase  L1-L12 P1 P2 P3 P4 P5 P6
primase__m2-s2.h5  primase  L1-L24 P1 P2 P3 P4 P5 P6
primase__m2-s3.h5  primase  L1-L14 P1 P2 P3 P4 P5 P6
primase__m2-s4.h5  primase  L1-L24 P1 P2 P3 P4 P5 P6
primase__m3-s0.h5  primase  L1-L12 P1 P2 P3 P4 P5 P6
primase__m3-s1.h5  primase  L1-L24 P1 P2 P3 P4 P5 P6
primase__m3-s2.h5  primase  L1-L24 P1 P2 P3 P4 P5 P6
primase__m3-s3.h5  primase  L1-L24 P1 P2 P3 P4 P5 P6
primase__m3-s4.h5  primase  L1-L24 P1 P2 P3 P4 P5 P6
primase__m4-s0.h5  primase  L1-L24 P1 P2 P3 P4 P5 P6
primase__m4-s1.h5  primase  L1-L24 P1 P2 P3 P4 P5 P6
primase__m4-s2.h5  primase  L1-L24 P1 P2 P3 P4 P5 P6
primase__m4-s3.h5  primase  L1-L24 P1 P2 P3 P4 P5 P6
primase__m4-s4.h5  primase  L1-L24 P1 P2 P3 P4 P5 P6
rnapol2__m0-s0.h5  rnapol2  L1-L3 P1 P2 P3 P4 P5 P6
rnapol2__m0-s1.h5  rnapol2  L1-L4 P1 P2 P3 P4 P5 P6
rnapol2__m0-s2.h5  rnapol2  L1-L4 P1 P2 P3 P4 P5 P6
rnapol2__m0-s3.h5  rnapol2  L1-L4 P1 P2 P3 P4 P5 P6
rnapol2__m0-s4.h5  rnapol2  L1-L4 P1 P2 P3 P4 P5 P6
rnapol2__m1-s0.h5  rnapol2  L1-L5 P1 P2 P3 P4 P5 P6
rnapol2__m1-s1.h5  rnapol2  L1-L4 P1 P2 P3 P4 P5 P6
rnapol2__m1-s2.h5  rnapol2  L1-L6 P1 P2 P3 P4 P5 P6
rnapol2__m1-s3.h5  rnapol2  L1-L4 P1 P2 P3 P4 P5 P6
rnapol2__m1-s4.h5  rnapol2  L1-L5 P1 P2 P3 P4 P5 P6
rnapol2__m2-s0.h5  rnapol2  L1-L8 P1 P2 P3 P4 P5 P6
rnapol2__m2-s1.h5  rnapol2  L1-L5 P1 P2 P3 P4 P5 P6
rnapol2__m2-s2.h5  rnapol2  L1-L6 P1 P2 P3 P4 P5 P6
rnapol2__m2-s3.h5  rnapol2  L1-L8 P1 P2 P3 P4 P5 P6
rnapol2__m2-s4.h5  rnapol2  L1-L5 P1 P2 P3 P4 P5 P6
rnapol2__m3-s0.h5  rnapol2  L1-L4 P1 P2 P3 P4 P5 P6
rnapol2__m3-s1.h5  rnapol2  L1-L5 P1 P2 P3 P4 P5 P6
rnapol2__m3-s2.h5  rnapol2  L1-L5 P1 P2 P3 P4 P5 P6
rnapol2__m3-s3.h5  rnapol2  L1-L4 P1 P2 P3 P4 P5 P6
rnapol2__m3-s4.h5  rnapol2  L1-L8 P1 P2 P3 P4 P5 P6
rnapol2__m4-s0.h5  rnapol2  L1-L24 P1 P2 P3 P4 P5 P6
rnapol2__m4-s1.h5  rnapol2  L1-L24 P1 P2 P3 P4 P5 P6
rnapol2__m4-s2.h5  rnapol2  L1-L17 P1 P2 P3 P4 P5 P6
rnapol2__m4-s3.h5  rnapol2  L1-L21 P1 P2 P3 P4 P5 P6
rnapol2__m4-s4.h5  rnapol2  L1-L18 P1 P2 P3 P4 P5 P6
vltf3__m0-s0.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m0-s1.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m0-s2.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m0-s3.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m0-s4.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m1-s0.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m1-s1.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m1-s2.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m1-s3.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m1-s4.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m2-s0.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m2-s1.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m2-s2.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m2-s3.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m2-s4.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m3-s0.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m3-s1.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m3-s2.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m3-s3.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m3-s4.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m4-s0.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m4-s1.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m4-s2.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m4-s3.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
vltf3__m4-s4.h5  vltf3  L1-L24 P1 P2 P3 P4 P5 P6
```

A `manifest-runs` block names a folder by its path from the root of the
repository. Each line gives a
file, by its path in that folder, and each of its runs as `label:genes`, with
the genes that the run surveys separated by commas.

```manifest-runs surveys/ncldv-ordination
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
