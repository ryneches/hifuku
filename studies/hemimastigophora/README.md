# Hemimastigophora gene alignments

**Files:** [`studies/hemimastigophora/`](https://github.com/ryneches/hifuku/tree/main/studies/hemimastigophora)
on GitHub.

The 351 per-gene protein alignments over 104 eukaryotes from the
phylogenomic analysis that placed Hemimastigophora among the eukaryotes,
screened for errors and trimmed, with the authors' key to the taxon codes
and a table that annotates each gene. Archives of 15 groups of genes are
ready to drop on the browser page. Five runs are shipped: the screen
(`results_screen/20261229T080240Z`), the trimmed alignments
(`results_trimmed/20261229T080246Z`), the gene table
(`results_genes/20261229T080355Z`), the key to the taxon codes
(`results_species/20261229T080357Z`) and the group archives
(`results_groups/20261229T084047Z`). `build.py` makes each of them again
from its sources.

## Source

The alignments are the authors' deposit of the data of Lax et al. (2018),
"Data from: Hemimastigophora is a novel supra-kingdom-level lineage of
Eukaryotes" (Lax, Eglit, Eme, Bertrand, Roger and Simpson, 21 August 2019),
on Dryad (<https://doi.org/10.5061/dryad.n5g39d7>) and on Zenodo
(<https://zenodo.org/records/4986647>), under CC0. The deposit also holds
micrographs, small-subunit rDNA, transcriptome assemblies, the concatenated
alignments with their trees, and the alignments of a few genes that not all
eukaryotes carry. The study takes one file of it,
`5_individual gene alignments.zip`, which holds one amino acid alignment for
each gene, named by the gene.

The genes are the 351 of the eukaryote dataset of Brown et al. (2018), to
which Lax et al. added the hemimastigote sequences. Table S2 of Brown et al.
annotates them.

The paper also has supplementary information at the publisher: a reporting
summary and three Supplementary Tables. Table 1 lists environmental rDNA
reads of hemimastigotes, and Table 3 lists genes of deep origin found in
them. Table 2 is the authors' key to the taxon codes, which the species
step reads. The study takes Table 2 from a capture of 10 December 2021 in
the Wayback Machine of the Internet Archive, because the publisher's servers
were offline when the study was built.

<div class="admonition note" markdown>
<p class="admonition-title">The Springer Nature outage of December 2026</p>

On 24 December 2026, Springer Nature took Nature, Springer Nature Link,
BioMed Central and its manuscript system (SNAPP) offline, after it
"uncovered evidence of a cybersecurity incident". A statement of 25 December
said that "There is currently no evidence that customer data has been
impacted". A notice of 27 December said: "It is anticipated that access will
be restored in a phased approach starting in the coming week. For the time
being, websites and publishing systems remain suspended." The publisher did
not say what had happened, whether anyone had taken data, or on what date
access would return.

On 29 December 2026, when this study was built, `www.nature.com`,
`link.springer.com`, `www.springernature.com` and
`static-content.springer.com`, which serves the supplementary files of
Nature articles, all returned HTTP 503. The study could not get Supplementary
Table 2 from its publisher, so the species step reads the capture in the
Internet Archive and checks it against an MD5. When the publisher's servers
return, the file at its original address can be compared with that MD5.

- Gatlan, S. "Academic publishing giant Springer Nature hit by cyberattack." *BleepingComputer*. <https://www.bleepingcomputer.com/news/security/academic-publishing-giant-springer-nature-hit-by-cyberattack/>
- Constantin, A. M. "Nature's publisher expects its sites to start returning this week." *TNW*, 26 December 2026, updated 28 December 2026. <https://thenextweb.com/news/springer-nature-cybersecurity-incident-nature-offline>
- Cakmak, B. N. "Cybersecurity incident at Springer Nature disrupts access to scientific publications worldwide." *Anadolu Agency*, 27 December 2026. <https://aa.com.tr/en/science-technology/cybersecurity-incident-at-springer-nature-disrupts-access-to-scientific-publications-worldwide/4172417>
</div>

## The trimmed alignments

The deposited alignments are not trimmed. The authors trimmed each gene with
BMGE before they inferred its single-gene tree. They concatenated the
untrimmed alignments and trimmed the concatenation separately, with other
options (`-h 0.42 -g 1`). The trimmed step first sets aside the sequences
that the [errata](#errata) list. Then it applies the authors' single-gene
options (`-m BLOSUM30 -h 0.5 -g 0.2`) with BMGE 1.12.

- 350 alignments. The errata set aside one gene, `AMP2B`, which duplicates
  `metap2`, and 63 sequences in 30 other genes. The file stem is the gene
  name, from `AAP` to `YKT6`; a few names are in lower case, such as `xpb`
  and `nsf1-H`.
- 57 to 1232 columns in an alignment, median 275.5, and 104,027 in all. The
  351 deposited alignments have 303,493 columns in all, median 683.
- BMGE leaves out 24 sequences in 11 genes, each of which keeps no residue
  or almost none in the columns that BMGE selects. The run log names the 11
  genes.
- 26 to 102 taxa in an alignment, median 82.
- The symbols are the 20 amino acids, `X` and gaps. `load_alignment` reads
  every file as protein.

Without the errata, the trimmed step reproduces the counts of Supplementary
Table 2 of Lax et al. (2018). Each of the 104 taxa has the number of genes
and the number of sites that the table gives it, where a site is a column
in which the taxon has a residue or `X`. So the table counts the
per-gene trimmed alignments, and its gene counts are lower than those of
the deposit by the 24 sequences that BMGE leaves out.

Of the 61,075 pairs of genes, these share fewer taxa than each metric needs
to give a distance:

| Metric | Shared taxa needed | Pairs with fewer | Pairs that clear it |
| - | -: | -: | -: |
| quartet (the default) | 25 | 422 | 99.3% |
| branch score | 35 | 2171 | 96.4% |

`SYNJ` carries 26 taxa, the fewest of any gene. Under the quartet metric 233
of its 349 pairs fall short, and under the branch score all 349 do.

## Genes

`results_genes/20261229T080355Z/genes.tsv` gives, for each gene, the columns
of Table S2 of Brown et al. (2018), sheet "Reference Ortholog Queries":

- `gene`: the gene name, as the alignment files use it.
- `orthomcl`: the OrthoMCL v5 ortholog group.
- `swissprot`: the Swiss-Prot entry name of the query protein.
- `description`: the Swiss-Prot description of the query protein.
- `query`: the source of the query sequence, most often a protein of
  *Arabidopsis thaliana* or *Homo sapiens*.

A gene name is not always the name of its protein. For example, `arpc1` is
an AP-1 complex subunit, and `ar21` is the Arp2/3 complex subunit. The
`swissprot` and `description` columns name the protein.

## Gene groups

The groups step puts 236 of the genes in 15 groups, and writes one ZIP
archive for each group with the trimmed alignments of its genes. To load a
group as one data set, drop its archive on the
[browser page](https://ryneches.github.io/hifuku/app/). The page reads the
alignments inside the archive and needs no other file.

<div class="admonition note" markdown>
<p class="admonition-title">Our own selection, for convenience</p>

These groups are our own selection, and they are somewhat opinionated.
Neither Lax et al. (2018) nor Brown et al. (2018) groups the genes. We
assigned most genes from the description of their query protein in
`genes.tsv`. We placed some from what is known of the protein, not from its
description: ten of the 15 genes of `cilium`, for example. Other groupings
are equally defensible. A gene is in one group at most, and 115 genes,
`SYNJ` among them, are in none. For another selection, drop any set of
files from the trimmed run, or edit `groups.tsv` and run the groups step.
</div>

| Archive | Genes | Taxa | Core | Median columns | Contents |
| - | -: | -: | -: | -: | - |
| [`classic-markers`](https://github.com/ryneches/hifuku/raw/main/studies/hemimastigophora/results_groups/20261229T084047Z/hemimastigophora-classic-markers.zip) | 13 | 104 | 17 | 550 | EF-1α, EF-2, actin, α-, β- and γ-tubulin, cytosolic and mitochondrial HSP70, HSP90, cpn60, and the largest subunits of RNA polymerases I, II and III |
| [`cct-chaperonin`](https://github.com/ryneches/hifuku/raw/main/studies/hemimastigophora/results_groups/20261229T084047Z/hemimastigophora-cct-chaperonin.zip) | 8 | 104 | 65 | 491 | the eight subunits of the CCT chaperonin |
| [`v-atpase`](https://github.com/ryneches/hifuku/raw/main/studies/hemimastigophora/results_groups/20261229T084047Z/hemimastigophora-v-atpase.zip) | 7 | 103 | 72 | 276 | subunits A, B, C, E, a, c and d of the V-type proton ATPase |
| [`proteasome`](https://github.com/ryneches/hifuku/raw/main/studies/hemimastigophora/results_groups/20261229T084047Z/hemimastigophora-proteasome.zip) | 24 | 104 | 39 | 240 | the six α and six β subunits of the 20S core, and six ATPase and six non-ATPase regulatory subunits of the 26S proteasome |
| [`ribosomal-small-subunit`](https://github.com/ryneches/hifuku/raw/main/studies/hemimastigophora/results_groups/20261229T084047Z/hemimastigophora-ribosomal-small-subunit.zip) | 21 | 104 | 46 | 137 | proteins of the small ribosomal subunit |
| [`ribosomal-large-subunit`](https://github.com/ryneches/hifuku/raw/main/studies/hemimastigophora/results_groups/20261229T084047Z/hemimastigophora-ribosomal-large-subunit.zip) | 34 | 104 | 21 | 147 | proteins of the large ribosomal subunit |
| [`ribosome-biogenesis`](https://github.com/ryneches/hifuku/raw/main/studies/hemimastigophora/results_groups/20261229T084047Z/hemimastigophora-ribosome-biogenesis.zip) | 13 | 103 | 40 | 243 | nucleolar GTPases, rRNA modification enzymes and other factors of ribosome assembly and export |
| [`translation`](https://github.com/ryneches/hifuku/raw/main/studies/hemimastigophora/results_groups/20261229T084047Z/hemimastigophora-translation.zip) | 20 | 104 | 15 | 375.5 | initiation and release factors, enzymes that modify translation factors, and five aminoacyl-tRNA synthetases |
| [`vesicle-coats`](https://github.com/ryneches/hifuku/raw/main/studies/hemimastigophora/results_groups/20261229T084047Z/hemimastigophora-vesicle-coats.zip) | 13 | 103 | 26 | 352 | subunits of the AP adaptor complexes, of COPI and COPII, and clathrin |
| [`vesicle-fusion`](https://github.com/ryneches/hifuku/raw/main/studies/hemimastigophora/results_groups/20261229T084047Z/hemimastigophora-vesicle-fusion.zip) | 12 | 104 | 17 | 256 | NSF, α-SNAP, SNARE-associated proteins, and proteins of endosomal sorting and membrane traffic |
| [`respiration`](https://github.com/ryneches/hifuku/raw/main/studies/hemimastigophora/results_groups/20261229T084047Z/hemimastigophora-respiration.zip) | 16 | 103 | 26 | 289 | subunits of respiratory complexes I, II and III, enzymes of the TCA cycle and of pyruvate dehydrogenase, ETF α, SCO1 and COQ4 |
| [`cilium`](https://github.com/ryneches/hifuku/raw/main/studies/hemimastigophora/results_groups/20261229T084047Z/hemimastigophora-cilium.zip) | 15 | 77 | 22 | 233 | axonemal dyneins, intraflagellar transport proteins and other proteins of the cilium |
| [`dna-replication-repair`](https://github.com/ryneches/hifuku/raw/main/studies/hemimastigophora/results_groups/20261229T084047Z/hemimastigophora-dna-replication-repair.zip) | 15 | 103 | 20 | 360 | MCM helicase subunits, ribonucleotide reductase, topoisomerase I, repair proteins, the four core histones and TATA-binding protein |
| [`ubiquitin-like`](https://github.com/ryneches/hifuku/raw/main/studies/hemimastigophora/results_groups/20261229T084047Z/hemimastigophora-ubiquitin-like.zip) | 9 | 104 | 33 | 196 | enzymes that attach ubiquitin, SUMO and NEDD8, subunits of the COP9 signalosome, and ubiquitin |
| [`signaling`](https://github.com/ryneches/hifuku/raw/main/studies/hemimastigophora/results_groups/20261229T084047Z/hemimastigophora-signaling.zip) | 16 | 104 | 6 | 270.5 | proteins of the TOR complexes, AKT, the Rheb and Rag GTPases, protein phosphatases and G-protein subunits |

`Taxa` counts the taxa that have at least one gene of the group, and `Core`
the taxa that have every gene of the group. The cilium group has 77 taxa.
Most of the 27 taxa with none of its genes have no cilium, such as the six
red algae, *Dictyostelium* and *Coprinus*. But *Collodictyon*, *Telonema*
and *Mastigamoeba* are flagellates, so for them the absence is more likely
a gap in the data.

No two genes of a group share fewer than 25 taxa, the floor of the quartet
metric, which the page uses by default. With the branch score, whose floor
is 35 taxa, 11 pairs of genes in `signaling` fall below the floor. Such a
pair has no distance, and the chart search gives it no weight.

`results_groups/20261229T084047Z/summary.tsv` gives these numbers for each
group, and also counts the pairs below each floor.

## Taxon codes

The alignments label each taxon with a short code, such as `AcanGEN` or
`Ampqueen`. The deposit gives no key to the codes, but Supplementary Table 2
of Lax et al. (2018) does. The species step copies it to
`results_species/20261229T080357Z/species.tsv`, with the columns:

- `code`: the label in the alignments.
- `name`: the name of the tip in the trees of the paper.
- `species`: the species of the taxon.
- `group`: the heading of the table above the row, such as
  `Discoba + Metamonada` or `Orphan lineages`.
- `genes`, `sites`: the genes and the sites of the taxon in the per-gene
  trimmed alignments.
- `source`: the source of the data of the taxon, such as a culture
  collection strain, an MMETSP transcriptome or an NCBI record.

The step copies each name as the table prints it. Errata 7 to 13 give the
names that the table misspells.

Before the table was found, `taxa.tsv` was made from the figures of the
paper. It matches each code to its tip in Extended Data Fig. 4, the tree of
the 104-taxon concatenation. Its columns:

- `code`: the label in the alignments.
- `label`: the tip label as the figure prints it. Most are genus names, and
  some name a culture collection strain, such as `Pavlovales CCMP2436`.
- `group`: the group of the colored bar beside the tip in the figure.
- `match`: how the code was matched to the tip.
- `note`: a remark on the code or the label, where there is one.

The deposit holds the same tree with the codes as tip labels
(`CAT_104tax_h0.42_g1.bmge.fas.UFboot.treefile`). A code was matched to a
tip in one of three ways:

| `match` | Rule | Codes |
| - | - | -: |
| name | The code abbreviates the label, and the tip has the same place in the deposited tree as in the figure. | 91 |
| branch length | The codes of two sister tips do not tell them apart. In each pair, the code with the longer terminal branch in the deposited tree is the tip that the figure draws longer. | 8 |
| place | The code does not abbreviate the label. The sister group of the tip in the deposited tree identifies it. | 5 |

Supplementary Table 2 agrees with all 104 matches of `taxa.tsv`, the 13 by
branch length or by place among them. Two codes abbreviate another name of
the species than the figure and the table give it: `Trimpyri` abbreviates
*Trimastix pyriformis*, which they call *Paratrimastix pyriformis*, and
`AndaInca` abbreviates *Andalucia incarcerata*, which they call *Stygiella
incarcerata*. *Telonema* and *Picozoa* PB58411a carry an unlabeled bar, so
their `group` in `taxa.tsv` is empty. Erratum 6 corrects one label of the
figure.

## Errata

Each entry gives a mistake in the data, how it was found, and what the study
does about it. Where the data cannot tell which of two readings is right,
the entry counts as a mistake, and the study sets the data aside. Errata 1
to 5 are in the alignments. `errata.tsv` lists the sequences that each of
them sets aside, and the trimmed step leaves these sequences out before it
trims. The study changes no residue of a sequence that it keeps. Errata 6
to 13 are in the names that the figure and Supplementary Table 2 print. They
change no data: `taxa.tsv` and `species.tsv` keep each name as printed, and
the entry gives the correction.

### The screens

Two screens of the screen step find the candidates, in
`results_screen/20261229T080240Z`:

- **Similar sequences** (`similar.tsv`). For two sequences of a gene, the
  screen counts the columns where both have a residue, and the columns of
  these where the residues differ. It also sums, over the same columns, the
  rate of each column: the probability that two members of the gene differ
  there. The ratio of the differences to that sum is the distance of the two
  taxa in the gene, and its median over the genes is their typical distance.
  A pair is a candidate when it differs at no more than 2% of the compared
  columns, when its typical distance predicts differences at 10% or more,
  and when the Poisson probability of so few differences is below 10⁻⁸. Of
  about 1.1 million comparisons, 50 are candidates, in 22 pairs of taxa.
  With 5% in place of 10%, the screen adds 8 candidates, none of them a
  new kind: 6 in the tubulins, and two genes between close relatives with
  3 and 8 differences (`Actin` of *Saprolegnia* and *Phytophthora*,
  `nsf1-I` of *Bigelowiella* and *Chlorarachnion*).
- **Shared sequences** (`shared.tsv`). The screen lists each sequence of 50
  or more residues that one taxon has in two genes, either the same in both
  or the shorter inside the longer. It finds 90, in 4 pairs of genes.

Biology explains some candidates as well as an error does, and the study
keeps their sequences:

- **α- and β-tubulin** (`Atub`, `Btub`): 17 candidates in 15 pairs of taxa.
  No other gene has candidates in more than one pair. Some pairs join taxa
  of different groups, such as *Mesostigma*, a green alga, with
  *Percolomonas* or *Reclinomonas*. The candidates follow the gene, not the
  taxa. The tubulins are among the most conserved proteins of eukaryotes,
  and in some lineages they are more conserved than one typical distance
  for each pair of taxa allows. *Saprolegnia* and *Phytophthora* also have
  the same β-tubulin, over 446 residues. The screen does not list them,
  because their typical distance predicts differences at only 8.5% of the
  columns. The 17 include the two hemimastigotes
  (7 differences in 448 columns of α-tubulin, 1 in 334 of β-tubulin), and
  *Paramecium* and *Tetrahymena*, whose β-tubulins are the same over 439
  columns.
- **Five genes with one candidate each**, between two members of one group:
  `arpc1` (*Chrysochromulina* and *Prymnesium*, 7 differences in 428
  columns), `pp2A-b` (*Cyanophora* and *Gloeochaete*, 5 in 297), `arf3`
  (*Ancyromonas* and *Nutomonas*, 3 in 180), `atp6` (*Bigelowiella* and
  *Chlorarachnion*, 2 in 165) and `PP2BC` (*Euglena* and *Eutreptiella*, 2
  in 150). The two sequences of each pair differ, so neither is an exact
  copy of the other. One gene that evolves slowly in one lineage gives this
  pattern. A contaminant from a third, related organism can also give it,
  and the data do not exclude that.
- **The `SPTC2` sequence of *Pleurochrysis***: it has 544 residues, and its
  residues 303 to 528 are the 226 residues of its `SPTLC1` sequence. The two
  genes code the two subunits of serine palmitoyltransferase, which are
  paralogs. The first part fits `SPTC2`: its nearest members are the
  haptophytes *Emiliania* (0.68 identity over 468 columns) and *Prymnesium*
  (0.67). The second part fits `SPTLC1`, with a median identity of 0.48 to
  the other members, where an ordinary member has 0.39. In the `SPTC2`
  alignment, only 6 other taxa have 30 or more residues in the columns of
  the second part. The transcript can be a fusion of the two genes or a
  chimera of the assembly. Either way, each trimmed alignment holds the
  right subunit: BMGE removes every residue of the second part from
  `SPTC2`, and `SPTLC1` keeps it.

### Erratum 1: `AMP2B` and `metap2` are one gene

**Mistake.** The gene set holds methionine aminopeptidase 2 twice: as
`AMP2B`, with 92 taxa, and as `metap2`, with 95. Of the 90 taxa in both
alignments, 81 have the same sequence in both, and 5 have one sequence
inside the other. The other 4, `DictDisc`, `OryzSati`, `Plasmodi` and
`Trypbruc`, have a different sequence in each. Some eukaryotes, among them
*Arabidopsis*, have two copies of this gene (2A and 2B), so both sequences
of a taxon can be real. The data do not tell which copy is the ortholog of
the sequences of the other taxa.

**How found.** Table S2 gives the two genes the same OrthoMCL group
(OG5_127231) and the same Swiss-Prot entry as the query (AMP2B). The
shared-sequence screen lists the 86 taxa. For the 4 taxa, the two sequences
fit the gene equally well. The median identity of each to the other members
of its alignment, in `AMP2B` and in `metap2`, is 0.597 and 0.598
(`DictDisc`), 0.653 and 0.662 (`OryzSati`), 0.536 and 0.589 (`Plasmodi`,
whose `metap2` sequence has 73 residues), and 0.575 and 0.572 (`Trypbruc`).

**Action.** The trimmed step sets aside `AMP2B`, the alignment with fewer
taxa, and the 4 sequences of `metap2` whose taxa have two different
sequences. `metap2` keeps 91 taxa. `CyanMero` and `TriPCT`, which only
`AMP2B` has, lose this gene.

### Erratum 2: `rpo-C` holds the `rpo-B` sequence of three taxa

**Mistake.** `rpo-B` and `rpo-C` are the largest subunits of RNA
polymerases II and III (RPB1 and RPC1), two paralogs. For `ProtAdhe`,
`Spironem` and `VitrBras`, the two alignments hold the same sequence, of
1624, 1006 and 1320 residues. A protein belongs to one of the two families,
so one of the two alignments holds the wrong paralog.

**How found.** The shared-sequence screen. Table S2 gives the two genes the
same OrthoMCL group (OG5_126637). The median identity of each of the three
sequences to the other members is 0.50 to 0.53 in `rpo-B`, where an ordinary
member has 0.38 to 0.74 (median 0.52). In `rpo-C` it is 0.35 to 0.36, below
every ordinary member (0.40 to 0.69, median 0.51). The three sequences are
RPB1.

**Action.** The trimmed step sets aside the three sequences of `rpo-C`.
`rpo-B` keeps them.

### Erratum 3: *Acanthocystis* and *Choanocystis* share sequences in 25 genes

**Mistake.** In 24 genes of ribosomal proteins and in `Actin`, the two
centrohelids have the same sequence (14 genes) or sequences that differ at 1
to 3 columns (11 genes). Over all genes, their typical distance is 0.67
times the average distance of a gene. In `Rpl3`, for example, none of 386
compared columns differ, where their typical distance predicts 93
differences. So in each of the 25 genes, one of the two sequences very
probably comes from the other organism. Contamination between two
transcriptomes affects the most abundant transcripts first, and ribosomal
proteins are among them. Supplementary Table 2 gives one source for the
data of both taxa, "Burki et al 2016".

**How found.** The similar-sequence screen lists 25 candidates for this
pair. No other pair has more than 2.

**Action.** The data do not tell which organism each sequence comes from,
so the trimmed step sets aside the sequences of both taxa in the 25 genes,
50 in all. `errata.tsv` names the genes. The two taxa keep their other
genes.

### Erratum 4: *Cryptosporidium* and *Toxoplasma* have the same EF-1α and EF-2

**Mistake.** The two apicomplexans have the same sequence over all 831
compared columns of `EF2` and all 448 of `ef1alpha`. Their typical distance
predicts 276 and 108 differences.

**How found.** The similar-sequence screen.

**Action.** The data do not tell which of the two taxa the sequences belong
to, so the trimmed step sets aside both sequences in both genes, 4 in all.

### Erratum 5: *Amoebidium* and *Ministeria* have the same `rps15`

**Mistake.** The two taxa have the same sequence over all 149 compared
columns of `rps15`. Their typical distance predicts 47 differences.

**How found.** The similar-sequence screen.

**Action.** The data do not tell which of the two taxa the sequence belongs
to, so the trimmed step sets aside both sequences.

### Erratum 6: Extended Data Fig. 4 prints *Cyanoptyche* for `CyanMero`

**Mistake.** The figure labels two tips *Cyanoptyche*, a glaucophyte. The
second, `CyanMero`, is the sister of *Galdieria* among the red algae.

**How found.** The match of the codes to the tips of the figure. The code
abbreviates *Cyanidioschyzon merolae*, a red alga, and the place of the tip
agrees with it. Supplementary Table 2 names the tip *Cyanidioschyzon* and
the species *Cyanidioschyzon merolae*.

**Action.** `taxa.tsv` gives the label as the figure prints it, and its
note names *Cyanidioschyzon merolae*. The study keeps the sequences.

### Errata 7 to 13: misspelled names

**Mistake.** Each row is one erratum: a name that the figure or
Supplementary Table 2 misspells. The last two columns give the spelling of
the GBIF Backbone and of NCBI Taxonomy, and the `fuzz.ratio` of fuzzywuzzy
between the two spellings.

| Erratum | Code | Printed | Where | GBIF and NCBI | Ratio |
| -: | - | - | - | - | -: |
| 7 | `Emilhuxl` | *Emiliana huxleyi* | figure; Table 2, name and species | *Emiliania huxleyi* | 97 |
| 8 | `Ectosili` | *Ectocaprus siliculosus* | Table 2, species | *Ectocarpus siliculosus* | 95 |
| 9 | `Phytinfe` | *Phytophtora* | Table 2, name | *Phytophthora* | 96 |
| 10 | `Saprdecl` | *Saprolegnia declina* | Table 2, species | *Saprolegnia diclina* | 95 |
| 11 | `Gloewitr` | *Gloeochaete witrockiana* | Table 2, species | *Gloeochaete wittrockiana* | 98 |
| 12 | `Cryppara` | *Cryptomonas paramecium* | Table 2, species | *Cryptomonas paramaecium* | 98 |
| 13 | `VannDIVA` | *Vanella* | Table 2, name and species | *Vannella* | 93 |

**How found.** On 29 December 2026, each species name and each tree name
of the table was looked up in the GBIF Backbone and in NCBI Taxonomy. Each
name that GBIF does not match exactly was scored against the closest name
that either catalog finds. A name counts as misspelled when GBIF has no
exact match for it and the closest name scores 95 or more. Errata 7 to 12
meet this rule. Another name of the same taxon scores 84 or less, such as
*Striomonas longa* against *Nutomonas longa*, and the study does not count
it as an erratum. *Vanella* (erratum 13) scores 93, and GBIF has it only as
a synonym of *Vannella*, with no author. NCBI Taxonomy has no record of
*Vanella*, and the figure prints *Vannella*. Three names differ from their
NCBI record by a letter or two: *Protocruzia adherens*, *Compsopogon
coeruleus* and *Telonema subtilis*. GBIF has each of them as printed, with
its author, so the study does not count them either.

**Action.** `species.tsv`, and `taxa.tsv` for erratum 7, keep each name as
printed. The codes do not change.

## Steps

`build.py` runs six steps. Each writes a new folder,
`results_<step>/<UTC time>/`, with the settings, the commit of the checkout
and the log.

1. **alignments**: downloads the archive from Zenodo, about 6 MB, checks it
   against the MD5 that the record states
   (`cc91620653ffb7d2c49fca90de5d4e2f`), and extracts the 351 alignments.
   The run records the source, the checksum and the time of the download
   (`source.txt`).
2. **screen**: runs the two [screens](#the-screens) on every alignment of a
   named alignments run, and keeps a copy of its `source.txt`. The settings
   record the thresholds.
3. **trimmed**: sets aside the sequences that `errata.tsv` lists, trims
   every remaining alignment of a named alignments run with BMGE, and keeps
   a copy of `errata.tsv` and of the `source.txt` of the alignments run. The
   settings record the BMGE version.
4. **genes**: reads Table S2 from the supplementary archive of Brown et al.
   (2018), checks the archive against its MD5
   (`ea2760d7a1e425a3a81b440a3466fd88`), and writes `genes.tsv`. The run
   records the source, the checksum and the time (`source.txt`).
5. **species**: downloads Supplementary Table 2 of Lax et al. (2018) from
   its capture of 10 December 2021 in the Wayback Machine, about 22 kB,
   checks it against its MD5 (`24c9d3b7ce3611df11fcb5849d0092a1`), and
   writes `species.tsv`. The run records the original address, the capture,
   the checksum and the time (`source.txt`).
6. **groups**: reads `groups.tsv` and a named trimmed run, and writes one
   ZIP archive for each group, `hemimastigophora-<group>.zip`. Each
   archive holds the alignments of the group in a folder of the same name,
   copied from the trimmed run without a change. Each entry has the same
   fixed time, so a new run writes the same archives. The run also writes
   `summary.tsv`, and keeps a copy of `groups.tsv` and of the `source.txt`
   of the trimmed run.

```
python studies/hemimastigophora/build.py alignments
python studies/hemimastigophora/build.py screen --alignments <time>
python studies/hemimastigophora/build.py trimmed --alignments <time>
python studies/hemimastigophora/build.py genes --supplement <evy014_supp.zip>
python studies/hemimastigophora/build.py species
python studies/hemimastigophora/build.py groups --trimmed <time>
```

The trimmed step needs BMGE on the `PATH` as the command `bmge`, which the
`bmge` package of Bioconda provides. The genes and species steps need
`openpyxl`. The genes step also needs a
copy of `evy014_supp.zip`, which you download from the Supplementary Data of
the article (<https://doi.org/10.1093/gbe/evy014>). The journal serves the
archive only through a link that it signs for each visitor, so the step
cannot download it.

The alignments step does not extract the macOS metadata of the archive
(`__MACOSX/`, `.DS_Store`). Three descriptions in Table S2 end in a second
record after ` >gi|`, which the genes step removes.

The shipped runs `results_screen/20261229T080240Z` and
`results_trimmed/20261229T080246Z` read the alignments run
`20261229T080233Z`, which is not shipped. A new alignments run extracts the
same files, because the step checks the archive against its MD5.

<div class="admonition info" markdown>
<p class="admonition-title">Sources</p>

- Lax, G., Eglit, Y., Eme, L., Bertrand, E. M., Roger, A. J., & Simpson, A. G. B. (2018). Hemimastigophora is a novel supra-kingdom-level lineage of eukaryotes. *Nature*, **564**(7736), 410-414. The phylogenomic analysis whose per-gene alignments the deposit holds, the BMGE options of its single-gene trees, the tree of Extended Data Fig. 4, and Supplementary Table 2, the key to the taxon codes.
- [:material-lock: DOI](https://doi.org/10.1038/s41586-018-0708-8) · [:material-database-outline: Dryad](https://doi.org/10.5061/dryad.n5g39d7) · [:material-database-outline: Zenodo](https://zenodo.org/records/4986647) · [:material-archive-outline: Supplementary Table 2, Wayback Machine](https://web.archive.org/web/20211210230306/https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-018-0708-8/MediaObjects/41586_2018_708_MOESM3_ESM.xlsx)
- Brown, M. W., Heiss, A. A., Kamikawa, R., Inagaki, Y., Yabuki, A., Tice, A. K., Shiratori, T., Ishida, K.-I., Hashimoto, T., Simpson, A. G. B., & Roger, A. J. (2018). Phylogenomics places orphan protistan lineages in a novel eukaryotic super-group. *Genome Biology and Evolution*, **10**(2), 427-433. The 351 genes, and Table S2, which annotates them.
- [:material-lock-open-variant: DOI](https://doi.org/10.1093/gbe/evy014)
- Criscuolo, A., & Gribaldo, S. (2010). BMGE (Block Mapping and Gathering with Entropy): a new software for selection of phylogenetic informative regions from multiple sequence alignments. *BMC Evolutionary Biology*, **10**, 210. The trimming program of the trimmed step.
- [:material-lock-open-variant: DOI](https://doi.org/10.1186/1471-2148-10-210)
- [:material-code-tags: `load_alignment`](https://ryneches.github.io/hifuku/api/alignment/#hifuku.alignment.load_alignment)
</div>
