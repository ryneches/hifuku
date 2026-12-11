# Review: Latency hiding, throughput bounds and batch size, for the walker count of a device survey

!!! info "Citations"
    - **Little, J. D. C. (1961).** A proof for the queuing formula: L = λW.
      *Operations Research*, **9**(3), 383-387.
      [:material-lock: DOI](https://doi.org/10.1287/opre.9.3.383)
      Bibliography key `little1961queuing`.
    - **Volkov, V. (2016).** *Understanding Latency Hiding on GPUs*. PhD
      thesis, University of California, Berkeley. Technical Report
      UCB/EECS-2016-143.
      [:material-web: Report](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/EECS-2016-143.html)
      Bibliography key `volkov2016latency`.
    - **Hong, S., & Kim, H. (2009).** An analytical model for a GPU
      architecture with memory-level and thread-level parallelism awareness.
      *Proceedings of the 36th Annual International Symposium on Computer
      Architecture (ISCA '09)*, 152-163.
      [:material-lock: DOI](https://doi.org/10.1145/1555754.1555775)
      Bibliography key `hong2009analytical`.
    - **Williams, S., Waterman, A., & Patterson, D. (2009).** Roofline: an
      insightful visual performance model for multicore architectures.
      *Communications of the ACM*, **52**(4), 65-76.
      [:material-lock: DOI](https://doi.org/10.1145/1498765.1498785)
      Bibliography key `williams2009roofline`.
    - **Lim, B., Allard, M., Grillotti, L., & Cully, A. (2022).** Accelerated
      quality-diversity through massive parallelism. arXiv:2202.01258.
      [:material-web: arXiv](https://arxiv.org/abs/2202.01258)
      Bibliography key `lim2022accelerated`.
    - **Cantú-Paz, E. (2001).** *Efficient and Accurate Parallel Genetic
      Algorithms*. Kluwer Academic Publishers.
      [:material-lock: DOI](https://doi.org/10.1007/978-1-4615-4369-5)
      Bibliography key `cantupaz2000efficient`.
    - **Cantú-Paz, E. (1999).** *Designing Efficient and Accurate Parallel
      Genetic Algorithms*. PhD thesis, University of Illinois at
      Urbana-Champaign. IlliGAL Report No. 99017. The dissertation from
      which the book was made, with the same chapter on master-slave
      algorithms (chapter 3, from p. 33 in both). Bibliography key
      `cantupaz1999designing`.

## Scope

A device survey runs M walkers in parallel. Each pass gives every walker K
steps on the device, and between passes the host draws parents, reads the
statistics and applies the halting rule. The walker count M sets three
things: how busy the device is, how much memory the walkers take from the
elite pool, and how many variations each generation of the archive makes
before the next generation can use them. This review collects what the
sources say about each, for a principled choice of M.

The parts read are: all of Little; sections 1.3 to 1.5, chapter 3, section
5.9, section 7.1 and pp. 52, 83, 90 and 91 of Volkov; sections 1 to 3.4 of Hong and Kim; the
Roofline model and its ceilings in Williams et al. (pp. 65-69); sections 1
to 5.3 and 8 of Lim et al.; and chapter 3 of Cantú-Paz's dissertation,
with the two-page previews of chapters 3 and 9 of the book. The book
itself was not available, so the page numbers for Cantú-Paz are those of
the dissertation; its chapter 3 matches the book's in title, outline and
first page, and the book's chapter 9 states the same results. Other page
numbers are those of each source.

## Abstracts

> **Little (1961).** In a queuing process, let 1/λ be the mean time
> between the arrivals of two consecutive units, L be the mean number of
> units in the system, and W be the mean time spent by a unit in the
> system. It is shown that, if the three means are finite and the
> corresponding stochastic processes strictly stationary, and, if the
> arrival process is metrically transitive with nonzero mean, then L = λW.

> **Volkov (2016).** Modern commodity processors such as GPUs may execute
> up to about a thousand of physical threads per chip to better utilize
> their numerous execution units and hide execution latencies.
> Understanding this novel capability, however, is hindered by the overall
> complexity of the hardware and complexity of typical workloads. In this
> dissertation, we suggest a better way to understand modern multithreaded
> performance by considering a family of synthetic workloads, which use the
> same key hardware capabilities – memory access, arithmetic operations,
> and multithreading – but are otherwise as simple as possible. One of our
> surprising findings is that prior performance models for GPUs fail on
> these workloads: they mispredict observed throughputs by factors of up to
> 1.7. We analyze these prior approaches, identify a number of common
> pitfalls, and discuss the related subtleties in understanding concurrency
> and Little's Law. Also, we help to further our understanding by
> considering a few basic questions, such as on how different latencies
> compare with each other in terms of latency hiding, and how the number of
> threads needed to hide latency depends on basic parameters of executed
> code such as arithmetic intensity. Finally, we outline a performance
> modeling framework that is free from the found limitations. As a
> tangential development, we present a number of novel experimental
> studies, such as on how mean memory latency depends on memory throughput,
> how latencies of individual memory accesses are distributed around the
> mean, and how occupancy varies during execution.

> **Hong & Kim (2009).** To provide insights into the performance
> bottlenecks of parallel applications on GPU architectures, we propose a
> simple analytical model that estimates the execution time of massively
> parallel programs. The key component of our model is estimating the
> number of parallel memory requests (we call this the memory warp
> parallelism) by considering the number of running threads and memory
> bandwidth. Based on the degree of memory warp parallelism, the model
> estimates the cost of memory requests, thereby estimating the overall
> execution time of a program.

> **Lim et al. (2022).** [...] We show that QD algorithms are ideal
> candidates to take advantage of progress in hardware acceleration. We
> demonstrate that QD algorithms can scale with massive parallelism to be
> run at interactive timescales without any significant effect on the
> performance. [...] More surprising, we observe that reducing the number of
> generations by two orders of magnitude, and thus having significantly
> shorter lineage does not impact the performance of QD algorithms.

The abstracts of Little and of Hong and Kim are quoted in part; the
Roofline paper and the book have none.

## Concurrency, throughput and latency

Little proves that the mean number in a system equals the arrival rate
times the mean time in the system, L = λW (Theorem 2, p. 386), for strictly
stationary processes with finite means. The result does not depend on the
distributions, the number of servers or the queue discipline, and what
counts as "the system" is left to the user, provided the three quantities
are defined consistently (p. 387).

Volkov applies it to a GPU: mean concurrency = mean latency × throughput
(§3.1, p. 22). The metrics must come from the same items and the same
interval. For instructions, the concurrency needed for peak throughput is
latency × peak throughput: 24 arithmetic instructions per multiprocessor
on Maxwell (6 cycles × 4 per cycle), and about 30 memory instructions
(368 cycles × 0.081 per cycle) (Table 3.1, pp. 22-23).

Concurrent instructions are not concurrent warps (§3.3, pp. 23-24).
Instruction-level parallelism lets one warp hold several instructions in
flight, and the instruction mix lets a warp hold only one type at a time,
so the warps needed for a given instruction concurrency depend on the code,
not only on the hardware. Volkov finds this overlooked in the occupancy
estimates of prior models, Hong and Kim's MWP among them (p. 24).

## Two modes of performance

Volkov's model (§3.5, pp. 26-28) bounds warp throughput two ways: by the
hardware's throughput limits, and, through Little's law, by occupancy over
the lower bound on warp latency:

$$\text{warp throughput} \approx \min\left(\frac{\text{occupancy}}{\text{latency bound}},\ \text{throughput bound}\right).$$

At small occupancy throughput grows linearly with occupancy (latency
bound); at large occupancy it is constant (throughput bound). In practice
the change is gradual, because warps interfere and mean memory latency
grows with contention: the "gradual saturation effect" (p. 28, Figure 3.4).
The occupancy needed for the best throughput is

$$\text{needed occupancy} \approx \text{warp latency} \times \text{warp throughput}$$

(§3.10, p. 36), which makes its dependence on the code easy to judge: a
change that lowers throughput more than it raises latency, such as
non-coalesced access, lowers the occupancy needed (pp. 36-38). Latency is
"hidden" when some hardware throughput limit is reached, whether or not
the functional units are busy (§3.9, p. 35).

Volkov finds that prior models, among them the CUDA C Programming Guide's
estimate, underestimate the occupancy needed for peak throughput by up to
about a factor of two at intermediate arithmetic intensity (§1.3, p. 4).
Hiding arithmetic and memory latency together can need more warps than
hiding either alone, the "cusp behavior" (§1.4, Figure 1.3).

Hong and Kim divide execution in a similar way, with the memory warp
parallelism MWP, the warps per multiprocessor that can access memory at
once, and the computation warp parallelism CWP, the warps that can compute
while one waits for memory, plus one (§3.1). When CWP exceeds MWP the
execution is memory bound, and when MWP exceeds CWP it is compute bound
(§3.2, Equations 1-3); with too few warps, MWP = CWP = N (§3.2.3,
Equation 4). MWP is bounded by the bandwidth through what is Little's law
(Equations 5-7). Volkov finds that this model ignores arithmetic latency
and overestimates throughput at small occupancy by up to a factor of 2.1
in his test (§7.1, pp. 93-95).

The Roofline model bounds attainable performance by the smaller of peak
compute and peak bandwidth × operational intensity (operations per byte of
memory traffic) (pp. 66-67). The ridge point, where the two lines meet,
gives the operational intensity needed for peak compute. Ceilings below the
roof show what each optimization can gain (pp. 68-69). Volkov notes that
the model includes throughput bounds but no latency-bound solution
(§1.4, p. 6; §3.5, p. 28).

## Occupancy over a run

Occupancy varies during execution. Thread blocks that start together need
not end together, and with persistent threads, a fixed set of long-running
blocks, occupancy can fall late in a run below what hides latency; launching
many short blocks keeps it higher on most GPUs tested (§5.9, pp. 75-76).

## Batch size in MAP-Elites

Lim et al. run MAP-Elites with batch sizes from 256 to 131,072 on one GPU
at a fixed number of evaluations (§5.2, p. 5). The final QD-score does not
differ significantly between batch sizes (Wilcoxon rank-sum test with a
Bonferroni correction, p > 0.05), but larger batches "have a trend to be
slower in terms of number of evaluations to converge" (p. 5). Their
archives are small: the QD-RL tasks use 625 to 10,000 cells (Table 2,
p. 16). The QD-score of such an archive is bounded by its cell count times
the best objective, and a long run approaches that bound. "The same final
score" is therefore every batch size reaching one ceiling within the
budget, and a larger batch only delays the approach. A larger
batch makes fewer iterations of the archive for the same evaluations, and
the authors find that the iteration count itself matters little as long as
the evaluations are the same (pp. 6-7). Throughput in evaluations per
second rises with batch size and plateaus at the device's limit: batch
65,536 on an A100 and 8,192 on an RTX 2080 (§5.3, Figure 4, pp. 7-8). They
note the archive's memory as a limit on larger archives (§8, pp. 9-10).

## Master-slave parallelism

Cantú-Paz's chapter 3 studies a synchronous master-slave genetic algorithm:
a master holds the population and the slaves evaluate it, so the search is
that of the serial algorithm, and every generation pays a communication
cost that grows with the number of slaves (p. 33). The time of one
generation is

$$T_p = \mathcal{P} T_c + \frac{n T_f}{\mathcal{P}} \tag{3.1}$$

where n is the population, T_f the time to evaluate one individual, T_c
the time for the master to communicate with each slave, and
P = S + 1 the processors, the master among them, since it evaluates a
share of the population (§3.2.1, p. 38). Setting the derivative to zero
gives the optimal number of processors

$$\mathcal{P}^* = \sqrt{\frac{n T_f}{T_c}} = \sqrt{n\gamma}, \qquad \gamma = \frac{T_f}{T_c} \tag{3.2}$$

(p. 39). With T_c = Bx + L, a bandwidth term and a latency, the optimum
changes little, because the latency dominates (pp. 39-40). Parallelism
helps at all only when gamma > 4/n (3.4); the efficiency is
E_f = T_s / (T_p P) (3.5); P_l = (gamma n)^{1/3} processors keep an
efficiency of 1 - 1/P_l (3.7); and at P* the efficiency is 0.5, so the
largest speedup is 0.5 sqrt(n gamma) (3.8) (§3.2.2, pp. 40-44). On a
network of workstations with T_c = 19 ms, n = 120 and T_f = 2 ms, the
model predicts S* = 2.55 slaves, and the measured optimum is two or three
(§3.3, Figure 3.5, p. 45). A population distributed over the processors
gives the same form with kappa communications per generation,
P* = sqrt(n T_f / (kappa T_c)) (§3.4, Equations 3.9-3.10, p. 50). The book
states the same results in its summary (chapter 9, pp. 135-136).

The model is one of message passing on distributed memory. T_c is the
cost of one message, paid once for each slave in every generation, and
its refinement is a network's bandwidth and latency; the experiments run
on workstations over 10 Mbit/s Ethernet with PVM (§3.3, p. 44), and the
background cites transputers and shared-memory multiprocessors (§3.1,
pp. 35-36). A GPU does not have this cost structure: the walkers share one
device's memory, and the host's work in one pass does not grow by one
message for each walker.

## Relevance to Hifuku

### What the halting benchmark found

In the halting surveys of December 2026, the CUDA engine's fit gave the
1024-taxon classes one walker. It reserved room in memory for a quarter of
the variation budget as elites before it sized the walkers: 6 million
slots of 32 KB, 183 GiB, against 97 GiB free. At one walker each pass made
8 variations, the host's work per checkpoint dominated, and the device was
two thirds busy.

### The questions, and what each source answers

- **How many walkers keep the device busy.** Little's law and Volkov's two
  modes give the shape: throughput rises with M while the walk is latency
  bound and levels off once a throughput limit is reached, gradually. The
  M needed is about the latency of a pass times its throughput, and it
  depends on the walk's code (its instruction mix and concurrency within a
  walker), so it is better measured than predicted. Volkov's and Lim et
  al.'s plots suggest the measurement: a short sweep of M, taking the
  smallest M near the plateau. Volkov states the needed occupancy that way,
  as the smallest that attains 90% of the best throughput (pp. 52 and 91),
  because the approach to the peak is gradual and a closer threshold is
  sensitive to noise (p. 83). He also finds throughput falling as the
  working set grows (§6.7, p. 90), which no device query reports. The
  Roofline model and Hong and Kim's MWP/CWP tell which limit the peel or
  the placement meets, which is what a change to a kernel would have to
  move.
- **How much memory the pool needs.** None of these sources answers it,
  and the accumulation functions the halting rule fits
  (colwell1994extrapolation, soberon1993accumulation) do not answer it
  safely. They describe how the growth of the niche count slows on
  average. A bound for memory needs the growth exponent to stay below an
  early value, and in the halting surveys it reached 1.04 over one
  doubling late in a run. The highest ratio of niches to variations also
  varied tenfold across the benchmark classes. The CUDA fit therefore
  divides memory instead of predicting the count: the walkers may take
  half of what is left after the fixed costs, and the pool gets the rest
  (`DEVICE_WALKER_MEMORY_SHARE`).
- **How M changes the answer.** The passes between two checkpoints draw
  their parents from one snapshot of the archive, so the batch of a
  MAP-Elites generation is M times the passes per checkpoint. Lim et al. find that batch size leaves the final QD-score
  unchanged, in archives small enough to approach their bound, and that
  a larger batch makes the QD-score rise more slowly per evaluation. A
  Hifuku survey of a large gene is not in that regime. Its grid holds far
  more cells than a survey fills, and the halt is not a convergence
  condition: the QD-score rule stops a survey when a doubling of effort
  adds less than a set fraction to its QD-score, which limits the cost of
  the information the survey gains. In the halting surveys the 16-taxon
  classes came close to saturation, with growth exponents of 0.0 to 0.4
  over one late doubling, but the 256- and 1024-taxon classes did not,
  with 0.56 to 1.04. Without a ceiling there is no final score at which
  the batch sizes agree, and what matters is how M changes the shape of
  the curve.
  Two forms bound the possibilities
  (`docs/theory/algebra/lim2022accelerated-soberon1993accumulation-batch-effort-scale.py`).
  If a batch costs a fixed number of variations, a lag, the variations
  to halt grow by an amount that becomes small beside their total as tau
  falls. If a batch divides the effective effort by a factor s(M), as
  when progress is set by the number of sequential generations, the
  growth exponent at v is the unbatched one at v/s, so the variations to
  halt are multiplied by s for every tau. For a curve that does not
  saturate, the QD-score at a given v then falls short by a constant
  factor that no budget removes. Under that form the best M is not the
  throughput plateau but the M that maximizes throughput(M)/s(M), which
  can lie below the plateau. Hifuku has seen the second form at very large
  batches: with 4096 device passes sharing one parent snapshot, a walk
  cannot chain outward from what the batch found, and the niche count fell
  to 0.74 of the host survey's (`_MAX_PASSES_PER_SNAPSHOT`).
- **How the host and the device share the work.** Cantú-Paz's synchronous
  master-slave model shows the method for the cost side, though not its
  form. His master-slave algorithm, by construction, explores the search
  space as the serial algorithm does, whatever the processor count
  (p. 33); M changes Hifuku's search. The method is the time of one unit of work,
  written as computation plus coordination and minimized over the
  parallelism. His terms do not carry over. The host's work in one pass is
  mostly fixed, with parts in proportion to M (the parent draws and the
  readbacks), not one message for each walker; and a pass of M walkers
  takes the time of Volkov's two modes, not nT_f/P. The optimum for a
  device survey has to be derived for those terms, so the sqrt(n gamma)
  law does not apply.

### What Hifuku does with these answers

- **The walker count is measured.** Each device fit computes a bound from
  memory, the bindings, the waves and `ARCHIVE_WALK_M`. It then times
  survey passes at the bound and at each halving of it, and keeps the
  smallest count within `WALKER_PROBE_FRACTION` (0.9) of the best rate,
  Volkov's threshold (`hifuku.walker_probe`). The result is cached for
  each device, Hifuku version, state count and walk steps, and it serves
  genes whose walkers are within an octave of its size. By Little's law
  the knee is where the walkers keep a fixed amount of work in flight, so
  if a walker's work in flight is in proportion to its size, the knee
  falls as one over the size; between two cached sizes the knee is
  interpolated on log-log axes
  (`docs/theory/algebra/little1961queuing-volkov2016latency-walker-knee-bucket.py`).
  On an NVIDIA GB10 the CUDA
  walk fell to a third of its best rate once the walkers' partials passed
  about 20 GiB, so the probe chose 96 walkers for dna-256taxa-10000sites,
  where the memory and wave bounds gave 192.
- **M does not move the curve at fitted batch sizes.** A measurement on
  the halting benchmark's classes, at 48 to 384 walkers and 8 passes per
  snapshot, found the log2 v shift between the QD-score curves at M and 2M
  within the spread between seeds, with no constant shift over the run
  (the study `studies/batch-effort-scale/`). So s(M) is close to 1 at these sizes,
  the time-optimal M is the throughput plateau, and per-device M leaves
  halting results comparable. M can change where a survey halts only
  through the size of a checkpoint, which sets the guard and the spacing
  of the checkpoints at which the rule is tested; the
  guard has a floor in variations (`HALT_QD_GUARD_VARIATIONS`).
- **The host work overlaps the device where it can.** The driver submits
  the next chunk before it builds the landscape row and calls the monitor.
  The reads and the halt test come first, so the device is idle for them.

## In-document navigation

| Source | Section | Content |
|---|---|---|
| Little | Theorems 1-2, pp. 384-386 | L = λW and its conditions |
| Little | Discussion, p. 387 | The freedom to define "the system" |
| Volkov | 3.1-3.3, pp. 21-24 | Little's law on a GPU; instruction concurrency against occupancy |
| Volkov | 3.5, pp. 26-28 | The two modes, the min bound, the gradual saturation effect |
| Volkov | 3.9-3.10, pp. 35-40 | What hidden latency means; the needed occupancy |
| Volkov | pp. 52, 83, 91 | The needed occupancy as the smallest that attains 90% of the best throughput |
| Volkov | 5.9, pp. 75-76 | Persistent threads against oversubscription |
| Volkov | 6.7, p. 90 | Throughput against the size of the working set |
| Volkov | 7.1, pp. 93-95 | The Hong and Kim model evaluated |
| Hong & Kim | 3.1-3.3, pp. 154-157 | MWP, CWP and the three execution cases |
| Williams et al. | pp. 66-69 | The Roofline bound, the ridge point and the ceilings |
| Lim et al. | 5.2, pp. 5-7 | Batch size against QD-score, evaluations and iterations |
| Lim et al. | 5.3, pp. 7-8 | Throughput against batch size on two GPUs |
| Lim et al. | B.2, Table 2, p. 16 | Archive sizes of the QD-RL tasks |
| Cantú-Paz (1999) | 3.2.1, pp. 38-40 | The time of one generation (3.1) and the optimal processors (3.2) |
| Cantú-Paz (1999) | 3.2.2, pp. 40-44 | Speedup, efficiency, P_l and the largest speedup (3.3-3.8) |
| Cantú-Paz (1999) | 3.3, pp. 44-45 | The model against measurement on networked workstations |
| Cantú-Paz (1999) | 3.4, pp. 48-50 | A distributed population (3.9-3.10) |
| Cantú-Paz (2001) | ch. 9, pp. 135-136 | The same results, in the book's summary |
