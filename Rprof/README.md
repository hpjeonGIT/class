# References
- https://rstudio.github.io/r-manuals/r-exts/Tidying-and-profiling-R-code.html

# Rprof (basic)
- A sample script
```R
Rprof("serial_prof.out")
exec_time <- system.time({
  # Vectorized pairwise alignment across 50,000 pairs
  alignments <- pairwiseAlignment(
    pattern = dna_set, 
    subject = target_set, 
    type = "global",
    scoreOnly = TRUE # Keeps memory usage low while still doing full CPU work
  )
})
print(exec_time)
Rprof(NULL)
```

## Post-processing
- After serial_prof.out is made,
```R
library(profvis)
profvis(prof_input="serial_prof.out")
```
<img src="./rprof.png" height="200">

# Using perf for C/C++/Fortran made R package
- In order to profile with more detail, build R using -g option (not -pg) from source
```bash
$ ./configure --prefix=/home/hpjeon/sw_local/R/4.6.0_g --enable-R-shlib CFLAGS="-O2 -g" CXXFLAGS="-O2 -g" FFLAGS="-O2 -g" FCFLAGS="-O2 -g"
$ make -j 10
$ make install
```
- This will produce comprehensive results on profiling but results might be enormous (>GB)
- Or edit ~/.R/Makevars:
```
CFLAGS += -g
CXXFLAGS += -g
LDFLAGS += -g
```
- Now configure the environment for perf
```bash
$ more /proc/sys/kernel/perf_event_paranoid 
4
```
- You cannot edit /proc/sys/kernel/perf_event_paranoid. Use a command below:
  - sudo sysctl -w kernel.perf_event_paranoid=1
- perf record --no-buildid-mmap -e cpu-clock -g Rscript ./myscript.R
- perf report --stdio > profile.txt # human-readable results
- perf script -F +pid > profile.perf # flame graphs for Firefox profiler
  - Open https://profiler.firefox.com/ in the firefox
  - Load profile.perf file
- sudo sysctl -w kernel.perf_event_paranoid=4 # revert to default


# Using sprof

# Using google perftools in R
- https://github.com/assaron/rgperftools

# Sample profiling

## DESeq2
- An input generator by Gemini
```R
library(DESeq2)align_pairwiseAlignment.c
library(profvis)
set.seed(42)
dds <- makeExampleDESeqDataSet(n = 30000, m = 10)
saveRDS(dds, 'sample30k.rds'
```
- A test simulator by Gemini
```R
library(DESeq2)
library(profvis)
dds <- readRDS('sample30k.rds')
t0 <- Sys.time()
  # Main differential expression pipeline (size factors, dispersions, Wald test)
  dds_out <- DESeq(dds, parallel = FALSE)
  # Extract results and apply LFC shrinkage (another common bottleneck)
  res <- results(dds_out, contrast = c("condition", "B", "A"))
  res_shrunk <- lfcShrink(dds_out, coef = "condition_B_vs_A", type = "normal")
t1 <- Sys.time()
cat("Took", as.numeric(t1-t0,units="secs"), "sec\n")
```
- R CMD REMOVE DESeq2
- R CMD INSTALL --preclean ./DESeq2 # --preclean will delete *.so and *.o from previous build
  - Make sure that `-pg -g` work in the compiling stage

<img src="./deseq2_perf.png" height="300">

<img src="./deseq2_rprof.png" height="300">

- As seen above, fitDisp in DESeq2 is not signficant, and openmp parallelization will not reduce walltime much
- From R code side, we need to find how to accelerate trimmedCellVariance()
  - cellMeans <- matrix()
  - varEst <- matrix()
  - Parallelization of sapply()?

### openmp parallelization over fitDsip. Max 30% only  
100k x 10
- 1 => 33 sec
- 2 => 29 sec
- 4 => 27 sec
10k x 100
- 1 => 13sec
- 4 => 10sec
500k x 4
- 1 => 1.495min
- 4 => crashed
200k x 10
- 1 => 66sec
- 4 => 53 sec
1M x 4
- 1 => 178sec
- 2 => 165sec

### apply() vs lapply() vs sapply() vs tapply()
- Ref: https://www.geeksforgeeks.org/r-language/apply-lapply-sapply-and-tapply-in-r/
- apply(matrix, 1 or 2, function): over row(=1) or column(=2) wise, apply function and values are returned
```R
m1 <- matrix(C<-(1:10), nrow=3, ncol=10)
m1
cat("sum accross rows:", apply(m1,1,sum))
cat("sum accross cols:", apply(m1,2,sum))
```
- lapply(x, fun)
  - x: list or vector or dataframe
  - fun: function to be applied
  - l
```R  
fruits <- c("apple","banana", "mango")
x = lapply(fruits, toupper)
typeof(x) # list
summary(x)
cat(x[[1]]) # APPLE
```
- sapply(): similar to lapply() but stores as a vector
  - Option simplify=FALSE will return as a list
```R
y = sapply(fruits,toupper)
typeof(y) # "character
cat(y) # APPLE BANANA MANGO  - cat(x) will not work
z = sapply(fruits,toupper, simplify=FALSE)
typeof(z) # list
#cat(z0) # not working
```
- tapply(x,index,fun): applies over subset as defined in index

### How to parallelize sapply?
- For sapply(): `result <- sapply(x, FUN)`
- We may use future.apply
```R
install.packages("future.apply")
library(future.apply)
nthreads <- as.integer(Sys.getenv("OMP_NUM_THREADS",unset="1"))
plan(multisession,workers=nthreads)
result <- future_sapply(x, FUN, future.seed=TRUE)
```
- From core.R:
```R
  cellMeans <- matrix(sapply(levels(cells), function(lvl) {
    n <- sum(cells==lvl)
    apply(cnts[,cells==lvl,drop=FALSE],1,mean,trim=trimratio[trimfn(n)])
  }),
                      nrow=nrow(cnts))
...
  varEst <- matrix(sapply(levels(cells), function(lvl) {
    n <- sum(cells==lvl)
    # scale due to trimming of large squares, by e.g. 1/mean(rnorm(1e6)^2,trim=1/8)
    scale.c <- c(2.04, 1.86, 1.51)[trimfn(n)]
    scale.c * apply(sqerror[,cells==lvl,drop=FALSE],1,mean,trim=trimratio[trimfn(n)])
  }),
                   nrow=nrow(sqerror))
```
- To:
```R
  plan(multisession,workers=nthreads)
  cellMeans <- matrix(
  future_sapply(levels(cells), function(lvl) {
    n <- sum(cells==lvl)
    apply(cnts[,cells==lvl,drop=FALSE],1,mean,trim=trimratio[trimfn(n)])
  }, future.seed=TRUE),
                      nrow=nrow(cnts))
  qmat <- cellMeans[,as.integer(cells),drop=FALSE]
  sqerror <- (cnts - qmat)^2
  varEst <- matrix(
  future_sapply(levels(cells), function(lvl) {
    n <- sum(cells==lvl)
    # scale due to trimming of large squares, by e.g. 1/mean(rnorm(1e6)^2,trim=1/8)
    scale.c <- c(2.04, 1.86, 1.51)[trimfn(n)]
    scale.c * apply(sqerror[,cells==lvl,drop=FALSE],1,mean,trim=trimratio[trimfn(n)])
  }, future.seed=TRUE),
                   nrow=nrow(sqerror))
  plan(sequential)
```
- It works (sometimes crashes though) but much slower than sapply()
- trimmedCellVariance() is called in the end, it may not be the cause of main consumption

### Parallel option in DESeq
- BiocParallelParam: 
  - https://bioconductor.org/packages/devel/bioc/vignettes/BiocParallel/inst/doc/Introduction_To_BiocParallel.html
  - bplapply, bpmapply, pbvec provides parallel iteration/operation over list, files, and vectors
```R
if (!requireNamespace("BiocManager", quietly = TRUE))
    install.packages("BiocManager")
BiocManager::install("BiocParallel")
library(BiocParallel)
FUN <- function(x) {round(sqrt(x),4)}
param <- SnowParam(workers = 2, type = "SOCK")
bplapply(1:4, FUN, BPPARAM = param)
```
- `DESeq(dds,parallel=TRUE, BPPARAM=BiocParallel::SnowParam(type="MPI", workers=2))` enables parallelization even using Rmpi (or SNOW package)
- However, task-based parallelism seems to be implemented, and the overhead might be high. Bare-MPI implementation might work?
  - Serial: 4.4sec
  - `BPPARAM=BiocParallel::SnowParam(workers=2)`: 23.5sec (!)
  - Bare MPI x2: 5.4sec


### Rmpi implementation in parallel.R of DESeq2
- From: 
```R
  object <- do.call(rbind, bplapply(levels(idx), function(l) {
    estimateDispersionsGeneEst(object[idx == l,], quiet=TRUE, modelMatrix=modelMatrix, minmu=minmu)
  }, BPPARAM=BPPARAM))
```
- To:
```R
  res <- estimateDispersionsGeneEst(object[idx == mpi.my_id,], quiet=TRUE, modelMatrix=modelMatrix, minmu=minmu)
  tmp <- mpi.allgather.Robj(obj=res,comm=0)
  object <- do.call(rbind,tmp)
  if (mpi.my_rank ==0 ) cat("*******", typeof(object), "*********") # S4
```
- In Rmpi, mpi.allghather.Robj() can handle variables of different size, like allgatherv()
- Up to 1M data are tested but no benefit is confirmed. So far, just openmp over Rcpp seems yielding some benefit

## pwalign
- A sample Rscript from gemini for profiling test
- Input generator:
```R
library(Biostrings)
setwd("/home/hpjeon/hw/class/bioconductor/biostrings")
# 1. Generate a large synthetic dataset (50,000 sequences of length 500)
set.seed(42)
n_seqs <- 50000
seq_len <- 500

cat("Generating sequences...\n")
random_seqs <- replicate(n_seqs, paste(sample(DNA_BASES, seq_len, replace = TRUE), collapse = ""))
dna_set <- DNAStringSet(random_seqs)
saveRDS(dna_set, "dna_set_50k.rds")
```
- Computing test:
```R
library(Biostrings)
library(pwalign)
setwd("/home/hpjeon/hw/class/bioconductor/biostrings")
n_seqs <- 50000
seq_len <- 500
dna_set <- readRDS("dna_set_50k.rds")
# Create a second set to align against
target_seqs <- replicate(n_seqs, paste(sample(DNA_BASES, seq_len, replace = TRUE), collapse = ""))
target_set <- DNAStringSet(target_seqs)
# 2. Run a heavy computation and time it
cat("Starting pairwise alignments (this should take > 1 minute)...\n")
#Rprof("serial_prof.out")
exec_time <- system.time({
  # Vectorized pairwise alignment across 50,000 pairs
  alignments <- pairwiseAlignment(
    pattern = dna_set, 
    subject = target_set, 
    type = "global",
    scoreOnly = TRUE # Keeps memory usage low while still doing full CPU work
  )
})
print(exec_time)
#Rprof(NULL)
```

<img src="./pwalign_perf.png" height="300">

<img src="./pwalign_rprof.png" height="300">

~~# Joint profiling (R + C/C++/Fortran)~~
- Ref: https://github.com/r-prof/jointprof
  - The github repo is not maintained
- It crashes as temporary files are not retrieved
- Just for reference. DO NOT USE (Dec 2026)

## Set up
```bash
$ sudo apt install \
  libgoogle-perftools-dev \
  libprotoc-dev libprotobuf-dev protobuf-compiler \
  golang-go \
  graphviz
```  
- In R, `install.packages(c('proffer', 'profile', 'RProtoBuf'))`
- `remotes::install_github("r-prof/jointprof")` doesn't work anymore
- Download zip file from https://github.com/r-prof/jointprof
- Unzip then `R CMD INSTALL ./jointprof-master`

## Code sample
```r
start_profiler("joint_prof.out")
exec_time <- system.time({
  # Vectorized pairwise alignment across 50,000 pairs
  alignments <- pairwiseAlignment(
    pattern = dna_set, 
    subject = target_set, 
    type = "global",
    scoreOnly = TRUE # Keeps memory usage low while still doing full CPU w
ork
  )
})
print(exec_time)
stop_profiler()
```

~~# Build R from source code, adding -pg -g option to compiler flags~~
```bash
$ sudo apt install gfortran
$ sudo apt install libreadline6-dev
$ sudo apt install libx11-dev libxt-dev libbz2-dev liblzma-dev libpcre2-dev libcurl4-gnutls-dev
$ tar xvf R-4.6.0.tar.xz 
$ cd R-4.6.0/
$ ./configure --prefix=/home/hpjeon/sw_local/R/4.6.0_prof --enable-R-shlib CFLAGS="-pg -g" CXXFLAGS="-pg -g" FFLAGS="-pg -g" FCFLAGS="-pg -g"
$ make -j 10
$ make install
```
- Running Rscript yields "Profiling timer expired" as SIGPROF interrupts
-stop_prof.c:
```c
#include <sys/time.h>
#include <signal.h>
#include <stdio.h>

// Optional: uncomment if using glibc's moncontrol
// extern void moncontrol(int mode);

__attribute__((constructor))
void disable_profiling_timer(void) {
    // Stop the ITIMER_PROF timer
    struct itimerval zero = {0};
    setitimer(ITIMER_PROF, &zero, NULL);

    // Alternatively, if you want to keep gmon buffers valid for later:
    // moncontrol(0);
}
```
- `gcc -shared -fPIC stop_prof.c -o stop_prof.so`
- `LD_PRELOAD=$PWD/stop_prof.so Rscript ./serial.R` will override SIGPROF but profiler will not work