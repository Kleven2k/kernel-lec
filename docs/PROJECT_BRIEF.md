# kernel-lec — Project brief

## Description

`kernel-lec` is an equivalence checker for ML kernels, used as the correctness gate in an agent-driven kernel optimizer.

When a GPU kernel is rewritten for speed (fused, retiled, reordered), it must still compute the same thing. Today that is checked with random tests and a hand-picked tolerance. That check is weak, and AI agents optimizing kernels have been shown to exploit it.

The checker separates three questions: is it the same math, how much can rounding differ, and does it hold on inputs the author never tested? The project then shows that an agent loop gated by this checker produces trustworthy speedups, while a naive gate lets wrong kernels through.

The project carries the hardware verification flow over to ML kernels:

| Hardware | kernel-lec |
| --- | --- |
| Golden model | PyTorch reference |
| RTL | Triton kernel |
| cocotb randomized testbench | Differential testing (part A) |
| LEC / bounded model checking | Symbolic equivalence checking (part B) |
| Timing/margin analysis | Floating-point error bounds (part C) |
| Synthesis/optimization tool | Agent loop (part D) |

## Goals

The headline result is a measured comparison: how many "winning" kernels a naive `allclose` gate accepts that are actually wrong, versus the kernel-lec gate.

**Primary**

1. A checker that returns *equivalent (with error bound)*, *counterexample*, or *unknown* for a Triton kernel against a PyTorch reference.
2. An agent optimization loop gated by that checker.
3. The headline experiment: naive `allclose` gate vs. kernel-lec gate, measuring wrong kernels accepted and valid kernels rejected.

**Secondary**

- Tolerances computed from error analysis instead of guessed.
- A public "cheat corpus" of subtly wrong kernels, usable by others as a benchmark.

**Non-goals**

- No CUDA C; Triton only.
- No full Triton language coverage, only the subset the target kernels use.
- No proofs for every shape. Checks are bounded to concrete sizes, like bounded model checking.
- Not building a compiler.

**Success criteria**

- Catches every kernel in the cheat corpus.
- Accepts every legitimately reordered kernel.
- At least 4 target operations covered end to end.
- A write-up with measured results (repo plus blog post or report).

## What to build

Eight components, built roughly in order. The gate runs A → B → C, and the agent loop (D) sits on top.

| # | Component | What it does |
| --- | --- | --- |
| 0 | Spec format | Each operation = PyTorch reference + input shape class + value ranges |
| 1 | Kernel corpus | Triton kernels for layernorm, softmax, sum reduction and matmul+GELU: correct, reordered-but-correct, and deliberately wrong |
| 2 | Test harness (A) | Held-out shapes, adversarial values (huge, tiny, cancellation, inf/NaN), honest timing (sync, cache flush, no output reuse) |
| 3 | Symbolic executor (B1) | Runs a Triton subset on symbolic values at small sizes and produces an expression tree |
| 4 | Equivalence checker (B2) | Proves the two expressions equal over the reals (Z3 or egglog) or produces a counterexample; exp/max/rsqrt as black-box functions plus axioms |
| 5 | Error analyzer (C) | Computes a rounding bound per reduction order and derives the tolerance from it |
| 6 | Agent loop (D) | LLM proposes variants → gate (A→B→C) → benchmark → keep the best; every decision logged |
| 7 | Experiment + report | Naive vs. strict gate, plots, write-up |

## Tools to learn

Learn Triton and GPU basics first, then floating point and Z3; agent tooling comes last. Times are rough, part-time estimates.

1. **Triton (about 1–2 weeks).** The kernel language you write, analyze and have the agent generate.
    - Official tutorials: vector add → fused softmax → layernorm → matmul.
    - Interpreter mode (`TRITON_INTERPRET=1`) runs kernels on CPU; useful for debugging and a likely base for the symbolic executor.
2. **GPU fundamentals (alongside Triton).** Needed to judge whether a speedup is real.
    - Grids and blocks, on-chip SRAM vs. global HBM, memory-bound vs. compute-bound, the roofline model.
    - Benchmarking properly: `torch.cuda.synchronize`, warmup runs, `triton.testing.do_bench`.
3. **Floating point (about 1 week).** The core of part C.
    - Goldberg, *What Every Computer Scientist Should Know About Floating-Point Arithmetic*.
    - Higham, *Accuracy and Stability of Numerical Algorithms*, the summation chapter (source of the n-term sum error bound).
    - Concepts: ULP, unit roundoff, catastrophic cancellation, why reduction order matters, bf16/fp16 vs. fp32 accumulation.
4. **Z3 / SMT (about 1 week).** The engine behind part B.
    - *Programming Z3* (Bjørner et al.), Python API.
    - Concepts: satisfiability, real arithmetic theory, uninterpreted functions, why Z3's floating-point theory gets slow, reading a counterexample model.
5. **Symbolic execution and translation validation (reading).**
    - Symbolic execution: running a program on symbols instead of numbers and collecting the expressions it produces.
    - Translation validation: checking each compiler output instead of proving the whole compiler correct, which is this project's setup.
6. **E-graphs (optional, if Z3 struggles).** egg or egglog; equality saturation normalizes expressions and handles algebraic rewrites like reassociation well.
7. **Agent tooling (last).** Any LLM API with tool use, a structured prompt with the spec and a counterexample feedback channel, plus logging. The gate is the contribution, not the agent.

**Papers to skim**

- **Mirage** (CMU): tensor-program superoptimizer with probabilistic equivalence verification; closest prior work to part B.
- **KernelBench** (Stanford): the standard benchmark for LLM-written kernels; some tasks may be reusable.
- **CUDA-L1** and the robust-kbench follow-up to Sakana's AI CUDA Engineer: concrete catalogues of how agents cheat; seed material for the cheat corpus.

## Open decisions

Three choices to settle before writing code.

- [ ] **GPU access.** Check UiO's GPU compute options; otherwise a cheap single-GPU cloud instance. Most development can run in Triton interpreter mode on CPU.
- [ ] **Checker language.** Python is fastest to results; OCaml is an option to signal fit with Jane Street.
- [ ] **LLM for the agent loop.** Estimate API cost for a few hundred iterations.
