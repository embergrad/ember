# Mojo limitations encountered in Ember

This register records development observations through Ember 0.4.5 on Mojo
1.2.0 (`2016d0cd`) and MAX 26.7.0. GPU observations primarily concern the
RTX 5060 Ti under WSL 2. Numbers identify findings, including related symptoms
and constraints. They do not count independent compiler defects. Unless a row
says otherwise, newer toolchains remain unverified.

## Numerical behavior

The [activation notes](performance/gpu-elementwise.md#tanh) describe the
historical accuracy tests. ULP measures error in units of the spacing between
neighboring representable numbers. The [logarithm change](https://github.com/nico-byte/ember/commit/bf27062)
documents the earlier investigation. The 0.4.5 general operators bypassed
some of the more accurate formulas used elsewhere.

| ID | Observation | Consequence or response |
| --- | --- | --- |
| 1 | CPU vector `exp` returned finite values for NaN and both infinities. | Preserve NaN and handle the full exponential range. |
| 2 | GPU float32 sigmoid using library `exp` reached 60 ULP error. | Use split range reduction. |
| 3 | Float64 sigmoid using library `exp` reached millions of ULP at large negative inputs. | Ember uses a degree-13 polynomial. |
| 4 | GPU float32 `log` lost precision near one. | Reuse Ember's range-reduced logarithm. |
| 5 | CPU float32 and BF16 `tanh` could exceed one. | Use bounded activation formulas. |
| 6 | CPU `tanh` turned NaN into a finite value. | Restore NaNs explicitly. |
| 7 | GPU float32 `tanh` reached 128 ULP error. | Ember supplies its own formula. |
| 8 | GPU float64 `tanh` showed roughly float32 precision. | Keep double-precision intermediates. |
| 9 | SIMD `ne` is ordered, so NaN compared unequal to itself returned false. | Invert equality for Python-compatible inequality. This is a semantics choice. |
| 10 | CPU and GPU library powers differed by up to 38 ULP in prior samples. | Specialize squares and square roots where applicable. |
| 11 | CPU vector logarithm scaled poorly across threads in the original experiments. | Ember has a separate SIMD polynomial. |

During the 0.4.6 checks on x86, converting the float32 result of
`exp(-92)` to BF16 produced zero on CPU. The nearest BF16 value is the
smallest positive subnormal, about 9.18e-41. Ember's CPU exponential now
rounds the float32 bits to nearest even and keeps that subnormal. This
observation concerns the tested conversion path on this host.

For a small regression case, evaluate float32 vectors containing NaN, both
infinities and the float immediately above one. On 0.4.5, GPU `log` of that
last input gave about 1.936e-7 versus 1.192e-7 expected. Include both full
vectors and tails. A small absolute tolerance alone can hide this error.

## GPU compilation

See the [original optimization log](https://github.com/nico-byte/ember/blob/v0.3.9/docs/performance/gpu-dead-ends.md)
and [memory access notes](performance/gpu-dead-ends.md). Check generated PTX
and assembler diagnostics separately from the performance of a tile.

| ID | Observation | Consequence or response |
| --- | --- | --- |
| 12 | Scalar float32 read-only loads emitted PTX rejected by the assembler. | Removed the hint. |
| 13 | Read-only vector loads became ordinary global loads. | Check actual instructions before assuming cache behavior. |
| 14 | An L1-bypassing scalar load hint also yielded invalid PTX. | Inline PTX was used in the experiment. |
| 15 | Some launch metadata experiments, including minimum blocks per SM, crashed compilation. | Isolate each metadata form before reporting. |
| 16 | A register cap passed through link options appeared ineffective. | Maximum threads per block metadata did affect allocation. Spills can still outweigh the benefit. |
| 17 | Dependent shifts scheduled immediately after loads exposed memory latency. | Restructure the convolution loop and inspect instructions per target. |
| 18 | Insufficient alignment information split a 16-byte access into four loads. | Supply proven alignment and keep an unaligned fallback. |
| 19 | A seven-line standalone GPU boolean fill and a CPU-only bitcast of SIMD bool to uint8 both reproduce a compiler pass failure on Mojo 1.2.0. | Ember 0.4.5 fills the one-byte mask storage through a uint8 view. A possible shared root cause is under investigation. |
| 20 | The compiler reported only a pass manager failure for that case. | Reduce bindings until one failing instantiation remains. |
| 21 | A GPU kernel parameter declared as plain `Int` failed in the initial port. | Use fixed-width integer arguments at launch boundaries. |
| 22 | Ember's `has_accelerator()` guards omit GPU paths on CPU-only build hosts. | Test GPU compilation separately. This is a build choice. |

## GPU runtime and graph capture

| ID | Observation | Consequence or response |
| --- | --- | --- |
| 23 | A captured owning buffer filled with zero, read and overwritten with 77 gave zero on the first replay and 77 later. A non-owning view reset correctly. | Use an explicit reset kernel for ordered slice locks. Recheck the capture contract upstream. |
| 24 | Compiled kernels have different `DeviceFunction` types. | A single typed list cannot hold all specializations. |
| 25 | The capturing function requirement of `compile_function` propagated to the cache initializer. | The private global initializer rejected it. |
| 26 | The inferred kernel argument type list could not be matched by the generic wrapper. | No safe generic handle cache was found. |
| 27 | GPU contexts need persistent shared state. | The registry relies on private `std.ffi._Global`. |
| 28 | Captured addresses outlive some original tensor handles. | Retain referenced allocations for the graph lifetime. |
| 29 | Launching small kernels still incurs host lookup overhead. | Use step capture where appropriate. The context already caches compiled code. |

See [compiled handles](performance/gpu-kernels.md#why-the-compiled-kernels-are-not-cached-by-ember),
[ordered slices](performance/gpu-matmul.md#ordered-slices) and
[graph lifetimes](performance/gpu-training.md#step-capture).

## Random state

Mojo 1.2.0 exposes seeding but lacks a public snapshot of the shared
Philox generator. Ember isolates its dependency on the private
`std.random._rng._get_global_random_state` in `ember/nn/init.mojo`.
The checkpoint stores the two key words, four counter words, four cached
lanes and next lane index individually. Saving just the seed or counter
loses the position after an odd number of float draws. When upgrading
Mojo, check the seeded sequence and partial-block restore tests in
`test/python/test_checkpoint.py`. Change the checkpoint RNG identifier
if the algorithm or state representation changes.

## CPU runtime

| ID | Observation | Consequence or response |
| --- | --- | --- |
| 30 | Nested parallel regions scaled poorly. | Use one level of GEMM parallelism. |
| 31 | Workers started progressively in short regions. | Investigate wake-up latency across core counts. |
| 32 | Region setup dominated some small layers. | Batch work and use size thresholds. |
| 33 | A compiled program's main thread runs outside the worker pool. | Enter a runtime worker for a whole loop. |
| 34 | Python calls also arrive outside the pool. | Use `ember.run` or group sufficiently large steps. |
| 35 | The tested public API lacked the low-level thread controls needed by the prototype. | A native thread experiment could start workers. |
| 36 | The prototype could not pass a capturing closure as a runtime function pointer. | Investigate explicit task payloads and the existing scheduler first. |

See [compiled programs](getting-started/install.md#a-program-made-with-mojo-build)
and [the Python handoff change](https://github.com/nico-byte/ember/commit/8999ecc).

## Language and type system

These include intentional safety rules and language design tradeoffs.
See [autograd design](autograd/design.md#how-mojo-affects-the-design) and
[formula dispatch](performance/gpu-elementwise.md).

| ID | Constraint | Ember design |
| --- | --- | --- |
| 37 | No trait objects in the tested version. | Concrete models, layer variants and thin backward functions. |
| 38 | Capturing closures could not be stored as arbitrary runtime callbacks. | Limits the proposed dynamic hook API. |
| 39 | Formula types depending on inferred variadic pack length failed to match. | Generate overloads for input and output counts. |
| 40 | A variadic type pack could not precede the required `//` separator. | Keep explicit signatures. |
| 41 | Same-name overloads from separate modules did not merge as required. | Keep generated overloads together. |
| 42 | First use checked many overload candidates. | Compiled Python formulas emit the body directly. |
| 43 | Ordinary mutable module state was unavailable for this design. | Precision settings also use private globals. |
| 44 | Copy constructors cannot raise. | Use `clone()` for recoverable allocation errors. |
| 45 | Borrowing a node while mutating its tape can conflict. | Copy IDs before mutation. |
| 46 | A borrow lasting until a future tape reset was difficult to express. | Use handles and reference-counted storage. |
| 47 | Destruction occurs after last use. | Preserve pointer origins and explicitly retain asynchronous resources. |
| 48 | SIMD widths are powers of two. | Pad argument storage. The public arity limits are Ember choices. |
| 49 | Ember cannot inspect arbitrary compiled function bodies for differentiation. | Supply derivatives or trace Python expressions. |

## Python and development tools

| ID | Observation | Consequence or response |
| --- | --- | --- |
| 50 | No native Windows distribution in the tested setup. | Develop under WSL 2. |
| 51 | Python imports compile the extension on a cold cache. | Reuse cached builds. |
| 52 | Compiling many specializations concurrently exhausted WSL memory. | Serialize large builds. The subsequent systemd shutdown loop was a host problem. |
| 53 | Explicit Python binding registration and conversions require substantial code. | Maintain a binding inventory and check exports. |
| 54 | Python and runtime workers need coordinated GIL ownership. | Release and reacquire it around handoffs. |
| 55 | Direct CPython thread symbol linkage failed on macOS. | Resolve symbols through the hosting interpreter. |
| 56 | The binding API could not set `__module__` on extension types. | Suppress the specific import warning. |
| 57 | `mojo doc` produces JSON for our documentation workflow. | Generate Markdown and binding coverage from it. |
| 58 | `mojo format` rejected valid calls and imports of `where`. | Check compiler acceptance separately from formatting. |
| 59 | The 1.2 migration changed syntax, pointers, ownership and package paths. | Pin the supported versions and test upgrades separately. |

## Upstream work

Keep the official distribution as the release baseline. Compare each minimal
reproducer against the pinned version and a recorded upstream revision. Start
with numerical behavior, graph replay, boolean fills, PTX hints and register
metadata. Then investigate scheduling, handle caching, diagnostics and build
memory. Discuss variadics, closures and trait objects with maintainers before
changing language semantics.

For each experimental patch, record the target, compiler revision, expected
and actual behavior, a standalone regression, the upstream issue and the
condition for dropping the patch. Measure performance changes separately
from correctness. Follow the [build guide](https://github.com/modular/modular/blob/main/bazel/docs/usage.md)
and [contribution guide](https://github.com/modular/modular/blob/main/Mojo/CONTRIBUTING.md).
Review the licenses of the components being distributed before publishing a
custom toolchain. Ember releases must remain usable without it.
