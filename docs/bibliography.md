# Bibliography

The pages of this site refer to these sources. A public record confirms each entry.

## Matrix multiplication

1. <span id="goto-2008"></span>K. Goto and R. A. van de Geijn. Anatomy of high-performance
   matrix multiplication. *ACM Transactions on Mathematical Software* 34(3):12, 2008.
   [doi:10.1145/1356052.1356053](https://doi.org/10.1145/1356052.1356053)
   The packing and the five-loop structure that BLIS and Ember use.
2. <span id="vanzee-2015"></span>F. G. Van Zee and R. A. van de Geijn. BLIS: a framework for
   rapidly instantiating BLAS functionality. *ACM Transactions on Mathematical Software*
   41(3):14, 2015. [doi:10.1145/2764454](https://doi.org/10.1145/2764454)
   The micro kernel and macro kernel design.
3. <span id="low-2016"></span>T. M. Low, F. D. Igual, T. M. Smith and E. S. Quintana-Ortí.
   Analytical modeling is enough for high-performance BLIS. *ACM Transactions on Mathematical
   Software* 43(2):12, 2016. [doi:10.1145/2925987](https://doi.org/10.1145/2925987)
   The cache model for `kc` and `mc` in `cache_block_sizes`.
4. <span id="matmul-mojo"></span>Y. Wu. matmul.mojo.
   [github.com/YichengDWu/matmul.mojo](https://github.com/YichengDWu/matmul.mojo)
   The Mojo GEMM that the Ember kernel started from.

## Automatic differentiation

1. <span id="wengert-1964"></span>R. E. Wengert. A simple automatic derivative evaluation
   program. *Communications of the ACM* 7(8):463–464, 1964.
   [doi:10.1145/355586.364791](https://doi.org/10.1145/355586.364791)
   Divides a program into a list of simple steps. This is the Wengert list that a tape
   stores. Forward mode.
2. <span id="linnainmaa-1976"></span>S. Linnainmaa. Taylor expansion of the accumulated
   rounding error. *BIT* 16:146–160, 1976.
   [doi:10.1007/BF01931367](https://doi.org/10.1007/BF01931367)
   Reverse accumulation of derivatives. It first appeared in his 1970 master's thesis (in
   Finnish, University of Helsinki). Other works cite the thesis, but it is not online.
3. <span id="speelpenning-1980"></span>B. Speelpenning. *Compiling Fast Partial Derivatives of
   Functions Given by Algorithms*. PhD thesis, University of Illinois at Urbana-Champaign,
   1980. [IDEALS record](https://www.ideals.illinois.edu/items/66615)
   An early reverse-mode system (Jake). It calculates gradients from a recorded program.
4. <span id="baur-1983"></span>W. Baur and V. Strassen. The complexity of partial derivatives.
   *Theoretical Computer Science* 22(3):317–330, 1983.
   [doi:10.1016/0304-3975(83)90110-X](https://doi.org/10.1016/0304-3975(83)90110-X)
   Shows that all partial derivatives cost a small constant multiple of the function.
5. <span id="rumelhart-1986"></span>D. E. Rumelhart, G. E. Hinton and R. J. Williams.
   Learning representations by back-propagating errors. *Nature* 323:533–536, 1986.
   [doi:10.1038/323533a0](https://doi.org/10.1038/323533a0)
   Backpropagation for neural network training.
6. <span id="griewank-2008"></span>A. Griewank and A. Walther. *Evaluating Derivatives:
   Principles and Techniques of Algorithmic Differentiation*, 2nd edition. SIAM, 2008.
   ISBN 978-0-89871-659-7.
   The standard textbook. It covers tapes, forward and reverse mode, cost limits and
   checkpointing.
7. <span id="baydin-2018"></span>A. G. Baydin, B. A. Pearlmutter, A. A. Radul and
   J. M. Siskind. Automatic differentiation in machine learning: a survey. *JMLR*
   18(153):1–43, 2018. [jmlr.org](https://jmlr.org/papers/v18/17-468.html)
   The best single overview of the theory and its history.
8. <span id="griewank-2000"></span>A. Griewank and A. Walther. Algorithm 799: revolve.
   *ACM Transactions on Mathematical Software* 26(1):19–45, 2000.
   [netlib](https://netlib.org/toms-2014-06-10/799)
   An optimal binomial checkpointing schedule.
9. <span id="chen-2016"></span>T. Chen, B. Xu, C. Zhang and C. Guestrin. Training deep nets
   with sublinear memory cost. arXiv:1604.06174, 2016.
   [arxiv.org](https://arxiv.org/abs/1604.06174)
   O(√n) activation memory for one extra forward pass.
10. <span id="adolc-1996"></span>A. Griewank, D. Juedes and J. Utke. Algorithm 755: ADOL-C.
    *ACM Transactions on Mathematical Software* 22(2):131–167, 1996.
    [doi:10.1145/229473.229474](https://doi.org/10.1145/229473.229474)
    The classic tape-based AD tool for C and C++.
11. <span id="stan-2015"></span>B. Carpenter, M. D. Hoffman, M. Brubaker, D. Lee, P. Li and
    M. Betancourt. The Stan Math Library: reverse-mode automatic differentiation in C++.
    arXiv:1509.07164, 2015. [arxiv.org](https://arxiv.org/abs/1509.07164)
    A reverse-mode stack in arena memory. The backward pass runs it in reverse. This is
    similar to the buffer-reuse idea.
12. <span id="rufflewind-2016"></span>Rufflewind. Reverse-mode automatic differentiation: a
    tutorial. Rufflewind's Scratchpad, 30 December 2016.
    [rufflewind.com](https://rufflewind.com/2016-12-30/reverse-mode-automatic-differentiation)
    A tape as an array of nodes. Each node identifies its parents by index, as in Ember's
    design.
13. <span id="chainer-2015"></span>S. Tokui, K. Oono, S. Hido and J. Clayton. Chainer: a
    next-generation open source framework for deep learning. Workshop on Machine Learning
    Systems (LearningSys), NIPS 2015.
    [Preferred Networks](https://tech.preferred.jp/en/publications/chainer-a-next-generation-open-source-framework-for-deep-learning/)
    Define-by-run. PyTorch and this design use the same style.
14. <span id="paszke-2017"></span>A. Paszke, S. Gross, S. Chintala, G. Chanan, E. Yang,
    Z. DeVito, Z. Lin, A. Desmaison, L. Antiga and A. Lerer. Automatic differentiation in
    PyTorch. NIPS 2017 Autodiff Workshop.
    [openreview.net](https://openreview.net/pdf/25b8eee6c373d48b84e5e9c6e10e7cbbbce4ac73.pdf)
    The design of the PyTorch autograd system.
15. <span id="paszke-2019"></span>A. Paszke et al. PyTorch: an imperative style,
    high-performance deep learning library. NeurIPS 2019.
    [arXiv:1912.01703](https://arxiv.org/abs/1912.01703)
    The full PyTorch paper.
16. <span id="pytorch-src"></span>PyTorch source, `torch/csrc/autograd/` (mainly
    `engine.cpp` and `function.h`).
    [github.com/pytorch/pytorch](https://github.com/pytorch/pytorch/tree/main/torch/csrc/autograd)
    The location of grad_fn nodes, saved variables, version counters and the engine.

## Optimizers

1. <span id="kingma-2015"></span>D. P. Kingma and J. Ba. Adam: a method for stochastic
   optimization. ICLR 2015.
   [arXiv:1412.6980](https://arxiv.org/abs/1412.6980)
   The Adam update and its bias correction. `ember.optim.Adam` follows it, with the
   order of operations of `torch.optim.Adam`.
2. <span id="hinton-2012"></span>G. Hinton, N. Srivastava and K. Swersky. Lecture 6e,
   rmsprop: divide the gradient by a running average of its recent magnitude. Neural
   Networks for Machine Learning, Coursera, 2012.
   [Lecture slides](https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf)
   The RMSprop update. `ember.optim.RMSprop` follows `torch.optim.RMSprop`, which adds
   the centered variant, momentum and weight decay.
3. <span id="duchi-2011"></span>J. Duchi, E. Hazan and Y. Singer. Adaptive subgradient
   methods for online learning and stochastic optimization. JMLR 12, 2011.
   [JMLR](https://jmlr.org/papers/v12/duchi11a.html)
   The Adagrad update. `ember.optim.Adagrad` follows `torch.optim.Adagrad`, which adds
   learning rate decay, weight decay and an initial accumulator value.

## Data

1. <span id="sd19"></span>P. J. Grother and K. K. Hanaoka. *NIST Special Database 19:
   Handprinted Forms and Characters Database*, 2nd edition. NIST, 2016.
   [nist.gov](https://www.nist.gov/srd/nist-special-database-19)
   The source of the 128 x 128 digits.
2. <span id="mnist"></span>Y. LeCun, C. Cortes and C. J. C. Burges. The MNIST database of
   handwritten digits.
   The 28 x 28 digits of the MNIST experiment.

## Writing style

1. <span id="ste"></span>ASD-STE100, *Simplified Technical English*. ASD.
   [asd-ste100.org](https://www.asd-ste100.org/)
   The base of the writing style of this site.
