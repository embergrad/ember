# Changelog

All changes to Ember, by version. `scripts/release.py` writes this file from the git history. Do not edit it by hand.

## [0.6.0](https://github.com/embergrad/ember/releases/tag/v0.6.0) - 2026-12-28

- Name the accepted exceptions of the 0.6.0 timings and what was not timed ([5acebe9](https://github.com/embergrad/ember/commit/5acebe919bb98824bf984827c5be95f366622908))
- Publish the 0.6.0 timings with the checks that are still undecided ([bdc5a4f](https://github.com/embergrad/ember/commit/bdc5a4f6432ebc99765341b792ee41fb70435669))
- Document a Mojo constructor that destroys an unset field ([d2f13d1](https://github.com/embergrad/ember/commit/d2f13d140fbd7c61f2074e38ea84fcef42bc3b16))
- Compile Ember again once a GPU is visible ([19b0923](https://github.com/embergrad/ember/commit/19b09236f5d98923ad4481b8d6a500a1d682e0c5))
- Keep ember.compile formulas built without a GPU apart from GPU builds ([57bcac6](https://github.com/embergrad/ember/commit/57bcac6a6c15211738ab4c327f20dc15d892ba8c))
- Select the measured BF16 profile on the 170-SM GeForce RTX 5090 ([4f4a8b8](https://github.com/embergrad/ember/commit/4f4a8b8264da2b7ce272541fd4e1204a77c86455))
- Consume uniform gradients directly in dense GPU multiply backward ([1d26ce7](https://github.com/embergrad/ember/commit/1d26ce7f11f55438022aef3eeab3f013a4671d84))
- Compute fresh L1 and Huber GPU gradients in one pass ([60e577b](https://github.com/embergrad/ember/commit/60e577bda141ef70db3044a260ec882a03e21a90))
- Share the rational division in exact GELU on SM 120 ([52c3023](https://github.com/embergrad/ember/commit/52c3023052b7361f14fdc7768c64cb4ee8dcb194))
- Scatter rectangular slice gradients in one GPU launch ([f91d4d5](https://github.com/embergrad/ember/commit/f91d4d5b6a4d4c38762fb6204287f5425048e169))
- Load only the model weights of a checkpoint for evaluation ([9df465c](https://github.com/embergrad/ember/commit/9df465c8cb92e81b18450978d474ebd7b3f9da70))
- Raise when a freed tape value is read in Mojo ([d1c2807](https://github.com/embergrad/ember/commit/d1c280726579e7e91941fef10a36d0f8a6a44b37))
- Raise when a scalar that backward freed is read in Python ([000898a](https://github.com/embergrad/ember/commit/000898a6f9681ff7a6c562025a79c2e186bf4245))
- Document short batches, GPU inference and gradient copies, and record the API review ([a1cb547](https://github.com/embergrad/ember/commit/a1cb547f24b4f461e29a1f84a11728e6f739525f))
- Show one Mojo model for float32 and bfloat16 training ([7fc44cb](https://github.com/embergrad/ember/commit/7fc44cb9a61b8bffd58299c410000a8257300925))
- Run every Mojo module on float32 and bfloat16 tapes ([a77d913](https://github.com/embergrad/ember/commit/a77d913b6b3269ce03a1a6e5f8cbac41f0cd0bbd))
- Explain how to move to 0.6.0 and list the loss classes in the reference ([2a1f353](https://github.com/embergrad/ember/commit/2a1f3530175ed1166b3cd979a707eac599ccec01))
- Add scale_lr to the Python optimizers ([be0993c](https://github.com/embergrad/ember/commit/be0993c168390c84a74810e95b47ad0ad3f3f7a3))
- Give Python mse_loss sum and none reductions and add MSELoss ([fbd4c17](https://github.com/embergrad/ember/commit/fbd4c17d843acfdc202b161c1e288bd83693596e))
- Add callable losses beside NLLLoss in the Mojo nn package ([15568bb](https://github.com/embergrad/ember/commit/15568bb142a915943e68471d23ce2123d19ab179))
- Add sum and none reductions to MSE and scale_lr to the Mojo optimizers ([5c68bd4](https://github.com/embergrad/ember/commit/5c68bd42e7e7ea8bdf6b71fb790b402a4fa5a187))
- Raise when opt.lr is read while groups have different rates ([31ad92b](https://github.com/embergrad/ember/commit/31ad92bd9ef3b30af6367962e70066e4f879366c))
- Save and restore the learning-rate scheduler in the training checkpoint ([08848e4](https://github.com/embergrad/ember/commit/08848e4a88d7640daf0f98c6e7120a51b214930d))
- Add CrossEntropyLoss, BCEWithLogitsLoss, L1Loss, HuberLoss and KLDivLoss modules ([649a40f](https://github.com/embergrad/ember/commit/649a40f41718e2a40349e0a4910572555c255e3a))
- Pass every argument of a module call to forward ([0385fde](https://github.com/embergrad/ember/commit/0385fde50435cbcfc0de9ae9cb8d2f609a7fceb3))
- Reject arange values that do not fit the requested integer type ([9e0a743](https://github.com/embergrad/ember/commit/9e0a7432adceb324197b399fe84c442a3eb0da31))
- Reject integers that do not fit a tensor and add ember.zeros ([01450ee](https://github.com/embergrad/ember/commit/01450ee2cb8c7810dc13a3d3b9d169320a979bcf))

## [0.5.7.post1](https://github.com/embergrad/ember/releases/tag/v0.5.7.post1) - 2026-12-24

- Accept post-releases such as 0.5.7.post1 in the release script ([f727f7b](https://github.com/embergrad/ember/commit/f727f7b313bee423440bef2067b97f3d0cc3b440))
- Point the docs, package and repository links to the embergrad organization ([550f533](https://github.com/embergrad/ember/commit/550f533b8dce561cd2c4c719dc22ffad987146b7))
- Use the Cutline Ember mark in the docs and browser tab ([e221706](https://github.com/embergrad/ember/commit/e221706516c8adebabd30e78c96957a217bea9e2))

## [0.5.7](https://github.com/embergrad/ember/releases/tag/v0.5.7) - 2026-12-24

- Check float16 GELU files strictly and explain ONNX Runtime's ARM precision ([1445f6f](https://github.com/embergrad/ember/commit/1445f6f6c26896d1d178f633958d5913bc1e2238))
- Leave roadmap plans out of the 0.5.7 release notes ([16beb2e](https://github.com/embergrad/ember/commit/16beb2ea0a560fa207c8d63a5af3031af3dfc649))
- Import Ember without a python3 on PATH and keep the caller's Python environment ([0d6c0a3](https://github.com/embergrad/ember/commit/0d6c0a3e76eb11f796aa6c75bfee5cb2e44eef62))
- Record the slower SD19 grouping run and plan repeated runs in 0.6.0 ([ff3a30e](https://github.com/embergrad/ember/commit/ff3a30edea5a55841ba9a0bfff408dcb4aaefab0))
- Generate API pages for classes that extend a Python built-in ([d8d4f49](https://github.com/embergrad/ember/commit/d8d4f4939a00a5dbf6d0d1e669818a00e6290faf))
- Show the ONNX Runtime example with the basic export ([2f5ac81](https://github.com/embergrad/ember/commit/2f5ac816d5c0c24d3b4aef281a7b5e47142074f8))
- Tell readers to reload both files when the schedule fails to load ([16ea83d](https://github.com/embergrad/ember/commit/16ea83ddfb267907f26b8cca34ed335671955ebb))
- Add the checkpoint and scheduler pairs that 0.5.6 wrote ([ad948b2](https://github.com/embergrad/ember/commit/ad948b266a0f4ab05e4bcc73a2091664baa5a528))
- Check grouped mixed-precision training across a restart against per-step updates ([0b25d66](https://github.com/embergrad/ember/commit/0b25d66eb6ad0b13da3abdf3937cf6ff8584fde6))
- List the data types and ONNX versions that import reads ([fa94787](https://github.com/embergrad/ember/commit/fa94787853bdbc2c12046a51edfa3f3791b7c3a1))
- Report each failing layer once and isolate the GELU attribute check ([1be2c9b](https://github.com/embergrad/ember/commit/1be2c9b20d1a2f3c01c43e7e677a96438ccea247))
- Resume checkpoint and scheduler pairs written by the published 0.5.6 ([bc86db7](https://github.com/embergrad/ember/commit/bc86db7862dccad5f8bb8bfff57e99a57fa96fab))
- Restart every kind of schedule in a fresh process and refuse mismatched pairs ([f05d9ef](https://github.com/embergrad/ember/commit/f05d9ef70f87637491dcf78b773b733826eb96bb))
- List the data types and ONNX versions that export writes ([5faeadb](https://github.com/embergrad/ember/commit/5faeadb99c0860b17b05364fabfd16147cbbd408))
- Type the Adam snapshots and count exact branch losses on CPU ([d7b01ff](https://github.com/embergrad/ember/commit/d7b01ff4eeb0f8c6fe0a52f1d7e6f37afff5e0f6))
- Use Float64 expectations in the native fixture and scope interrupt injection ([22793f1](https://github.com/embergrad/ember/commit/22793f1674e578223bdaff0d38048a05a993ef6e))
- Read PyTorch flatten targets with literal batch and feature dimensions ([6c43ee5](https://github.com/embergrad/ember/commit/6c43ee5d4a3269c9709a88491d1117c5e8fa1b08))
- Validate scalar constants and test layer encodings at the opset boundary ([0228ada](https://github.com/embergrad/ember/commit/0228ada2487a8e9895db4b15be6a07a2e20a0b48))
- Reject ambiguous or nonfinite weights and test four export round trips ([2962cee](https://github.com/embergrad/ember/commit/2962cee688339ef53adad1a4814d42d39ebb6ae2))
- Require explicit conversion of uniform floating point models to FP32 ([bd21363](https://github.com/embergrad/ember/commit/bd213631984131de06d1aee274c10d068da8d893))
- Load fixed-shape ONNX chains as trainable Sequential layers ([b3f7909](https://github.com/embergrad/ember/commit/b3f790964938bd52de24411ee5a44bdcfcb91015))
- Preserve scaled Softplus without a cutoff when converting imported models ([bb010fe](https://github.com/embergrad/ember/commit/bb010fe5875aa4db8fdceee7dbea26f28d718f76))
- Preserve plain Softplus in narrow files and check the FP16 overflow boundary ([c087827](https://github.com/embergrad/ember/commit/c08782768e3a6d1112f0f9a435084770de98b446))
- Say that ONNX export refuses weights that are not finite ([3a16981](https://github.com/embergrad/ember/commit/3a1698127f26d45ce17bf06ae09907ab0f4afa05))
- Isolate Adam from BF16 cancellation and detect a missed rate change ([45a051d](https://github.com/embergrad/ember/commit/45a051d2de051f2d88843a0bb9c95c02d0bd5a14))
- List grouped transfers and ONNX in the Python API table and describe moving to 0.5.7 ([81a45b3](https://github.com/embergrad/ember/commit/81a45b3641b7b06763593bb28c2180ce91e54d5b))
- Leave the ONNX data types and versions open until their tests pass ([b017576](https://github.com/embergrad/ember/commit/b01757699de9ff5ef0cd9f58bd5866772a732288))
- Allow explicit floating-point file conversions and retain opset 20 for FP32 ([713b2b8](https://github.com/embergrad/ember/commit/713b2b86002f964b2b9a80c6e4a26a2678fb8261))
- Explain ONNX dtype conversion, opsets up to 22 and export from PyTorch ([057d976](https://github.com/embergrad/ember/commit/057d976bb96d5aa60d5dbee734d5fdb47962375f))
- Keep the previous checkpoint pair in case a power failure damages the newest ([b2267b4](https://github.com/embergrad/ember/commit/b2267b4ed273d073d3f9f26a192c655493a04bd0))
- List the models that ONNX export and import support ([4a3149c](https://github.com/embergrad/ember/commit/4a3149ced4103bda3619647fe5410c492873fd15))
- Explain when to group GPU transfers and what grouping costs ([ac3441d](https://github.com/embergrad/ember/commit/ac3441d624096aa85f1a1c6d7863f67a0ec9766e))
- Show exact resume across a rate change and gradients of detached branches ([ee0e2a1](https://github.com/embergrad/ember/commit/ee0e2a182ecd8376d05bbf70d7b3c94a684d335c))
- Compare frozen MLPs, CNNs and activation boundaries with ONNX Runtime ([9b1e841](https://github.com/embergrad/ember/commit/9b1e841fcd18d18d94acb4ae01976ddee2621b01))
- Reject reuse if an interrupt breaks a failed group’s drain ([d93a33a](https://github.com/embergrad/ember/commit/d93a33a191f89d7db35f3a69130881991261495c))
- Export fixed-shape Sequential inference graphs to ONNX opset 20 ([22d9a3e](https://github.com/embergrad/ember/commit/22d9a3eb0a56e7fc7e0027699978eb6946050590))
- Measure grouped MNIST and SD19 updates with matched graph replay and Spark records ([9ce6799](https://github.com/embergrad/ember/commit/9ce679981fbcfd6a24eed9129517b5dc36f4ed21))
- Add the optional ONNX package and require its wheel tests ([54aba82](https://github.com/embergrad/ember/commit/54aba82c2de72ae6663ab2d5980b16ea44127355))
- Verify native branch gradients, BF16 scheduled restores and Adam recording failures ([ef4b2e1](https://github.com/embergrad/ember/commit/ef4b2e11ce47a3e800d1e3c8c3b608bf5c73fbb0))
- Verify grouped Adam replay, partial failures and restart at a scheduler tick ([fdba808](https://github.com/embergrad/ember/commit/fdba8088eb8a78f685400da8db7017cd2003318b))
- Exercise shared batches and restart before the fourth update’s rate change ([7b319c4](https://github.com/embergrad/ember/commit/7b319c4b5f59148583a6ae3f8a703ac974f4e9d9))
- Group GPU transfers around one captured update per mini-batch ([20498e1](https://github.com/embergrad/ember/commit/20498e110fa61a818a225a6ba28fca708568ebfc))
- Share the two-group classifier and changing batches with grouped restart tests ([231fa44](https://github.com/embergrad/ember/commit/231fa442ec9d70cbb0792692fa59900d279b1930))
- Check shared-branch training against Torch and recover from failed Adam capture ([161f9f8](https://github.com/embergrad/ember/commit/161f9f86f64048703e0808278e9ea290a8a7a2e1))

## [0.5.6](https://github.com/embergrad/ember/releases/tag/v0.5.6) - 2026-12-23

- Guide PyTorch users and hand-written GELU formulas to the 0.5.6 activations ([af9f579](https://github.com/embergrad/ember/commit/af9f579ec875d8a0d74f121c73d50d84bdfa889c))
- Add ELU and Softplus functions and modules in Mojo and Python ([19179dd](https://github.com/embergrad/ember/commit/19179dd79fa8e57d264a69532ab0a32ed4268c33))
- Add LeakyReLU and SiLU functions and modules in Mojo and Python ([8b15ef4](https://github.com/embergrad/ember/commit/8b15ef44b938831e84763e39f06f41e89517cdad))
- Show the roadmap's finished items as checkboxes ([1665ca0](https://github.com/embergrad/ember/commit/1665ca09886b2861ee758a8f758ecf773b39e1de))
- Add GELU functions and modules in Mojo and Python with PyTorch's exact default ([49da6e7](https://github.com/embergrad/ember/commit/49da6e7da2e0a4e32eeb242d7e79d8a616b3fc1a))

## [0.5.5](https://github.com/embergrad/ember/releases/tag/v0.5.5) - 2026-12-22

- Reject an invalid reduction or weight shape when nn.NLLLoss is created ([b409e0e](https://github.com/embergrad/ember/commit/b409e0ec66c766fa5acb234a368008e0ccca3b03))
- Guide PyTorch users to the 0.5.5 losses and list the milestone's checks ([6061837](https://github.com/embergrad/ember/commit/6061837cb69f296cda566b6cb3b9d883541b2767))
- Expose L1, Huber and KL divergence losses in Python and the Mojo namespaces ([d0900c8](https://github.com/embergrad/ember/commit/d0900c845abca1e6241d5ed19ddb0ab3f3f5eb9a))
- Expose binary cross-entropy with logits in Python and the Mojo namespaces ([1ead9d6](https://github.com/embergrad/ember/commit/1ead9d6a9307904ff4393956ac1e3126f954e14b))
- Expose nll_loss and NLLLoss in Python and the Mojo namespaces ([6c3c01c](https://github.com/embergrad/ember/commit/6c3c01c94cf60eb61855dfd67fb8a31170b56722))
- Show padding, class weights, seeded rows and capture for cross-entropy ([597850e](https://github.com/embergrad/ember/commit/597850e01acde598d023831a4e4bf688d0f80661))
- Accept class weights, ignored labels, smoothing and reductions in Python cross_entropy ([1794de6](https://github.com/embergrad/ember/commit/1794de667e594b97b41e31771a5864570cbeaee3))
- Make the README training comparison reproducible from a checkout ([fd42ab8](https://github.com/embergrad/ember/commit/fd42ab8b7a440a8623a1f282b1d9640dce20cf84))

## [0.5.4](https://github.com/embergrad/ember/releases/tag/v0.5.4) - 2026-12-22

- Rework the README around Ember's goals, with 30-epoch GPU training and matrix benchmarks against PyTorch ([6557cf9](https://github.com/embergrad/ember/commit/6557cf97139562c1255146e7b0a096efd11bc087))
- Add ten learning-rate schedulers in Mojo and Python; checkpoints are unchanged and schedulers save their own state ([67d83a8](https://github.com/embergrad/ember/commit/67d83a8895aea69e45fb17eb143b751961de3f51))
- Select generic maps with the optional Mojo 1.3.0+ember.1 SDK ([c3d3e6d](https://github.com/embergrad/ember/commit/c3d3e6db40721c75984bc64c7a385920c3e8f53f))
- Guide scheduler users through Mojo 1.3.0, MAX 26.8.0 and the end of Mojo 1.2 support ([3592d06](https://github.com/embergrad/ember/commit/3592d063a4c0ce0271c2d45cd1b69d934bbb60ca))
- Add CosineAnnealingWarmRestarts with fractional jumps and staged restart history ([1d29f61](https://github.com/embergrad/ember/commit/1d29f61bf27e3e87d71423d7dab2a7cc9a4558ac))
- Add chainable CosineAnnealingLR with additive rises after odd troughs ([65e1fdd](https://github.com/embergrad/ember/commit/65e1fddfcea4725ee7fcfda5f634faa1911b52b2))
- Add LinearLR warm-up and decay over current group rates ([ddbfb2d](https://github.com/embergrad/ember/commit/ddbfb2dd9399f1d1157b700e3b668e671300660d))
- Add MultiStepLR and ExponentialLR with chainable and explicit decay rules ([1ca7e54](https://github.com/embergrad/ember/commit/1ca7e54ac842b8d382a523d0e634134890fee71d))
- Schedule OneCycleLR rates and inverse momentum together in Mojo and Python ([b58cd3a](https://github.com/embergrad/ember/commit/b58cd3aa5189380b6e026fac88ce8876d644c73c))
- Compose scheduler proposals and validate all children before restoring a sequence ([b51357d](https://github.com/embergrad/ember/commit/b51357da36d9e757058f94e4acb0f83e62893162))
- Reduce rates after validation plateaus and preserve cooldown across resume ([84bfd78](https://github.com/embergrad/ember/commit/84bfd78c22912bb67006d4c1c57ffbf2b53db20b))
- Apply shared or per-group LambdaLR callbacks at explicit host transitions ([4370ef3](https://github.com/embergrad/ember/commit/4370ef333ddc0dbe8f82bcedf8873a20733b0489))
- Let the optimizer recover failed Python scheduler construction ([6c5129d](https://github.com/embergrad/ember/commit/6c5129d04419bd809ae4b7b967a312e526c88030))
- Validate all optimizer rows before enqueue and retain exact proposals for recovery ([d24f9a8](https://github.com/embergrad/ember/commit/d24f9a875817ed108aae2c4fc0d0234615402404))
- Reject replay after replacing a recorded optimizer’s state ([c681a4d](https://github.com/embergrad/ember/commit/c681a4d5a7e18c507606accb463d1c86e3005577))

## [0.5.4-alpha.1](https://github.com/embergrad/ember/releases/tag/v0.5.4-alpha.1) - 2026-12-21

- Move to exactly Mojo 1.3.0 and MAX 26.8.0, ending Mojo 1.2 support; checkpoints and saved files are unchanged, LR schedulers come in stable 0.5.4, and native Mojo programs that load triton must set sys.modules['triton'] = None first ([4e46ca0](https://github.com/embergrad/ember/commit/4e46ca0f883e2723d3f441a9f71bf20ba17435be))
- Check docstrings on Mojo 1.3.0 without failing on its deprecation and capture warnings ([75db140](https://github.com/embergrad/ember/commit/75db1402b9b0fae59e550e0656498c9fb783b416))
- Require Mojo 1.3.0 and MAX 26.8.0 and end Mojo 1.2.0 support ([015b7e3](https://github.com/embergrad/ember/commit/015b7e3cf5b7575b4762240832decad6ea5d8a35))
- Stop selecting generic maps with the Mojo 1.2.0 SDK ([f9b5b3e](https://github.com/embergrad/ember/commit/f9b5b3e55159b01f0cbeabcd0b61cd19dc776f6a))
- Document that native Mojo 1.3.0 programs crash when they load triton, with a workaround ([1e35857](https://github.com/embergrad/ember/commit/1e35857d241d840ffe46a7f4830eafc25998b54f))
- Block triton in the native nn test, which Mojo 1.3.0's LLVM aborts on ([4abf353](https://github.com/embergrad/ember/commit/4abf353de3fa553bab62ca386543cf3f71cc39fe))
- Check that an empty view keeps its offset parent's address ([8bbdbad](https://github.com/embergrad/ember/commit/8bbdbadd9ce45c0b4f9f897542ed2a590ea5752a))
- Cast NaN to True when converting floats to bool, as in PyTorch ([c4eb658](https://github.com/embergrad/ember/commit/c4eb6582f7fbe2750b3207e4fd821bc02c29f63d))
- Document pre-release tag and package spellings ([dcce348](https://github.com/embergrad/ember/commit/dcce3489941c96d14f368d916f759cd78249652d))
- Separate stock Mojo 1.2 and 1.3 builds in GPU kernel and optimizer comparisons ([fe28b10](https://github.com/embergrad/ember/commit/fe28b1021caf93739e14d95c11a7af00e025bcc9))
- Tag pre-releases as v0.5.4-alpha.1 and publish them as 0.5.4a1 ([368b83f](https://github.com/embergrad/ember/commit/368b83f10a627986f622d481d0497ed240282e99))
- Test tensors without elements on fused-formula paths ([7cd911f](https://github.com/embergrad/ember/commit/7cd911f89b0853a458f62761fa0eca0ca2f8875b))
- Check tape text with substring membership ([70e4387](https://github.com/embergrad/ember/commit/70e4387844d82767835a6ba1daacf557746dd0a9))
- Use Pointer in the Python extension ([0491402](https://github.com/embergrad/ember/commit/04914023313257424bf62310f81deaa19b2d9fbd))
- Bind stored device contexts and let GPU buffer views raise ([c1dbf7a](https://github.com/embergrad/ember/commit/c1dbf7afb920451e131d6ff771284d83a6125ea9))
- Replace @__parameter closures with capture lists ([c805433](https://github.com/embergrad/ember/commit/c8054332c81e946adcd402d58dc11d7d1b093a32))
- Add the shared verification queue for the WSL machine ([394a5d5](https://github.com/embergrad/ember/commit/394a5d5c41749c3102ed59c10e8c8635e8ac1403))

## [0.5.3](https://github.com/embergrad/ember/releases/tag/v0.5.3) - 2026-12-20

- Prepare 0.5.3: migration notes and completed optimizer roadmap ([6d6d0cc](https://github.com/embergrad/ember/commit/6d6d0ccab42bf617f71a004360416ad0a0ca3923))
- Convert optimizer and remaining Python API docstrings to checked reST fields ([f16460c](https://github.com/embergrad/ember/commit/f16460c294dfba96e37de24b42d3acee021bf68c))
- Add AdamW as Adam with decoupled weight decay ([9eb7727](https://github.com/embergrad/ember/commit/9eb77271a8ef21af2d162b056084fa36b1b47511))
- Limit Adagrad's CUDA parity claim to torch's default implementation ([43d61b4](https://github.com/embergrad/ember/commit/43d61b42ec9cb573297be4e5c495970e745e393f))
- Stage Adagrad's refilled sums before committing initial_accumulator_value ([e2e4b76](https://github.com/embergrad/ember/commit/e2e4b76584cc71c9169972eab319add9763b47c6))
- Document Adagrad, its rounding and its checkpoint state ([f12db50](https://github.com/embergrad/ember/commit/f12db50c84937c235508db87b42449f5086b4d98))
- Add Adagrad with per-group settings that apply on graph replay ([1b7cd9e](https://github.com/embergrad/ember/commit/1b7cd9e64c37b413f9ab9db5645d3f04a09ac6d7))
- Round Adam as torch 2.15 does, from Float64 settings ([7fd975f](https://github.com/embergrad/ember/commit/7fd975f53ddb6e1e8def9b4ec700add184404c5f))
- Build and serve the Ember manual and API reference with Zensical ([71c8e9e](https://github.com/embergrad/ember/commit/71c8e9efdff295f330b23ef7c76d27e658a69763))
- Document Python array, tape, transfer and checkpoint arguments with checked reST fields ([837cd30](https://github.com/embergrad/ember/commit/837cd303350e745b391a7242943885b3ea907cdc))
- Render Mojo and Python together on searchable per-symbol API pages ([f2cb8fb](https://github.com/embergrad/ember/commit/f2cb8fbab56da4fdb8e43671d867d579d2699ca9))
- Give the Ember manual a compact Line layout and a guided tour ([2c343d4](https://github.com/embergrad/ember/commit/2c343d464cd936892250b440841a11906d3f430b))
- Compare several optimizer candidates and add step 1 and AdamW presets ([25fda08](https://github.com/embergrad/ember/commit/25fda08ace6f9a5d2ee7a91d12b4ec9f983379cf))
- Add paired optimizer step comparison writing Spark v2 runs ([f855ecc](https://github.com/embergrad/ember/commit/f855ecc5583eb15173bbb6992c6ab9703fe06dda))
- Document RMSprop, its torch CPU rounding and its checkpoint state ([2cc3905](https://github.com/embergrad/ember/commit/2cc3905103b526f08d7f6f33717f9cb4dcee4c81))
- Add RMSprop with per-group settings that apply on graph replay ([fe7db74](https://github.com/embergrad/ember/commit/fe7db7465cdc5ca2c20501a2289df3b970ab81e2))
- Document SGD momentum and weight decay and note partial settings writes ([ac080a5](https://github.com/embergrad/ember/commit/ac080a5c215e792341f83c7bead628620973cad1))
- Add momentum, dampening, nesterov and weight decay to SGD ([3f7d691](https://github.com/embergrad/ember/commit/3f7d691525f772cd125cf421d13668060fcdc12c))
- Compute Adam bias corrections in adjacent GPU lanes ([07a66e8](https://github.com/embergrad/ember/commit/07a66e8d3ac718ed1e8f270232627aa12dde7dad))
- Document the version 3 optimizer state format for every optimizer kind ([fc1f55e](https://github.com/embergrad/ember/commit/fc1f55e16ec78a3d8e7891486bfd15a19c20dbc9))
- Check that 0.5.2 optimizer state resumes bitwise against a fixture written by the release ([1177436](https://github.com/embergrad/ember/commit/1177436f3f70e5113ad74ebb72d6516942e11b4e))
- Settle version 3 optimizer state for every kind and keep decay on 0.5.2 loads ([0da1cbb](https://github.com/embergrad/ember/commit/0da1cbb78cda71f693e903294c6348980fe1a6f3))
- Document Adam group settings, weight decay and version 3 optimizer state ([1b691f5](https://github.com/embergrad/ember/commit/1b691f55ac57c0e166df97b0c003ec1817618aa0))
- Give Adam per-group settings, weight decay and per-parameter steps with version 3 optimizer state ([d17e69b](https://github.com/embergrad/ember/commit/d17e69bd041baf46e4c358a9226914f16c54909d))
- Document Ember development and verification rules for coding agents ([5977fb9](https://github.com/embergrad/ember/commit/5977fb99b4b7a22481458850509e56e5c7acd920))

## [0.5.2](https://github.com/embergrad/ember/releases/tag/v0.5.2) - 2026-12-18

- Document 0.5.2 learning-rate groups and gradient clipping ([083c38e](https://github.com/embergrad/ember/commit/083c38e047117acb685bb8f70066f6f4fe506b64))
- Support grouped SGD and Adam with replayable learning rates and gradient clipping ([48b0c2e](https://github.com/embergrad/ember/commit/48b0c2e51d02e0401c1f966edd3b3991cac36faf))

## [0.5.1](https://github.com/embergrad/ember/releases/tag/v0.5.1) - 2026-12-18

- Document the 0.5.1 formula engine and CPU accuracy improvements ([4f24918](https://github.com/embergrad/ember/commit/4f249187851aff173802508d6e0ab0e9f0552fc0))
- Bound CPU FP32 GEMM reduction error across cache block sizes ([05b98c7](https://github.com/embergrad/ember/commit/05b98c7c83077d44f4c7118d75ebe4a12305cc08))
- Label compiled GPU formulas in Spark and isolate instrumented caches ([2f11d6b](https://github.com/embergrad/ember/commit/2f11d6b5f05788bf0fba705c033d25c7e5601c24))
- Validate Spark extensions against the selected Ember compiler and map backend ([c82c2d1](https://github.com/embergrad/ember/commit/c82c2d1e1e227e23569c30f82a22a16c20d4402f))
- Select generic maps for the active Ember SDK and isolate compiler caches ([79a8f4d](https://github.com/embergrad/ember/commit/79a8f4d32e01c98b72b70c7f2397f752ef1e7445))
- Add opt-in generic multi-output map and test every supported arity ([4327708](https://github.com/embergrad/ember/commit/43277085050495c400c2e7ae37763ca6bda77633))
- Document automatic input and output count inference for SIMD callbacks ([da0d95d](https://github.com/embergrad/ember/commit/da0d95de9632bb086c9e00ba7fbae7e906bf8397))
- Document the SIMD callback specialization fix and inference limits ([ee2901e](https://github.com/embergrad/ember/commit/ee2901ea370b3e0fe9515ff3c9e71c672a04ff2a))
- Document variadic callback fixes and the remaining SIMD specialization crash ([0bffc0c](https://github.com/embergrad/ember/commit/0bffc0c17a8bd7a86255e6ef20738125d9466072))
- Compile multi-output Python formulas and fuse resident parameter and optimizer updates ([704cbf9](https://github.com/embergrad/ember/commit/704cbf99212289e17f93ea2097b33d50c0b9d51a))
- Publish Ember 0.5.0 RTX 5060 Ti results and document CPU and GPU timing controls ([fcde462](https://github.com/embergrad/ember/commit/fcde4628fe9776d5ab9b7aa1e38c8bf6f809a246))

## [0.5.0](https://github.com/embergrad/ember/releases/tag/v0.5.0) - 2026-12-18

- Plan the optimization toolkit through 0.6.0 and document stable Mojo compatibility ([8493493](https://github.com/embergrad/ember/commit/849349384c24895e30c3595c1af4b7c1167b7e81))
- Restore module, optimizer and RNG state across training checkpoints ([e15891f](https://github.com/embergrad/ember/commit/e15891f7fc11aa6b1730be16ae446f64baa679a0))
- Accelerate YOLO input preparation and verify parity across loader and staging modes ([bd9906a](https://github.com/embergrad/ember/commit/bd9906ac3f34c33b9aa9fa0106ce2a6fd57ce0a0))
- Train progressive OI-20 detectors and compare matched PyTorch runs ([2aa2fe2](https://github.com/embergrad/ember/commit/2aa2fe21c05c91e309970cd0e5b20157b9aec3b9))
- Train and evaluate deeper OI-20 detectors with cross-scale targets and scheduled Adam ([95a526b](https://github.com/embergrad/ember/commit/95a526be28e1775ba42bfae373af5c490fd1ba5b))
- Add a single-scale OI-20 object detector with paired Ember and PyTorch runs ([399abd7](https://github.com/embergrad/ember/commit/399abd7a227d0cc1bdf87e75c3793751af41fb91))
- Generalize BF16 RGB and pooling kernels with measured profiles and optional runtime tuning ([fa6d9f2](https://github.com/embergrad/ember/commit/fa6d9f2bfeec674abcec55ca7a78df709a82cc7f))
- Add pinned GPU transfers and a double-buffered batch pipeline for training ([53545a0](https://github.com/embergrad/ember/commit/53545a0d0f8304a7ddbd6ed5f4e2e1165fd7d9c6))
- Compare double-buffered OI-20 training and transfer overlap across Ember and PyTorch ([0708f0c](https://github.com/embergrad/ember/commit/0708f0c62c6a64348e3ce2be6a0224cb936b06f1))
- Verify OI-20 upload parity and compare training across three seeds ([3fee260](https://github.com/embergrad/ember/commit/3fee2608897b0677562652693a1ca55db9f71d51))
- Optimize BF16 RGB convolutions and pooled ReLU gradients and validate OI-20 training ([7fc2778](https://github.com/embergrad/ember/commit/7fc277806d2783f3503ce6d9e46c516271eecca1))
- Measure OI-20 bottlenecks across pooling, convolutions, transfers and CUDA graphs ([396ef66](https://github.com/embergrad/ember/commit/396ef6630ca3a9af6cb339f0f1c7ea8049e9240f))
- Profile OI-20 GPU steps and compare channels-last PyTorch training ([9d7b04a](https://github.com/embergrad/ember/commit/9d7b04ace6c0d8946f3c52fc7b198b9b63e3a43f))
- Compare OI-20 training against PyTorch eager, compiled and CUDA Graph modes ([a6c4a5f](https://github.com/embergrad/ember/commit/a6c4a5f9c3284336c1a084e3d87b5035aed2fa57))
- Add the OI-20 RGB training pilot and Spark convolution and pooling traces ([ec967d0](https://github.com/embergrad/ember/commit/ec967d04c4043e637b0f0ce368a2b33bae8634cb))
- Add opt-in Spark tracing for Ember operations and GPU graph replay ([48ca627](https://github.com/embergrad/ember/commit/48ca6273e2cfdbe869fadcfa917cfd8955985f2d))

## [0.4.6](https://github.com/embergrad/ember/releases/tag/v0.4.6) - 2026-12-15

- Fix exponential and logarithm accuracy, NaN comparisons and cross-entropy gradients on CPU and GPU ([1b1b9bb](https://github.com/embergrad/ember/commit/1b1b9bbe2ae3e3d69f7f0d7686124bd72fd07b28))

## [0.4.5](https://github.com/embergrad/ember/releases/tag/v0.4.5) - 2026-12-15

- Add differentiable math, batched matmul, indexing, masks and ordered selections to Mojo and Python ([2fc4c49](https://github.com/embergrad/ember/commit/2fc4c494b4898673ca7204cd7c7cc947134205ee))

## [0.4.4](https://github.com/embergrad/ember/releases/tag/v0.4.4) - 2026-12-15

- Add axis reductions, broadcast arithmetic and gradients for expanded views ([511d59c](https://github.com/embergrad/ember/commit/511d59c366045a7480865a8cdfbb169c27081bb9))

## [0.4.3](https://github.com/embergrad/ember/releases/tag/v0.4.3) - 2026-12-15

- Validate tape handles and saved tensors, differentiate views and add gradient controls and gradcheck ([057f817](https://github.com/embergrad/ember/commit/057f817bbfb21a9866ed2da7dfc3a6f928d6da55))

## [0.4.2](https://github.com/embergrad/ember/releases/tag/v0.4.2) - 2026-12-14

- Generate compiled Python formulas with the new map input helpers ([94935a2](https://github.com/embergrad/ember/commit/94935a227e9d9d44e874ec2a245858fd7e30a1cc))
- Support shared tensor views, strided copies and Python layout APIs ([faf4592](https://github.com/embergrad/ember/commit/faf4592a75db8b59ac872bd208d5a47f5c137220))
- Track storage offsets and support safe rectangular tensor copies ([7e89f21](https://github.com/embergrad/ember/commit/7e89f2131be559c245771f6f54d217c9287c5ff9))
- Publish ten-epoch RTX 5060 Ti results for Ember 0.4.1 and PyTorch 2.15 ([e0556b9](https://github.com/embergrad/ember/commit/e0556b9e170f190c1e73114cf2f92595e4d06495))
- Track unfinished storage and view work ahead of autograd ([b28c365](https://github.com/embergrad/ember/commit/b28c36534aff1db76f1ffb7cb69e016b10199214))
- Register verified Ember 0.4.1 artifacts for GPU benchmarks ([8c5d42d](https://github.com/embergrad/ember/commit/8c5d42d1212987ce17dfc109f3619baaca85a5dd))

## [0.4.1](https://github.com/embergrad/ember/releases/tag/v0.4.1) - 2026-12-14

- Separate captured convolution gradient timings and report paired ratios ([4b369ce](https://github.com/embergrad/ember/commit/4b369ce348f772ffd65678201001f2f0e710e11e))
- Widen mixed-precision gradients directly into fresh parameter buffers ([2c15ec2](https://github.com/embergrad/ember/commit/2c15ec27d4f8d4c8c61f1c0fcf6ce0666ad04e58))
- Report Ember 0.4.0 RTX 5060 Ti benchmarks and paired release checks ([40f1969](https://github.com/embergrad/ember/commit/40f19690892fd197b15a9abd01c5741a280e925d))
- Register the verified Ember 0.4.0 wheel and training runner ([6f39b1a](https://github.com/embergrad/ember/commit/6f39b1a36d3d65b0f66c0cef77245a432b12cd8e))

## [0.4.0](https://github.com/embergrad/ember/releases/tag/v0.4.0) - 2026-12-14

- Validate tensor and training operations, namespace Python APIs and unify benchmark tooling ([1e8c700](https://github.com/embergrad/ember/commit/1e8c700c38f45d5e07e612a04e2840e8c85bfcb1))
- Validate elementwise operations and track stable core coverage ([083dcb2](https://github.com/embergrad/ember/commit/083dcb2bec517a5f665692a5a6bf652ba408682f))
- Report A100-SXM4-80GB benchmarks for Ember 0.3.9 and PyTorch 2.15.0 ([8f2030c](https://github.com/embergrad/ember/commit/8f2030c835d036775b3d58f30202a4f3486156a2))
- Register the verified Ember 0.3.9 wheel for GPU benchmark submissions ([d202a00](https://github.com/embergrad/ember/commit/d202a005bdc0873b5dfc3e4f0188afe42d386fed))

## [0.3.9](https://github.com/embergrad/ember/releases/tag/v0.3.9) - 2026-12-14

- Run GPU training cases in registry order with support for filtered runs ([daa296e](https://github.com/embergrad/ember/commit/daa296eb970a4536563862811288ba6915bfd6ef))
- Introduce GPU benchmark suite 1.0 with stable case IDs and coverage checks ([f685334](https://github.com/embergrad/ember/commit/f68533436add107adf0e77942c8abe9bf160ab9c))
- Verify GPU benchmark submissions and separate patched builds from release results ([895d729](https://github.com/embergrad/ember/commit/895d729d699f37b0c0a264d9b121bd869433b3c2))
- Report all 84 RTX 5060 Ti training cases with Ember 0.3.8 and PyTorch 2.15.0 ([38b744a](https://github.com/embergrad/ember/commit/38b744a0f751821fcecfcca197599ddc107fb873))

## [0.3.8](https://github.com/embergrad/ember/releases/tag/v0.3.8) - 2026-12-14

- Add versioned GPU training comparisons with PyTorch 2.15 and a benchmarking playbook ([dbda164](https://github.com/embergrad/ember/commit/dbda164b4ce81d750e281ad92048bd8268de6473))
- Reset FP32 split-K locks on every graph replay and support A100 GPU profiles ([c94f59f](https://github.com/embergrad/ember/commit/c94f59f666bf031ec20565412ed66c5b5d4fe2ae))

## [0.3.7](https://github.com/embergrad/ember/releases/tag/v0.3.7) - 2026-12-13

- Add GPU tuning profiles and accelerate BF16 pointwise and stride-2 convolutions ([8fa14ab](https://github.com/embergrad/ember/commit/8fa14aba1a88e972e6373031c6039097670c1993))

## [0.3.6](https://github.com/embergrad/ember/releases/tag/v0.3.6) - 2026-12-13

- Accelerate BF16 5x5 convolution input gradients on GPU tensor cores ([28aecfc](https://github.com/embergrad/ember/commit/28aecfcdbea13543252004168cfabfe1d7df102b))
- Accelerate BF16 5x5 forward convolution on GPU tensor cores ([1d08efd](https://github.com/embergrad/ember/commit/1d08efd9bb14a9e126815e1d3bc4fe885ea73071))

## [0.3.5](https://github.com/embergrad/ember/releases/tag/v0.3.5) - 2026-12-13

- Accelerate BF16 5x5 convolution weight gradients on GPU tensor cores ([0502880](https://github.com/embergrad/ember/commit/050288005b36c3951f3b1052763c7b51ffa67fc0))

## [0.3.4](https://github.com/embergrad/ember/releases/tag/v0.3.4) - 2026-12-13

- Accelerate BF16 stride-2 convolution input gradients on GPU tensor cores ([03217ed](https://github.com/embergrad/ember/commit/03217edde5a290d9ba08de8d3ff7483ee7b671f8))

## [0.3.3](https://github.com/embergrad/ember/releases/tag/v0.3.3) - 2026-12-13

- Tune FP32 and TF32 matmul, BF16 pointwise convolution gradients, CPU MSE and normalization ([d36dfc5](https://github.com/embergrad/ember/commit/d36dfc56d8a98f903d59217281de4d9e8696cd73))

## [0.3.2](https://github.com/embergrad/ember/releases/tag/v0.3.2) - 2026-12-13

- Fuse gradient writes in Mojo map and Python ember.compile ([ca4d932](https://github.com/embergrad/ember/commit/ca4d9329cf7a0f61e181a9d6279508b0cd3c8201))
- GPU: load bfloat16 pairs for narrow layer gradients without float32 casts ([cc2acbb](https://github.com/embergrad/ember/commit/cc2acbb1b8a3b9dba624eeeda83817c9350a5580))

## [0.3.1](https://github.com/embergrad/ember/releases/tag/v0.3.1) - 2026-12-13

- Python: resolve CPython thread functions at runtime so ember.run links on macOS ([51a591f](https://github.com/embergrad/ember/commit/51a591f73244d7e8a77ef5ca99ca68b40e2b8d67))
- GPU: select smaller TF32 tiles for partial waves and cover unaligned matrix products ([560a6ea](https://github.com/embergrad/ember/commit/560a6ea13072e287852c517cb2d6fcd49425a638))
- Python: run CPU training loops on a Mojo worker with ember.run ([99b2c21](https://github.com/embergrad/ember/commit/99b2c2149b4d71709b2bee3f762b383d5aae70d5))
- Docs: what a batch copy from the host costs, and batches from a data set on the GPU ([0d2020b](https://github.com/embergrad/ember/commit/0d2020b0e4cbc0cba3efdf71f93f23758fa94504))
- GPU: a captured step keeps the memory of the tensors it uses ([efacc91](https://github.com/embergrad/ember/commit/efacc919e061021b3b62893ab361d700c7a4b72c))
- Docs: the GPU matmul sweep, the clock of the card, and the float32 limit for rows that are not a multiple of 4 ([59f69ed](https://github.com/embergrad/ember/commit/59f69ed260f942e6b34c67d9c56c2070676aca62))
- Benchmark: GFLOP/s sweep of the matrix product on the GPU against PyTorch ([8a090f3](https://github.com/embergrad/ember/commit/8a090f34d07509122cb63bff443d31cde8d00c50))
- Docs: bfloat16 convolutions on tensor cores, with the cycles of each pass and of the CNN step ([d72ff72](https://github.com/embergrad/ember/commit/d72ff726dd4819fe1897ab973c3c12109a6fea28))
- GPU: bfloat16 convolutions 3 columns wide with stride 1 run on tensor cores ([6b0d249](https://github.com/embergrad/ember/commit/6b0d249c7d524265c29381cdeac87f9b49afc6b6))
- Docs: formulas with up to four results, map with several results, and their build cost ([8d5972f](https://github.com/embergrad/ember/commit/8d5972f4dd0acac12ef1b28fe8fa83e1514c1ced))
- map: four results for map_, and map returns several results as new tensors ([a53e8fc](https://github.com/embergrad/ember/commit/a53e8fc9a3fdc23ebc334256310869205c270ca4))
- Docs: which steps run on a thread of the runtime from Python, with the times of 13 models ([accac9f](https://github.com/embergrad/ember/commit/accac9f7a4760e9605307ee2f3238c76832542dc))
- Python: Sequential records its layers in one call, and only a large step leaves the Python thread ([8999ecc](https://github.com/embergrad/ember/commit/8999ecc04f4853fa53c8fe754a1e2e7eeb2312fa))
- Docs: the cost of a parallel region from Python and in a built program ([d560511](https://github.com/embergrad/ember/commit/d560511af94d2cad5045dde03d52664df1170596))
- Python: the backward pass runs on a thread of the Mojo runtime ([8cf0597](https://github.com/embergrad/ember/commit/8cf0597d50eddf2e07e03b67de8fc7e148f66d8e))
- Docs: formulas with several results, and an optimizer as a formula ([0cb28e1](https://github.com/embergrad/ember/commit/0cb28e106b406976e84451656d5b20b74fd53859))
- map_: a formula with two or three results writes its tensors in one pass ([f957b17](https://github.com/embergrad/ember/commit/f957b173501b7159c57d1b5e8113022b542342c7))
- Docs: hooks come later, as a callback for each node, not "not planned" ([c6586f1](https://github.com/embergrad/ember/commit/c6586f1d94c19f020e714067500f75f39f7b50bf))
- Docs: simple English, a history page, GPU pages, three guides, a Python reference ([af81842](https://github.com/embergrad/ember/commit/af818422be1741ba8e65973f797194ec4d0f0c82))
- Python: a docstring for every public name, and a test for a model saved to a file ([8d1c8d3](https://github.com/embergrad/ember/commit/8d1c8d399e7fc78a11bcd66250803b903c422bab))
- Roadmap: the road to version 1.0 ([ad96d0e](https://github.com/embergrad/ember/commit/ad96d0ebf7f4276d3b5157532ac84fdc249c15b7))

## [0.3.0](https://github.com/embergrad/ember/releases/tag/v0.3.0) - 2026-12-12

- Show GPU training, step capture, compile and out= in the package README ([d566a25](https://github.com/embergrad/ember/commit/d566a253785d2980a2b5388f704bc38f87bece22))
- Add ember.compile: a Python function as one loop or one GPU kernel ([5eb8729](https://github.com/embergrad/ember/commit/5eb872978685c26f1d48f08b06f330224bca01c7))
- Keep the gradient of sum as one number; own log, square root, parallel sum ([bf27062](https://github.com/embergrad/ember/commit/bf27062a66fa45c811fee9eff865a11563423efb))
- Add map: a formula over tensors and scalars in one loop or one GPU kernel ([0b3f02a](https://github.com/embergrad/ember/commit/0b3f02ab5ed7080aa42b6690ecc808a50a75c53e))
- Sum long GPU products in ordered K slices, as cuBLAS does ([a97539e](https://github.com/embergrad/ember/commit/a97539eedc03b3c5de347ea61e91b09defe99876))
- Own exp in sigmoid: accurate in float64 and on the GPU, NaN kept ([17830f1](https://github.com/embergrad/ember/commit/17830f1cee685f3a6c027be3f03f3bf7c3d8b802))
- Own tanh formulas: accurate on the GPU, NaN kept, never beyond 1 ([31fc5ae](https://github.com/embergrad/ember/commit/31fc5ae8a168e4f3d47441f0c54010296dee5776))
- Fit the float64 direct weight-gradient kernel in shared memory ([b03e9d3](https://github.com/embergrad/ember/commit/b03e9d3d1373e2e53aa51573b2160501894a71ac))
- Sum long products in blocks on the CPU, widen 16-bit vector products and convolutions ([efdaae9](https://github.com/embergrad/ember/commit/efdaae9023e6a501f1b2d12235ebadca2023e5a2))
- Sum bfloat16 channels in float32 on the CPU, tests that can fail ([ad7459d](https://github.com/embergrad/ember/commit/ad7459da9d90c726ec56495305c4cbc7564e457e))
- Round bfloat16 sums once, exact channel sums, re-tuned 16-bit K splits ([6b2ce1d](https://github.com/embergrad/ember/commit/6b2ce1d40c7097838473d6aa3e8e5fb5a4fc10ac))
- Train in bfloat16: tensor-core products, autocast tapes, float32 master weights ([2040c64](https://github.com/embergrad/ember/commit/2040c641dbde878443e1857822c6caa3ebb120d2))
- Run conv forward passes on tensor cores in TF32 and round in one instruction ([06b5a36](https://github.com/embergrad/ember/commit/06b5a362bb7a23d3d1f7d1091c520f75c60a0615))
- Run float32 matmuls on tensor cores in TF32 when precision is high ([ee460a0](https://github.com/embergrad/ember/commit/ee460a00698d0e9e1cfa98864031429585ffb838))
- Train on the GPU and capture steps from Python ([5bfef63](https://github.com/embergrad/ember/commit/5bfef63ee0adf3d32ab92d7df9e55abf3a0c3727))
- Train on the GPU and capture a training step ([a3f6a63](https://github.com/embergrad/ember/commit/a3f6a63ef2b8d70fa6860fc7ca0812f3821e066b))
- Run matmul and conv2d on the GPU with Ember's own kernels ([13cc1e0](https://github.com/embergrad/ember/commit/13cc1e02bd9ac445d679a13f2e45cd8a97c55567))
- Document how the GPU kernels work ([9134bae](https://github.com/embergrad/ember/commit/9134bae5c1e2b017c6790d0c2c5f501bae32875f))
- Run reductions and max pooling on the GPU ([8247619](https://github.com/embergrad/ember/commit/8247619e65428edca7f80d286766239da4dc46d3))
- Run elementwise operations on the GPU ([5e3da88](https://github.com/embergrad/ember/commit/5e3da882e9cce0db2e95eccfab36a031b687e26f))
- Give tensors a device: CPU or GPU ([a463513](https://github.com/embergrad/ember/commit/a463513726d5fc6eb0cb1c45f23bf81f967c9b35))
- Add an experiments README with current results ([c8bbff9](https://github.com/embergrad/ember/commit/c8bbff9d9c6dde8e67117ef4fd1d923e3a8a9c1f))

## [0.2.1](https://github.com/embergrad/ember/releases/tag/v0.2.1) - 2026-12-10

- Scale the CPU paths: bands, skinny linear, huge pages, mmap data ([87b7ec2](https://github.com/embergrad/ember/commit/87b7ec284cf60f93f999ba79de3c26f72d10e619))

## [0.2.0](https://github.com/embergrad/ember/releases/tag/v0.2.0) - 2026-12-10

- Add a Python training API and the Mojo layers it wraps ([8e39906](https://github.com/embergrad/ember/commit/8e39906b2dd5b511f1907d9d85eeb188ad963e67))
- Update the roadmap and give autograd its own docs section ([5632705](https://github.com/embergrad/ember/commit/5632705eb1fd0d2bb6fc7cb6f1e22bf313abff16))
- Speed up conv2d: shifted-plane im2col and one backward pass ([ac0c453](https://github.com/embergrad/ember/commit/ac0c45374ac4666727b978fd9f7d29938d465e3b))
- Reuse gradient memory in elementwise backward functions ([f5ca9d0](https://github.com/embergrad/ember/commit/f5ca9d02730f83e3f7e803d7d4a39df86a1dc04f))
- Add an in-place ReLU and use it in the CNNs ([039e1f2](https://github.com/embergrad/ember/commit/039e1f294dd634d9f65896a512f75d0c60a27d47))
- Free tape values and gradients during the backward pass ([ee958a6](https://github.com/embergrad/ember/commit/ee958a6b6917c5508301cb22755468daeee6476d))
- Speed up conv2d by splitting the batch across cores ([e4b9d6d](https://github.com/embergrad/ember/commit/e4b9d6d477d5ac90cf1462aaa33f522842dd6e00))
- Add conv2d and max_pool2d, and a small MNIST CNN ([0b18d2a](https://github.com/embergrad/ember/commit/0b18d2a4ac85c642b2e43a30e87ddea2d0d088c1))
- Keep dataset images as bytes and convert each batch ([91619fa](https://github.com/embergrad/ember/commit/91619fa1a557be9145bbe77bb5bfae44a1ea0380))
- License Ember under the Apache License 2.0 ([694f570](https://github.com/embergrad/ember/commit/694f5704af3a925cb1a867b95e51bf102b72d642))
- Reference-count tensor memory and tie unsafe_ptr() to its tensor ([221c220](https://github.com/embergrad/ember/commit/221c220c3033276873f2cfba7755274087238d90))
- Keep skipped and pull request docs runs out of the pages concurrency group ([e3c9083](https://github.com/embergrad/ember/commit/e3c9083f302a410fdef59b58a52f575e71ee6470))
- Reference-count parameter memory so the tape and optimizers keep it alive ([c6ef2cf](https://github.com/embergrad/ember/commit/c6ef2cf11ee45c4f0937083def64244db817c01a))
- Show the tape: kept values in summary(), DOT and JSON export, and a viewer ([f9ebdd8](https://github.com/embergrad/ember/commit/f9ebdd81b3e6b64cbfcfe19980e725d3a347de9b))
- Pick the matmul thread grid by estimated time ([40271ef](https://github.com/embergrad/ember/commit/40271ef8902414a45e136ada7c79ec154f4e1188))
- Train on the tape: Parameter, Module, step() and zero_grad() ([b784662](https://github.com/embergrad/ember/commit/b784662991408512c9287e67a8f08070bcc5f873))
- Add matmul_tn, accumulating matmuls and parallel elementwise loops ([88deeec](https://github.com/embergrad/ember/commit/88deeec9f3b057805274370586bbb64b3173d9b5))
- Add the first autograd operations ([ccc5a30](https://github.com/embergrad/ember/commit/ccc5a30c28820256e1d9b2f82aaed260fdcac18c))
- Add the autograd tape core ([47642b7](https://github.com/embergrad/ember/commit/47642b74d7c1eff38cce92b5b6fa19bd39eceaa6))
- Add the Adam optimizer ([28c0281](https://github.com/embergrad/ember/commit/28c0281ff801e323711e174c8b19e8d43cf09be2))
- Replace sgd_step with an Optimizer trait and an SGD struct ([a5c1abf](https://github.com/embergrad/ember/commit/a5c1abf1cfa208680ea40d49210ba4c97ddf4f3c))
- Move the SGD update from Linear to ember.optim ([4b0b7ec](https://github.com/embergrad/ember/commit/4b0b7ecb0b97a853d5204f7a207668eb2c4cc317))
- Rename LayoutTensor to TensorLayout and make DataPointer internal ([23302d9](https://github.com/embergrad/ember/commit/23302d95a850b11832b4f945d2a1ea176c8be1bd))
- Split tensor.mojo into layout, kernels and ember.interop ([e05c769](https://github.com/embergrad/ember/commit/e05c769753215ca9f7b4e43de87bdf4feb36f2e2))
- Split the matmul into ops and ember/kernels/cpu ([02d2b37](https://github.com/embergrad/ember/commit/02d2b37de17db3985289941178b2ce031e362195))
- Add a pre-push hook that checks release tags and the Python bindings ([393cfe6](https://github.com/embergrad/ember/commit/393cfe699bbd9f8c1076fc55dadf0a485dc7b106))
- Add a Python bindings page that tracks coverage and unreleased changes ([5909f3e](https://github.com/embergrad/ember/commit/5909f3e3352e75ec3a8286f56f76037c27f1477e))
- Create a GitHub release with the wheel and sdist for each version tag ([3dd8b75](https://github.com/embergrad/ember/commit/3dd8b754df4c941c393546d109f0c7821b83c965))

## [0.1.0](https://github.com/embergrad/ember/releases/tag/v0.1.0) - 2026-12-09

- Keep LF line endings in the working tree on every system ([c0a6729](https://github.com/embergrad/ember/commit/c0a6729948c50feade1bf300a744af26004f5f42))
- Add ./version.sh for release commits and tags, and a generated changelog ([e6790b0](https://github.com/embergrad/ember/commit/e6790b07e101299c918f8b8aa5d914dfa446ed2d))
- Add the ember-mojo Python package (import ember) with a test and publish workflow ([03acfbf](https://github.com/embergrad/ember/commit/03acfbf336edf14fd76eb449c44601fc3c7722c4))
- Add matmul_into and matmul_nt_into, which write into an existing tensor ([b5a376d](https://github.com/embergrad/ember/commit/b5a376d5113ea7502bb39e513e68f5c05a85f99c))
- Docs: use the new repository name (nico-byte/ember) ([7085c73](https://github.com/embergrad/ember/commit/7085c735c2453f1d0557ee1a432985467c01634c))
- Add documentation site on GitHub Pages ([2a6365e](https://github.com/embergrad/ember/commit/2a6365e9c7add9175703ce66829edd133e960f3a))
- Vectorize transposed B packing with in-register tile transposes ([4c07afa](https://github.com/embergrad/ember/commit/4c07afa3cdb5c3674632fcefe0ef67411c4dfaf3))
- Add a NIST SD19 digits experiment for large matmuls ([d5407a5](https://github.com/embergrad/ember/commit/d5407a5891d552a79dda23e2bbc6a95db09036e4))
- Add matmul_nt; stop copying the weight in Linear.forward ([8470643](https://github.com/embergrad/ember/commit/8470643d3036229c4d7177959878aba6d23c34ff))
- Rename examples to experiments; document the kernel and results ([5ea3939](https://github.com/embergrad/ember/commit/5ea393956780e6e96399d46cab336f626ad602fd))
- Pack A as row-major panels; count whole panels in the grid split ([b0751c1](https://github.com/embergrad/ember/commit/b0751c1d5cbb7c4117b62216d67777fe9ef3cd16))
- Derive GEMM block sizes from the machine's caches at run time ([dacd794](https://github.com/embergrad/ember/commit/dacd79488d8b62cc9c005b2773ffd55d4dc6565f))
- Overwrite C in the first K-block; skip zero-filling matmul outputs ([e94b805](https://github.com/embergrad/ember/commit/e94b805420fa5f7a99ab185a836a29e039ac9964))
- Use all logical CPUs for large matmuls ([a9b848e](https://github.com/embergrad/ember/commit/a9b848ebe0459e1f2d4bdcbd64c5bc5676b76901))
- Add MNIST training example; loss, SGD and faster transpose ([f0b9b9c](https://github.com/embergrad/ember/commit/f0b9b9cd89ca1404f5c57959882b1f42149af186))
- Pick matmul worker count by size; fair numpy/torch benchmark ([ad47053](https://github.com/embergrad/ember/commit/ad47053614d1d0a7f3332bd4bf32c8887e3e2300))
- Use a single parallel region per matmul ([1d797d0](https://github.com/embergrad/ember/commit/1d797d00cc620b3a38b0e2d466a83d8278774053))
- Update benchmark results for Ember on Mojo 1.2.0 ([3d77a35](https://github.com/embergrad/ember/commit/3d77a35daf533822da70af46bd3d3469981b6638))
- Rename package to Ember ([0a43451](https://github.com/embergrad/ember/commit/0a434513e9ac54b01035abc8def20d54f76fcc1e))
- Port to Mojo 1.2.0 ([41c5ccd](https://github.com/embergrad/ember/commit/41c5ccdb2b61ebdcba84e2ac7a93d2a6333ea79f))
- Downgraded mojo version again due to conversion issues between python and mojo types ([92dbdaf](https://github.com/embergrad/ember/commit/92dbdaf2a4f444a10bcb390c59910cfcd724733a))
- Updated to nightly mojo version, added torch to benchmark and fixed issue with uninitialized tensors ([c46606d](https://github.com/embergrad/ember/commit/c46606dc6707af84c279f5dc8b142487d6c9476c))
- Added benchmarking of matmul ([f7ccf2c](https://github.com/embergrad/ember/commit/f7ccf2ce9a4c28ec401f0c89e9f84c3801a2942e))
- Tensor transposing now to row-major for right matmul, added test for transposed matmul, cleaned main.mojo and main.py ([d36a0b3](https://github.com/embergrad/ember/commit/d36a0b3802b26120881156a0e144560a07872904))
- Updated matmul params for m4 mac ([eec713d](https://github.com/embergrad/ember/commit/eec713dd05f698a58a93e566ac23cc35350f2d41))
- Implemented better matmul and Tensor, almost upated everything ([c35fb48](https://github.com/embergrad/ember/commit/c35fb48b01b17d507f408de8533d911cf7890f9d))
- Fixed tiled matmul and vibecoded some more testing ([a148bbe](https://github.com/embergrad/ember/commit/a148bbea2d1bfc56ccf25f527dd8036c5ea1b7e0))
- Added PyTorch like matmul behaviour + testing for it ([d1a9869](https://github.com/embergrad/ember/commit/d1a98690e09312ed489a894cb6217201fc3666d6))
- Using np.ones instead of np.random.randn for array creation in python matmul baseline ([259f860](https://github.com/embergrad/ember/commit/259f860cfedf9c7937adc321ee06b55ca1166992))
- initial commit ([a55cde8](https://github.com/embergrad/ember/commit/a55cde8fcc23c28b3f3d9ea5ddc798e8c9094faf))
