# Testing

The tests compare Ember with PyTorch and NumPy. They are in `test/mojo/`, one file for each
area:

| File                     | What it checks                                                          |
| ------------------------ | ----------------------------------------------------------------------- |
| `test/mojo/matmul_test.mojo`  | `matmul` for all shape rules, `matmul_nt`, errors for bad shapes.       |
| `test/mojo/nn_test.mojo`      | `Linear`, `relu`, `cross_entropy` and an MLP against `torch.autograd`.  |
| `test/mojo/bfloat16_test.mojo` | bfloat16 products, tape operations and optimizers against float32.     |

Run each suite from the repository root.

```sh
make test             # native Mojo suites
make test-python      # installed wheel
make test-benchmarks  # suite inventory, reports, submissions and tuning
```

## How a test file works

`test/run.py` finds each `*_test.mojo` file and each function in it whose name ends in
`_test`. It runs each function and counts the results. A test function calls check functions,
and each check adds results to a `TensorTestResults` object.

The nn tests calculate the same values with PyTorch through Mojo's Python interop. Then
`_check` compares the two element by element. It accepts an error of
`1e-5 + 1e-4 * |expected|`.

`matmul_nt` must give the same bits as `matmul(a, b.T())`, so its test compares exactly.

## Add a test

1. Write a `check_...(mut results: TensorTestResults)` function in the correct file.
2. Call it from the `..._test()` function at the end of the file.
3. Run `make test`.

For a new area, make a new `test/mojo/<area>_test.mojo` with a `<area>_test() raises` function.
`run.py` finds it.

Use shapes that are not multiples of the tile size, for example 67 x 129 x 300. Most errors
in a blocked kernel occur at the edges of the tiles.
