"""Regression tests for the shared API page generator. No extension required."""

import ast
import unittest

from gen_api import ROOT, symbol_page
from gen_python_api import Source, callable_doc


class ReferenceTest(unittest.TestCase):
    def test_adamw_inherits_optimizer_methods_through_adam(self):
        src = Source(ROOT / "python/ember")
        adamw = src.entry("optim.AdamW")
        self.assertEqual(adamw["base"], "Adam")
        members = [m["name"] for m in adamw["functions"]]
        self.assertIn("step", members)
        self.assertIn("param_groups", members)
        self.assertIn("load_state_dict", members)

    def test_shared_layout(self):
        fn = ast.parse('''
def scale(x, *, factor: float = 1) -> float:
    """Scale a value.

    :param x: Value to scale.
    :type x: float
    :param factor: Multiplier applied
        to the value.
    :return: The product.
    :raises ValueError: If the input is invalid.
    """
''').body[0]
        py = dict(callable_doc("scale", fn, fn), source="scale.py")
        mojo = dict(
            source="scale.mojo",
            overloads=[
                dict(
                    signature="def scale(x: Float32) -> Float32",
                    raises=True,
                    args=[dict(name="x", type="Float32", description="Input.")],
                    returns=dict(type="Float32", doc="The product."),
                    raisesDoc="Invalid input.",
                ),
                dict(signature="def scale(x: Float64) -> Float64"),
            ],
        )
        page = symbol_page("scale", mojo, py)
        for section in ("Arguments", "Returns", "Raises"):
            self.assertEqual(page.count(f"**{section}:**"), 2)
        self.assertIn("raises -> Float32", page)
        self.assertIn("-> Float64", page)
        self.assertIn("(`float`): Multiplier applied to the value.", page)
        self.assertIn("`float`: The product.", page)
        self.assertNotIn(":param", page)

    def test_field_list_checks_keyword_only_arguments(self):
        for fields, problem in [
            (":param old: Value.", "unknown parameter old"),
            (":param x: One.\n:param x: Two.", "duplicate field"),
            (":param x: One.", "missing :param factor:"),
        ]:
            with (
                self.subTest(fields=fields),
                self.assertRaisesRegex(ValueError, problem),
            ):
                fn = ast.parse(
                    f'def scale(x, *, factor=1):\n    """Scale.\n\n{fields}"""'
                ).body[0]
                callable_doc("scale", fn, fn)
