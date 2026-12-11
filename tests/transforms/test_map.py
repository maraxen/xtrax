import jax
import jax.numpy as jnp
import pytest

from xtrax.transforms.map import chunked_map


class TestSafeMapVmapPath:
    """Tests for batch_size=None (vmap) and n <= batch_size cases."""

    def test_batch_size_none_vmap(self):
        """batch_size=None should use vmap."""
        xs = jnp.arange(10).reshape(10, 1)

        def identity(x):
            return x

        result = chunked_map(identity, xs, batch_size=None)
        expected = jax.vmap(identity)(xs)

        assert jnp.allclose(result, expected)

    def test_n_less_than_batch_size_vmap(self):
        """n < batch_size should use vmap."""
        xs = jnp.arange(5).reshape(5, 1)

        def double(x):
            return x * 2

        result = chunked_map(double, xs, batch_size=10)
        expected = jax.vmap(double)(xs)

        assert jnp.allclose(result, expected)

    def test_n_equals_batch_size_vmap(self):
        """n == batch_size should use vmap."""
        xs = jnp.arange(10).reshape(10, 1)

        def add_one(x):
            return x + 1

        result = chunked_map(add_one, xs, batch_size=10)
        expected = jax.vmap(add_one)(xs)

        assert jnp.allclose(result, expected)

    def test_vmap_shape_invariant(self):
        """Output shape should match input shape (vmap path)."""
        xs = jnp.ones((7, 3, 4))

        def identity(x):
            return x

        result = chunked_map(identity, xs, batch_size=None)
        assert result.shape == xs.shape


class TestSafeMapLaxPath:
    """Tests for n > batch_size (lax.map) cases."""

    def test_n_greater_batch_size_divisible(self):
        """n > batch_size (divisible) should use lax.map and match vmap."""
        xs = jnp.arange(20).reshape(20, 1)

        def square(x):
            return x**2

        result = chunked_map(square, xs, batch_size=5)
        expected = jax.vmap(square)(xs)

        assert jnp.allclose(result, expected)

    def test_lax_map_with_multiple_dimensions(self):
        """lax.map should preserve shape across multiple dimensions."""
        xs = jnp.ones((12, 3, 4))

        def identity(x):
            return x

        result = chunked_map(identity, xs, batch_size=4)
        expected = jax.vmap(identity)(xs)

        assert jnp.allclose(result, expected)
        assert result.shape == xs.shape

    def test_lax_map_with_computation(self):
        """lax.map should correctly apply function across batches."""
        xs = jnp.arange(100).reshape(100, 1)

        def add_ten(x):
            return x + 10

        result = chunked_map(add_ten, xs, batch_size=25)
        expected = jax.vmap(add_ten)(xs)

        assert jnp.allclose(result, expected)


class TestSafeMapPyTree:
    """Tests for pytree inputs (dict with multiple keys)."""

    def test_pytree_dict_input(self):
        """chunked_map should handle pytree inputs (dict)."""
        xs = {
            "a": jnp.arange(8).reshape(8, 1),
            "b": jnp.arange(8, 16).reshape(8, 1),
        }

        def extract_a(tree):
            return tree["a"]

        result = chunked_map(extract_a, xs, batch_size=None)
        expected = jax.vmap(extract_a)(xs)

        assert jnp.allclose(result, expected)

    def test_pytree_dict_with_multiple_outputs(self):
        """chunked_map should handle pytrees with multiple outputs."""
        xs = {
            "x": jnp.arange(6).reshape(6, 1),
            "y": jnp.arange(6, 12).reshape(6, 1),
        }

        def process(tree):
            return {
                "sum": tree["x"] + tree["y"],
                "prod": tree["x"] * tree["y"],
            }

        result = chunked_map(process, xs, batch_size=None)
        expected = jax.vmap(process)(xs)

        assert jnp.allclose(result["sum"], expected["sum"])
        assert jnp.allclose(result["prod"], expected["prod"])

    def test_pytree_lax_map_path(self):
        """lax.map should work with pytrees and n > batch_size."""
        xs = {
            "a": jnp.arange(10).reshape(10, 1),
            "b": jnp.arange(10, 20).reshape(10, 1),
        }

        def add_trees(tree):
            return tree["a"] + tree["b"]

        result = chunked_map(add_trees, xs, batch_size=2)
        expected = jax.vmap(add_trees)(xs)

        assert jnp.allclose(result, expected)


class TestSafeMapErrors:
    """Tests for error handling."""

    def test_non_divisible_raises_value_error(self):
        """#5565: n % batch_size != 0 runs a ragged final chunk and matches vmap."""
        xs = jnp.arange(10).reshape(10, 1)

        def fn(x):
            return x * 3 + 1

        assert jnp.array_equal(chunked_map(fn, xs, batch_size=3), jax.vmap(fn)(xs))

    def test_non_divisible_error_message_format(self):
        """#5565: ragged chunking handles pytrees and a prime cardinality."""
        xs = {"a": jnp.arange(7.0).reshape(7, 1), "b": jnp.ones((7, 3))}

        def fn(r):
            return {"s": r["a"].sum() + r["b"].sum(), "a": r["a"] * 2}

        out, ref = chunked_map(fn, xs, batch_size=2), jax.vmap(fn)(xs)
        for got, want in zip(jax.tree.leaves(out), jax.tree.leaves(ref), strict=True):
            assert jnp.array_equal(got, want)


def test_chunked_map_remainder_inside_two_scans():
    """A remainder of 1 under two nested scans matches vmap.

    Mapped axis length 3 and ``batch_size=2`` take the peel path. The carry
    update is scaled by 0.1: at scale 1 the carry feedback amplifies float32
    rounding to about 7e-3, while the peel and vmap agree to 1e-11 in float64.
    """
    xs = jnp.linspace(-0.5, 0.5, 5 * 8 * 3, dtype=jnp.float32).reshape(5, 8, 3)
    weight = jnp.array([0.2, 0.3, 0.4], dtype=jnp.float32)

    def step_chunked(carry, row):
        y = chunked_map(lambda z: jnp.sin(z * weight + carry), row, batch_size=2)
        return carry + 0.1 * jnp.sum(y), y

    def step_vmap(carry, row):
        y = jax.vmap(lambda z: jnp.sin(z * weight + carry))(row)
        return carry + 0.1 * jnp.sum(y), y

    def nested(step, values):
        def outer(carry, x):
            carry2, ys = jax.lax.scan(step, jnp.float32(0.0), x)
            return carry + jnp.sum(ys), ys

        return jax.lax.scan(outer, jnp.float32(0.0), values)

    got = nested(step_chunked, xs)
    expected = nested(step_vmap, xs)
    for left, right in zip(jax.tree.leaves(got), jax.tree.leaves(expected), strict=True):
        assert float(jnp.max(jnp.abs(left - right))) <= 1e-5


class TestZeroSizeOutputs:
    """A zero-size per-element output must not reach lax.map's reshape (#6151)."""

    @staticmethod
    def _check(fn, xs, batch_size):
        got = chunked_map(fn, xs, batch_size=batch_size)
        expected = jax.vmap(fn)(xs)
        assert jax.tree.structure(got) == jax.tree.structure(expected)
        for left, right in zip(jax.tree.leaves(got), jax.tree.leaves(expected), strict=True):
            assert left.shape == right.shape
            assert left.dtype == right.dtype
            assert bool(jnp.all(left == right))

    def test_empty_output_divisible(self):
        self._check(lambda x: jnp.zeros((0,), x.dtype), jnp.ones((8, 3)), 2)

    def test_empty_output_ragged(self):
        self._check(lambda x: jnp.zeros((0,), x.dtype), jnp.ones((8, 3)), 3)

    def test_empty_output_remainder_of_one(self):
        self._check(lambda x: jnp.zeros((0,), x.dtype), jnp.ones((5, 3)), 2)

    def test_empty_trailing_input_axis(self):
        self._check(lambda x: x, jnp.ones((8, 0, 3)), 2)

    def test_mixed_empty_and_nonempty_leaves(self):
        def fn(x):
            return {"empty": jnp.zeros((0, 2), jnp.int32), "full": x * 2.0}

        self._check(fn, jnp.arange(24.0).reshape(8, 3), 3)

    def test_empty_output_under_jit(self):

        def empty(x):
            return jnp.zeros((0,), x.dtype)

        got = jax.jit(lambda v: chunked_map(empty, v, batch_size=2))(jnp.ones((8, 3)))
        assert got.shape == (8, 0)


class TestAxesSupport:
    """GH #186: in_axes and out_axes support with jax.vmap semantics and no full copy."""

    def test_gh186_repro_in_axes_non_leading_and_broadcast(self) -> None:
        n, c = 12, 3
        act = jax.random.normal(jax.random.PRNGKey(0), (n, n, c))
        mask = jnp.ones((n, n))

        def col_fn(col, m):
            return (col * m[:, None]).sum(-1)

        ref = jax.vmap(col_fn, in_axes=(1, 1))(act, mask)
        for batch_size in (None, 20, 4, 1):
            got = chunked_map(lambda t: col_fn(*t), (act, mask), batch_size=batch_size, in_axes=1)
            assert got.shape == ref.shape
            assert jnp.allclose(got, ref)

        bias = jnp.arange(n * n, dtype=jnp.float32).reshape(n, n)
        want = jax.vmap(lambda r, b: r @ b, in_axes=(0, None))(mask, bias)
        for batch_size in (None, 4, 1):
            got = chunked_map(
                lambda t: t[0] @ t[1],
                (mask, bias),
                batch_size=batch_size,
                in_axes=(0, None),
            )
            assert got.shape == want.shape
            assert jnp.allclose(got, want)

    def test_vmap_branch_bit_identical_to_jax_vmap(self) -> None:
        act = jax.random.normal(jax.random.PRNGKey(7), (6, 8, 4))
        fn = lambda col: jnp.sin(col) * 2.0 + 1.0  # noqa: E731
        ref = jax.vmap(fn, in_axes=1, out_axes=1)(act)
        got = chunked_map(fn, act, batch_size=8, in_axes=1, out_axes=1)
        assert jnp.array_equal(got, ref)

    def test_size1_guard_with_in_and_out_axes(self) -> None:
        act = jax.random.normal(jax.random.PRNGKey(1), (4, 1, 3))
        fn = lambda col: col + 2.0  # noqa: E731
        ref = jax.vmap(fn, in_axes=1, out_axes=1)(act)
        for batch_size in (None, 1, 2):
            got = chunked_map(fn, act, batch_size=batch_size, in_axes=1, out_axes=1)
            assert got.shape == ref.shape
            assert jnp.allclose(got, ref)

    @pytest.mark.parametrize("n,batch_size", [(13, 4), (14, 4), (12, 4), (5, 1)])
    def test_ragged_and_divisible_in_out_negative_axes_and_grad(
        self, n: int, batch_size: int
    ) -> None:
        a = jax.random.normal(jax.random.PRNGKey(2), (5, n, 3))
        b = jax.random.normal(jax.random.PRNGKey(3), (3, n))
        c = jnp.ones((5, 3))

        def fn(tree):
            x, y, z = tree["x"], tree["y"], tree["c"]
            return {"sum": (x @ z[0]) + y.sum(), "scaled": y * 2.0, "const": z}

        in_axes = {"x": 1, "y": -1, "c": None}
        out_axes = {"sum": -1, "scaled": 1, "const": None}
        xs = {"x": a, "y": b, "c": c}

        ref = jax.vmap(fn, in_axes=(in_axes,), out_axes=out_axes)(xs)
        got = chunked_map(fn, xs, batch_size=batch_size, in_axes=in_axes, out_axes=out_axes)
        for g, r in zip(jax.tree.leaves(got), jax.tree.leaves(ref), strict=True):
            assert g.shape == r.shape
            assert jnp.allclose(g, r, atol=1e-5)

        def loss(arr):
            out = chunked_map(
                lambda col: (col * c[0, :]).sum(),
                arr,
                batch_size=batch_size,
                in_axes=1,
                out_axes=0,
            )
            return jnp.sum(out**2)

        def loss_ref(arr):
            out = jax.vmap(lambda col: (col * c[0, :]).sum(), in_axes=1, out_axes=0)(arr)
            return jnp.sum(out**2)

        assert jnp.allclose(jax.grad(loss)(b), jax.grad(loss_ref)(b), atol=1e-5)

    def test_zero_size_outputs_with_non_zero_axes(self) -> None:
        xs = jnp.ones((5, 8, 3))

        def fn(col):
            return {"empty": jnp.zeros((0, 2), col.dtype), "norm": col.sum(-1)}

        ref = jax.vmap(fn, in_axes=1, out_axes={"empty": 1, "norm": 1})(xs)
        got = chunked_map(fn, xs, batch_size=3, in_axes=1, out_axes={"empty": 1, "norm": 1})
        for g, r in zip(jax.tree.leaves(got), jax.tree.leaves(ref), strict=True):
            assert g.shape == r.shape
            assert jnp.allclose(g, r)

    def test_invalid_axes_rejected(self) -> None:
        xs = (jnp.ones((4, 3)), jnp.ones((5, 3)))
        with pytest.raises(ValueError, match="at least one non-None"):
            chunked_map(lambda t: t[0], xs, batch_size=2, in_axes=None)
        with pytest.raises(ValueError, match="inconsistent mapped axis sizes"):
            chunked_map(lambda t: t[0], xs, batch_size=2, in_axes=(0, 0))
        with pytest.raises(ValueError, match="out of bounds"):
            chunked_map(lambda t: t, xs[0], batch_size=2, in_axes=5)
        with pytest.raises(TypeError, match="int or None"):
            chunked_map(lambda t: t, xs[0], batch_size=2, in_axes=True)

    def test_in_axes_non_leading_uses_less_temp_than_moveaxis(self) -> None:
        from xtrax.tiling import lowered_memory_analysis

        n = 32
        act = jax.ShapeDtypeStruct((n, n, 16), jnp.float32)

        def step(col):
            return jnp.sin(col) * 2.0

        direct = lowered_memory_analysis(
            lambda a: chunked_map(step, a, batch_size=4, in_axes=1),
            act,
        )
        moved = lowered_memory_analysis(
            lambda a: chunked_map(step, jnp.moveaxis(a, 1, 0), batch_size=4),
            act,
        )
        assert direct.temp < moved.temp

    def test_pytree_with_none_nodes_on_default_and_custom_axes(self) -> None:
        xs1 = (jnp.ones((1, 3)), None)
        out1 = chunked_map(lambda t: t, xs1, batch_size=2)
        assert out1[0].shape == (1, 3) and out1[1] is None

        xs4 = (jnp.arange(12.0).reshape(3, 4), None)
        ref = jax.vmap(lambda t: (t[0] * 2.0, None), in_axes=((1, None),), out_axes=(1, None))(xs4)
        got = chunked_map(
            lambda t: (t[0] * 2.0, None),
            xs4,
            batch_size=2,
            in_axes=(1, None),
            out_axes=(1, None),
        )
        assert got[1] is None and jnp.allclose(got[0], ref[0])

    def test_out_axes_none_rejects_varying_outputs_like_vmap(self) -> None:
        with pytest.raises(ValueError, match="out_axes"):
            chunked_map(
                lambda x: x * 2, jnp.array([1.0, 2.0, 3.0, 4.0]), batch_size=1, out_axes=None
            )
        with pytest.raises(ValueError, match="out_axes"):
            chunked_map(lambda x: x * 2, jnp.array([1.0]), batch_size=2, out_axes=None)
        with pytest.raises(ValueError, match="out_axes"):
            chunked_map(
                lambda x: (x[:0], x.sum()),
                jnp.zeros((2, 5)),
                batch_size=2,
                in_axes=1,
                out_axes=(None, 0),
            )

    @pytest.mark.parametrize("bad_bs", [0, -1])
    @pytest.mark.parametrize("in_axes", [0, 1])
    def test_invalid_non_positive_batch_size_raises(self, bad_bs: int, in_axes: int) -> None:
        with pytest.raises(ValueError, match="positive int"):
            chunked_map(lambda x: x, jnp.ones((2, 4)), batch_size=bad_bs, in_axes=in_axes)

    @pytest.mark.parametrize("bad_bs", [True, 1.5])
    def test_invalid_type_batch_size_raises(self, bad_bs) -> None:
        with pytest.raises((TypeError, Exception)):
            chunked_map(lambda x: x, jnp.ones((2, 4)), batch_size=bad_bs)

    def test_python_scalar_outputs_and_empty_or_mismatched_fast_path(self) -> None:
        assert jnp.array_equal(
            chunked_map(lambda _x: 1.0, jnp.ones((1, 2)), batch_size=2),
            jnp.array([1.0]),
        )
        assert jnp.array_equal(
            chunked_map(lambda _x: 1.0, jnp.ones((2, 3)), batch_size=2, in_axes=1),
            jnp.array([1.0, 1.0, 1.0]),
        )
        with pytest.raises(ValueError, match="at least one array leaf"):
            chunked_map(lambda x: x, (), batch_size=2)
        with pytest.raises(ValueError, match="inconsistent mapped axis sizes"):
            chunked_map(lambda x: x, (jnp.ones((1, 3)), jnp.ones((5, 3))), batch_size=2)
