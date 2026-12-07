"""Kernel seam: one callable that runs a backend kernel where one applies.

``op(reference, kernels=...)`` pairs a plain-JAX *reference* with optional
per-backend *kernels* that share its signature. The returned callable runs the
kernel for the resolved backend when the :class:`~xtrax.intent.context.Context`
it is bound to allows it, and the reference otherwise. The Context is explicit:
``Op.with_context(ctx)`` returns a new op, and an unbound op uses the default
``Context()`` (``kernels=False``), so it runs the reference. No ambient state
decides, and differently bound ops are different callables for ``jax.jit``.

Derivatives come from the reference. The kernel form is a ``jax.custom_jvp``
whose primal is the kernel and whose JVP is ``jax.jvp(reference)``; reverse
mode, ``vmap`` and Hessians follow because JAX transposes that linear JVP. A
backward kernel is an opt-in (``vjp_kernels``) that turns the selected call into
a ``jax.custom_vjp``: reverse mode runs the kernel, and forward mode raises
:class:`~xtrax.intent.errors.IntentError`.

Inside :func:`xtrax.intent.compile` an op call is one more intent site, of kind
``"op"``. The compile's ``Context`` reaches the op through the active
:class:`~xtrax.intent.sites.Session`, not through ambient state, and it wins over
the context the op is bound to: the plan is a function of one context. The plan
records ``kernel:<backend>`` or ``reference`` (and the derivative form) with the
reason, and says when a bound context was overridden. Execution follows the
planned decision. Outside ``compile`` an op selects against its own bound
context and records nothing.

Ops nest. While a derivative rule differentiates a reference, any op that
reference calls runs its own reference, so derivatives come from references all
the way down and a nested ``vjp_kernels`` op never meets the seam's own
``jax.jvp``. Forward passes still run kernels. ``jax.jit`` caches do not see this
switch, so do not wrap an inner op in its own ``jax.jit`` inside a reference.
"""

import contextlib
import contextvars
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import update_wrapper
from typing import Any, Literal, NamedTuple

import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax.interpreters import ad as _ad

from xtrax.intent._trace import _active_session, _suspend_registration, decision_for
from xtrax.intent.context import Context
from xtrax.intent.errors import IntentError
from xtrax.intent.plan import OpPrimal, SiteDecision
from xtrax.intent.sites import OpChoice, Session, _leaf_struct, current_session

__all__ = ["Op", "OpSelection", "VjpKernel", "op"]

_PRIMAL_FORMS: dict[str, Literal["reference", "custom_jvp", "custom_vjp"]] = {
    "reference": "reference",
    "kernel": "custom_jvp",
    "vjp_kernel": "custom_vjp",
}

# TODO(#6098, spec section 4b): the reasons a plan row can give for a reference run are export
# target, ``kernels=False`` and no kernel for the backend. Add "dtype not supported" and
# "non-deterministic kernel refused" once an op can declare supported dtypes and determinism;
# until then no refusal of either kind exists to report.


class VjpKernel(NamedTuple):
    """A forward and backward kernel pair for one backend.

    Attributes
    ----------
    fwd : Callable
        ``fwd(*args) -> (out, residuals)``. ``out`` has the reference's output
        structure, shapes and dtypes. ``residuals`` is any pytree of arrays.
    bwd : Callable
        ``bwd(residuals, cotangent) -> input cotangents``, one per positional
        argument (a tuple). ``cotangent`` has the structure of ``out``, with
        ``float0`` leaves for integer and bool outputs. Entries for integer and
        bool arguments are ignored.
    fused_primal_and_grad : Callable or None
        Optional fused evaluation of primal output and gradient in a single pass.
    """

    fwd: Callable[..., tuple[Any, Any]]
    bwd: Callable[[Any, Any], tuple[Any, ...]]
    fused_primal_and_grad: Callable[..., tuple[Any, Any]] | None = None


@dataclass(frozen=True)
class OpSelection:
    """Which implementation an op call uses, and why.

    Attributes
    ----------
    form : {"reference", "kernel", "vjp_kernel"}
        ``"kernel"`` is the ``custom_jvp`` form. ``"vjp_kernel"`` is the
        ``custom_vjp`` form.
    backend : str or None
        Backend whose kernel is used. ``None`` for the reference.
    reason : str
        Why this implementation was chosen.
    """

    form: Literal["reference", "kernel", "vjp_kernel"]
    backend: str | None
    reason: str

    @property
    def primal(self) -> str:
        """Primal label: ``kernel:<backend>`` or ``reference``.

        Parameters
        ----------
        self : OpSelection
            Selection whose backend is read.

        Returns
        -------
        str
            The label a plan records for this call.
        """
        return "reference" if self.backend is None else f"kernel:{self.backend}"

    def to_primal(self) -> OpPrimal:
        """Plan form of this selection.

        Parameters
        ----------
        self : OpSelection
            Selection to record.

        Returns
        -------
        OpPrimal
            The backend and the derivative form (``reference``, ``custom_jvp`` or
            ``custom_vjp``) a plan stores.
        """
        return OpPrimal(self.backend, _PRIMAL_FORMS[self.form])


def _is_float(x: Any) -> bool:
    """True when ``x`` has an inexact dtype (a differentiable input or output)."""
    return bool(jnp.issubdtype(jnp.result_type(x), jnp.inexact))


def _zero_tangent(x: Any) -> Any:
    """Zero tangent of ``x``: zeros for floats, a ``float0`` array otherwise."""
    if _is_float(x):
        return jnp.zeros_like(x)
    return np.zeros(np.shape(x), jax.dtypes.float0)


def _coerce_tangents(primals: tuple[Any, ...], tangents: tuple[Any, ...]) -> tuple[Any, ...]:
    """Replace the tangent of every integer or bool input with a ``float0`` array."""
    return tuple(
        t if _is_float(p) else np.zeros(np.shape(p), jax.dtypes.float0)
        for p, t in zip(primals, tangents, strict=True)
    )


_IN_REFERENCE_DERIVATIVE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "xtrax_op_in_reference_derivative", default=False
)


@contextlib.contextmanager
def _reference_derivative() -> Iterator[None]:
    """Run nested ops as their references while a derivative rule traces a reference."""
    token = _IN_REFERENCE_DERIVATIVE.set(True)
    try:
        yield
    finally:
        _IN_REFERENCE_DERIVATIVE.reset(token)


def _forward_mode_active(args: tuple[Any, ...]) -> bool:
    """True when an argument is traced by forward-mode ``jvp`` (not by reverse mode).

    With direct linearize on (the default), reverse mode traces with
    ``LinearizeTracer`` and only forward mode uses ``JVPTracer``. With it off,
    both use ``JVPTracer``, so this returns False and the caller relies on
    catching JAX's own error, which JAX raises when an eager forward-mode
    call reaches the ``custom_vjp``. Under ``jit`` that error comes at lowering,
    outside any frame this module can catch.
    """
    if not getattr(jax.config, "jax_use_direct_linearize", False):
        return False
    tracer = getattr(_ad, "JVPTracer", None)
    return tracer is not None and any(isinstance(leaf, tracer) for leaf in jax.tree.leaves(args))


def _normalize_cotangents(args: tuple[Any, ...], cts: tuple[Any, ...]) -> tuple[Any, ...]:
    """Return ``cts`` with ``float0`` zeros at integer and bool inputs."""
    cts = tuple(cts)
    if len(cts) != len(args):
        raise ValueError(f"bwd returned {len(cts)} cotangents for {len(args)} arguments")
    return tuple(c if _is_float(a) else _zero_tangent(a) for a, c in zip(args, cts, strict=True))


def _structs(tree: Any) -> tuple[Any, list[tuple[tuple[int, ...], Any]]]:
    """Tree structure and per-leaf ``(shape, dtype)`` of ``tree`` (abstract values)."""
    leaves, treedef = jax.tree.flatten(tree)
    return treedef, [(tuple(leaf.shape), jnp.dtype(leaf.dtype)) for leaf in leaves]


def _normalize_block_alignment(
    block_alignment: int | Sequence[int] | None,
) -> int | tuple[int, ...] | None:
    """Validate and normalize ``Op.block_alignment``."""
    if block_alignment is None:
        return None
    if isinstance(block_alignment, bool):
        raise TypeError("Op block_alignment must be an int, Sequence[int], or None, got bool")
    if isinstance(block_alignment, int):
        if block_alignment < 1:
            raise ValueError(f"Op block_alignment must be >= 1, got {block_alignment}")
        return int(block_alignment)
    if isinstance(block_alignment, (str, bytes, bytearray)) or not isinstance(
        block_alignment, Sequence
    ):
        raise TypeError(
            "Op block_alignment must be an int, Sequence[int], or None, "
            f"got {type(block_alignment).__name__}"
        )
    if len(block_alignment) == 0:
        raise ValueError("Op block_alignment sequence must be non-empty")
    normalized: list[int] = []
    for item in block_alignment:
        if isinstance(item, bool) or not isinstance(item, int):
            raise TypeError(
                "Op block_alignment sequence elements must be positive ints, "
                f"got {type(item).__name__}"
            )
        if item < 1:
            raise ValueError(f"Op block_alignment sequence elements must be >= 1, got {item}")
        normalized.append(int(item))
    return tuple(normalized)


class Op:
    """A reference plus per-backend kernels behind one callable.

    Build one with :func:`op`. Call it with positional arguments.

    Attributes
    ----------
    reference : Callable
        The plain-JAX implementation. It defines the output structure, the
        derivatives, and what runs when no kernel is selected.
    name : str
        Name used in errors and selections.
    kernels : Mapping[str, Callable]
        Backend name to kernel with the reference's signature.
    vjp_kernels : Mapping[str, VjpKernel]
        Backend name to forward and backward kernel pair.
    context : Context
        Context selection uses outside ``xtrax.compile``. An unbound op has the
        default ``Context()`` (``kernels=False``), so it runs the reference. Bind
        one with :meth:`with_context`.
    bound : bool
        Whether a context was bound. Inside ``xtrax.compile`` the compile's
        context is used instead, and a bound op whose selection differs from the
        compile's gets a warning on its plan row.

    memory_estimate : Callable[..., int] or None
        Optional per-op memory estimator callable (e.g. Pallas grid/block
        memory hook) consumed by ``xtrax.tiling`` planning.
    block_alignment : int, tuple of int, or None
        Optional per-op alignment constraint (scalar or per-axis tuple of
        positive integers) consumed by ``xtrax.tiling.ladder_rung``.

    Notes
    -----
    An op is immutable and hashed by identity. :meth:`with_context` returns a new
    op, so two differently bound ops are different callables and a ``jax.jit``
    cache entry made for one is never reused for the other.
    """

    def __init__(
        self,
        reference: Callable[..., Any],
        kernels: Mapping[str, Callable[..., Any]],
        vjp_kernels: Mapping[str, VjpKernel],
        name: str,
        context: Context | None = None,
        memory_estimate: Callable[..., int] | None = None,
        block_alignment: int | Sequence[int] | None = None,
    ) -> None:
        """Store the pair and the per-backend implementations.

        Parameters
        ----------
        reference : Callable
            Plain-JAX implementation.
        kernels : Mapping[str, Callable]
            Backend name to kernel.
        vjp_kernels : Mapping[str, VjpKernel]
            Backend name to forward and backward kernel pair.
        name : str
            Name used in errors.
        context : Context or None
            Context to select against. ``None`` is the default ``Context()``.
        memory_estimate : Callable[..., int] or None
            Optional per-op memory estimator callable.
        block_alignment : int, Sequence of int, or None
            Optional positive block-alignment constraint (sequences are
            normalized to ``tuple[int, ...]``).

        Returns
        -------
        None
        """
        if memory_estimate is not None and not callable(memory_estimate):
            raise TypeError(
                f"Op memory_estimate must be callable or None, got {type(memory_estimate).__name__}"
            )
        self.reference = reference
        self.kernels = dict(kernels)
        self.vjp_kernels = dict(vjp_kernels)
        self.name = name
        self.context = Context() if context is None else context
        self.bound = context is not None
        self.memory_estimate = memory_estimate
        self.block_alignment: int | tuple[int, ...] | None = _normalize_block_alignment(
            block_alignment
        )
        self._built: dict[tuple[str, str], Callable[..., Any]] = {}
        # updated=(): copying reference.__dict__ would overwrite these fields when the
        # reference is itself an Op.
        update_wrapper(self, reference, updated=())
        self._frozen = True

    def __setattr__(self, key: str, value: Any) -> None:
        """Reject assignment once the op is built.

        Parameters
        ----------
        key : str
            Attribute name.
        value : Any
            Value to store.

        Returns
        -------
        None

        Raises
        ------
        AttributeError
            The op is already built.
        """
        if self.__dict__.get("_frozen"):
            raise AttributeError(f"Op is immutable; cannot set {key!r}")
        object.__setattr__(self, key, value)

    def with_context(self, ctx: Context) -> "Op":
        """Return a new op that selects against ``ctx``.

        Parameters
        ----------
        ctx : Context
            Constraints for selection. The op itself is not modified.

        Returns
        -------
        Op
            An op with the same reference, kernels, vjp kernels and name,
            bound to ``ctx``.
        """
        return Op(
            self.reference,
            self.kernels,
            self.vjp_kernels,
            self.name,
            ctx,
            memory_estimate=self.memory_estimate,
            block_alignment=self.block_alignment,
        )

    def select(self, ctx: Context | None = None) -> OpSelection:
        """Apply the selection rules to ``ctx``.

        Parameters
        ----------
        ctx : Context or None
            Context to select against. ``None`` uses the op's bound context.

        Returns
        -------
        OpSelection
            In order: export target selects the reference; ``kernels=False``
            selects the reference; a ``vjp_kernels`` entry for the resolved
            backend selects the ``custom_vjp`` form; a ``kernels`` entry selects
            the ``custom_jvp`` form; otherwise the reference.
        """
        ctx = self.context if ctx is None else ctx
        if ctx.target == "export":
            return OpSelection("reference", None, "export target")
        if not ctx.kernels:
            return OpSelection("reference", None, "kernels=False")
        backend = ctx.resolved_backend()
        if backend in self.vjp_kernels:
            return OpSelection("vjp_kernel", backend, f"vjp kernel for backend {backend!r}")
        if backend in self.kernels:
            return OpSelection("kernel", backend, f"kernel for backend {backend!r}")
        return OpSelection("reference", None, f"no kernel for backend {backend!r}")

    def __call__(self, *args: Any) -> Any:
        """Run the selected implementation.

        With no active session this selects against the op's bound context. Inside
        ``xtrax.compile`` the call is an intent site of kind ``"op"``: it selects
        against the session's context, which wins over a bound one, and in exec
        mode it runs what the plan decided. Registration is suspended while a
        closure is converted for its record. The call is then neither recorded nor
        checked, and still selects against the session's context.

        Parameters
        ----------
        args : Any
            Positional arguments of the reference.

        Returns
        -------
        Any
            The reference's output pytree.

        Raises
        ------
        IntentError
            A kernel's output structure, shape or dtype differs from the
            reference's, forward mode was applied through a selected vjp kernel,
            or the plan decided on a kernel this op does not have.
        SiteMismatchError
            Exec mode, and the call is not in the plan or its argument shapes or
            dtypes differ from the plan's.
        """
        if _IN_REFERENCE_DERIVATIVE.get():
            return self.reference(*args)
        session = current_session()
        if session is None:
            return self._apply(self.select(), args)
        ctx = self.context if session.context is None else session.context
        if _active_session() is None:
            return self._apply(self.select(ctx), args)
        return self._call_site(session, ctx, args)

    def _call_site(self, session: Session, ctx: Context, args: tuple[Any, ...]) -> Any:
        """Enter this call as a site of ``session``, then run what it decided."""
        sel = self.select(ctx)
        note = self._override_note(sel, session)
        choice = OpChoice(sel.to_primal(), sel.reason, note)
        avals = tuple(_leaf_struct(leaf) for leaf in jax.tree.leaves(args))
        key = session.enter_site("op", self.name, avals, None, None, op=choice)
        decision = decision_for(session, key)
        if decision is not None:
            sel = self._selection_from(decision)
        with session.scope(key, "primal"):
            return self._apply(sel, args)

    def _override_note(self, sel: OpSelection, session: Session) -> tuple[str, ...]:
        """Warning for a bound context that selects differently from the session's."""
        if not self.bound or session.context is None:
            return ()
        bound = self.select()
        if (bound.form, bound.backend) == (sel.form, sel.backend):
            return ()
        return (
            f"op bound with_context() selects {bound.primal} ({bound.reason}); "
            f"the compile context selects {sel.primal} ({sel.reason}); "
            "the compile context wins",
        )

    def _selection_from(self, decision: SiteDecision) -> OpSelection:
        """Selection a planned decision names.

        Raises
        ------
        IntentError
            The decision's primal is not an ``OpPrimal``, or it names a kernel this
            op does not have.
        """
        primal = decision.primal
        site = str(decision.key)
        if not isinstance(primal, OpPrimal):
            raise IntentError(
                f"op {self.name!r}: site {site} has a {type(primal).__name__} decision, "
                "not an OpPrimal",
                site=site,
                path="primal",
                constraint=repr(primal),
            )
        if primal.form == "reference":
            return OpSelection("reference", None, decision.primal_reason)
        kernels = self.vjp_kernels if primal.form == "custom_vjp" else self.kernels
        if primal.backend not in kernels:
            raise IntentError(
                f"op {self.name!r}: the plan names {primal.label} ({primal.form}) but the op "
                f"has no {primal.form} kernel for backend {primal.backend!r}",
                site=site,
                path="primal",
                constraint=f"planned {primal.label} ({primal.form})",
            )
        form = "vjp_kernel" if primal.form == "custom_vjp" else "kernel"
        return OpSelection(form, primal.backend, decision.primal_reason)

    def _apply(self, sel: OpSelection, args: tuple[Any, ...]) -> Any:
        """Run the implementation ``sel`` names."""
        if sel.form == "reference":
            return self.reference(*args)
        with _suspend_registration():
            self._check_signature(sel, args)
        fn = self._function(sel)
        if sel.form == "kernel":
            return fn(*args)
        if _forward_mode_active(args):
            raise self._forward_mode_error(sel)
        try:
            return fn(*args)
        except TypeError as err:
            if "forward-mode" in str(err) and "custom_vjp" in str(err):
                raise self._forward_mode_error(sel) from err
            raise

    def _forward_mode_error(self, sel: OpSelection) -> IntentError:
        """Error for forward-mode autodiff through a selected vjp kernel."""
        return IntentError(
            f"op {self.name!r}: vjp kernel selected for backend {sel.backend!r}; "
            "forward mode needs the JVP form",
            site=self.name,
            path="diff",
            constraint="forward mode (jvp, jacfwd) needs the custom_jvp form; "
            "remove the vjp kernel for this backend or use reverse mode",
        )

    @staticmethod
    def _kernel_backend(sel: OpSelection) -> str:
        """Backend of a kernel selection; only the reference selection has none."""
        if sel.backend is None:
            raise RuntimeError(f"{sel.form} selection has no backend: {sel!r}")
        return sel.backend

    def _function(self, sel: OpSelection) -> Callable[..., Any]:
        """Build (once) the differentiable function for a selection."""
        backend = self._kernel_backend(sel)
        key = (sel.form, backend)
        if key not in self._built:
            if sel.form == "kernel":
                self._built[key] = self._build_jvp_form(self.kernels[backend])
            else:
                self._built[key] = self._build_vjp_form(self.vjp_kernels[backend])
        return self._built[key]

    def _check_signature(self, sel: OpSelection, args: tuple[Any, ...]) -> None:
        """Raise when the kernel's abstract output differs from the reference's."""
        backend = self._kernel_backend(sel)
        if sel.form == "vjp_kernel":
            kernel_out = jax.eval_shape(lambda *a: self.vjp_kernels[backend].fwd(*a)[0], *args)
        else:
            kernel_out = jax.eval_shape(self.kernels[backend], *args)
        ref_out = jax.eval_shape(self.reference, *args)
        got, want = _structs(kernel_out), _structs(ref_out)
        if got != want:
            raise IntentError(
                f"op {self.name!r}: kernel for backend {sel.backend!r} returns {got[1]} "
                f"but the reference returns {want[1]}",
                site=self.name,
                path="primal",
                constraint="kernel output structure, shapes and dtypes must match the reference",
            )

    def _build_jvp_form(self, kernel: Callable[..., Any]) -> Callable[..., Any]:
        """``custom_jvp``: primal is ``kernel``, JVP is ``jax.jvp(reference)``."""
        reference = self.reference

        @jax.custom_jvp
        def fn(*args):
            """Run the kernel."""
            return kernel(*args)

        @fn.defjvp
        def fn_jvp(primals, tangents):
            """Reference JVP with ``float0`` tangents for integer and bool inputs."""
            tangents = _coerce_tangents(primals, tangents)
            out = fn(*primals)
            with _suspend_registration(), _reference_derivative():
                _, tangent_out = jax.jvp(reference, primals, tangents)
            return out, tangent_out

        return fn

    def _build_vjp_form(self, vk: VjpKernel) -> Callable[..., Any]:
        """``custom_vjp``: reverse mode runs ``vk.bwd``; second order uses the reference.

        The forward pair and the backward call are each a ``custom_jvp`` whose JVP
        is taken from the reference, so differentiating the gradient (reverse over
        reverse) never reaches a kernel.
        """
        reference = self.reference

        @jax.custom_jvp
        def fwd_pair(*args):
            """Run the forward kernel: ``(out, residuals)``."""
            return vk.fwd(*args)

        @fwd_pair.defjvp
        def fwd_pair_jvp(primals, tangents):
            """Reference JVP for ``out``; residuals are constants."""
            tangents = _coerce_tangents(primals, tangents)
            out, residuals = fwd_pair(*primals)
            with _suspend_registration(), _reference_derivative():
                _, tangent_out = jax.jvp(reference, primals, tangents)
            return (out, residuals), (tangent_out, jax.tree.map(_zero_tangent, residuals))

        def reference_bwd(args, ct):
            """Input cotangents by reference autodiff."""
            with _suspend_registration(), _reference_derivative():
                return _normalize_cotangents(args, jax.vjp(reference, *args)[1](ct))

        @jax.custom_jvp
        def bwd_apply(args, residuals, ct):
            """Run the backward kernel."""
            return _normalize_cotangents(args, vk.bwd(residuals, ct))

        @bwd_apply.defjvp
        def bwd_apply_jvp(primals, tangents):
            """Second-order JVP of the backward call, from the reference."""
            args, _, ct = primals
            t_args, _, t_ct = tangents
            t_args = _coerce_tangents(args, t_args)
            _, tangent_out = jax.jvp(reference_bwd, (args, ct), (t_args, t_ct))
            return bwd_apply(*primals), tangent_out

        def _unwrap_custom_vjp_primal(tree: Any) -> Any:
            return jax.tree_util.tree_map(
                lambda leaf: (
                    leaf.value if isinstance(leaf, jax.custom_derivatives.CustomVJPPrimal) else leaf
                ),
                tree,
                is_leaf=lambda leaf: isinstance(leaf, jax.custom_derivatives.CustomVJPPrimal),
            )

        @jax.custom_vjp
        def fn(*args):
            """Run the forward kernel, dropping residuals."""
            return vk.fwd(*args)[0]

        def fn_fwd(*args):
            """Forward pass saving arguments and kernel residuals."""
            unwrapped_args = _unwrap_custom_vjp_primal(args)
            out, residuals = fwd_pair(*unwrapped_args)
            return out, (unwrapped_args, residuals)

        def fn_bwd(saved, ct):
            """Backward pass through the kernel with symbolic_zeros handling."""
            args, residuals = saved
            leaves = jax.tree_util.tree_leaves(ct)
            if all(isinstance(leaf, jax.custom_derivatives.SymbolicZero) for leaf in leaves):

                def _to_symbolic_zero(leaf: Any) -> Any:
                    val = (
                        leaf.value
                        if isinstance(leaf, jax.custom_derivatives.CustomVJPPrimal)
                        else leaf
                    )
                    if hasattr(val, "shape") and hasattr(val, "dtype"):
                        return jax.custom_derivatives.SymbolicZero(
                            jax.core.ShapedArray(val.shape, val.dtype)
                        )
                    return None

                return tuple(
                    jax.tree_util.tree_map(
                        _to_symbolic_zero,
                        a,
                        is_leaf=lambda leaf: isinstance(
                            leaf, jax.custom_derivatives.CustomVJPPrimal
                        ),
                    )
                    for a in args
                )

            def _resolve_ct_leaf(leaf):
                if isinstance(leaf, jax.custom_derivatives.SymbolicZero):
                    return jnp.zeros(leaf.aval.shape, leaf.aval.dtype)
                return leaf

            resolved_ct = jax.tree_util.tree_map(_resolve_ct_leaf, ct)
            unwrapped_args = _unwrap_custom_vjp_primal(args)
            return bwd_apply(unwrapped_args, residuals, resolved_ct)

        fn.defvjp(fn_fwd, fn_bwd, symbolic_zeros=True)
        return fn

    def fused_primal_and_grad(
        self, *args: Any, cotangent: Any = None
    ) -> tuple[Any, tuple[Any, ...]]:
        """Evaluate both primal output and gradient with fused computation where available."""
        sel = self.select()
        if sel.form == "vjp_kernel" and sel.backend is not None:
            vk = self.vjp_kernels.get(sel.backend)
            if vk is not None and vk.fused_primal_and_grad is not None:
                try:
                    return vk.fused_primal_and_grad(*args, cotangent=cotangent)
                except TypeError:
                    if cotangent is None:
                        return vk.fused_primal_and_grad(*args)
        out, vjp_fn = jax.vjp(self.reference, *args)
        if cotangent is None:
            cotangent = jax.tree_util.tree_map(
                lambda leaf: jnp.ones_like(leaf) if hasattr(leaf, "shape") else 1.0,
                out,
            )
        grads = vjp_fn(cotangent)
        return out, grads


def op(
    reference: Callable[..., Any],
    *,
    kernels: Mapping[str, Callable[..., Any]] | None = None,
    vjp_kernels: Mapping[str, VjpKernel] | None = None,
    name: str | None = None,
    context: Context | None = None,
    memory_estimate: Callable[..., int] | None = None,
    block_alignment: int | Sequence[int] | None = None,
) -> Op:
    """Pair a plain-JAX reference with per-backend kernels.

    The result runs the kernel for ``Context.resolved_backend()`` when the
    Context is not an export target and has ``kernels=True``, and the reference
    otherwise. Derivatives of a kernel call come from the reference (see the
    module docstring). ``kernels`` and ``vjp_kernels`` entries are checked
    against the reference's output structure, shapes and dtypes at call time.

    Parameters
    ----------
    reference : Callable
        Plain-JAX implementation. Takes positional arguments.
    kernels : Mapping[str, Callable] or None
        Backend name (``"gpu"``, ``"tpu"``, ``"cpu"``) to a kernel with the
        reference's signature and output. The call is a ``custom_jvp``: primal
        is the kernel, JVP is ``jax.jvp(reference)`` with ``float0`` tangents for
        integer and bool inputs. An op whose outputs are all integer or bool has
        ``float0`` output tangents.
    vjp_kernels : Mapping[str, VjpKernel] or None
        Backend name to a forward and backward kernel pair. When one is
        selected the call is a ``custom_vjp``: reverse mode runs the backward
        kernel, second-order reverse mode falls back to the reference, and
        forward mode raises :class:`~xtrax.intent.errors.IntentError`. A
        backend present in both mappings uses the vjp kernel.
    name : str or None
        Name used in errors. Defaults to the reference's ``__name__``.
    context : Context or None
        Convenience for ``op(...).with_context(context)``. ``None`` leaves the op
        unbound, so it selects against the default ``Context()`` and runs the
        reference.
    memory_estimate : Callable[..., int] or None
        Optional per-op memory estimator callable (e.g. Pallas grid/block
        memory hook) stored on the returned ``Op``.
    block_alignment : int, Sequence of int, or None
        Optional positive block-alignment constraint (scalar or per-axis
        sequence normalized to ``tuple[int, ...]``) stored on the returned ``Op``.

    Returns
    -------
    Op
        Callable with the reference's signature.
    """
    label = name if name is not None else getattr(reference, "__name__", "op")
    return Op(
        reference,
        kernels or {},
        vjp_kernels or {},
        label,
        context,
        memory_estimate=memory_estimate,
        block_alignment=block_alignment,
    )
