"""Launch a Triton kernel through its compiled handle.

``kernel[grid](*args)`` goes through ``JITFunction.run``: it binds the arguments,
derives every argument's specialization (on ROCm a Python call per tensor, for
the 32-bit pointer-range attribute), builds the cache key, and only then finds the
compiled kernel and launches it. For a small kernel that is most of the host
time: ~15 us per launch on MI455X for a 20-argument kernel, of which the launch
itself is ~3.5 us. A speculative decode step makes a dozen such launches.

``fast_launch(kernel, grid, *args, **kwargs)`` is the same call. The first time
it sees a call it runs ``kernel[grid](...)`` and keeps the compiled kernel under
a key made of everything Triton's specialization can depend on:

* a tensor: its dtype, whether its address is 16-byte aligned and whether its
  storage fits a 32-bit range (the attributes of ``get_tensor_specialization``),
* an int: its value, or only its width class for a ``do_not_specialize``
  parameter,
* a bool or float of a runtime parameter: its type; a tuple: its members, each
  as above; any ``tl.constexpr`` parameter and every launch option
  (``num_warps``, ...): its value.

Later calls with an equal key launch that compiled kernel directly, with the same
grid and arguments: the same binary runs on the same operands, so results are
unchanged. Anything the key cannot describe (argument types it does not know, a
Triton launch hook, pre-run hooks, another thread compiling) takes
``kernel[grid](...)`` as before.

``SGLANG_OPT_TRITON_FAST_LAUNCH=0`` makes every call ``kernel[grid](...)``.
"""

from __future__ import annotations

import functools
import logging
from typing import Any, Optional

import torch
from triton.runtime import driver

from sglang.srt.environ import envs

try:
    from triton import knobs
    from triton.knobs import HookChain
except ImportError:  # vendor builds without the launch-hook API keep the normal path
    knobs = None

logger = logging.getLogger(__name__)

_MAX_INT32 = 2**31 - 1
_MIN_INT32 = -(2**31)
# Compiled kernels kept per Triton function; a function that exceeds it (an int
# argument that changes every call without do_not_specialize) starts over.
_MAX_ENTRIES = 256
_Tensor = torch.Tensor
_Parameter = torch.nn.Parameter

_CONSTEXPR, _SPECIALIZED, _TYPE_ONLY = 0, 1, 2


@functools.lru_cache(maxsize=1)
def _enabled() -> bool:
    """SGLANG_OPT_TRITON_FAST_LAUNCH, read by the first launch: the default asks the GPU
    for its arch, and processes that never launch a kernel import this module too."""
    return envs.SGLANG_OPT_TRITON_FAST_LAUNCH.get()


class _State:
    """What is fixed for one Triton function: parameter order, defaults, and how
    each parameter enters the specialization."""

    __slots__ = ("names", "index", "defaults", "kinds", "entries", "num_params")

    def __init__(self, jit_fn):
        params = jit_fn.params
        self.names = tuple(p.name for p in params)
        self.index = {name: i for i, name in enumerate(self.names)}
        self.defaults = tuple(p.default for p in params)
        self.kinds = tuple(
            (
                _CONSTEXPR
                if p.is_constexpr
                else (_TYPE_ONLY if p.do_not_specialize else _SPECIALIZED)
            )
            for p in params
        )
        self.num_params = len(params)
        self.entries: dict = {}


def _launch_hooked() -> bool:
    """A profiler hooks Triton launches (proton): those go through Triton's runner."""
    if knobs is None:
        return True
    runtime = knobs.runtime
    for hook in (runtime.launch_enter_hook, runtime.launch_exit_hook):
        # an empty HookChain is Triton's default
        if hook is not None and not (isinstance(hook, HookChain) and not hook.calls):
            return True
    return False


def _state_of(jit_fn) -> Optional[_State]:
    state = getattr(jit_fn, "_sgl_fast_launch", None)
    if state is None:
        try:
            # Pre-run hooks see the call's arguments; an interpreted or wrapped
            # function has no compiled handle.
            usable = (
                hasattr(jit_fn, "device_caches")
                and not jit_fn.pre_run_hooks
                and all(hasattr(p, "do_not_specialize") for p in jit_fn.params)
            )
            state = _State(jit_fn) if usable else False
        except Exception:  # noqa: BLE001 - an unfamiliar Triton keeps the normal path
            state = False
        try:
            jit_fn._sgl_fast_launch = state
        except Exception:  # noqa: BLE001
            return None
    return state or None


def _key_of(value: Any, kind: int):
    """The part of ``value`` a compiled kernel can depend on; raises TypeError for
    a value this module does not know how Triton specializes."""
    tv = type(value)
    if tv is _Tensor or tv is _Parameter:
        # dtype; "D": 16-byte aligned address; "S" (ROCm): storage within 2 GiB
        return (
            value.dtype,
            value.data_ptr() & 15,
            value.untyped_storage().nbytes() > _MAX_INT32,
        )
    if kind == _CONSTEXPR:
        hash(value)
        return value
    if tv is tuple:
        # Triton specializes every member like a plain specialized argument
        return tuple([_key_of(member, _SPECIALIZED) for member in value])
    if tv is int:
        if kind == _SPECIALIZED:
            return value
        # i32 / i64 / u64 by range
        return 0 if _MIN_INT32 <= value <= _MAX_INT32 else (2 if value >= 2**63 else 1)
    if tv is bool or tv is float or value is None:
        return tv
    raise TypeError(tv)


def fast_launch(jit_fn, grid, *args, **kwargs):
    """``jit_fn[grid](*args, **kwargs)``; see the module docstring."""
    if not _enabled():
        return jit_fn[grid](*args, **kwargs)
    state = _state_of(jit_fn)
    if state is None or callable(grid) or _launch_hooked():
        return jit_fn[grid](*args, **kwargs)
    num_params = state.num_params
    index = state.index
    values = list(args)
    num_args = len(values)
    if num_args > num_params:
        return jit_fn[grid](*args, **kwargs)
    if num_args < num_params:
        values.extend(state.defaults[num_args:])
    options = None
    for name, value in kwargs.items():
        i = index.get(name)
        if i is None:
            # a launch option: part of the compiled kernel's identity
            options = (name, value) if options is None else (*options, name, value)
        elif i < num_args:
            return jit_fn[grid](*args, **kwargs)  # Triton raises its own error
        else:
            values[i] = value
    try:
        device = torch.cuda.current_device()
        key = (
            device,
            options,
            tuple([_key_of(v, k) for v, k in zip(values, state.kinds)]),
        )
        entry = state.entries.get(key)
    except TypeError:
        return jit_fn[grid](*args, **kwargs)
    if entry is None:
        compiled = jit_fn[grid](*args, **kwargs)
        try:
            # Triton's launcher takes every parameter, constexprs included.
            if compiled is not None and len(compiled.src.signature) == num_params:
                if len(state.entries) >= _MAX_ENTRIES:
                    state.entries.clear()
                state.entries[key] = (
                    compiled.run,
                    compiled.function,
                    compiled.packed_metadata,
                )
        except Exception as exc:  # noqa: BLE001 - Triton's compiled-kernel API moved
            logger.warning(
                "%s keeps Triton's launch path: %s",
                getattr(jit_fn, "__name__", jit_fn),
                exc,
            )
            jit_fn._sgl_fast_launch = False
        return compiled
    run, function, metadata = entry
    n = len(grid)
    run(
        grid[0],
        grid[1] if n > 1 else 1,
        grid[2] if n > 2 else 1,
        driver.active.get_current_stream(device),
        function,
        metadata,
        None,
        None,
        None,
        *values,
    )
    return None
