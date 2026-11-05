# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Plugin hooks for third-party Transformer Engine backends.

Everything in this module is inert unless ``NVTE_PLUGIN`` names an importable
plugin package: ``plugin_enabled()`` gates every entry point, so a stock
Transformer Engine install never reaches this code and keeps its original
behaviour.

With a plugin active, Transformer Engine may run on hardware for which the
compiled extensions were never built (``transformer_engine_torch`` and the core
library). The plugin supplies pure-Python operator implementations instead, so
the loader here treats a missing shared object as a supported configuration
rather than an error. See ``skip_cuda()`` for how that case is detected.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import warnings
from typing import Callable, Optional


def plugin_enabled() -> bool:
    """Whether a plugin backend is configured.

    This is the master switch: without ``NVTE_PLUGIN`` nothing in this module
    runs and Transformer Engine behaves exactly as it does upstream.
    """
    return bool(os.environ.get("NVTE_PLUGIN"))


def plugin_name() -> str:
    """Name of the configured plugin package."""
    return os.environ.get("NVTE_PLUGIN", "")


def _skip_cuda_override() -> Optional[bool]:
    """Explicit ``NVTE_PLUGIN_SKIP_CUDA`` setting, or None when unset."""
    value = os.environ.get("NVTE_PLUGIN_SKIP_CUDA")
    if value is None or value == "":
        return None
    try:
        return bool(int(value))
    except ValueError:
        return None


def skip_cuda(locate_shared_object: Callable[[str], object], library: str = "core") -> bool:
    """Whether to run plugin-only, without Transformer Engine's compiled libraries.

    Three inputs, in order of precedence:

    1. No plugin configured -> never skip. Stock Transformer Engine must keep
       failing loudly if its own libraries are missing, since that is a broken
       install rather than a supported mode.
    2. ``NVTE_PLUGIN_SKIP_CUDA`` set -> honour it, so a vendor platform can force the
       plugin-only path even when a stale shared object is present.
    3. Otherwise autodetect: a plugin plus no compiled ``library`` means the
       extensions were never built for this hardware. Detecting this rather
       than requiring a second environment variable keeps a plugin install
       working with no extra configuration, and keeps CUDA platforms (where the
       shared object is present) on exactly the original code path.
    """
    if not plugin_enabled():
        return False

    override = _skip_cuda_override()
    if override is not None:
        return override

    try:
        locate_shared_object(library)
    except FileNotFoundError:
        return True
    return False


def skip_native_extension(
    locate_shared_object: Callable[[str], object],
    framework: str,
) -> bool:
    """Whether to bypass loading the compiled framework extension entirely.

    Only the PyTorch extension can be replaced by a plugin stub -- JAX has no
    stub -- so a JAX build always loads natively.
    """
    return framework == "torch" and skip_cuda(locate_shared_object, framework)


def _import_plugin():
    """Import the plugin package named by ``NVTE_PLUGIN``."""
    return importlib.import_module(plugin_name())


def _apply_plugin_patches(plugin) -> None:
    """Run the plugin's device patches, if it ships any.

    Patches rewrite process-global state in place and cannot be rolled back, so
    they run after the backends are registered and must not be depended on by
    registration. The submodule is optional: a CUDA-like plugin may omit it,
    and a single-file plugin has no submodules to search.
    """
    if not hasattr(plugin, "__path__"):
        return
    if importlib.util.find_spec(f"{plugin_name()}.patches") is None:
        return
    importlib.import_module(f"{plugin_name()}.patches").apply_patches()


def _load(framework: str, solib) -> None:
    """Let the plugin take over ``transformer_engine_{framework}``.

    ``solib`` is the compiled extension when one was loaded, or None when it
    was never built. It is registered under the ``_nv`` alias so the plugin's
    CUDA backend can still reach the original pybind module after the plugin's
    stub takes the canonical name.

    On failure the pre-plugin state is restored and a warning is issued, so a
    broken plugin degrades to stock Transformer Engine rather than breaking the
    import -- except when there is no compiled extension to degrade to.
    """
    module_name = f"transformer_engine_{framework}"
    original_module = sys.modules.get(module_name)
    try:
        # Register the _nv alias BEFORE importing the plugin, because the
        # plugin module may import transformer_engine_torch_nv at top level.
        if solib is not None:
            sys.modules[module_name + "_nv"] = solib
        plugin = _import_plugin()
        plugin.load_plugins()
        _apply_plugin_patches(plugin)
    except Exception as e:  # pylint: disable=broad-exception-caught
        # Roll back to the pre-plugin state if the plugin failed to initialize.
        sys.modules.pop(module_name + "_nv", None)
        if original_module is not None:
            sys.modules[module_name] = original_module
        else:
            sys.modules.pop(module_name, None)
        warnings.warn(
            f"NVTE_PLUGIN={plugin_name()} but plugin loading failed: {e}",
            RuntimeWarning,
            stacklevel=2,
        )
        if solib is None:
            # Without the compiled extension there is no module to fall back
            # to, so a failed plugin leaves Transformer Engine unusable. Say so
            # here rather than letting an opaque ImportError surface later.
            raise


def load_alongside_native(framework: str, solib) -> None:
    """Hand the just-loaded framework extension to the plugin.

    Called after Transformer Engine loads its own compiled extension. Does
    nothing without a plugin, and nothing for JAX, which has no plugin stub.
    """
    if not plugin_enabled() or framework != "torch":
        return
    _load(framework, solib)


def load_plugin_only(framework: str) -> None:
    """Load the plugin in place of a framework extension that was never built.

    Called instead of loading the compiled extension; see
    ``skip_native_extension``.
    """
    _load(framework, None)
