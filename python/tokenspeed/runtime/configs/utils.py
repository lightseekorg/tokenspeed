# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Shared configuration utilities."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tokenspeed.runtime.configs.protocols import ConfigLike as PretrainedConfig


def get_rope_theta(config, default: float = 10000.0) -> float:
    """Return rope_theta from config, including the transformers 5.x fallback."""
    theta = getattr(config, "rope_theta", None)
    if theta is not None:
        return theta
    rope_scaling = getattr(config, "rope_scaling", None)
    if isinstance(rope_scaling, dict):
        return rope_scaling.get("rope_theta", default)
    return default


def get_rope_parameters(config):
    """Return TokenSpeed's full RoPE config, including MRoPE extensions."""
    return getattr(config, "rope_parameters", None) or {}


def rope_config_validation(config: PretrainedConfig, ignore_keys: set | None = None):
    """Validate the RoPE config arguments on a config object.

    When `ignore_keys` is provided, those keys are merged with
    `config.ignore_keys_at_rope_validation` for the duration of validation and
    the config's previous attribute state is restored afterwards.
    """
    config.standardize_rope_params()
    if not ignore_keys:
        config.validate_rope()
        return

    # config.validate_rope() takes no arguments and reads
    # config.ignore_keys_at_rope_validation, so temporarily shadow it on the
    # instance and restore the prior instance value (or class-level default).
    had_instance_attr = "ignore_keys_at_rope_validation" in config.__dict__
    prior_instance_value = config.__dict__.get("ignore_keys_at_rope_validation")
    existing = getattr(config, "ignore_keys_at_rope_validation", None) or set()
    config.ignore_keys_at_rope_validation = set(existing) | set(ignore_keys)
    try:
        config.validate_rope()
    finally:
        if had_instance_attr:
            config.ignore_keys_at_rope_validation = prior_instance_value
        else:
            del config.ignore_keys_at_rope_validation
