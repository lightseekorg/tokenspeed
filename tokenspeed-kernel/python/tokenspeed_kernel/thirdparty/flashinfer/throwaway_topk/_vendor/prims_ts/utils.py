# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Modified for TokenSpeed Kimi prefill. See the adjacent NOTICE.

"""
Prims-TS compile options.
"""

import os


def prims_ts_debug_checks_enabled() -> bool:
    """Enable schedule checks unless the flag is 0, false, no or off.

    Matching is case-insensitive; unset leaves production checks disabled.
    Any other value, including empty, enables the checks.
    """
    return os.environ.get("TOKENSPEED_PRIMS_TS_DEBUG_CHECKS", "0").lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def get_prims_ts_compile_options() -> str:
    return os.environ.get("TOKENSPEED_PRIMS_TS_COMPILE_OPTIONS", "--opt-level 2")
