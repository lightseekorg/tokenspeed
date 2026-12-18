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

"""Cache recipe and pool declarations used before execution is initialized."""

from collections.abc import Callable
from functools import partial

from tokenspeed_kernel.import_ref import ImportRef

_RECIPES: dict[str, Callable] = {
    name: partial(
        ImportRef(
            "tokenspeed.runtime.layers.attention.kv_cache.recipes.ordinary",
            "OrdinaryRecipe",
        ),
        family=name,
    )
    for name in ("mha", "mla", "dsa", "msa")
}
_RECIPES.update(
    {
        "qwen_gdn": ImportRef(
            "tokenspeed.runtime.layers.attention.kv_cache.recipes.qwen35",
            "QwenGDNRecipe",
        ),
        "qwen4_exp": ImportRef(
            "tokenspeed.runtime.layers.attention.kv_cache.recipes.qwen4_exp",
            "Qwen4ExpRecipe",
        ),
        "mamba2": ImportRef(
            "tokenspeed.runtime.layers.attention.kv_cache.recipes.mamba2",
            "Mamba2Recipe",
        ),
        "inkling": ImportRef(
            "tokenspeed.runtime.layers.attention.kv_cache.recipes.inkling",
            "InklingRecipe",
        ),
        "kimi_k3": ImportRef(
            "tokenspeed.runtime.layers.attention.kv_cache.recipes.kimi_k3",
            "KimiK3Recipe",
        ),
        "glm53_flash": ImportRef(
            "tokenspeed.runtime.layers.attention.kv_cache.recipes.glm53_flash",
            "Glm53FlashRecipe",
        ),
        "deepseek_v41": ImportRef(
            "tokenspeed.runtime.layers.attention.kv_cache.recipes.deepseek_v41",
            "DeepseekV41Recipe",
        ),
        "dots3_note": ImportRef(
            "tokenspeed.runtime.layers.attention.kv_cache.recipes.dots3_note",
            "Dots3NoteRecipe",
        ),
        "nemochonk": ImportRef(
            "tokenspeed.runtime.layers.attention.kv_cache.recipes.nemochonk",
            "NemoChonkRecipe",
        ),
    }
)

_POOL_FACTORIES: dict[str, Callable] = {
    "mha": ImportRef(
        "tokenspeed.runtime.layers.attention.kv_cache.factory", "_mha_shaped_pool"
    ),
    "inkling": ImportRef(
        "tokenspeed.runtime.layers.attention.kv_cache.factory", "_mha_shaped_pool"
    ),
    "qwen_gdn": ImportRef(
        "tokenspeed.runtime.layers.attention.kv_cache.factory", "_mha_shaped_pool"
    ),
    "qwen4_exp": ImportRef(
        "tokenspeed.runtime.layers.attention.kv_cache.factory", "_mha_shaped_pool"
    ),
    "mamba2": ImportRef(
        "tokenspeed.runtime.layers.attention.kv_cache.factory", "_mha_shaped_pool"
    ),
    "mla": ImportRef(
        "tokenspeed.runtime.layers.attention.kv_cache.factory", "_mla_pool"
    ),
    "kimi_k3": ImportRef(
        "tokenspeed.runtime.layers.attention.kv_cache.factory", "_hybrid_kda_pool"
    ),
    "dsa": ImportRef(
        "tokenspeed.runtime.layers.attention.kv_cache.factory", "_dsa_pool"
    ),
    "dots3_note": ImportRef(
        "tokenspeed.runtime.layers.attention.kv_cache.factory", "_dots3_note_pool"
    ),
    "msa": ImportRef(
        "tokenspeed.runtime.layers.attention.kv_cache.factory", "_msa_pool"
    ),
    "glm53_flash": ImportRef(
        "tokenspeed.runtime.layers.attention.kv_cache.factory", "_glm53_flash_pool"
    ),
    "deepseek_v41": ImportRef(
        "tokenspeed.runtime.layers.attention.kv_cache.factory", "_deepseek_v41_pool"
    ),
    "nemochonk": ImportRef(
        "tokenspeed.runtime.layers.attention.kv_cache.factory", "_nemochonk_pool"
    ),
}
