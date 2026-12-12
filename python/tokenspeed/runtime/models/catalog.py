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

"""Built-in model entry points; declarations do not import execution modules."""

from tokenspeed_kernel.import_ref import ImportRef

BUILTIN_MODELS = {
    "BeamForCausalLM": ImportRef("tokenspeed.runtime.models.beam", "BeamForCausalLM"),
    "DFlash2BeamDraftModel": ImportRef(
        "tokenspeed.runtime.models.beam_dflash2", "DFlash2BeamDraftModel"
    ),
    "DeepseekV3ForCausalLMNextN": ImportRef(
        "tokenspeed.runtime.models.deepseek_nextn", "DeepseekV3ForCausalLMNextN"
    ),
    "DeepseekV3ForCausalLM": ImportRef(
        "tokenspeed.runtime.models.deepseek_v3", "DeepseekV3ForCausalLM"
    ),
    "Eagle3DeepseekV2ForCausalLM": ImportRef(
        "tokenspeed.runtime.models.deepseek_v3", "Eagle3DeepseekV2ForCausalLM"
    ),
    "DeepseekV32ForCausalLM": ImportRef(
        "tokenspeed.runtime.models.deepseek_v32", "DeepseekV32ForCausalLM"
    ),
    "DeepseekV32ForCausalLMNextN": ImportRef(
        "tokenspeed.runtime.models.deepseek_v32_nextn", "DeepseekV32ForCausalLMNextN"
    ),
    "DeepseekV41ForCausalLM": ImportRef(
        "tokenspeed.runtime.models.deepseek_v41", "DeepseekV41ForCausalLM"
    ),
    "DeepseekV41ForCausalLMDSpark": ImportRef(
        "tokenspeed.runtime.models.deepseek_v41_dspark", "DeepseekV41ForCausalLMDSpark"
    ),
    "DFlashDraftModel": ImportRef(
        "tokenspeed.runtime.models.dflash", "DFlashDraftModel"
    ),
    "DFlash2DraftModel": ImportRef(
        "tokenspeed.runtime.models.dflash2", "DFlash2DraftModel"
    ),
    "DFlash2DominoDraftModel": ImportRef(
        "tokenspeed.runtime.models.dflash2_domino", "DFlash2DominoDraftModel"
    ),
    "Dots3NoteForCausalLM": ImportRef(
        "tokenspeed.runtime.models.dots3_note", "Dots3NoteForCausalLM"
    ),
    "Dots3NoteForCausalLMNextN": ImportRef(
        "tokenspeed.runtime.models.dots3_note_nextn", "Dots3NoteForCausalLMNextN"
    ),
    "DSparkDraftModel": ImportRef(
        "tokenspeed.runtime.models.dspark", "DSparkDraftModel"
    ),
    "ErgoForCausalLM": ImportRef("tokenspeed.runtime.models.ergo", "ErgoForCausalLM"),
    "GlmMoeDsaForCausalLM": ImportRef(
        "tokenspeed.runtime.models.glm5", "GlmMoeDsaForCausalLM"
    ),
    "Glm53FlashForConditionalGeneration": ImportRef(
        "tokenspeed.runtime.models.glm53_flash", "Glm53FlashForConditionalGeneration"
    ),
    "Glm53FlashForConditionalGenerationNextN": ImportRef(
        "tokenspeed.runtime.models.glm53_flash_nextn",
        "Glm53FlashForConditionalGenerationNextN",
    ),
    "GlmMoeDsaForCausalLMNextN": ImportRef(
        "tokenspeed.runtime.models.glm_moe_dsa_nextn", "GlmMoeDsaForCausalLMNextN"
    ),
    "GptOssForCausalLM": ImportRef(
        "tokenspeed.runtime.models.gpt_oss", "GptOssForCausalLM"
    ),
    "InklingForConditionalGeneration": ImportRef(
        "tokenspeed.runtime.models.inkling", "InklingForConditionalGeneration"
    ),
    "Inkling2ForConditionalGeneration": ImportRef(
        "tokenspeed.runtime.models.inkling2", "Inkling2ForConditionalGeneration"
    ),
    "Inkling2LoopForConditionalGeneration": ImportRef(
        "tokenspeed.runtime.models.inkling2", "Inkling2LoopForConditionalGeneration"
    ),
    "Inkling2ForConditionalGenerationMTP": ImportRef(
        "tokenspeed.runtime.models.inkling2_mtp", "Inkling2ForConditionalGenerationMTP"
    ),
    "InklingForConditionalGenerationNextN": ImportRef(
        "tokenspeed.runtime.models.inkling_nextn",
        "InklingForConditionalGenerationNextN",
    ),
    "KimiK25ForConditionalGeneration": ImportRef(
        "tokenspeed.runtime.models.kimi_k25", "KimiK25ForConditionalGeneration"
    ),
    "KimiK3ForConditionalGeneration": ImportRef(
        "tokenspeed.runtime.models.kimi_k3", "KimiK3ForConditionalGeneration"
    ),
    "KimiK31ForConditionalGeneration": ImportRef(
        "tokenspeed.runtime.models.kimi_k31", "KimiK31ForConditionalGeneration"
    ),
    "K3DSparkModel": ImportRef(
        "tokenspeed.runtime.models.kimi_k3_dspark", "K3DSparkModel"
    ),
    "KimiK3ForConditionalGenerationNextN": ImportRef(
        "tokenspeed.runtime.models.kimi_k3_nextn", "KimiK3ForConditionalGenerationNextN"
    ),
    "LlamaForCausalLM": ImportRef(
        "tokenspeed.runtime.models.llama", "LlamaForCausalLM"
    ),
    "LlamaForCausalLMEagle3": ImportRef(
        "tokenspeed.runtime.models.llama_eagle3", "LlamaForCausalLMEagle3"
    ),
    "LlamaForCausalLMEagle4": ImportRef(
        "tokenspeed.runtime.models.llama_eagle4", "LlamaForCausalLMEagle4"
    ),
    "LongcatFlashForCausalLM": ImportRef(
        "tokenspeed.runtime.models.longcat_flash", "LongcatFlashForCausalLM"
    ),
    "MiniMaxM3SparseForConditionalGeneration": ImportRef(
        "tokenspeed.runtime.models.minimax_m3",
        "MiniMaxM3SparseForConditionalGeneration",
    ),
    "DSparkMiniMaxDraftModel": ImportRef(
        "tokenspeed.runtime.models.minimax_m3_dspark", "DSparkMiniMaxDraftModel"
    ),
    "MuseSparkForConditionalGeneration": ImportRef(
        "tokenspeed.runtime.models.muse_spark", "MuseSparkForConditionalGeneration"
    ),
    "NemotronHForCausalLM": ImportRef(
        "tokenspeed.runtime.models.nemotron_h", "NemotronHForCausalLM"
    ),
    "NemotronHForCausalLMNextN": ImportRef(
        "tokenspeed.runtime.models.nemotron_h_nextn", "NemotronHForCausalLMNextN"
    ),
    "NemotronH_Nano_Omni_Reasoning_V3": ImportRef(
        "tokenspeed.runtime.models.nemotron_omni", "NemotronH_Nano_Omni_Reasoning_V3"
    ),
    "NemotronH_Omni_Reasoning_V3": ImportRef(
        "tokenspeed.runtime.models.nemotron_omni", "NemotronH_Omni_Reasoning_V3"
    ),
    "NemotronH_Omni_Reasoning_V3NextN": ImportRef(
        "tokenspeed.runtime.models.nemotron_omni", "NemotronH_Omni_Reasoning_V3NextN"
    ),
    "Qwen3ForCausalLM": ImportRef(
        "tokenspeed.runtime.models.qwen3", "Qwen3ForCausalLM"
    ),
    "Qwen3_5MoeForConditionalGeneration": ImportRef(
        "tokenspeed.runtime.models.qwen3_5", "Qwen3_5MoeForConditionalGeneration"
    ),
    "Qwen3_5ForConditionalGeneration": ImportRef(
        "tokenspeed.runtime.models.qwen3_5", "Qwen3_5ForConditionalGeneration"
    ),
    "Qwen3_5MoeForCausalLM": ImportRef(
        "tokenspeed.runtime.models.qwen3_5", "Qwen3_5MoeForCausalLM"
    ),
    "Qwen3_5ForConditionalGenerationNextN": ImportRef(
        "tokenspeed.runtime.models.qwen3_5_nextn",
        "Qwen3_5ForConditionalGenerationNextN",
    ),
    "Qwen3_5MoeForConditionalGenerationNextN": ImportRef(
        "tokenspeed.runtime.models.qwen3_5_nextn",
        "Qwen3_5MoeForConditionalGenerationNextN",
    ),
    "Qwen3_5MoeForCausalLMNextN": ImportRef(
        "tokenspeed.runtime.models.qwen3_5_nextn", "Qwen3_5MoeForCausalLMNextN"
    ),
    "Qwen3ASRForConditionalGeneration": ImportRef(
        "tokenspeed.runtime.models.qwen3_asr", "Qwen3ASRForConditionalGeneration"
    ),
    "Qwen3MoeForCausalLM": ImportRef(
        "tokenspeed.runtime.models.qwen3_moe", "Qwen3MoeForCausalLM"
    ),
    "Qwen3OmniMoeForConditionalGeneration": ImportRef(
        "tokenspeed.runtime.models.qwen3_omni", "Qwen3OmniMoeForConditionalGeneration"
    ),
    "Qwen4ExpForConditionalGeneration": ImportRef(
        "tokenspeed.runtime.models.qwen4_exp", "Qwen4ExpForConditionalGeneration"
    ),
    "Qwen4ExpForCausalLM": ImportRef(
        "tokenspeed.runtime.models.qwen4_exp", "Qwen4ExpForCausalLM"
    ),
    "Qwen4ExpForCausalLMNextN": ImportRef(
        "tokenspeed.runtime.models.qwen4_exp_nextn", "Qwen4ExpForCausalLMNextN"
    ),
    "Qwen4MoeForConditionalGeneration": ImportRef(
        "tokenspeed.runtime.models.qwen4_exp", "Qwen4MoeForConditionalGeneration"
    ),
    "Qwen4MoeForCausalLM": ImportRef(
        "tokenspeed.runtime.models.qwen4_exp", "Qwen4MoeForCausalLM"
    ),
}
