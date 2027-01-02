# TensorRT-LLM self-sampling GVR top-k

Sources:

- [TensorRT-LLM Blackwell top-k sources](https://github.com/NVIDIA/TensorRT-LLM/tree/2773d73512f6a04e2ba2eb43ec1d72db76389b3f/tensorrt_llm/_torch/kernels/blackwell/top_k):
  `gvr_topk_decode_self_sampling.py`, `gvr_topk_decode_self_sampling_host.py`,
  `gvr_topk_decode_self_sampling_bf16.py`, `gvr_topk_decode_self_sampling_fp16.py`,
  `gvr_topk_decode_tall_ws.py`
- [TensorRT-LLM Rubin top-k sources](https://github.com/NVIDIA/TensorRT-LLM/tree/2773d73512f6a04e2ba2eb43ec1d72db76389b3f/tensorrt_llm/_torch/kernels/rubin/top_k):
  `gvr_topk_rubin_dispatch.py` (SM 10.7 tuning)

Revision: `2773d73512f6a04e2ba2eb43ec1d72db76389b3f`.
Upstream files retain their Apache-2.0 notices; see [LICENSE](LICENSE).
Local adaptation: package imports are relative; TensorRT-LLM's on-disk CuTe DSL
compile cache (`cute_dsl_file_cache.KernelCache`) is replaced by a per-process
dict. Vocabulary selection prepares the prefill row tiers for a fixed tile
width. Attention and vocabulary selection share the runtime-managed workspace
in local MIT-licensed `workspace.py` (not from upstream).
FP32 radix keys map negative zero to the same key as positive zero so ties
can be resolved by index without rewriting the input logits.
Prefill rows of at most K candidates write their window and exit as decode
rows do (`GvrMainKernel`, `not self.prefill or not self.split`) instead of
running the zero-work pass.
`sd_en` is a shift: rows of `(K << sd_en, SCAP]` keys take the small-dense pair
sample (`GvrMainKernel` reads `k << sd_en` where upstream reads `k << 1`).
Tier-0 prefill plans pass it too: 1 for 16-bit rows, 2 for FP32 rows, which
measured slower with it below 4K keys and faster from there to SCAP.
For more information about the algorithm, see TensorRT-LLM's
[GVR V2 self-sampling and multi-thresholding article](https://github.com/NVIDIA/TensorRT-LLM/blob/2773d73512f6a04e2ba2eb43ec1d72db76389b3f/docs/source/blogs/tech_blog/blog29_GVR_V2_Self_Sampling_Exact_TopK_for_Sparse_Attention.md).
