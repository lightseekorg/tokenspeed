# Reasoning and tool calling

Use this reference to select reasoning and tool-call parsers and to enforce a reasoning-token budget.

| Parameter | Purpose |
| --- | --- |
| `--reasoning-parser` | Parser for extracting reasoning content from model outputs (handled by the smg gateway). The engine also uses its single-token block markers to emit cumulative `reasoning_tokens` in output batches, independently of `--grammar-backend`, and to enforce a request's `thinking_budget` (see below), which needs `--grammar-backend xgrammar`; parsers without known markers report zero. |
| `--tool-call-parser` | Parser for OpenAI-compatible tool-call payloads (handled by the smg gateway). |

## Thinking budget

A request's `thinking_budget` bounds how many tokens its reasoning block may
hold. The engine reads it from the request's sampling parameters: the Dynamo
frontend carries it as `thinking_budget` or `nvext.max_thinking_tokens`, and a
gateway whose request schema has no such field cannot pass it on, the block then
staying unbounded. It needs `--reasoning-parser` with known single-token block
markers (for example `longcat_xml`) and `--grammar-backend xgrammar`, and applies
only when
the prompt ends inside an open block, that is, when the last marker in the
prompt is the opening marker (a chat template run with thinking on). Once the
block holds `thinking_budget` tokens, the only token the next position may take
is the closing marker, and the answer follows. A budget of 0 closes the block at
the first token. The model may close the block earlier, or leave it through a
token that implicitly ends it (DeepSeek V4.1's tool-block opener); the budget
then has nothing left to enforce.

The closing marker is an ordinary sampled token, enforced through the grammar
bitmask: speculative verify, the accepted frontier and the request's token
history see no rewritten token. The count depends only on the prompt and the
committed output, so it holds the same whether or not a prefix was cached and
on either role of a disaggregated deployment.

A budget can be combined with `json_schema`. The reasoning block is then held to
the budget inside the same structural tag that makes the schema wait for the
block, so one grammar carries both. Each distinct budget value compiles and
caches its own grammar for a given schema.

A request whose prompt does not end inside an open block, or that runs on a
server whose parser has no known single-token markers, carries a budget the
engine has nothing to bound, and runs as if it had none. On an open block these
are refused as the request's error (HTTP 400):

- a negative budget (refused on any prompt);
- a budget when the server runs with `--grammar-backend none`, because the
  budget rides the grammar bitmask;
- a budget together with `regex`, `ebnf` or `structural_tag`, or with a
  json_object response or a `json_schema` that is not valid JSON: these
  constrain the reply from its first token, the reasoning block included.

Common reasoning parser values include `kimi_k25`, `base`, `qwen3`,
`deepseek_r1`, `deepseek_v31`, and `deepseek_v41`. Common tool-call parser values include
`kimik2`, `qwen`, `deepseek_v4`, `json`, and `passthrough`. The SMG gateway
validates the parser names, so use the values accepted by the bundled
`tokenspeed-smg` package.

When neither parser is named and the model family has no parser defaults,
`ts serve` passes `--reasoning-parser passthrough` to the gateway, unless the
model's `tokenizer_config.json` declares a `response_template` and no other
`--tokenizer` is given: `ts serve` then passes `--parser symphony`,
`--reasoning-parser hf`, and `--tool-call-parser hf` so the bundled
`tokenspeed-smg` gateway selects both parsers from that template. Naming any
parser option keeps its existing behavior.
