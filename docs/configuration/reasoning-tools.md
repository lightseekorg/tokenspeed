# Reasoning and tool calling

Use this reference to select reasoning and tool-call parsers and to enforce a reasoning-token budget.

## Parser options

The following table summarizes the parser options and their engine-side behavior:

| Parameter | Purpose |
| --- | --- |
| `--reasoning-parser` | Extracts reasoning content from model outputs in the SMG gateway. The engine also uses the parser's single-token block markers to emit cumulative `reasoning_tokens` in output batches, independently of `--grammar-backend`. The engine uses the same markers to enforce a request's `thinking_budget`, which requires `--grammar-backend xgrammar`. For budget behavior, see [Thinking budget](#thinking-budget) on this page. Parsers without known markers report zero `reasoning_tokens`. |
| `--tool-call-parser` | Parses OpenAI-compatible tool-call payloads in the SMG gateway. |

## Parser values

Common `--reasoning-parser` values include `kimi_k25`, `base`, `qwen3`, `deepseek_r1`, `deepseek_v31`, `deepseek_v41`, and `hy_v4` (alias `hy4`). Common `--tool-call-parser` values include `kimik2`, `qwen`, `deepseek_v4`, `hy_v4`, `json`, and `passthrough`.

`ts serve` keeps these names for the engine and translates them to Symphony formats for SMG. For example, `deepseek_v41` becomes `deepseek_v4.1`, `hy_v4` becomes `hy4`, and `passthrough` becomes `plain`. When running `smg launch` directly, use the format names listed by `smg launch --help`. SMG 1.18 always uses Symphony.

## Default parser selection

When neither you nor the model family specifies a parser, `ts serve` passes `--reasoning-parser plain` to SMG. The gateway uses a known checkpoint's format when available and falls back to plain text otherwise. If the selected tokenizer's `tokenizer_config.json` declares a `response_template`, `ts serve` instead selects `hf` for both parsers so the gateway reads the template.

For `Amazon-FMR/Ergo` and `Amazon-FMR/Ergo-bf16`, `ts serve` selects Symphony's `ergo` table for both parsers and enables `xgrammar` for structured output. The checkpoint's chat template opens a thought with `<ctrl1>` and closes it with `<ctrl2>`. Setting `chat_template_kwargs.enable_thinking` to `false` closes the thought in the prompt, so the response begins with the answer. The gateway reads each `<ctrl3>…<ctrl4>` block as a tool call.

For HY4 / HY4-Flash checkpoints, `ts serve` defaults to `--reasoning-parser hy_v4`, `--tool-call-parser hy_v4`, and `--grammar-backend xgrammar` (stepping aside from `xgrammar` when tree drafting is active). Public HY4 checkpoints emit `<think:opensource>` / `</think:opensource>` and `:opensource` tool markers via SMG's `hy4` format table. When an explicit `--chat-template` (file path or inline Jinja) selects bare `<think>` / `</think>` markers instead, pass `--tool-call-parser qwen3` so the gateway selects the matching `qwen3` format table; `ts serve` forwards `--chat-template` to the engine and validates that the resolved markers round-trip as single tokens in the serving tokenizer.

## Thinking budget

The following sections describe how to bound the tokens in a reasoning block.

### Requirements

A request's `thinking_budget` bounds how many tokens its reasoning block may hold. The engine reads the budget from the request's sampling parameters. The Dynamo frontend carries it as `thinking_budget` or `nvext.max_thinking_tokens`. If a gateway's request schema has neither field, the gateway cannot pass on the budget, and the reasoning block remains unbounded.

The engine enforces a budget only when all of the following conditions are true:

- The server sets `--reasoning-parser` to a parser with known single-token block markers, such as `longcat_xml`.
- The server uses `--grammar-backend xgrammar`.
- The prompt ends inside an open reasoning block. In other words, the last marker in the prompt is the opening marker, as produced by a chat template that runs with thinking enabled.

### Budget enforcement

Once the reasoning block contains `thinking_budget` tokens, the grammar bitmask permits only the closing marker at the next position. If the model has already started a multi-token implicit closing sequence, the bitmask also permits the next token in that sequence. The answer follows the closing marker. A budget of 0 closes the block at the first token.

The model can close the block before it exhausts the budget. DeepSeek V4.1 can also end reasoning with its tool-block opener, which acts as an implicit closing sequence. After the block ends, the budget no longer constrains generation.

The closing marker remains an ordinary sampled token. Grammar enforcement does not rewrite the tokens seen by speculative verification, the accepted frontier, or the request's token history. The count depends only on the prompt and the committed output, so prefix caching and either role of a disaggregated deployment do not change it.

### JSON Schema compatibility

You can combine a budget with `json_schema`. The engine holds the reasoning block to the budget inside the same structural tag that makes the schema wait for the block, so one grammar carries both constraints. Each distinct budget value compiles and caches its own grammar for a given schema.

### Request validation

A non-negative budget has no effect when the prompt does not end inside an open block or the server's parser has no known single-token markers. In these cases, the request runs as if it had no budget.

The server returns an HTTP `400 Bad Request` status code in the following cases:

- The budget is negative, regardless of the prompt.
- The prompt ends inside an open block, and the server runs with `--grammar-backend none`. Budget enforcement requires the grammar bitmask.
- The prompt ends inside an open block, and the request combines the budget with `regex`, `ebnf`, or `structural_tag`; with a `json_object` response; or with a `json_schema` value that is not valid JSON. These options constrain the reply from its first token, including the reasoning block.
