// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Launch configurations for the model recipe command builder.
//
// The builder on each recipe page is the only place a launch command is
// written down; the page explains the configuration around it. `args` holds
// one flag per entry so options can replace or remove a flag.

/**
 * Hardware the builder offers, in display order. A model lists a platform
 * only when one of its configurations has a command for it; the builder
 * leaves out the others.
 */
export const platforms = [
  {
    id: "gb200",
    label: "GB200",
    vendor: "NVIDIA",
    covers: "GB200 and B200 (SM100)",
    layout: "A GB200 tray has 4 GPUs; a B200 node has 8.",
    tray: "GB200",
    node: "B200"
  },
  {
    id: "gb300",
    label: "GB300",
    vendor: "NVIDIA",
    covers: "GB300 and B300 (SM103)",
    layout: "A GB300 tray has 4 GPUs; a B300 node has 8.",
    tray: "GB300",
    node: "B300"
  },
  {
    id: "vera-rubin",
    label: "Vera Rubin",
    vendor: "NVIDIA",
    covers: "Vera Rubin (SM107)",
    layout: "A Vera Rubin tray has 4 GPUs.",
    tray: "Vera Rubin"
  },
  { id: "mi355x", label: "MI355X", vendor: "AMD", covers: "MI355X and MI350X (gfx950)", node: "MI355X" }
] as const;

export type Platform = (typeof platforms)[number]["id"];

export interface Effect {
  /** Flags to add, or to replace in place when the flag is already present. */
  set?: string[];
  /** Flag names to drop. A trailing `*` matches a prefix. */
  remove?: string[];
  /** Environment variables prefixed to the launch command. */
  env?: string[];
  /** Commands to run before the launch command. */
  setup?: string[];
  /** Replaces the model path or ID. */
  model?: string;
  /** Replaces the whole launch command, for a host that runs another program. */
  command?: string;
  note?: string;
}

export interface Choice extends Effect {
  id: string;
  label: string;
}

export interface Option {
  id: string;
  label: string;
  help?: string;
  /** A toggle uses `on`/`off`; a select uses `choices`. */
  on?: Effect;
  off?: Effect;
  choices?: Choice[];
  default: string;
  /** Show the option only while another option has this value. */
  when?: Record<string, string>;
  /** Show the option only on these platforms. Defaults to all of the variant's. */
  platforms?: Platform[];
}

export interface Variant {
  id: string;
  /** Platforms this command runs on. */
  platforms: Platform[];
  /**
   * GPU count and layout, such as "2 {tray} trays × 4 GPUs". `{tray}` and `{node}` name the
   * selected platform's tray or node, so a GB200 command over two 4-GPU trays never reads as
   * the same 8 GPUs in one B200 node.
   */
  topology: string;
  /** What sets this configuration apart: checkpoint format, draft, or layout. */
  weights: string;
  nodes?: number;
  bin: string;
  env?: string[];
  setup?: string[];
  model: string;
  /** Pass the model with `--model` instead of as a positional argument. */
  modelFlag?: boolean;
  args: string[];
  options?: Option[];
  verify: string;
  notes?: string[];
}

export interface Recipe {
  id: string;
  family: string;
  name: string;
  page: string;
  /** Offer the model only in its own page's builder, not in the full one. */
  pageOnly?: boolean;
  variants: Variant[];
}

const readiness = "curl --fail http://127.0.0.1:8000/readiness";

const speculativeOff = (flags: string[], note?: string): Option => ({
  id: "spec",
  label: "Speculative decoding",
  default: "on",
  on: {},
  off: { remove: flags, note }
});

const kimiK3Verify = (model: string) =>
  [
    "curl --fail http://127.0.0.1:8000/v1/chat/completions \\",
    "  -H 'Content-Type: application/json' \\",
    "  -d '{",
    `    "model": "${model}",`,
    '    "messages": [{"role": "user", "content": "What is 2 + 2?"}],',
    '    "max_tokens": 64',
    "  }'"
  ].join("\n");

const kimiK31NvidiaArgs = [
  "--served-model-name moonshotai/Kimi-K3.1-Pro",
  "--trust-remote-code",
  "--kv-cache-dtype fp8",
  "--tensor-parallel-size 8",
  "--mm-encoder-tp-mode data",
  "--moe-backend flashinfer_trtllm",
  "--max-num-seqs 64",
  "--prefill-graph-capture-batch-sizes 1 64",
  "--speculative-algorithm DSPARK",
  "--speculative-draft-model-path Inferact/Kimi-K3.1-Pro-DSpark",
  "--speculative-num-draft-tokens 8",
  "--drafter-attention-backend mha"
];

const kimiK31MultiNodeArgs = [
  "--nnodes 2",
  "--node-rank 0",
  "--dist-init-addr <first-node>:<port>"
];

const kimiK31DsparkOff = speculativeOff(
  [
    "--speculative-algorithm",
    "--speculative-draft-model-path",
    "--speculative-num-draft-tokens",
    "--drafter-attention-backend"
  ],
  "Serves the target alone."
);

const qwen38Args = (layout: string[]) => [
  "--served-model-name Qwen/Qwen3.8-2.4T-A95B",
  "--nnodes 2",
  "--node-rank 0",
  "--nprocs-per-node 8",
  "--world-size 16",
  "--dist-init-addr <node0-host>:25000",
  ...layout,
  "--quantization fp8",
  "--kv-cache-dtype fp8",
  "--attention-backend trtllm",
  "--chunked-prefill-size 8192",
  "--max-num-seqs 128",
  "--speculative-algorithm MTP",
  "--reasoning-parser qwen3_thinking",
  "--tool-call-parser qwen_coder"
];

const inkling2SmallOptions: Option[] = [
  {
    id: "json",
    label: "JSON response_format",
    help: "Constrain requests that send a schema. Requests without one decode as fast as before.",
    default: "off",
    on: { set: ["--grammar-backend xgrammar"] }
  },
  speculativeOff(
    ["--max-model-len", "--speculative-algorithm"],
    "Without the DSpark draft, the server uses the checkpoint's full 1,048,576-token context."
  )
];

const inkling2Verify = [
  "curl --silent --show-error \\",
  "  --output /dev/null \\",
  "  --write-out '%{http_code}\\n' \\",
  "  http://127.0.0.1:8000/readiness"
].join("\n");

const multimodal: Option = {
  id: "mm",
  label: "Multimodal requests",
  help: "Install ffmpeg before you start the server.",
  default: "off",
  on: { setup: ["apt-get update && apt-get install -y ffmpeg"] }
};

// The MI355X agentic configurations below follow the TokenSpeed recipes that
// InferenceX benchmarks on MI355X, one choice per benchmarked concurrency.

const decodeGraphs = (maxNumSeqs: number, sizes: number[]) => [
  `--max-num-seqs ${maxNumSeqs}`,
  `--max-cudagraph-capture-size ${maxNumSeqs}`,
  `--cudagraph-capture-sizes ${sizes.join(" ")}`
];

const upTo = (n: number) => Array.from({ length: n }, (_, i) => i + 1);

const draftSteps = (steps: number) => [
  `--speculative-num-steps ${steps}`,
  `--speculative-num-draft-tokens ${steps + 1}`
];

const amdAgenticEnv = ["GPU_MAX_HW_QUEUES=2", "HSA_USERPTR_FOR_PAGED_MEM=0"];

const agenticConcurrency = (defaultId: string, choices: Choice[]): Option => ({
  id: "concurrency",
  label: "Agentic concurrency",
  help: "Concurrent agent sessions. The running cap, decode graphs, and draft depth follow it.",
  default: defaultId,
  choices
});

const glm53Amd = (id: string, gpus: number, args: string[], concurrency: Option): Variant => ({
  id,
  platforms: ["mi355x"],
  topology: `${gpus} GPUs`,
  weights: "Quark MXFP4",
  bin: "ts serve",
  env: amdAgenticEnv,
  model: "amd/GLM-5.3-Quark-MXFP4-AttnFP8",
  args: [
    "--served-model-name glm-5.3",
    "--trust-remote-code",
    `--attn-tp-size ${gpus}`,
    "--kv-cache-dtype fp8",
    "--max-model-len 1048576",
    "--chunked-prefill-size 8192",
    "--gpu-memory-utilization 0.95",
    "--disable-kvstore",
    ...args,
    "--sampling-backend triton",
    "--draft-model-path-use-base",
    "--speculative-algorithm MTP"
  ],
  options: [concurrency],
  verify: readiness,
  notes: [
    "Keep --sampling-backend triton: without it, AMD uses greedy sampling and ignores temperature, top_p, and top_k."
  ]
});

const glm53FlashMixed = (maxNumSeqs: number, sizes: number[], steps: number) => [
  ...decodeGraphs(maxNumSeqs, sizes),
  `--speculative-num-steps ${steps}`,
  "--enable-mixed-batch"
];

const glm53FlashHostL2: Effect = { remove: ["--disable-kvstore"] };

const glm53FlashAmd = (id: string, weights: string, model: string, fp8: boolean): Variant => ({
  id,
  platforms: ["mi355x"],
  topology: "4 GPUs",
  weights,
  bin: "ts serve",
  env: amdAgenticEnv,
  model,
  modelFlag: true,
  args: [
    "--trust-remote-code",
    ...(fp8 ? [] : ["--quantization mxfp4"]),
    "--attn-tp-size 4",
    "--kv-cache-dtype fp8",
    "--max-model-len 1048576",
    "--chunked-prefill-size 8192",
    "--gpu-memory-utilization 0.92",
    "--enable-state-checkpoint-in-forward",
    "--disable-kvstore",
    ...glm53FlashMixed(16, [1, 2, 4, 8, 12, 16], 5),
    "--sampling-backend triton",
    "--draft-model-path-use-base",
    "--speculative-algorithm MTP"
  ],
  options: [
    agenticConcurrency("8", [
      {
        id: "1",
        label: "1",
        remove: ["--enable-mixed-batch"],
        set: [...decodeGraphs(2, [1, 2]), "--speculative-num-steps 5"]
      },
      {
        id: "2",
        label: "2",
        remove: ["--enable-mixed-batch"],
        set: [...decodeGraphs(4, [1, 2, 4]), "--speculative-num-steps 5"]
      },
      { id: "8", label: "8" },
      {
        id: "16",
        label: "16",
        set: glm53FlashMixed(32, [1, 2, 4, 8, 12, 16, 20, 24, 28, 32], 4)
      },
      {
        id: "24",
        label: "24",
        set: glm53FlashMixed(48, [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48], 3)
      },
      {
        id: "32",
        label: "32",
        set: glm53FlashMixed(64, [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64], 3)
      },
      {
        id: "40",
        label: "40",
        ...(fp8 ? glm53FlashHostL2 : {}),
        set: [
          ...glm53FlashMixed(80, [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80], 3),
          ...(fp8 ? ["--kvstore-size 160"] : [])
        ]
      },
      {
        id: "48",
        label: "48",
        ...(fp8 ? glm53FlashHostL2 : {}),
        set: [
          ...glm53FlashMixed(
            96,
            [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96],
            3
          ),
          ...(fp8 ? ["--kvstore-size 160"] : [])
        ]
      }
    ]),
    {
      id: "mm",
      label: "Multimodal requests",
      help: "Loads the vision encoder. Install ffmpeg before you start the server.",
      default: "off",
      on: { setup: ["apt-get update && apt-get install -y ffmpeg"] },
      off: { set: ["--language-model-only"] }
    }
  ],
  verify: readiness,
  notes: [
    "Keep --sampling-backend triton: without it, AMD uses greedy sampling and ignores temperature, top_p, and top_k."
  ]
});

const kimiK31Amd = (dflash: boolean): Variant => {
  // DSpark drafts 7 tokens up to concurrency 8 and 5 above; DFlash2 drafts 7
  // at concurrency 1 and 4, 4 at concurrency 32, and 5 elsewhere.
  const single: Effect = {
    remove: [
      "--kv-parallel-size",
      "--decode-context-parallel-size",
      "--prefill-graph-capture-token-sizes",
      "--prefill-graph-max-tokens",
      "--prefill-decode-interval",
      "--kvstore-size"
    ]
  };
  const singleSet = [
    "--gpu-memory-utilization 0.95",
    "--disable-prefill-graph",
    "--disable-kvstore",
    ...draftSteps(7)
  ];
  return {
    id: dflash ? "mi355x-dflash" : "mi355x",
    platforms: ["mi355x"],
    topology: "8 GPUs",
    weights: dflash ? "DFlash2 draft" : "DSpark draft",
    bin: "ts serve",
    env: amdAgenticEnv,
    model: "moonshotai/Kimi-K3.1-Pro",
    args: [
      "--served-model-name moonshotai/Kimi-K3.1-Pro",
      "--trust-remote-code",
      "--attn-tp-size 8",
      "--kv-cache-dtype fp8",
      "--dsa-index-k-format mxfp4",
      "--max-model-len 1048560",
      "--chunked-prefill-size 8192",
      `--gpu-memory-utilization ${dflash ? "0.92" : "0.95"}`,
      "--kvstore-size 128",
      ...decodeGraphs(8, upTo(8)),
      "--kv-parallel-size 8",
      "--decode-context-parallel-size 8",
      "--prefill-graph-capture-token-sizes 256 512 1024 1536 2048 3072",
      "--prefill-graph-max-tokens 3072",
      "--prefill-decode-interval 64",
      ...(dflash
        ? [
            "--drafter-attention-backend mla",
            "--speculative-algorithm DFLASH",
            "--speculative-draft-model-path RadixArk/Kimi-K3.1-Dflash2-Preview-v2"
          ]
        : [
            "--drafter-attention-backend mha",
            "--speculative-algorithm DSPARK",
            "--speculative-draft-model-path Inferact/Kimi-K3.1-Pro-DSpark"
          ]),
      ...draftSteps(dflash ? 5 : 7),
      "--sampling-backend triton",
      "--speculative-rejection-sample-method block"
    ],
    options: [
      agenticConcurrency("8", [
        { id: "1", label: "1", ...single, set: [...decodeGraphs(1, [1]), ...singleSet] },
        { id: "4", label: "4", ...single, set: [...decodeGraphs(2, [1, 2]), ...singleSet] },
        { id: "8", label: "8" },
        {
          id: "16",
          label: "16",
          set: ["--prefill-decode-interval 80", "--prefill-decode-min-interval 8", ...draftSteps(5)]
        },
        {
          id: "24",
          label: "24",
          set: [
            ...decodeGraphs(12, upTo(12)),
            "--prefill-decode-min-interval 24",
            "--enable-short-prefill-first",
            ...draftSteps(5)
          ]
        },
        {
          id: "32",
          label: "32",
          set: [
            ...decodeGraphs(16, upTo(16)),
            "--prefill-decode-min-interval 24",
            "--enable-short-prefill-first",
            "--enable-mixed-batch",
            ...draftSteps(dflash ? 4 : 5)
          ]
        },
        {
          id: "48",
          label: "48",
          set: [
            ...decodeGraphs(48, upTo(48)),
            "--prefill-decode-interval 80",
            "--prefill-decode-min-interval 4",
            "--enable-mixed-batch",
            ...draftSteps(5)
          ]
        }
      ]),
      {
        id: "mm",
        label: "Multimodal requests",
        help: "On loads the vision encoder at TP1 on each rank. Off serves text-only requests. Video and some audio formats require ffmpeg; static images do not.",
        default: "on",
        choices: [
          {
            id: "on",
            label: "On",
            set: ["--mm-encoder-tp-mode data"]
          },
          { id: "off", label: "Off", set: ["--language-model-only"] }
        ]
      }
    ],
    verify: readiness,
    notes: [
      "The eight GPUs' --kvstore-size must fit the node's amdgpu GTT pool, about half of host memory."
    ]
  };
};

const pdLayout = (id: string, role: string, choices: Choice[]): Option => ({
  id,
  label: "Node layout and concurrency",
  help: "Prefill and decode node counts, and the concurrent agent sessions they serve.",
  default: choices[0].id,
  when: { role },
  choices
});

const kimiK31PdPrefillBusy = [
  "--max-num-seqs 24",
  "--short-prefill-aging wait-rounds",
  "--prefill-chunk-yield-tokens 8192"
];

const kimiK31PdDecode = (maxNumSeqs: number, sizes: number[], extraSlots: number) => [
  ...decodeGraphs(maxNumSeqs, sizes),
  `--disaggregation-decode-extra-slots ${extraSlots}`
];

const kimiK31PdDecodeKvp = ["--kv-parallel-size 8", "--decode-context-parallel-size 8"];

// The SMG gateway of a prefill/decode deployment: one worker URL, with its own
// port, per prefill engine and per decode engine.
const pdGateway = (model: string, prefillEngines: number, decodeEngines: number, flags: string[]) =>
  [
    "smg launch --pd-disaggregation --backend tokenspeed",
    ...upTo(prefillEngines).map((n) => `--prefill tcp://<gateway-host>:${31000 + n}`),
    ...upTo(decodeEngines).map((n) => `--decode tcp://<gateway-host>:${31100 + n}`),
    `--model-path ${model}`,
    `--tokenizer-path ${model}`,
    ...flags,
    "--host 0.0.0.0",
    "--port 8000"
  ].join(" \\\n  ");

const kimiK31PdGateway = (prefillNodes: number, decodeNodes: number, extra: string[] = []) =>
  pdGateway("moonshotai/Kimi-K3.1-Pro", prefillNodes, decodeNodes, [
    "--reasoning-parser passthrough",
    "--tool-call-parser passthrough",
    "--prefill-policy cache_aware",
    "--decode-policy cache_aware",
    "--disable-circuit-breaker",
    "--disable-retries",
    "--disable-load-monitoring",
    "--tokenizer-cache-enable-l0",
    "--tokenizer-cache-enable-l1",
    "--log-level warn",
    "--worker-startup-timeout-secs 10800",
    "--health-failure-threshold 1000",
    "--worker-wedge-secs 600",
    "--worker-stall-secs 60",
    "--pd-admission-wait-secs 3600",
    "--queue-timeout-secs 3600",
    "--request-timeout-secs 3600",
    ...extra
  ]);

// Prefill/decode disaggregation: the base command is a prefill node's. The
// Role option turns it into a decode node's or replaces it with the gateway's.
const kimiK31AmdPd: Variant = {
  id: "mi355x-pd",
  platforms: ["mi355x"],
  topology: "Prefill and decode nodes × 8 GPUs",
  weights: "DSpark draft, PD disaggregation",
  bin: "ts serve --headless",
  env: [
    ...amdAgenticEnv,
    "MC_DISABLE_HIP=1",
    "MOONCAKE_DISABLE_HIP_DMABUF=1",
    "MC_MAX_MR_SIZE=2147483648",
    "TOKENSPEED_DISAGGREGATION_BOOTSTRAP_TIMEOUT=3600",
    "TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT=3600"
  ],
  model: "moonshotai/Kimi-K3.1-Pro",
  modelFlag: true,
  args: [
    "--served-model-name moonshotai/Kimi-K3.1-Pro",
    "--trust-remote-code",
    "--attn-tp-size 8",
    "--kv-cache-dtype fp8",
    "--dsa-index-k-format mxfp4",
    "--language-model-only",
    "--max-model-len 1048560",
    "--kv-parallel-size 8",
    "--chunked-prefill-size 16384",
    "--max-prefill-tokens 16384",
    "--enable-eager-prefill-padding",
    "--gpu-memory-utilization 0.88",
    "--max-num-seqs 8",
    "--kvstore-size 176",
    "--kvstore-write-policy write_back",
    "--checkpoint-retention-requests 2112",
    "--prefill-graph-capture-token-sizes 256 512 1024 1536 2048 3072",
    "--prefill-graph-max-tokens 3072",
    "--prefill-scheduling-policy short-prefill-first",
    "--prefill-chunk-yield-tokens 4096",
    "--enable-state-checkpoint-in-forward",
    "--drafter-attention-backend mha",
    "--speculative-algorithm DSPARK",
    "--speculative-draft-model-path Inferact/Kimi-K3.1-Pro-DSpark",
    ...draftSteps(7),
    "--sampling-backend triton",
    "--speculative-rejection-sample-method block",
    "--distributed-timeout-seconds 7200",
    "--disaggregation-mode prefill",
    "--disaggregation-ib-device <rdma-devices>",
    "--data-parallel-address <gateway-host>",
    "--data-parallel-rpc-port <worker-port>"
  ],
  options: [
    {
      id: "role",
      label: "Role",
      help: "Start the gateway first, then one engine on each prefill node and each decode node.",
      default: "gateway",
      choices: [
        { id: "gateway", label: "1. Gateway" },
        { id: "prefill", label: "2. Prefill node" },
        {
          id: "decode",
          label: "3. Decode node",
          remove: [
            "--kv-parallel-size",
            "--enable-eager-prefill-padding",
            "--kvstore-size",
            "--kvstore-write-policy",
            "--checkpoint-retention-requests",
            "--prefill-graph-capture-token-sizes",
            "--prefill-graph-max-tokens",
            "--prefill-scheduling-policy",
            "--prefill-chunk-yield-tokens",
            "--enable-state-checkpoint-in-forward"
          ],
          set: [
            "--chunked-prefill-size 8192",
            "--max-prefill-tokens 8192",
            "--gpu-memory-utilization 0.95",
            "--disaggregation-mode decode"
          ]
        }
      ]
    },
    pdLayout("gateway-layout", "gateway", [
      { id: "1p3d", label: "1 prefill + 3 decode, 24-48", command: kimiK31PdGateway(1, 3) },
      { id: "1p2d-c64", label: "1 prefill + 2 decode, 64", command: kimiK31PdGateway(1, 2) },
      {
        id: "2p3d-c264",
        label: "2 prefill + 3 decode, 264",
        command: kimiK31PdGateway(2, 3, [
          "--max-tree-size 268435456",
          "--balance-prefix-margin-tokens 1024"
        ])
      }
    ]),
    pdLayout("layout", "prefill", [
      { id: "1p3d", label: "1 prefill + 3 decode, 24-48" },
      { id: "1p2d-c64", label: "1 prefill + 2 decode, 64", set: kimiK31PdPrefillBusy },
      {
        id: "2p3d-c264",
        label: "2 prefill + 3 decode, 264",
        set: [...kimiK31PdPrefillBusy, ...draftSteps(4)]
      }
    ]),
    pdLayout("decode-layout", "decode", [
      {
        id: "1p3d-c24",
        label: "1 prefill + 3 decode, 24",
        set: [...kimiK31PdDecode(1, [1], 7), "--disable-prefill-graph", "--disable-kvstore"]
      },
      {
        id: "1p3d-c32",
        label: "1 prefill + 3 decode, 32",
        set: [...kimiK31PdDecode(2, [1, 2], 6), "--disable-prefill-graph", "--disable-kvstore"]
      },
      {
        id: "1p3d-c48",
        label: "1 prefill + 3 decode, 48",
        set: [...kimiK31PdDecode(6, upTo(6), 2), "--disable-prefill-graph", "--disable-kvstore"]
      },
      {
        id: "1p2d-c64",
        label: "1 prefill + 2 decode, 64",
        set: [
          ...kimiK31PdDecode(16, upTo(16), 4),
          ...kimiK31PdDecodeKvp,
          "--disable-prefill-graph",
          "--disable-kvstore"
        ]
      },
      {
        id: "2p3d-c264",
        label: "2 prefill + 3 decode, 264",
        set: [
          ...kimiK31PdDecode(
            96,
            [...upTo(8), ...Array.from({ length: 20 }, (_, i) => 10 + 2 * i), 56, 64, 72, 80, 88, 96],
            8
          ),
          ...kimiK31PdDecodeKvp,
          "--disable-prefill-graph",
          "--disable-kvstore",
          ...draftSteps(4)
        ]
      }
    ])
  ],
  verify: readiness,
  notes: [
    "Run the readiness request on the gateway host after every engine has registered.",
    "Replace <gateway-host> with the gateway's address. On an engine node, replace <rdma-devices> with the node's RDMA devices and <worker-port> with the port of this node's --prefill or --decode URL."
  ]
};

const museSparkAmdArgs = (layout: string[], tuning: string[]) => [
  "--served-model-name muse-spark",
  ...layout,
  "--dtype bfloat16",
  "--quantization mxfp4",
  "--moe-backend gluon",
  "--kv-cache-dtype fp8_e4m3",
  "--max-model-len 1048576",
  ...tuning,
  "--max-cudagraph-capture-size 64",
  "--disable-prefill-graph",
  "--gpu-memory-utilization 0.92",
  "--sampling-backend triton",
  "--speculative-algorithm DFLASH",
  "--speculative-draft-model-path RadixArk/Muse-Spark-Open-DFlash2",
  "--speculative-num-steps 7",
  "--speculative-num-draft-tokens 8",
  "--enable-startup-requests",
  "--host 127.0.0.1"
];

const museSparkAmdEnv = ["DEBUG_HIP_FORCE_GRAPH_QUEUES=1", "DEBUG_HIP_GRAPH_BATCH_SIZE=1"];

const museSparkSchedulerNote =
  "The prefill interval flags need a tokenspeed-engine release that includes them.";

// The Kimi K2 DFlash toggle, shown for the checkpoint its draft was trained for.
const kimiK2Dflash = (ckpt: string, draft: string): Option => ({
  id: `dflash-${ckpt}`,
  label: "DFlash draft",
  help: `Speculative decoding with the ${draft} draft.`,
  default: "off",
  when: { ckpt },
  on: {
    set: [
      "--attention-backend tokenspeed_mla",
      "--speculative-algorithm DFLASH",
      `--speculative-draft-model-path ${draft}`,
      "--speculative-num-draft-tokens 8",
      "--speculative-num-steps 7",
      "--drafter-attention-backend fa4"
    ]
  }
});

// Beam on NVIDIA: one TP8 replica, either in one 8-GPU node or over two 4-GPU
// trays, which take one command each with the distributed-launch flags.
const beamNvidiaTrays: Variant = {
  id: "nvidia",
  platforms: ["gb200", "gb300"],
  topology: "2 {tray} trays × 4 GPUs",
  weights: "BF16, FP8, or NVFP4",
  nodes: 2,
  bin: "ts serve",
  model: "reflection/Beam-1.0-501B-A23B-NVFP4",
  modelFlag: true,
  args: [
    "--nnodes 2",
    "--node-rank 0",
    "--nprocs-per-node 4",
    "--world-size 8",
    "--dist-init-addr <node0-host>:29000",
    "--tensor-parallel-size 8",
    "--dtype bfloat16",
    "--max-model-len 1048576",
    "--grammar-backend xgrammar",
    "--enable-mixed-batch",
    "--prefill-graph-max-tokens 8192",
    "--speculative-algorithm DFLASH",
    "--speculative-draft-model-path reflection/Beam-1.0-501B-A23B-DFlash2",
    "--drafter-attention-backend trtllm",
    "--served-model-name reflection/Beam-1.0-501B-A23B-NVFP4"
  ],
  options: [
    speculativeOff(
      [
        "--speculative-algorithm",
        "--speculative-draft-model-path",
        "--drafter-attention-backend"
      ],
      "Without the drafter, the default batch limit is 160 requests instead of 80."
    ),
    {
      id: "batch",
      label: "512-request batches",
      help: "Raises the batch limit and the captured decode graphs together.",
      default: "off",
      on: {
        set: [
          "--max-num-seqs 512",
          "--max-cudagraph-capture-size 512",
          "--cudagraph-capture-sizes 1 8 32 64 128 160 256 384 512"
        ]
      }
    },
    {
      id: "firststart",
      label: "First start on this machine",
      help: "Kernel tuning takes 30 to 45 minutes on a fresh machine.",
      default: "off",
      on: { set: ["--engine-startup-timeout 5400"] }
    }
  ],
  verify: "curl --fail http://<node0-host>:8000/readiness",
  notes: [
    "Validated on GB200. The attention and MoE defaults also apply on GB300.",
    "Use target revision f40a3a29 (BF16), 21052137 (FP8), or 81a5ab6b (NVFP4), and drafter reflection/Beam-1.0-501B-A23B-DFlash2 at 8d26c952.",
    "Don't set --reasoning-parser or --tool-call-parser."
  ]
};

const beamMultiNodeFlags = [
  "--nnodes",
  "--node-rank",
  "--nprocs-per-node",
  "--world-size",
  "--dist-init-addr"
];

const beamNvidiaNode: Variant = {
  ...beamNvidiaTrays,
  id: "nvidia-node",
  topology: "1 {node} node × 8 GPUs",
  nodes: undefined,
  args: beamNvidiaTrays.args.filter(
    (line) => !beamMultiNodeFlags.includes(line.split(" ")[0])
  ),
  verify: readiness,
  notes: [
    "Not validated on one node: the recipe's measurements are on two GB200 trays.",
    ...beamNvidiaTrays.notes!.slice(1)
  ]
};

// The NVIDIA agentic configurations below follow the TokenSpeed recipes that
// InferenceX benchmarks on GB200, GB300, and B300.

// The headless engine of a prefill/decode deployment. A role that spans several
// trays passes the distributed-launch flags on each of them.
const pdEngine = (mode: "prefill" | "decode") => [
  `--disaggregation-mode ${mode}`,
  "--disaggregation-ib-device <rdma-devices>",
  "--disaggregation-layerwise-interval 0",
  "--data-parallel-address <gateway-host>",
  "--data-parallel-rpc-port <worker-port>"
];

const pdMultiTray = (trays: number) => [
  `--nnodes ${trays}`,
  "--node-rank <rank>",
  "--dist-init-addr <engine-first-tray>:<port>"
];

const pdRole = (decode: Effect, gateway: Effect = {}, prefill: Effect = {}): Option => ({
  id: "role",
  label: "Role",
  help: "Start the gateway first, then every prefill and decode engine.",
  default: "gateway",
  choices: [
    { id: "gateway", label: "1. Gateway", ...gateway },
    { id: "prefill", label: "2. Prefill engine", ...prefill },
    { id: "decode", label: "3. Decode engine", ...decode }
  ]
});

const pdTimeoutEnv = [
  "TOKENSPEED_DISAGGREGATION_BOOTSTRAP_TIMEOUT=3600",
  "TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT=3600"
];

const pdNotes = [
  "Run the readiness request on the gateway host after every engine has registered.",
  "Replace <gateway-host> with the gateway's address and <rdma-devices> with the tray's RDMA devices. Give each engine the port of its own --prefill or --decode URL as <worker-port>.",
  "On an engine that spans several trays, run the command on each of them with --node-rank 0, 1, and so on, and the engine's first tray as <engine-first-tray>."
];

const qwen38FlashNextNvidia: Variant = {
  id: "gb300-agentic",
  platforms: ["gb300"],
  topology: "1 GPU",
  weights: "NVFP4",
  bin: "ts serve",
  env: [
    "TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH=auto",
    "TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB=2048",
    "TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_QSA_SPARSE_ATTENTION=cute_dsl_blackwell_qsa_sparse_attention"
  ],
  model: "nvidia/Qwen3.8-Flash-Next-NVFP4",
  modelFlag: true,
  args: [
    "--trust-remote-code",
    "--tensor-parallel-size 1",
    "--speculative-draft-model-quantization modelopt_mixed",
    "--max-model-len 262144",
    "--attention-backend trtllm",
    "--drafter-attention-backend trtllm",
    "--moe-backend flashinfer_trtllm",
    "--draft-moe-backend flashinfer_trtllm",
    "--mamba-ssm-dtype bfloat16",
    "--kv-cache-dtype fp8_e4m3",
    "--gpu-memory-utilization 0.95",
    ...decodeGraphs(104, [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 84, 88, 92, 96, 100, 104]),
    "--chunked-prefill-size 16384",
    "--max-prefill-tokens 16384",
    "--prefill-graph-max-tokens 8192",
    "--enable-qsa-prefill-bf16-scratch",
    "--disable-cudagraph-memory-reserve",
    `--hf-overrides '{"ple_offload_embedding":true}'`,
    "--kvstore-size 236",
    "--kvstore-write-policy write_back",
    "--retraction-snapshot-host-gb 4",
    "--enable-state-checkpoint-in-forward",
    "--checkpoint-retention-requests 0",
    "--stream-interval 20",
    "--sampling-backend flashinfer",
    "--draft-model-path-use-base",
    "--speculative-algorithm MTP",
    ...draftSteps(3)
  ],
  options: [
    agenticConcurrency("108", [
      { id: "1-4", label: "1-4" },
      { id: "8", label: "8", set: decodeGraphs(2, [1, 2]) },
      { id: "20", label: "20", set: decodeGraphs(6, upTo(6)) },
      { id: "36", label: "36", set: decodeGraphs(12, upTo(12)) },
      { id: "56", label: "56", set: decodeGraphs(35, [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 35]) },
      {
        id: "80",
        label: "80",
        set: decodeGraphs(72, [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 72])
      },
      { id: "108", label: "108" }
    ])
  ],
  verify: readiness,
  notes: [
    "Size --kvstore-size so that it and the 4 GB snapshot pool fit in the GPU's share of host memory, with the offloaded PLE table."
  ]
};

const dsv41FlashEnv = [
  "PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction:0.95",
  "TOKENSPEED_DSV41_MQA_REDUCE_DTYPE=bfloat16",
  "TOKENSPEED_PREFILL_INDEX_LOGITS_MB=2048"
];

const dsv41FlashModel = "deepseek-ai/DeepSeek-V4.1-Flash";

const dsv41FlashAgg: Variant = {
  id: "gb200-agentic",
  platforms: ["gb200"],
  topology: "1 {tray} tray × 4 GPUs",
  weights: "DSpark, Engram tables in host memory",
  bin: "ts serve",
  env: dsv41FlashEnv,
  model: dsv41FlashModel,
  modelFlag: true,
  args: [
    "--served-model-name deepseek-v41-flash",
    "--trust-remote-code",
    "--language-model-only",
    "--reasoning-parser deepseek_v41",
    "--tool-call-parser deepseek_v41",
    "--max-model-len 1048576",
    "--tensor-parallel-size 4",
    "--engram-host-table",
    "--disable-kvstore",
    "--retraction-snapshot-ratio 0",
    "--gpu-memory-utilization 0.93",
    ...decodeGraphs(4, [1, 2, 3, 4]),
    "--chunked-prefill-size 8192",
    "--enable-mixed-batch",
    "--prefill-decode-interval 192",
    "--speculative-algorithm DSPARK",
    ...draftSteps(5),
    "--sampling-backend deepinfer",
    "--stream-interval 20",
    "--max-concurrent-requests 2",
    "--disable-worker-overload-protection",
    "--queue-timeout-secs 1800",
    "--request-timeout-secs 1800"
  ],
  options: [
    {
      id: "concurrency",
      label: "Agentic concurrency",
      help: "Concurrent agent sessions. The gateway runs one in four of them at a time; the rest wait in its queue.",
      default: "8",
      choices: [
        { id: "4", label: "4", set: ["--max-concurrent-requests 1"] },
        { id: "8", label: "8" },
        { id: "12", label: "12", set: ["--max-concurrent-requests 3"] }
      ]
    }
  ],
  verify: readiness
};

// One TP4 engine on MI355X, tuned on InferenceX AgentX at 64 concurrent sessions.
const dsv41FlashMi355x: Variant = {
  id: "mi355x-agentic",
  platforms: ["mi355x"],
  topology: "4 GPUs",
  weights: "DSpark, decode monokernel",
  bin: "ts serve",
  model: dsv41FlashModel,
  modelFlag: true,
  args: [
    "--served-model-name deepseek-v41-flash",
    "--trust-remote-code",
    "--tensor-parallel-size 4",
    "--disable-kvstore",
    "--max-num-seqs 64",
    `--cudagraph-capture-sizes ${[...upTo(32), 48, 64].join(" ")}`,
    "--chunked-prefill-size 16384",
    "--chunk-prefill-kv-size 1310720",
    "--prefill-decode-interval 48",
    "--decode-monokernel",
    "--deepseek-v41-indexer-query-parallel-size 4",
    "--speculative-algorithm DSPARK",
    ...draftSteps(5)
  ],
  verify: readiness,
  notes: [
    "This command samples greedily, the AMD default: requests' temperature, top_p, and top_k are ignored."
  ]
};

// Decode graphs cover up to the extra slots, not the whole running cap.
const dsv41FlashPdDecode = (maxNumSeqs: number, graphs: number) => [
  `--max-num-seqs ${maxNumSeqs}`,
  `--disaggregation-decode-extra-slots ${graphs}`,
  `--max-cudagraph-capture-size ${graphs}`,
  `--cudagraph-capture-sizes ${upTo(graphs).join(" ")}`
];

const dsv41FlashDspark = (blockSize: number) => [
  `--hf-overrides '{"dspark_block_size":${blockSize}}'`,
  ...draftSteps(blockSize)
];

// One TP4 engine on a Vera Rubin tray, tuned on SWE-smith multi-turn sessions at 1 to 16 concurrent requests.
const dsv41FlashVeraRubin: Variant = {
  id: "vera-rubin-agentic",
  platforms: ["vera-rubin"],
  topology: "1 {tray} tray × 4 GPUs",
  weights: "DSpark, Engram tables in HBM",
  bin: "ts serve",
  env: dsv41FlashEnv,
  model: "deepseek-ai/DeepSeek-V4.1-Flash-1214",
  modelFlag: true,
  args: [
    "--served-model-name deepseek-v41-flash",
    "--trust-remote-code",
    "--language-model-only",
    "--reasoning-parser deepseek_v41",
    "--tool-call-parser deepseek_v41",
    "--max-model-len 1048576",
    "--tensor-parallel-size 4",
    "--disable-kvstore",
    "--retraction-snapshot-ratio 0",
    "--gpu-memory-utilization 0.93",
    ...decodeGraphs(16, upTo(16)),
    "--chunked-prefill-size 32768",
    "--enable-mixed-batch",
    "--prefill-decode-interval 8",
    "--speculative-algorithm DSPARK",
    ...dsv41FlashDspark(7),
    "--sampling-backend greedy",
    "--stream-interval 20"
  ],
  options: [
    {
      id: "sampling",
      label: "Sampling parameters",
      help: "Samples with each request's temperature, top_p, and top_k instead of greedily.",
      default: "off",
      on: { set: ["--sampling-backend deepinfer"] }
    }
  ],
  verify: readiness
};

const dsv41FlashPdGateway = (prefillEngines: number) =>
  pdGateway(dsv41FlashModel, prefillEngines, 1, [
    "--reasoning-parser deepseek_v41",
    "--tool-call-parser deepseek_v41",
    "--prefill-policy manual",
    "--assignment-mode min_load",
    "--decode-policy power_of_two",
    "--power-of-two-load-metric least_requests",
    "--disable-circuit-breaker",
    "--disable-retries",
    "--disable-load-monitoring",
    "--disable-worker-overload-protection",
    "--disable-pd-admission",
    "--tokenizer-cache-enable-l0",
    "--tokenizer-cache-enable-l1",
    "--log-level warn",
    "--worker-wedge-secs 10",
    "--worker-startup-timeout-secs 3600",
    "--max-concurrent-requests 16384",
    "--queue-size 16384",
    "--queue-timeout-secs 1800",
    "--request-timeout-secs 1800"
  ]);

// Prefill/decode disaggregation: the base command is a prefill engine's, on
// one tray with attention DP4 and EP4. The decode engine spans 4 or 8 trays.
const dsv41FlashPd: Variant = {
  id: "gb200-pd",
  platforms: ["gb200"],
  topology: "Prefill and decode {tray} trays × 4 GPUs",
  weights: "DSpark, PD disaggregation",
  bin: "ts serve --headless",
  env: [...dsv41FlashEnv, ...pdTimeoutEnv],
  model: dsv41FlashModel,
  modelFlag: true,
  args: [
    "--served-model-name deepseek-v41-flash",
    "--trust-remote-code",
    "--language-model-only",
    "--reasoning-parser deepseek_v41",
    "--max-model-len 1048576",
    "--attn-tp-size 1",
    "--data-parallel-size 4",
    "--ep-size 4",
    "--moe-backend mega_moe",
    "--engram-host-table",
    "--gpu-memory-utilization 0.90",
    "--max-num-seqs 256",
    "--chunked-prefill-size 32768",
    "--max-prefill-tokens 32768",
    "--prefill-graph-max-tokens 8192",
    "--prefill-graph-decoder-capture-token-sizes 6 12 18 24 30 36 48 60 72 96 120 144 192 240 288 384 480 576 768 1020 1536 2048",
    "--kvstore-size 120",
    "--kvstore-write-policy write_back",
    "--speculative-algorithm DSPARK",
    ...draftSteps(5),
    "--sampling-backend deepinfer",
    "--stream-interval 20",
    ...pdEngine("prefill")
  ],
  options: [
    pdRole({
      remove: [
        "--engram-host-table",
        "--max-num-seqs",
        "--prefill-graph-max-tokens",
        "--prefill-graph-decoder-capture-token-sizes",
        "--kvstore-size",
        "--kvstore-write-policy"
      ],
      set: [
        "--data-parallel-size 16",
        "--ep-size 16",
        "--gpu-memory-utilization 0.85",
        "--deepseek-v4-mega-moe-max-num-tokens 1920",
        "--disable-kvstore",
        "--disable-prefill-graph",
        "--disable-prefix-caching",
        "--enable-eplb",
        "--eplb-balance-draft",
        "--ep-num-redundant-experts 16",
        "--expert-distribution-recorder-mode stat",
        "--ep-dispatch-algorithm static",
        "--eplb-window-size 3000",
        "--eplb-rebalance-num-iterations 15000",
        "--eplb-rebalance-layers-per-chunk 8",
        "--engram-group-size 16",
        "--engram-group-store <shared-dir>/engram-decode",
        "--disaggregation-mode decode",
        ...pdMultiTray(4)
      ]
    }),
    pdLayout("gateway-layout", "gateway", [
      { id: "3p-dep32-c3456", label: "3 prefill + 8 decode trays, 3456", command: dsv41FlashPdGateway(3) },
      { id: "3p-dep16-c3456", label: "3 prefill + 4 decode trays, 3456", command: dsv41FlashPdGateway(3) },
      { id: "4p-dep16-c4992", label: "4 prefill + 4 decode trays, 4992", command: dsv41FlashPdGateway(4) },
      { id: "5p-dep16-c6720", label: "5 prefill + 4 decode trays, 6720", command: dsv41FlashPdGateway(5) }
    ]),
    pdLayout("layout", "prefill", [
      { id: "3p-dep32-c3456", label: "3 prefill + 8 decode trays, 3456" },
      { id: "3p-dep16-c3456", label: "3 prefill + 4 decode trays, 3456" },
      { id: "4p-dep16-c4992", label: "4 prefill + 4 decode trays, 4992", set: dsv41FlashDspark(4) },
      { id: "5p-dep16-c6720", label: "5 prefill + 4 decode trays, 6720", set: dsv41FlashDspark(3) }
    ]),
    pdLayout("decode-layout", "decode", [
      {
        id: "3p-dep32-c3456",
        label: "3 prefill + 8 decode trays, 3456",
        set: [
          "--data-parallel-size 32",
          "--ep-size 32",
          "--ep-num-redundant-experts 32",
          "--engram-group-size 32",
          ...dsv41FlashPdDecode(576, 18),
          "--nnodes 8"
        ]
      },
      {
        id: "3p-dep16-c3456",
        label: "3 prefill + 4 decode trays, 3456",
        set: dsv41FlashPdDecode(768, 48)
      },
      {
        id: "4p-dep16-c4992",
        label: "4 prefill + 4 decode trays, 4992",
        set: [...dsv41FlashPdDecode(1280, 80), ...dsv41FlashDspark(4)]
      },
      {
        id: "5p-dep16-c6720",
        label: "5 prefill + 4 decode trays, 6720",
        set: [...dsv41FlashPdDecode(2048, 128), ...dsv41FlashDspark(3)]
      }
    ])
  ],
  verify: readiness,
  notes: [
    ...pdNotes,
    "Replace <shared-dir> with a fresh directory on a file system that all decode trays share."
  ]
};

const kimiK31GatewayGb300 = (decodeEngines: number) =>
  pdGateway("moonshotai/Kimi-K3.1-Pro", 1, decodeEngines, [
    "--reasoning-parser kimi_k3",
    "--tool-call-parser kimi_k3",
    "--dp-aware",
    "--prefill-policy least_load",
    "--least-load-kv-pressure-weight 0.15",
    "--least-load-default-throughput 2000",
    "--assignment-mode min_load",
    "--decode-policy power_of_two",
    "--power-of-two-load-metric resident_tokens:1000000",
    "--load-monitor-interval 1",
    "--max-idle-secs 14400",
    "--disable-retries",
    "--disable-circuit-breaker",
    "--disable-worker-overload-protection",
    "--disable-health-check",
    "--worker-wedge-secs 0",
    "--max-concurrent-requests -1",
    "--pd-admission-wait-secs 21600",
    "--queue-timeout-secs 21600",
    "--request-timeout-secs 21600",
    "--zmq-startup-timeout-secs 14400",
    "--worker-startup-timeout-secs 14400",
    "--log-level info"
  ]);

// Prefill/decode disaggregation on GB300: one prefill engine and three decode
// engines, each over two trays. The base command is the prefill engine's.
const kimiK31Gb300Pd: Variant = {
  id: "gb300-pd",
  platforms: ["gb300"],
  topology: "8 {tray} trays × 4 GPUs",
  weights: "DSpark draft, PD disaggregation",
  bin: "ts serve --headless",
  env: ["MC_MAX_MR_SIZE=4294967296", ...pdTimeoutEnv],
  setup: ["pip install flash-linear-attention"],
  model: "moonshotai/Kimi-K3.1-Pro",
  modelFlag: true,
  args: [
    "--served-model-name moonshotai/Kimi-K3.1-Pro",
    "--trust-remote-code",
    "--language-model-only",
    "--attn-tp-size 8",
    "--dense-tp-size 8",
    "--lm-head-tp-size 8",
    "--moe-tp-size 1",
    "--ep-size 8",
    "--kv-parallel-size 8",
    "--attention-backend dsa",
    "--moe-backend flashinfer_trtllm",
    "--kv-cache-dtype fp8",
    "--dsa-index-k-format mxfp4",
    "--indexer-logits-dtype bfloat16",
    "--max-model-len 1048576",
    "--max-num-seqs 32",
    "--gpu-memory-utilization 0.9",
    "--chunked-prefill-size 16384",
    "--max-prefill-tokens 16384",
    "--prefill-chunk-yield-tokens 4096",
    "--deepseek-v4-indexer-prefill-max-logits-mb 2048",
    "--enforce-eager",
    "--disable-overlap-schedule",
    "--disable-autotune",
    "--disable-prefill-graph",
    "--disaggregation-decode-allocation-policy early",
    "--kvstore-size 170",
    "--kvstore-release-checkpoint-cache",
    "--checkpoint-retention-leaf-distance 1",
    "--checkpoint-retention-requests 512",
    `--kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:20300"}'`,
    "--drafter-attention-backend mha",
    "--speculative-algorithm DSPARK",
    "--speculative-draft-model-path Inferact/Kimi-K3.1-Pro-DSpark",
    ...draftSteps(5),
    "--sampling-backend flashinfer",
    ...pdEngine("prefill"),
    ...pdMultiTray(2)
  ],
  options: [
    pdRole({
      remove: [
        "--prefill-chunk-yield-tokens",
        "--deepseek-v4-indexer-prefill-max-logits-mb",
        "--enforce-eager",
        "--disable-overlap-schedule",
        "--disable-autotune",
        "--disaggregation-decode-allocation-policy",
        "--kvstore-size",
        "--kvstore-release-checkpoint-cache"
      ],
      set: [
        "--moe-tp-size 8",
        "--ep-size 1",
        "--decode-context-parallel-size 8",
        "--chunked-prefill-size 4096",
        "--max-prefill-tokens 4096",
        `--cudagraph-capture-sizes ${upTo(32).join(" ")}`,
        "--disable-cuda-graph-padding",
        "--disaggregation-decode-extra-slots 4",
        "--disable-kvstore",
        "--retraction-snapshot-host-gb 20",
        `--kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:20400"}'`,
        "--speculative-rejection-sample-method block",
        "--disaggregation-mode decode"
      ]
    }, { command: kimiK31GatewayGb300(3) }),
    agenticConcurrency("32-64", [
      { id: "8", label: "8", set: draftSteps(7) },
      { id: "32-64", label: "32-64" }
    ])
  ],
  verify: readiness,
  notes: pdNotes
};

const kimiK31Gb300DwdpArgs = (mode: "prefill" | "decode") => [
  "--served-model-name moonshotai/Kimi-K3.1-Pro",
  "--trust-remote-code",
  "--language-model-only",
  "--attn-tp-size 1",
  "--data-parallel-size 16",
  "--moe-tp-size 1",
  "--kv-cache-dtype fp8",
  "--dsa-index-k-format mxfp4",
  "--indexer-logits-dtype bfloat16",
  "--max-model-len 1048576",
  "--disable-prefill-graph",
  "--disable-kvstore",
  "--checkpoint-retention-leaf-distance 1",
  `--kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:${mode === "prefill" ? 20300 : 20400}"}'`,
  "--drafter-attention-backend mha",
  "--speculative-algorithm DSPARK",
  "--speculative-draft-model-path Inferact/Kimi-K3.1-Pro-DSpark",
  ...draftSteps(5),
  "--sampling-backend flashinfer",
  ...pdEngine(mode),
  ...pdMultiTray(4)
];

// The shared Host L2 pool of the DWDP16 prefill engine: its owner address and
// each local GPU's RDMA devices.
const kimiK31SharedL2Config = JSON.stringify({
  owner_address: "tcp://<l2-owner-host>:47100",
  device_names: Array(4).fill("mlx5_0,mlx5_1"),
  request_timeout_ms: 30000,
  join_timeout_s: 1800,
  read_workers: 16,
  write_workers: 8,
  scheduler: { max_writes_in_flight: 16, max_keys_per_write: 1024 }
});

const kimiK31Gb300DwdpDecode = [
  ...kimiK31Gb300DwdpArgs("decode"),
  "--moe-backend mega_moe",
  "--ep-size 16",
  "--lm-head-tp-size 4",
  "--max-num-seqs 640",
  "--gpu-memory-utilization 0.945",
  "--chunked-prefill-size 4096",
  "--max-prefill-tokens 4096",
  `--cudagraph-capture-sizes ${upTo(40).join(" ")}`,
  "--disaggregation-decode-extra-slots 4",
  "--retraction-snapshot-host-gb 20",
  "--checkpoint-retention-requests 640",
  "--speculative-rejection-sample-method block"
];

const flagOf = (line: string) => line.split(" ")[0];

const kimiK31Gb300DwdpPrefill = [
  ...kimiK31Gb300DwdpArgs("prefill"),
  "--moe-backend flashinfer_cutedsl",
  "--moe-weight-sharing-size 16",
  "--dense-weight-sharing-size 16",
  "--max-num-seqs 512",
  "--gpu-memory-utilization 0.9",
  "--chunked-prefill-size 32768",
  "--max-prefill-tokens 32768",
  "--prefill-chunk-yield-tokens 8192",
  "--deepseek-v4-indexer-prefill-max-logits-mb 2048",
  "--enforce-eager",
  "--disable-overlap-schedule",
  "--disable-autotune",
  "--disaggregation-decode-allocation-policy deferred",
  "--checkpoint-retention-requests 512",
  `--shared-l2-config '${kimiK31SharedL2Config}'`
];

const kimiK31Gb300TpEnv = (tp: number) => [
  `TOKENSPEED_KIMI_K3_QKV_PROJ_TP_SIZE=${tp}`,
  `TOKENSPEED_KIMI_K3_O_PROJ_TP_SIZE=${tp}`,
  `TOKENSPEED_KIMI_K3_SHARED_EXPERT_TP_SIZE=${tp}`
];

// DWDP16 prefill and DEP16 decode on GB300: one prefill engine shares expert
// and dense weights over its 16 GPUs and reads KV from a shared Host L2 pool;
// one decode engine runs attention DP16 with EP16. Each spans four trays.
const kimiK31Gb300Dwdp: Variant = {
  id: "gb300-pd-dwdp",
  platforms: ["gb300"],
  topology: "8 {tray} trays × 4 GPUs",
  weights: "DSpark draft, PD with DWDP16 prefill",
  bin: "ts serve --headless",
  env: [
    "MC_MAX_MR_SIZE=4294967296",
    ...pdTimeoutEnv,
    "TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_DSA_PREFILL=flashinfer_prims_dsa_prefill",
    "TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_DSA_DECODE=flashinfer_prims_dsa_decode"
  ],
  setup: ["pip install flash-linear-attention"],
  model: "moonshotai/Kimi-K3.1-Pro",
  modelFlag: true,
  args: kimiK31Gb300DwdpPrefill,
  options: [
    pdRole(
      {
        env: kimiK31Gb300TpEnv(4),
        remove: kimiK31Gb300DwdpPrefill
          .map(flagOf)
          .filter((flag) => !kimiK31Gb300DwdpDecode.map(flagOf).includes(flag)),
        set: kimiK31Gb300DwdpDecode
      },
      { command: kimiK31GatewayGb300(1) },
      { env: kimiK31Gb300TpEnv(1) }
    )
  ],
  verify: readiness,
  notes: [
    ...pdNotes,
    "Start the shared Host L2 owner and providers before the prefill engine, as Shared L2 pool in KV cache tiers describes, and replace <l2-owner-host> with the owner's address."
  ]
};

export const recipes: Recipe[] = [
  {
    id: "deepseek-v4-1-flash",
    family: "DeepSeek",
    name: "DeepSeek-V4.1-Flash",
    page: "deepseek-v4-1-flash",
    variants: [
      {
        id: "tp8",
        platforms: ["gb300", "mi355x"],
        topology: "1 {node} node × 8 GPUs",
        weights: "MXFP4 MoE",
        bin: "ts serve",
        model: "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        args: [
          "--served-model-name deepseek-v41-flash",
          "--trust-remote-code",
          "--tensor-parallel-size 8",
          "--enable-expert-parallel",
          "--dtype bfloat16",
          "--max-model-len 32768",
          "--max-total-tokens 262144",
          "--max-num-seqs 32",
          "--chunked-prefill-size 8192",
          "--max-cudagraph-capture-size 32",
          "--disable-kvstore"
        ],
        options: [
          {
            id: "dspark",
            label: "DSpark speculative decoding",
            help: "Same-checkpoint DSpark; no draft checkpoint is needed.",
            default: "off",
            on: { set: ["--speculative-algorithm DSPARK"] }
          },
          {
            id: "blacklist",
            label: "Allow masked token IDs",
            help: "Lets BOS, PAD, and image control tokens be sampled.",
            default: "off",
            on: { set: ["--disable-deepseek-v41-token-blacklist"] }
          }
        ],
        verify: "curl --fail --silent --show-error http://127.0.0.1:8000/readiness"
      },
      dsv41FlashAgg,
      dsv41FlashPd,
      dsv41FlashVeraRubin,
      dsv41FlashMi355x
    ]
  },
  {
    id: "glm-5-3",
    family: "GLM",
    name: "GLM-5.3",
    page: "glm-5-3",
    variants: [
      {
        id: "nvidia",
        platforms: ["gb200", "gb300"],
        topology: "1 {node} node × 8 GPUs",
        weights: "Base checkpoint",
        bin: "ts serve",
        model: "zai-org/GLM-5.3",
        args: [
          "--served-model-name glm-5.3",
          "--trust-remote-code",
          "--tensor-parallel-size 8",
          "--enable-expert-parallel",
          "--moe-backend flashinfer_trtllm",
          "--kv-cache-dtype fp8",
          "--max-model-len 262144",
          "--max-num-seqs 128",
          "--draft-model-path-use-base",
          "--speculative-algorithm MTP"
        ],
        verify: readiness
      },
      glm53Amd(
        "amd",
        8,
        [...decodeGraphs(8, [1, 2, 4, 8]), "--speculative-num-steps 5"],
        agenticConcurrency("4", [
          { id: "1", label: "1", set: decodeGraphs(2, [1, 2]) },
          { id: "2", label: "2", set: decodeGraphs(4, [1, 2, 4]) },
          { id: "4", label: "4" }
        ])
      ),
      glm53Amd(
        "amd-4gpu",
        4,
        [
          ...decodeGraphs(16, [1, 2, 4, 8, 12, 16]),
          "--prefill-graph-max-tokens 2048",
          "--allreduce-quantization int8",
          "--comm-fusion-max-num-tokens 256"
        ],
        agenticConcurrency("8", [
          { id: "4", label: "4", set: decodeGraphs(8, [1, 2, 4, 8]) },
          { id: "8", label: "8" },
          { id: "10", label: "10", set: decodeGraphs(20, [1, 2, 4, 8, 12, 16, 20]) },
          { id: "12", label: "12", set: decodeGraphs(24, [1, 2, 4, 8, 12, 16, 24]) },
          { id: "16", label: "16", set: decodeGraphs(32, [1, 2, 4, 8, 12, 16, 24, 32]) }
        ])
      )
    ]
  },
  {
    id: "glm-5-3-flash",
    family: "GLM",
    name: "GLM-5.3-Flash",
    page: "glm-5-3-flash",
    variants: [
      {
        id: "nvidia",
        platforms: ["gb200", "gb300"],
        topology: "1 {node} node × 8 GPUs",
        weights: "Base checkpoint",
        bin: "ts serve",
        model: "zai-org/GLM-5.3-Flash",
        args: [
          "--trust-remote-code",
          "--tensor-parallel-size 8",
          "--enable-expert-parallel",
          "--moe-backend flashinfer_trtllm",
          "--kv-cache-dtype fp8",
          "--draft-model-path-use-base",
          "--speculative-algorithm MTP",
          "--speculative-num-steps 2"
        ],
        options: [multimodal],
        verify: readiness
      },
      glm53FlashAmd("amd", "Quark MXFP4", "amd/GLM-5.3-Flash-Quark-MXFP4", false),
      glm53FlashAmd("amd-fp8", "Base checkpoint (FP8)", "zai-org/GLM-5.3-Flash", true)
    ]
  },
  {
    id: "glm-5-4",
    family: "GLM",
    name: "GLM-5.4",
    page: "glm-5-4",
    variants: [
      {
        id: "b300",
        platforms: ["gb300"],
        topology: "4 GPUs",
        weights: "MXFP8",
        bin: "ts serve",
        model: "zai-org/GLM-5.4",
        args: [
          "--data-parallel-size 4",
          "--ep-size 4",
          "--dist-init-addr 127.0.0.1:29500",
          "--moe-backend mega_moe",
          "--kv-cache-dtype bfloat16",
          "--max-model-len 65536",
          "--max-num-seqs 32",
          "--gpu-memory-utilization 0.88",
          "--speculative-algorithm MTP",
          "--speculative-eagle-topk 1",
          "--speculative-num-steps 3",
          "--speculative-num-draft-tokens 4"
        ],
        verify: readiness
      },
      {
        id: "amd",
        platforms: ["mi355x"],
        topology: "8 GPUs",
        weights: "MXFP8",
        bin: "ts serve",
        env: ["HSA_NO_SCRATCH_RECLAIM=1"],
        model: "zai-org/GLM-5.4",
        args: [
          "--trust-remote-code",
          "--tensor-parallel-size 8",
          "--ep-size 1",
          "--decode-monokernel",
          "--max-model-len 65536",
          "--max-num-seqs 32",
          "--chunked-prefill-size 8192",
          "--max-prefill-tokens 8192",
          "--gpu-memory-utilization 0.92",
          "--disable-prefix-caching",
          "--disable-kvstore",
          "--enable-startup-requests",
          "--sampling-backend triton",
          "--speculative-algorithm MTP",
          "--speculative-eagle-topk 1",
          "--speculative-num-steps 3",
          "--speculative-num-draft-tokens 4"
        ],
        options: [
          {
            id: "kv",
            label: "KV cache",
            default: "standard",
            choices: [
              { id: "standard", label: "Standard" },
              {
                id: "sharded",
                label: "Sharded: 16 or more clients with long shared histories",
                remove: ["--decode-monokernel", "--disable-prefix-caching"],
                set: [
                  "--kv-parallel-size 8",
                  "--decode-context-parallel-size 8",
                  "--max-model-len 1048576",
                  "--enable-prefix-caching",
                  "--max-num-seqs 32",
                  "--cudagraph-capture-sizes 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32",
                  "--prefill-decode-interval 12",
                  "--prefill-decode-min-interval 8"
                ]
              }
            ]
          }
        ],
        verify: readiness
      }
    ]
  },
  {
    id: "kimi-k2",
    family: "Kimi",
    name: "Kimi K2.5 / K2.6 / K2.7 Code",
    page: "kimi-k2-5-k2-6",
    variants: [
      {
        id: "nvidia",
        platforms: ["gb200", "gb300"],
        topology: "4 GPUs",
        weights: "NVFP4",
        bin: "ts serve",
        model: "nvidia/Kimi-K2.7-Code-NVFP4",
        args: [
          "--trust-remote-code",
          "--max-model-len 262144",
          "--kv-cache-dtype fp8",
          "--quantization nvfp4",
          "--tensor-parallel-size 4",
          "--enable-expert-parallel",
          "--chunked-prefill-size 8192",
          "--max-num-seqs 256",
          "--attention-backend trtllm_mla",
          "--moe-backend flashinfer_trtllm",
          "--reasoning-parser kimi_k25",
          "--tool-call-parser kimik2"
        ],
        options: [
          {
            id: "ckpt",
            label: "Checkpoint",
            default: "k2-7",
            choices: [
              { id: "k2-5", label: "Kimi K2.5", model: "nvidia/Kimi-K2.5-NVFP4" },
              { id: "k2-6", label: "Kimi K2.6", model: "nvidia/Kimi-K2.6-NVFP4" },
              { id: "k2-7", label: "Kimi K2.7 Code" }
            ]
          },
          kimiK2Dflash("k2-6", "nvidia/Kimi-K2.6-DFlash"),
          kimiK2Dflash("k2-7", "nvidia/Kimi-K2.7-Code-DFlash")
        ],
        verify: readiness
      }
    ]
  },
  {
    id: "kimi-k3",
    family: "Kimi",
    name: "Kimi K3",
    page: "kimi-k3",
    variants: [
      {
        id: "nvidia",
        platforms: ["gb300"],
        topology: "1 {node} node × 8 GPUs",
        weights: "Base checkpoint",
        bin: "ts serve",
        setup: ["pip install flash-linear-attention"],
        model: "moonshotai/Kimi-K3",
        args: [
          "--served-model-name kimi-k3",
          "--trust-remote-code",
          "--max-model-len 32768",
          "--kv-cache-dtype fp8",
          "--tensor-parallel-size 8",
          "--mm-encoder-tp-mode data",
          "--ep-size 8",
          "--moe-backend flashinfer_trtllm",
          "--max-num-seqs 32",
          "--disable-kvstore"
        ],
        options: [
          {
            id: "ep",
            label: "Expert parallelism",
            help: "Recommended. Turn off for plain TP8.",
            default: "on",
            on: {},
            off: { remove: ["--ep-size"] }
          },
          {
            id: "cutedsl",
            label: "CuTe-DSL dense GEMM",
            help: "Runs block-FP8 attention projections on TRT-LLM CuTe-DSL. Validate accuracy on your workload.",
            default: "off",
            on: { set: ["--dense-gemm-backend trtllm_cutedsl"] }
          }
        ],
        verify: kimiK3Verify("kimi-k3")
      },
      {
        id: "amd-eagle3",
        platforms: ["mi355x"],
        topology: "8 GPUs",
        weights: "EAGLE3 draft",
        bin: "ts serve",
        model: "moonshotai/Kimi-K3",
        args: [
          "--served-model-name kimi-k3",
          "--trust-remote-code",
          "--max-model-len 65536",
          "--kv-cache-dtype fp8",
          "--tensor-parallel-size 8",
          "--mm-encoder-tp-mode data",
          "--speculative-algorithm EAGLE3",
          "--speculative-draft-model-path lightseekorg/kimi-k3-eagle3-mla",
          "--eagle3-layers-to-capture 2,46,90",
          "--attention-backend gluon",
          "--drafter-attention-backend gluon",
          "--max-num-seqs 16",
          "--chunked-prefill-size 8192",
          "--max-cudagraph-capture-size 16",
          "--cudagraph-capture-sizes 1 2 4 8 16",
          "--disable-prefill-graph",
          "--gpu-memory-utilization 0.92",
          "--disable-kvstore"
        ],
        verify: kimiK3Verify("kimi-k3"),
        notes: [
          "To raise --max-num-seqs, extend --cudagraph-capture-sizes and --max-cudagraph-capture-size with it.",
          "AMD defaults to greedy sampling, which ignores per-request temperature, top_p, and top_k."
        ]
      },
      {
        id: "amd",
        platforms: ["mi355x"],
        topology: "8 GPUs",
        weights: "No draft (TP8/EP8)",
        bin: "ts serve",
        model: "moonshotai/Kimi-K3",
        args: [
          "--served-model-name kimi-k3",
          "--trust-remote-code",
          "--max-model-len 8192",
          "--kv-cache-dtype fp8",
          "--tensor-parallel-size 8",
          "--mm-encoder-tp-mode data",
          "--enable-expert-parallel",
          "--attention-backend mla",
          "--max-num-seqs 32",
          "--disable-kvstore"
        ],
        verify: kimiK3Verify("kimi-k3")
      },
      {
        id: "amd-petit",
        platforms: ["mi355x"],
        topology: "8 GPUs",
        weights: "Gluon Petit MegaMoE",
        bin: "ts serve",
        env: ["TORCH_NCCL_BLOCKING_WAIT=1"],
        model: "moonshotai/Kimi-K3",
        args: [
          "--trust-remote-code",
          "--dtype bfloat16",
          "--tensor-parallel-size 1",
          "--data-parallel-size 8",
          "--ep-size 8",
          "--attention-backend mla",
          "--kv-cache-dtype fp8",
          "--moe-backend gluon_petit",
          "--all2all-backend gluon_petit",
          "--max-model-len 8192",
          "--max-num-seqs 32",
          "--chunked-prefill-size 1024",
          "--max-prefill-tokens 1024",
          "--disable-kvstore",
          "--disable-autotune"
        ],
        verify: kimiK3Verify("moonshotai/Kimi-K3")
      }
    ]
  },
  {
    id: "kimi-k3-1-pro",
    family: "Kimi",
    name: "Kimi K3.1 Pro",
    page: "kimi-k3-1-pro",
    variants: [
      {
        id: "nvidia",
        platforms: ["gb200", "gb300"],
        topology: "1 {node} node × 8 GPUs",
        weights: "DSpark draft",
        bin: "ts serve",
        setup: ["pip install flash-linear-attention"],
        model: "moonshotai/Kimi-K3.1-Pro",
        args: kimiK31NvidiaArgs,
        options: [kimiK31DsparkOff],
        verify: readiness
      },
      {
        id: "nvidia-2node",
        platforms: ["gb200", "gb300"],
        topology: "2 {tray} trays × 4 GPUs",
        weights: "DSpark draft",
        nodes: 2,
        bin: "ts serve",
        setup: ["pip install flash-linear-attention"],
        model: "moonshotai/Kimi-K3.1-Pro",
        args: [
          ...kimiK31NvidiaArgs,
          ...kimiK31MultiNodeArgs
        ],
        options: [kimiK31DsparkOff],
        verify: readiness
      },
      {
        id: "vera-rubin-2node",
        platforms: ["vera-rubin"],
        topology: "2 {tray} trays × 4 GPUs",
        weights: "DSpark draft",
        nodes: 2,
        bin: "ts serve",
        setup: ["pip install flash-linear-attention"],
        model: "moonshotai/Kimi-K3.1-Pro",
        args: [
          ...kimiK31NvidiaArgs,
          "--kv-parallel-size 8",
          "--decode-context-parallel-size 8",
          "--cudagraph-capture-sizes 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 24 32 40 48 56 64",
          ...kimiK31MultiNodeArgs
        ],
        options: [
          kimiK31DsparkOff,
          {
            id: "moe",
            label: "Mixed MoE TP and EP",
            help: "Faster decode at 16-64 concurrent requests; about 8% slower at 8.",
            default: "off",
            on: { set: ["--ep-size 2", "--moe-tp-size 4"] }
          },
          {
            id: "prefill",
            label: "16k prefill chunks",
            help: "About 8% faster first token for 16k- and 32k-token prompts.",
            default: "off",
            on: { set: ["--chunked-prefill-size 16384", "--max-prefill-tokens 16384"] }
          }
        ],
        verify: readiness
      },
      kimiK31Gb300Pd,
      kimiK31Gb300Dwdp,
      kimiK31Amd(false),
      kimiK31Amd(true),
      kimiK31AmdPd
    ]
  },
  {
    id: "minimax-m3",
    family: "MiniMax",
    name: "MiniMax-M3",
    page: "minimax-m3",
    variants: [
      {
        id: "nvidia",
        platforms: ["gb200", "gb300"],
        topology: "4 GPUs",
        weights: "NVFP4",
        bin: "ts serve",
        model: "nvidia/MiniMax-M3-NVFP4",
        args: [
          "--tensor-parallel-size 4",
          "--max-model-len 81920",
          "--max-num-seqs 16",
          "--chunked-prefill-size 8192",
          "--disable-cuda-graph-padding",
          "--attention-backend trtllm",
          "--kv-cache-dtype fp8",
          "--moe-backend flashinfer_trtllm",
          "--speculative-algorithm EAGLE3",
          "--speculative-draft-model-path Inferact/MiniMax-M3-EAGLE3",
          "--disable-kvstore",
          "--trust-remote-code"
        ],
        options: [
          {
            id: "draft",
            label: "Draft model",
            default: "eagle3",
            choices: [
              { id: "eagle3", label: "EAGLE3 (81,920-token context)" },
              {
                id: "dspark",
                label: "DSpark (262,144-token context)",
                set: [
                  "--max-model-len 262144",
                  "--speculative-algorithm DSPARK",
                  "--speculative-draft-model-path nvidia/MiniMax-M3-DSpark",
                  "--speculative-num-steps 8",
                  "--speculative-num-draft-tokens 9"
                ],
                note: "The DSpark widths match the checkpoint's block_size of 8; startup rejects other widths."
              }
            ]
          }
        ],
        verify: "curl --fail --silent --show-error http://127.0.0.1:8000/readiness"
      }
    ]
  },
  {
    id: "minimax-m3-1",
    family: "MiniMax",
    name: "MiniMax-M3.1-Flash",
    page: "minimax-m3-1",
    variants: [
      {
        id: "nvidia",
        platforms: ["gb200", "gb300"],
        topology: "4 GPUs",
        weights: "MXFP8 + NVFP4 experts",
        bin: "ts serve",
        setup: ["model_dir=$(hf download MiniMaxAI/MiniMax-M3.1-Flash --quiet)"],
        model: '"$model_dir"',
        args: [
          "--tensor-parallel-size 4",
          "--max-model-len 1048576",
          "--gpu-memory-utilization 0.95",
          "--attention-backend trtllm",
          "--kv-cache-dtype fp8",
          "--moe-backend flashinfer_trtllm",
          "--speculative-algorithm DSPARK",
          '--speculative-draft-model-path "$model_dir/dspark"',
          "--speculative-num-steps 7",
          "--speculative-num-draft-tokens 8",
          "--trust-remote-code"
        ],
        options: [speculativeOff(["--speculative-*"], "Serves the target alone.")],
        verify: [
          "curl --fail --silent --show-error \\",
          "  --output /dev/null --write-out '%{http_code}\\n' \\",
          "  http://127.0.0.1:8000/readiness"
        ].join("\n")
      }
    ]
  },
  {
    id: "inkling",
    family: "Inkling",
    name: "Inkling",
    page: "inkling",
    variants: [
      {
        id: "nvidia",
        platforms: ["gb200", "gb300"],
        topology: "4 GPUs",
        weights: "NVFP4",
        bin: "ts serve",
        model: "thinkingmachines/Inkling-NVFP4",
        modelFlag: true,
        args: [
          "--attn-tp-size 4",
          "--moe-tp-size 4",
          "--max-model-len 81920",
          "--max-num-seqs 16",
          "--chunked-prefill-size 8192",
          "--disable-cuda-graph-padding",
          "--trust-remote-code",
          "--attention-backend fa4",
          "--moe-backend flashinfer_trtllm",
          "--disable-kvstore",
          "--speculative-algorithm MTP"
        ],
        options: [
          {
            id: "docker",
            label: "Docker image",
            help: "Run in the published container instead of an existing environment.",
            default: "off",
            on: { setup: ["docker pull lightseekorg/tokenspeed:latest"] }
          }
        ],
        verify: readiness
      },
      {
        id: "amd",
        platforms: ["mi355x"],
        topology: "4 GPUs",
        weights: "MXFP4",
        bin: "ts serve",
        model: "lightseekorg/Inkling-MXFP4",
        modelFlag: true,
        args: [
          "--attn-tp-size 4",
          "--moe-tp-size 4",
          "--max-model-len 81920",
          "--max-num-seqs 16",
          "--chunked-prefill-size 8192",
          "--disable-cuda-graph-padding",
          "--trust-remote-code",
          "--disable-kvstore",
          "--speculative-algorithm MTP"
        ],
        options: [
          {
            id: "docker",
            label: "Docker image",
            help: "Run in the published container instead of an existing environment.",
            default: "off",
            on: { setup: ["docker pull lightseekorg/tokenspeed-amd:latest"] }
          }
        ],
        verify: readiness
      }
    ]
  },
  {
    id: "inkling-2-small",
    family: "Inkling",
    name: "Inkling 2 Small",
    page: "inkling-2",
    variants: [
      {
        id: "nvidia",
        platforms: ["gb300"],
        topology: "4 GPUs",
        weights: "NVFP4 + MXFP8 experts",
        bin: "ts serve",
        env: ["TRITON_USE_SLP_VECTORIZER=1"],
        model: "thinkingmachines/Inkling-2-Small",
        args: [
          "--tp 4",
          "--ep-size 4",
          "--mm-encoder-tp-mode data",
          "--max-model-len 1048552",
          "--sampling-backend triton",
          "--kv-cache-dtype mxfp8",
          "--speculative-algorithm DSPARK"
        ],
        options: inkling2SmallOptions,
        verify: inkling2Verify,
        notes: [
          "The first start autotunes kernels for about 10 minutes; later starts reuse ~/.cache/tokenspeed/flashinfer-autotune."
        ]
      },
      {
        id: "amd",
        platforms: ["mi355x"],
        topology: "4 GPUs",
        weights: "NVFP4 + MXFP8 experts",
        bin: "ts serve",
        model: "thinkingmachines/Inkling-2-Small",
        args: [
          "--tp 4",
          "--ep-size 4",
          "--mm-encoder-tp-mode data",
          "--max-model-len 1048552",
          "--sampling-backend triton",
          "--attention-backend triton",
          "--drafter-attention-backend triton",
          "--mm-attention-backend triton_attn",
          "--speculative-algorithm DSPARK"
        ],
        options: inkling2SmallOptions,
        verify: inkling2Verify,
        notes: ["Validated on four MI350X GPUs."]
      }
    ]
  },
  {
    id: "inkling-2-mini",
    family: "Inkling",
    name: "Inkling 2 Mini",
    page: "inkling-2",
    variants: [
      {
        id: "amd",
        platforms: ["mi355x"],
        topology: "4 GPUs",
        weights: "NVFP4 + MXFP8 experts",
        bin: "ts serve",
        model: "thinkingmachines/Inkling-2-Mini",
        args: [
          "--tp 4",
          "--ep-size 4",
          "--mm-encoder-tp-mode data",
          "--max-model-len 262120",
          "--sampling-backend triton",
          "--attention-backend triton",
          "--drafter-attention-backend triton",
          "--mm-attention-backend triton_attn",
          "--speculative-algorithm DSPARK",
          "--decode-monokernel",
          "--cudagraph-capture-sizes 1 2 4 8 16 32 64"
        ],
        options: [
          {
            id: "share",
            label: "Share loop KV cache",
            help: "Passes of a core layer share its KV cache, so the cache does not grow with the pass count.",
            default: "off",
            on: { set: ["--inkling2-loop-share-cache"] }
          }
        ],
        verify: inkling2Verify,
        notes: ["Validated on four MI350X GPUs."]
      }
    ]
  },
  {
    id: "qwen3-8",
    family: "Qwen",
    name: "Qwen3.8-2.4T-A95B",
    page: "qwen3-8",
    pageOnly: true,
    variants: [
      {
        id: "tp16",
        platforms: ["gb200", "gb300"],
        topology: "2 {node} nodes × 8 GPUs",
        weights: "FP8 · TP16",
        nodes: 2,
        bin: "ts serve",
        model: "Qwen/Qwen3.8-2.4T-A95B",
        args: qwen38Args(["--attn-tp-size 16"]),
        verify: "curl --fail http://<node0-host>:8000/readiness",
        notes: ["TP16 gives lower TTFT and TPOT at batch sizes 1-2."]
      },
      {
        id: "deepep",
        platforms: ["gb200", "gb300"],
        topology: "2 {node} nodes × 8 GPUs",
        weights: "FP8 · TP8 DP2 EP16 (DeepEP)",
        nodes: 2,
        bin: "ts serve",
        model: "Qwen/Qwen3.8-2.4T-A95B",
        args: qwen38Args([
          "--attn-tp-size 8",
          "--data-parallel-size 2",
          "--ep-size 16",
          "--moe-backend deep_gemm",
          "--all2all-backend deepep",
          "--low-latency-max-num-tokens-per-gpu 64"
        ]),
        verify: "curl --fail http://<node0-host>:8000/readiness",
        notes: [
          "This layout pulls ahead from mid-sized batches upward.",
          "Size --low-latency-max-num-tokens-per-gpu to the real per-rank decode token bound; on RoCE, mirror the NCCL settings into the NVSHMEM_IB_* variables."
        ]
      }
    ]
  },
  {
    id: "qwen3-8-27b",
    family: "Qwen",
    name: "Qwen3.8-27B",
    page: "qwen3-8",
    pageOnly: true,
    variants: [
      {
        id: "nvidia",
        platforms: ["gb200", "gb300"],
        topology: "1 GPU",
        weights: "FP8",
        bin: "ts serve",
        model: "Qwen/Qwen3.8-27B-FP8",
        args: [
          "--served-model-name Qwen/Qwen3.8-27B-FP8",
          "--world-size 1",
          "--attention-backend trtllm",
          "--moe-backend flashinfer_trtllm",
          "--chunked-prefill-size 8192",
          "--max-model-len 262144",
          "--max-num-seqs 128",
          "--kv-cache-dtype fp8_e4m3",
          "--speculative-algorithm MTP",
          "--speculative-draft-model-path Qwen/Qwen3.8-27B-FP8"
        ],
        verify: readiness
      }
    ]
  },
  {
    id: "qwen3-8-flash-next",
    family: "Qwen",
    name: "Qwen3.8-Flash-Next",
    page: "qwen3-8-flash-next",
    variants: [
      {
        id: "nvidia",
        platforms: ["gb200", "vera-rubin"],
        topology: "4 GPUs",
        weights: "FP8",
        bin: "ts serve",
        model: "Qwen/Qwen3.8-Flash-Next-FP8",
        modelFlag: true,
        args: [
          "--trust-remote-code",
          "--tensor-parallel-size 4",
          "--quantization fp8",
          "--moe-backend flashinfer_trtllm",
          "--speculative-algorithm MTP"
        ],
        options: [
          {
            id: "ple",
            label: "PLE hot cache",
            help: "Caches recently read PLE table rows in HBM. Unsupported configurations fail at startup.",
            default: "off",
            on: { set: ["--enable-ple-hot-cache"] }
          },
          {
            id: "routing",
            label: "Fused MoE routing kernel",
            help: "Selects the fused routing kernel for this model's routes. Set it only for this model.",
            default: "off",
            platforms: ["vera-rubin"],
            on: { env: ["FLASHINFER_ROUTING_FORCE_BLOCK_PER_TOKEN=0"] }
          }
        ],
        verify: readiness
      },
      qwen38FlashNextNvidia,
      {
        id: "amd",
        platforms: ["mi355x"],
        topology: "1 GPU",
        weights: "Quark MXFP4",
        bin: "ts serve",
        env: ["TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH=auto", "TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB=2048"],
        model: "amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8",
        modelFlag: true,
        args: [
          "--trust-remote-code",
          "--tensor-parallel-size 1",
          "--quantization mxfp4",
          "--max-model-len 262144",
          "--max-num-seqs 6",
          "--max-cudagraph-capture-size 6",
          "--mamba-ssm-dtype bfloat16",
          "--kv-cache-dtype fp8_e4m3",
          "--gpu-memory-utilization 0.92",
          "--chunked-prefill-size 16384",
          "--max-prefill-tokens 16384",
          "--disable-cudagraph-memory-reserve",
          "--kvstore-size 200",
          "--kvstore-write-policy write_back",
          "--enable-state-checkpoint-in-forward",
          "--checkpoint-retention-requests 0",
          "--retraction-snapshot-host-gb 4",
          "--stream-interval 20",
          "--sampling-backend triton",
          "--speculative-algorithm MTP"
        ],
        options: [
          {
            id: "concurrency",
            label: "Agentic concurrency",
            help: "Requests beyond the running cap wait for their first token.",
            default: "20",
            choices: [
              {
                id: "1-8",
                label: "1-8, one running request",
                set: ["--max-num-seqs 1", "--max-cudagraph-capture-size 1", "--decode-monokernel"]
              },
              {
                id: "4-8",
                label: "4-8, two running requests",
                set: ["--max-num-seqs 2", "--max-cudagraph-capture-size 2", "--decode-monokernel"]
              },
              { id: "20", label: "20" },
              {
                id: "36",
                label: "36",
                set: [
                  "--max-num-seqs 12",
                  "--max-cudagraph-capture-size 12",
                  `--hf-overrides '{"ple_offload_embedding":true}'`
                ]
              },
              {
                id: "56",
                label: "56",
                set: [
                  "--max-num-seqs 35",
                  "--max-cudagraph-capture-size 35",
                  `--hf-overrides '{"ple_offload_embedding":true}'`
                ]
              },
              {
                id: "80",
                label: "80",
                set: [
                  "--max-num-seqs 72",
                  "--max-cudagraph-capture-size 72",
                  `--hf-overrides '{"ple_offload_embedding":true}'`
                ]
              },
              {
                id: "108",
                label: "108",
                set: [
                  "--max-num-seqs 104",
                  "--max-cudagraph-capture-size 104",
                  "--kvstore-size 300",
                  `--hf-overrides '{"ple_offload_embedding":true}'`
                ]
              }
            ]
          }
        ],
        verify: readiness,
        notes: [
          "Size --kvstore-size so that it, the 4 GB snapshot pool, and the offloaded PLE table fit in host memory per GPU."
        ]
      }
    ]
  },
  {
    id: "qwen4",
    family: "Qwen",
    name: "Qwen4-35B-A3B",
    page: "qwen4",
    variants: [
      {
        id: "nvidia-fp8",
        platforms: ["gb200", "gb300"],
        topology: "1 GPU",
        weights: "FP8",
        bin: "ts serve",
        model: "Qwen/Qwen4-35B-A3B-FP8",
        modelFlag: true,
        args: [
          "--trust-remote-code",
          "--tensor-parallel-size 1",
          "--quantization fp8",
          "--moe-backend flashinfer_trtllm",
          "--kv-cache-dtype nvfp4",
          "--speculative-algorithm MTP",
          "--reasoning-parser qwen3_thinking",
          "--tool-call-parser qwen_coder"
        ],
        verify: readiness
      },
      {
        id: "nvidia-bf16",
        platforms: ["gb200", "gb300"],
        topology: "1 GPU",
        weights: "BF16",
        bin: "ts serve",
        model: "Qwen/Qwen4-35B-A3B",
        modelFlag: true,
        args: [
          "--trust-remote-code",
          "--tensor-parallel-size 1",
          "--moe-backend flashinfer_cutlass",
          "--kv-cache-dtype nvfp4",
          "--speculative-algorithm MTP",
          "--reasoning-parser qwen3_thinking",
          "--tool-call-parser qwen_coder"
        ],
        verify: readiness
      },
      {
        id: "amd",
        platforms: ["mi355x"],
        topology: "1 GPU",
        weights: "Quark MXFP4",
        bin: "ts serve",
        model: "amd/Qwen3.8-Flash-Next-Quark-MXFP4",
        modelFlag: true,
        args: [
          "--trust-remote-code",
          "--tensor-parallel-size 1",
          "--quantization mxfp4",
          "--max-num-seqs 16",
          "--max-cudagraph-capture-size 16",
          "--mamba-ssm-dtype bfloat16",
          "--speculative-algorithm MTP",
          "--speculative-draft-lm-head-quantization fp8_weight_only",
          "--speculative-draft-moe-quantization mxfp4",
          "--reasoning-parser qwen3_thinking",
          "--tool-call-parser qwen_coder"
        ],
        verify: readiness
      }
    ]
  },
  {
    id: "gpt-oss-120b",
    family: "gpt-oss",
    name: "gpt-oss-120b",
    page: "gpt-oss",
    variants: [
      {
        id: "tp4",
        platforms: ["gb200", "gb300", "mi355x"],
        topology: "4 GPUs",
        weights: "MXFP4",
        bin: "ts serve",
        model: "openai/gpt-oss-120b",
        args: [
          "--served-model-name gpt-oss-120b",
          "--tensor-parallel-size 4",
          "--max-model-len 131072",
          "--kv-cache-dtype fp8",
          "--chunked-prefill-size 8192",
          "--max-num-seqs 256",
          "--reasoning-parser base"
        ],
        verify: readiness
      },
      {
        id: "amd-petit",
        platforms: ["mi355x"],
        topology: "8 GPUs",
        weights: "MXFP4 · Gluon Petit MegaMoE",
        bin: "ts serve",
        env: ["TORCH_NCCL_BLOCKING_WAIT=1"],
        model: "openai/gpt-oss-120b",
        args: [
          "--tensor-parallel-size 1",
          "--data-parallel-size 8",
          "--expert-parallel-size 8",
          "--dtype bfloat16",
          "--moe-backend gluon_petit",
          "--all2all-backend gluon_petit",
          "--chunked-prefill-size 1024",
          "--max-prefill-tokens 1024",
          "--disable-autotune",
          "--disable-kvstore"
        ],
        verify: readiness
      }
    ]
  },
  {
    id: "gpt-oss-20b",
    family: "gpt-oss",
    name: "gpt-oss-20b",
    page: "gpt-oss",
    variants: [
      {
        id: "tp1",
        platforms: ["gb200", "gb300", "mi355x"],
        topology: "1 GPU",
        weights: "MXFP4",
        bin: "ts serve",
        model: "openai/gpt-oss-20b",
        args: [
          "--served-model-name gpt-oss-20b",
          "--tensor-parallel-size 1",
          "--max-model-len 131072",
          "--chunked-prefill-size 8192",
          "--reasoning-parser base"
        ],
        verify: readiness
      }
    ]
  },
  {
    id: "muse-spark-open",
    family: "Muse Spark",
    name: "Muse Spark Open",
    page: "muse-spark-open",
    variants: [
      {
        id: "amd",
        platforms: ["mi355x"],
        topology: "8 GPUs",
        weights: "Quark MXFP4",
        bin: "ts serve",
        env: museSparkAmdEnv,
        model: "amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4",
        modelFlag: true,
        args: museSparkAmdArgs(
          ["--attn-tp-size 8", "--moe-tp-size 8"],
          [
            "--decode-monokernel",
            "--max-num-seqs 2",
            "--prefill-decode-interval 384",
            "--chunked-prefill-size 8192",
            "--disable-kvstore",
            "--kvstore-ratio 0.0",
            "--cudagraph-capture-sizes 1 2 3 4 5 6 8 12 16 32 64"
          ]
        ),
        options: [
          {
            id: "concurrency",
            label: "Agentic concurrency",
            help: "Smaller decode batches lower TPOT; queued prompts wait longer for their first token.",
            default: "2-16",
            choices: [
              { id: "1", label: "1", set: ["--max-num-seqs 1", "--prefill-decode-interval 0"] },
              { id: "2-16", label: "2, 4, 8, or 16" },
              { id: "6", label: "6", set: ["--max-num-seqs 1", "--stream-interval 50"] },
              { id: "10", label: "10", set: ["--stream-interval 40"] },
              {
                id: "28",
                label: "28",
                set: [
                  "--max-num-seqs 8",
                  "--prefill-decode-interval 256",
                  "--max-consecutive-prefill-rounds 1",
                  "--prefill-interval-min-decoding 5",
                  "--stream-interval 20"
                ]
              }
            ]
          }
        ],
        verify: readiness,
        notes: [museSparkSchedulerNote]
      },
      {
        id: "amd-4gpu",
        platforms: ["mi355x"],
        topology: "4 GPUs",
        weights: "Quark MXFP4, TP4 and EP4",
        bin: "ts serve",
        env: museSparkAmdEnv,
        model: "amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4",
        modelFlag: true,
        args: museSparkAmdArgs(
          ["--attn-tp-size 4", "--moe-tp-size 1", "--ep-size 4"],
          [
            "--max-num-seqs 13",
            "--prefill-decode-interval 96",
            "--max-consecutive-prefill-rounds 1",
            "--prefill-interval-min-decoding 7",
            "--enable-short-prefill-first",
            "--chunked-prefill-size 24576",
            "--max-prefill-tokens 24576",
            "--owned-attention-output all-to-all",
            "--dense-fp8-small-m qkv",
            "--kvstore-size 360",
            "--stream-interval 20",
            `--cudagraph-capture-sizes ${[...upTo(21), 24, 26, 28, 30, 32, 40, 48, 56].join(" ")}`
          ]
        ),
        options: [
          agenticConcurrency("28", [
            { id: "28", label: "28" },
            {
              id: "36",
              label: "36",
              set: [
                "--max-num-seqs 20",
                "--prefill-decode-interval 80",
                "--prefill-interval-min-decoding 6"
              ]
            },
            {
              id: "40",
              label: "40",
              set: [
                "--max-num-seqs 80",
                "--prefill-decode-interval 48",
                "--prefill-interval-min-decoding 2"
              ]
            }
          ])
        ],
        verify: readiness,
        notes: [museSparkSchedulerNote]
      },
      {
        id: "nvidia",
        platforms: ["gb300"],
        topology: "4 GPUs",
        weights: "NVFP4",
        bin: "ts serve",
        model: "meta-models/Muse-Spark-Open-816B-A42B-NVFP4",
        modelFlag: true,
        args: [
          "--served-model-name muse-spark",
          "--tp 4",
          "--ep-size 4",
          "--attention-backend trtllm",
          "--moe-backend flashinfer_trtllm",
          "--dtype bfloat16",
          "--max-model-len 65536",
          "--max-num-seqs 8",
          "--cudagraph-capture-sizes 1 2 4 8",
          "--max-cudagraph-capture-size 8",
          "--sampling-backend flashinfer"
        ],
        options: [
          {
            id: "fp8kv",
            label: "FP8 KV cache",
            help: "Halves the KV cache on the same decode path.",
            default: "off",
            on: { set: ["--kv-cache-dtype fp8_e4m3"] }
          }
        ],
        verify: readiness
      }
    ]
  },
  {
    id: "nemotron-3-super",
    family: "Nemotron",
    name: "Nemotron 3 Super",
    page: "nemotron-3-super",
    variants: [
      {
        id: "nvidia",
        platforms: ["gb200", "gb300"],
        topology: "1 GPU",
        weights: "NVFP4",
        bin: "ts serve",
        model: "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4",
        args: [
          "--trust-remote-code",
          "--kv-cache-dtype fp8",
          "--max-model-len 16384",
          "--world-size 1"
        ],
        options: [
          {
            id: "mtp",
            label: "MTP speculative decoding",
            help: "Uses the checkpoint's multi-token prediction head as the draft.",
            default: "off",
            on: {
              set: [
                "--speculative-algorithm MTP"
              ]
            }
          }
        ],
        verify: readiness
      }
    ]
  },
  {
    id: "beam",
    family: "Beam",
    name: "Beam",
    page: "beam",
    variants: [
      beamNvidiaTrays,
      beamNvidiaNode,
      {
        id: "amd",
        platforms: ["mi355x"],
        topology: "8 GPUs",
        weights: "FP8 or BF16",
        bin: "ts serve",
        model: "reflection/Beam-1.0-501B-A23B-FP8",
        modelFlag: true,
        args: [
          "--tensor-parallel-size 8",
          "--dtype bfloat16",
          "--kv-cache-dtype bfloat16",
          "--attention-backend mha",
          "--moe-backend gluon",
          "--sampling-backend deepinfer",
          "--grammar-backend xgrammar",
          "--disable-tf32",
          "--layer-boundary-norm unfused",
          "--max-model-len 262144",
          "--max-num-seqs 16",
          "--chunked-prefill-size 8192",
          "--prefill-graph-max-tokens 8192",
          "--max-cudagraph-capture-size 16",
          "--cudagraph-capture-sizes 1 2 4 8 16",
          "--gpu-memory-utilization 0.85",
          "--disable-kvstore",
          "--disable-prefix-caching",
          "--enable-mixed-batch",
          "--speculative-algorithm DFLASH",
          "--speculative-draft-model-path reflection/Beam-1.0-501B-A23B-DFlash2",
          "--drafter-attention-backend mha",
          "--speculative-num-steps 15",
          "--speculative-num-draft-tokens 16",
          "--host 127.0.0.1"
        ],
        options: [
          {
            id: "target",
            label: "Target checkpoint",
            default: "fp8",
            choices: [
              { id: "fp8", label: "FP8 (W8A8)" },
              {
                id: "bf16",
                label: "BF16",
                model: "reflection/Beam-1.0-501B-A23B",
                set: ["--moe-backend triton"]
              }
            ]
          },
          speculativeOff([
            "--speculative-algorithm",
            "--speculative-draft-model-path",
            "--speculative-draft-model-quantization",
            "--drafter-attention-backend",
            "--speculative-num-steps",
            "--speculative-num-draft-tokens"
          ])
        ],
        verify: "curl --fail http://127.0.0.1:8000/readiness",
        notes: [
          "The context and memory fraction are starting budgets; check the startup allocation for your checkpoint and request lengths."
        ]
      }
    ]
  }
];
