// Launch configurations for the model recipe command builder.
//
// The builder on each recipe page is the only place a launch command is
// written down; the page explains the configuration around it. `args` holds
// one flag per entry so options can replace or remove a flag.

/**
 * Hardware the builder offers, in display order. A model lists a platform
 * only when one of its configurations has a command for it; the builder
 * shows the others as unavailable.
 */
export const platforms = [
  { id: "gb200", label: "GB200", vendor: "NVIDIA", covers: "GB200 and B200 (SM100)" },
  { id: "gb300", label: "GB300", vendor: "NVIDIA", covers: "GB300 and B300 (SM103)" },
  { id: "vera-rubin", label: "Vera Rubin", vendor: "NVIDIA", covers: "Vera Rubin (SM107)" },
  { id: "mi355x", label: "MI355X", vendor: "AMD", covers: "MI355X and MI350X (gfx950)" }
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
  /** GPU count and node layout, such as "2 nodes × 4 GPUs". */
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

const kimiK25Args = (name: string) => [
  `--served-model-name ${name}`,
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
  "--tool-call-parser kimik2",
  "--host 0.0.0.0",
  "--port 8000"
];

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
  "--served-model-name kimi-k3.1",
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
  "--drafter-attention-backend mha",
  "--host 0.0.0.0",
  "--port 8000"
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
  "--speculative-num-steps 3",
  "--speculative-eagle-topk 1",
  "--speculative-num-draft-tokens 4",
  "--reasoning-parser qwen3_thinking",
  "--tool-call-parser qwen_coder",
  "--host 0.0.0.0",
  "--port 8000"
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
    "--ep-size 1",
    "--kv-cache-dtype fp8",
    "--max-model-len 1048576",
    "--chunked-prefill-size 8192",
    "--max-prefill-tokens 8192",
    "--gpu-memory-utilization 0.95",
    "--disable-kvstore",
    ...args,
    "--sampling-backend triton",
    "--draft-model-path-use-base",
    "--speculative-algorithm MTP",
    "--speculative-eagle-topk 1"
  ],
  options: [concurrency],
  verify: readiness,
  notes: [
    "Keep --sampling-backend triton: without it, AMD uses greedy sampling and ignores temperature, top_p, and top_k."
  ]
});

const glm53FlashMixed = (maxNumSeqs: number, sizes: number[], steps: number) => [
  ...decodeGraphs(maxNumSeqs, sizes),
  ...draftSteps(steps),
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
    "--ep-size 1",
    "--kv-cache-dtype fp8",
    "--max-model-len 1048576",
    "--chunked-prefill-size 8192",
    "--max-prefill-tokens 8192",
    "--gpu-memory-utilization 0.92",
    "--enable-state-checkpoint-in-forward",
    "--disable-kvstore",
    ...glm53FlashMixed(16, [1, 2, 4, 8, 12, 16], 5),
    "--sampling-backend triton",
    "--draft-model-path-use-base",
    "--speculative-algorithm MTP",
    "--speculative-eagle-topk 1"
  ],
  options: [
    agenticConcurrency("8", [
      {
        id: "1",
        label: "1",
        remove: ["--enable-mixed-batch"],
        set: [...decodeGraphs(2, [1, 2]), ...draftSteps(5)]
      },
      {
        id: "2",
        label: "2",
        remove: ["--enable-mixed-batch"],
        set: [...decodeGraphs(4, [1, 2, 4]), ...draftSteps(5)]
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
    bin: "tokenspeed serve",
    env: amdAgenticEnv,
    model: "moonshotai/Kimi-K3.1-Pro",
    args: [
      "--served-model-name kimi-k3.1",
      "--trust-remote-code",
      "--attn-tp-size 8",
      "--ep-size 1",
      "--kv-cache-dtype fp8",
      "--dsa-index-k-format mxfp4",
      "--language-model-only",
      "--max-model-len 1048560",
      "--chunked-prefill-size 8192",
      "--max-prefill-tokens 8192",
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
      "--speculative-eagle-topk 1",
      "--sampling-backend triton",
      "--enable-speculative-sampling",
      "--speculative-rejection-sample-method block",
      "--host 0.0.0.0",
      "--port 8000"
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
      ])
    ],
    verify: readiness,
    notes: [
      "--language-model-only serves text requests; remove it to load the vision encoder.",
      "The eight GPUs' --kvstore-size must fit the node's amdgpu GTT pool, about half of host memory."
    ]
  };
};

const kimiK31PdLayout = (id: string, role: string, choices: Choice[]): Option => ({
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

const kimiK31PdGateway = (prefillNodes: number, decodeNodes: number, extra: string[] = []) =>
  [
    "smg launch --pd-disaggregation --backend tokenspeed",
    ...upTo(prefillNodes).map((n) => `--prefill tcp://<gateway-host>:${31000 + n}`),
    ...upTo(decodeNodes).map((n) => `--decode tcp://<gateway-host>:${31100 + n}`),
    "--model-path moonshotai/Kimi-K3.1-Pro",
    "--tokenizer-path moonshotai/Kimi-K3.1-Pro",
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
    ...extra,
    "--host 0.0.0.0",
    "--port 8000"
  ].join(" \\\n  ");

// Prefill/decode disaggregation: the base command is a prefill node's. The
// Role option turns it into a decode node's or replaces it with the gateway's.
const kimiK31AmdPd: Variant = {
  id: "mi355x-pd",
  platforms: ["mi355x"],
  topology: "Prefill and decode nodes × 8 GPUs",
  weights: "DSpark draft, PD disaggregation",
  bin: "tokenspeed serve --headless",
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
    "--served-model-name kimi-k3.1",
    "--trust-remote-code",
    "--attn-tp-size 8",
    "--ep-size 1",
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
    "--speculative-eagle-topk 1",
    "--sampling-backend triton",
    "--enable-speculative-sampling",
    "--speculative-rejection-sample-method block",
    "--distributed-timeout-seconds 7200",
    "--disaggregation-mode prefill",
    "--disaggregation-bootstrap-port 8998",
    "--disaggregation-transfer-backend mooncake",
    "--disaggregation-ib-device <rdma-devices>",
    "--data-parallel-address <gateway-host>",
    "--data-parallel-rpc-port <worker-port>",
    "--zmq-engine-index 0"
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
            "--enable-state-checkpoint-in-forward",
            "--disaggregation-bootstrap-port"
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
    kimiK31PdLayout("gateway-layout", "gateway", [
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
    kimiK31PdLayout("layout", "prefill", [
      { id: "1p3d", label: "1 prefill + 3 decode, 24-48" },
      { id: "1p2d-c64", label: "1 prefill + 2 decode, 64", set: kimiK31PdPrefillBusy },
      {
        id: "2p3d-c264",
        label: "2 prefill + 3 decode, 264",
        set: [...kimiK31PdPrefillBusy, ...draftSteps(4)]
      }
    ]),
    kimiK31PdLayout("decode-layout", "decode", [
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
  "--init-expert-location trivial",
  "--moe-backend gluon",
  "--all2all-backend none",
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
  "--speculative-eagle-topk 1",
  "--speculative-num-draft-tokens 8",
  "--enable-speculative-sampling",
  "--enable-startup-requests",
  "--host 127.0.0.1",
  "--port 8000"
];

const museSparkAmdEnv = ["DEBUG_HIP_FORCE_GRAPH_QUEUES=1", "DEBUG_HIP_GRAPH_BATCH_SIZE=1"];

const museSparkSchedulerNote =
  "The prefill interval flags need a tokenspeed-scheduler release that includes them.";

export const recipes: Recipe[] = [
  {
    id: "deepseek-v4-1-flash",
    family: "DeepSeek",
    name: "DeepSeek V4.1-Flash",
    page: "deepseek-v4-1-flash",
    variants: [
      {
        id: "tp8",
        platforms: ["gb200", "gb300", "mi355x"],
        topology: "8 GPUs",
        weights: "MXFP4 MoE",
        bin: "tokenspeed serve",
        model: "deepseek-ai/DeepSeek-V4.1-Flash",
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
          "--disable-kvstore",
          "--host 0.0.0.0",
          "--port 8000"
        ],
        options: [
          {
            id: "ckpt",
            label: "Checkpoint",
            default: "release",
            choices: [
              { id: "release", label: "DeepSeek-V4.1-Flash" },
              {
                id: "ci",
                label: "DeepSeek-V4.1-Flash-1017 (CI)",
                model: "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                note: "Reproduces the validated B200, AMD, and GB300 CI configurations."
              }
            ]
          },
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
      }
    ]
  },
  {
    id: "glm-5-3",
    family: "GLM",
    name: "GLM 5.3",
    page: "glm-5-3",
    variants: [
      {
        id: "nvidia",
        platforms: ["gb200", "gb300"],
        topology: "8 GPUs",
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
          "--speculative-algorithm MTP",
          "--speculative-num-steps 3"
        ],
        verify: readiness
      },
      glm53Amd(
        "amd",
        8,
        [...decodeGraphs(8, [1, 2, 4, 8]), ...draftSteps(5)],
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
          "--comm-fusion-max-num-tokens 256",
          ...draftSteps(3)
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
    name: "GLM 5.3 Flash",
    page: "glm-5-3-flash",
    variants: [
      {
        id: "nvidia",
        platforms: ["gb200", "gb300"],
        topology: "8 GPUs",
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
          "--speculative-num-steps 2",
          "--speculative-num-draft-tokens 3"
        ],
        options: [multimodal],
        verify: readiness
      },
      glm53FlashAmd("amd", "Quark MXFP4", "amd/GLM-5.3-Flash-Quark-MXFP4", false),
      glm53FlashAmd("amd-fp8", "Base checkpoint (FP8)", "zai-org/GLM-5.3-Flash", true)
    ]
  },
  {
    id: "glm-5-2",
    family: "GLM",
    name: "GLM5 / GLM5.2",
    page: "glm5-glm5-2",
    variants: [
      {
        id: "nvidia",
        platforms: ["gb200", "gb300"],
        topology: "8 GPUs",
        weights: "FP8",
        bin: "tokenspeed serve",
        model: "zai-org/GLM-5.2-FP8",
        args: [
          "--served-model-name glm-5.2",
          "--trust-remote-code",
          "--tensor-parallel-size 8",
          "--enable-expert-parallel",
          "--moe-backend flashinfer_trtllm",
          "--kv-cache-dtype fp8",
          "--max-model-len 262144",
          "--chunked-prefill-size 8192",
          "--max-num-seqs 128",
          "--host 0.0.0.0",
          "--port 8000"
        ],
        verify: "curl --fail http://127.0.0.1:8000/v1/models",
        notes: ["The reasoning parser defaults to glm45; pass --reasoning-parser to override it."]
      }
    ]
  },
  {
    id: "kimi-k2-5",
    family: "Kimi",
    name: "Kimi K2.5",
    page: "kimi-k2-5-k2-6",
    variants: [
      {
        id: "nvidia",
        platforms: ["gb200", "gb300"],
        topology: "4 GPUs",
        weights: "NVFP4",
        bin: "tokenspeed serve",
        model: "nvidia/Kimi-K2.5-NVFP4",
        args: kimiK25Args("kimi-k2.5"),
        verify: readiness
      }
    ]
  },
  {
    id: "kimi-k2-6",
    family: "Kimi",
    name: "Kimi K2.6",
    page: "kimi-k2-5-k2-6",
    variants: [
      {
        id: "nvidia",
        platforms: ["gb200", "gb300"],
        topology: "4 GPUs",
        weights: "NVFP4",
        bin: "tokenspeed serve",
        model: "nvidia/Kimi-K2.6-NVFP4",
        args: kimiK25Args("kimi-k2.6"),
        options: [
          {
            id: "dflash",
            label: "DFlash draft",
            help: "Speculative decoding with a compatible DFlash draft model.",
            default: "off",
            on: {
              set: [
                "--attention-backend tokenspeed_mla",
                "--speculative-algorithm DFLASH",
                "--speculative-draft-model-path /path/to/kimi-k2.6-dflash",
                "--speculative-num-draft-tokens 8",
                "--speculative-num-steps 7",
                "--drafter-attention-backend fa4"
              ]
            }
          }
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
        topology: "8 GPUs",
        weights: "Base checkpoint",
        bin: "tokenspeed serve",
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
          "--disable-kvstore",
          "--host 0.0.0.0",
          "--port 8000"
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
        bin: "tokenspeed serve",
        model: "moonshotai/Kimi-K3",
        args: [
          "--served-model-name kimi-k3",
          "--trust-remote-code",
          "--max-model-len 65536",
          "--kv-cache-dtype fp8",
          "--tensor-parallel-size 8",
          "--ep-size 1",
          "--mm-encoder-tp-mode data",
          "--speculative-algorithm EAGLE3",
          "--speculative-draft-model-path lightseekorg/kimi-k3-eagle3-mla",
          "--speculative-num-steps 3",
          "--speculative-num-draft-tokens 4",
          "--speculative-eagle-topk 1",
          "--speculative-draft-model-quantization unquant",
          "--eagle3-layers-to-capture 2,46,90",
          "--attention-backend gluon",
          "--drafter-attention-backend gluon",
          "--moe-backend auto",
          "--max-num-seqs 16",
          "--chunked-prefill-size 8192",
          "--max-prefill-tokens 8192",
          "--max-cudagraph-capture-size 16",
          "--cudagraph-capture-sizes 1 2 4 8 16",
          "--disable-prefill-graph",
          "--gpu-memory-utilization 0.92",
          "--disable-kvstore",
          "--host 0.0.0.0",
          "--port 8000"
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
        bin: "tokenspeed serve",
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
          "--moe-backend auto",
          "--max-num-seqs 32",
          "--disable-kvstore",
          "--host 0.0.0.0",
          "--port 8000"
        ],
        verify: kimiK3Verify("kimi-k3")
      },
      {
        id: "amd-petit",
        platforms: ["mi355x"],
        topology: "8 GPUs",
        weights: "Gluon Petit MegaMoE",
        bin: "tokenspeed serve",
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
        topology: "8 GPUs",
        weights: "DSpark draft",
        bin: "tokenspeed serve",
        setup: ["pip install flash-linear-attention"],
        model: "moonshotai/Kimi-K3.1-Pro",
        args: kimiK31NvidiaArgs,
        options: [kimiK31DsparkOff],
        verify: readiness
      },
      {
        id: "nvidia-2node",
        platforms: ["gb200", "gb300"],
        topology: "2 nodes × 4 GPUs",
        weights: "DSpark draft",
        nodes: 2,
        bin: "tokenspeed serve",
        setup: ["pip install flash-linear-attention"],
        model: "moonshotai/Kimi-K3.1-Pro",
        args: [
          ...kimiK31NvidiaArgs.slice(0, -2),
          ...kimiK31MultiNodeArgs,
          ...kimiK31NvidiaArgs.slice(-2)
        ],
        options: [kimiK31DsparkOff],
        verify: readiness
      },
      {
        id: "vera-rubin-2node",
        platforms: ["vera-rubin"],
        topology: "2 nodes × 4 GPUs",
        weights: "DSpark draft",
        nodes: 2,
        bin: "tokenspeed serve",
        setup: ["pip install flash-linear-attention"],
        model: "moonshotai/Kimi-K3.1-Pro",
        args: [
          ...kimiK31NvidiaArgs.slice(0, -2),
          "--kv-parallel-size 8",
          "--decode-context-parallel-size 8",
          "--cudagraph-capture-sizes 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 24 32 40 48 56 64",
          ...kimiK31MultiNodeArgs,
          ...kimiK31NvidiaArgs.slice(-2)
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
      kimiK31Amd(false),
      kimiK31Amd(true),
      kimiK31AmdPd
    ]
  },
  {
    id: "minimax-m3",
    family: "MiniMax",
    name: "MiniMax M3",
    page: "minimax-m3",
    variants: [
      {
        id: "nvidia",
        platforms: ["gb200", "gb300"],
        topology: "4 GPUs",
        weights: "NVFP4",
        bin: "tokenspeed serve",
        model: "nvidia/MiniMax-M3-NVFP4",
        args: [
          "--tensor-parallel-size 4",
          "--max-model-len 81920",
          "--max-num-seqs 16",
          "--max-prefill-tokens 8192",
          "--chunked-prefill-size 8192",
          "--disable-cuda-graph-padding",
          "--attention-backend trtllm",
          "--kv-cache-dtype fp8",
          "--moe-backend flashinfer_trtllm",
          "--speculative-algorithm EAGLE3",
          "--speculative-draft-model-path Inferact/MiniMax-M3-EAGLE3",
          "--speculative-num-steps 3",
          "--speculative-eagle-topk 1",
          "--speculative-num-draft-tokens 4",
          "--disable-kvstore",
          "--trust-remote-code",
          "--host 0.0.0.0",
          "--port 8000"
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
    name: "MiniMax M3.1",
    page: "minimax-m3-1",
    variants: [
      {
        id: "nvidia",
        platforms: ["gb200", "gb300"],
        topology: "4 GPUs",
        weights: "MXFP8 + NVFP4 experts",
        bin: "tokenspeed serve",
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
          "--speculative-eagle-topk 1",
          "--speculative-num-draft-tokens 8",
          "--trust-remote-code",
          "--host 0.0.0.0",
          "--port 8000"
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
          "--max-prefill-tokens 8192",
          "--chunked-prefill-size 8192",
          "--disable-cuda-graph-padding",
          "--trust-remote-code",
          "--attention-backend fa4",
          "--moe-backend flashinfer_trtllm",
          "--enable-prefix-caching",
          "--disable-kvstore",
          "--speculative-algorithm MTP",
          "--speculative-num-steps 3",
          "--speculative-eagle-topk 1",
          "--speculative-num-draft-tokens 4"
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
          "--max-prefill-tokens 8192",
          "--chunked-prefill-size 8192",
          "--disable-cuda-graph-padding",
          "--trust-remote-code",
          "--enable-prefix-caching",
          "--disable-kvstore",
          "--speculative-algorithm MTP",
          "--speculative-num-steps 3",
          "--speculative-eagle-topk 1",
          "--speculative-num-draft-tokens 4"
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
    variants: [
      {
        id: "tp16",
        platforms: ["gb200", "gb300"],
        topology: "2 nodes × 8 GPUs",
        weights: "FP8 · TP16",
        nodes: 2,
        bin: "tokenspeed serve",
        model: "Qwen/Qwen3.8-2.4T-A95B",
        args: qwen38Args(["--attn-tp-size 16", "--moe-backend auto"]),
        verify: "curl --fail http://<node0-host>:8000/readiness",
        notes: ["TP16 gives lower TTFT and TPOT at batch sizes 1-2."]
      },
      {
        id: "deepep",
        platforms: ["gb200", "gb300"],
        topology: "2 nodes × 8 GPUs",
        weights: "FP8 · TP8 DP2 EP16 (DeepEP)",
        nodes: 2,
        bin: "tokenspeed serve",
        model: "Qwen/Qwen3.8-2.4T-A95B",
        args: qwen38Args([
          "--attn-tp-size 8",
          "--data-parallel-size 2",
          "--ep-size 16",
          "--moe-backend deep_gemm",
          "--all2all-backend deepep",
          "--deepep-mode auto",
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
    variants: [
      {
        id: "nvidia",
        platforms: ["gb200", "gb300"],
        topology: "1 GPU",
        weights: "FP8",
        bin: "tokenspeed serve",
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
          "--speculative-draft-model-path Qwen/Qwen3.8-27B-FP8",
          "--speculative-num-steps 3"
        ],
        verify: readiness
      }
    ]
  },
  {
    id: "qwen3-8-flash-next",
    family: "Qwen",
    name: "Qwen3.8 Flash Next",
    page: "qwen3-8-flash-next",
    variants: [
      {
        id: "nvidia",
        platforms: ["gb200", "gb300", "vera-rubin"],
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
          "--speculative-algorithm MTP",
          "--speculative-num-steps 3"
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
          "--kvstore-io-backend kernel",
          "--kvstore-write-policy write_back",
          "--enable-state-checkpoint-in-forward",
          "--checkpoint-retention-requests 0",
          "--retraction-snapshot-host-gb 4",
          "--stream-interval 20",
          "--sampling-backend triton",
          "--speculative-algorithm MTP",
          "--speculative-num-steps 3",
          "--speculative-eagle-topk 1",
          "--speculative-num-draft-tokens 4"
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
          "--speculative-num-steps 3"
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
          "--speculative-num-steps 3"
        ],
        verify: readiness
      },
      {
        id: "amd",
        platforms: ["mi355x"],
        topology: "1 GPU",
        weights: "Quark MXFP4",
        bin: "ts serve",
        model: "/path/to/Qwen4-35B-A3B-Quark-MXFP4",
        modelFlag: true,
        args: [
          "--trust-remote-code",
          "--tensor-parallel-size 1",
          "--quantization mxfp4",
          "--max-num-seqs 16",
          "--max-cudagraph-capture-size 16",
          "--mamba-ssm-dtype bfloat16",
          "--speculative-algorithm MTP",
          "--speculative-num-steps 3",
          "--speculative-eagle-topk 1",
          "--speculative-num-draft-tokens 4",
          "--speculative-draft-lm-head-quantization fp8_weight_only",
          "--speculative-draft-moe-quantization mxfp4"
        ],
        verify: readiness,
        notes: [
          "Quantize the routed and shared experts to MXFP4 with AMD Quark first; keep the rest, including the MTP layer, in BF16."
        ]
      }
    ]
  },
  {
    id: "qwen3-30b-a3b",
    family: "Qwen",
    name: "Qwen3 30B-A3B",
    page: "qwen3",
    variants: [
      {
        id: "nvidia",
        platforms: ["gb200", "gb300"],
        topology: "2 GPUs",
        weights: "BF16",
        bin: "tokenspeed serve",
        model: "Qwen/Qwen3-30B-A3B",
        args: [
          "--served-model-name qwen3-30b-a3b",
          "--tensor-parallel-size 2",
          "--enable-expert-parallel",
          "--moe-backend flashinfer_cutlass",
          "--max-model-len 40960",
          "--reasoning-parser qwen3",
          "--host 0.0.0.0",
          "--port 8000"
        ],
        verify: readiness
      }
    ]
  },
  {
    id: "gpt-oss-120b",
    family: "GPT-OSS",
    name: "GPT-OSS 120B",
    page: "gpt-oss",
    variants: [
      {
        id: "tp4",
        platforms: ["gb200", "gb300", "mi355x"],
        topology: "4 GPUs",
        weights: "MXFP4",
        bin: "tokenspeed serve",
        model: "openai/gpt-oss-120b",
        args: [
          "--served-model-name gpt-oss-120b",
          "--tensor-parallel-size 4",
          "--max-model-len 131072",
          "--kv-cache-dtype fp8",
          "--chunked-prefill-size 8192",
          "--max-num-seqs 256",
          "--reasoning-parser base",
          "--host 0.0.0.0",
          "--port 8000"
        ],
        verify: readiness
      },
      {
        id: "amd-petit",
        platforms: ["mi355x"],
        topology: "8 GPUs",
        weights: "MXFP4 · Gluon Petit MegaMoE",
        bin: "tokenspeed serve",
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
    family: "GPT-OSS",
    name: "GPT-OSS 20B",
    page: "gpt-oss",
    variants: [
      {
        id: "tp1",
        platforms: ["gb200", "gb300", "mi355x"],
        topology: "1 GPU",
        weights: "MXFP4",
        bin: "tokenspeed serve",
        model: "openai/gpt-oss-20b",
        args: [
          "--served-model-name gpt-oss-20b",
          "--tensor-parallel-size 1",
          "--max-model-len 131072",
          "--chunked-prefill-size 8192",
          "--reasoning-parser base",
          "--host 0.0.0.0",
          "--port 8000"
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
          ["--attn-tp-size 8", "--moe-tp-size 8", "--ep-size 1"],
          [
            "--decode-monokernel",
            "--max-num-seqs 2",
            "--prefill-decode-interval 384",
            "--chunked-prefill-size 8192",
            "--max-prefill-tokens 8192",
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
    name: "Nemotron-3 Super",
    page: "nemotron-3-super",
    variants: [
      {
        id: "nvidia",
        platforms: ["gb200", "gb300"],
        topology: "1 GPU",
        weights: "NVFP4",
        bin: "tokenspeed serve",
        model: "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4",
        args: [
          "--trust-remote-code",
          "--kv-cache-dtype fp8",
          "--max-model-len 16384",
          "--world-size 1",
          "--host 0.0.0.0",
          "--port 8000"
        ],
        options: [
          {
            id: "mtp",
            label: "MTP speculative decoding",
            help: "Uses the checkpoint's multi-token prediction head as the draft.",
            default: "off",
            on: {
              set: [
                "--speculative-algorithm MTP",
                "--speculative-num-steps 3",
                "--speculative-num-draft-tokens 4"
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
      {
        id: "nvidia",
        platforms: ["gb200", "gb300"],
        topology: "2 nodes × 4 GPUs",
        weights: "BF16, FP8, or NVFP4",
        nodes: 2,
        bin: "ts serve",
        model: "<beam-checkpoint-dir>",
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
          "--speculative-draft-model-path <drafter-checkpoint-dir>",
          "--drafter-attention-backend trtllm",
          "--served-model-name reflection/Beam-1.0-501B-A23B-NVFP4",
          "--host 0.0.0.0",
          "--port 8000"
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
      },
      {
        id: "amd",
        platforms: ["mi355x"],
        topology: "8 GPUs",
        weights: "FP8 or BF16",
        bin: "ts serve",
        model: "<beam-fp8-checkpoint-dir>",
        modelFlag: true,
        args: [
          "--tensor-parallel-size 8",
          "--ep-size 1",
          "--dtype bfloat16",
          "--kv-cache-dtype bfloat16",
          "--attention-backend mha",
          "--moe-backend gluon",
          "--all2all-backend none",
          "--sampling-backend triton_full",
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
          "--speculative-draft-model-path <beam-dflash2-checkpoint-dir>",
          "--speculative-draft-model-quantization unquant",
          "--drafter-attention-backend mha",
          "--speculative-num-steps 15",
          "--speculative-num-draft-tokens 16",
          "--host 127.0.0.1",
          "--port 8000"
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
                model: "<beam-bf16-checkpoint-dir>",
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
