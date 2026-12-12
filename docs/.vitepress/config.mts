import { defineConfig } from "vitepress";

export default defineConfig({
  lang: "en-US",
  title: "TokenSpeed",
  description: "TokenSpeed is a speed-of-light LLM inference engine.",
  base: "/tokenspeed/",
  srcDir: ".",
  cleanUrls: true,
  lastUpdated: true,
  markdown: {
    theme: {
      light: "github-light",
      dark: "github-dark-dimmed"
    }
  },
  head: [
    [
      "link",
      {
        rel: "icon",
        type: "image/svg+xml",
        href: "/tokenspeed/brand/ts-monogram.svg"
      }
    ],
    [
      "link",
      {
        rel: "preload",
        href: "/tokenspeed/fonts/inter-latin.woff2",
        as: "font",
        type: "font/woff2",
        crossorigin: "anonymous"
      }
    ],
    ["meta", { name: "theme-color", content: "#ffffff" }],
    ["meta", { property: "og:title", content: "TokenSpeed Docs" }],
    [
      "meta",
      {
        property: "og:description",
        content:
          "Guides and reference for running TokenSpeed, configuring the server, and operating multi-GPU inference."
      }
    ]
  ],
  themeConfig: {
    logo: {
      light: "/brand/ts-monogram.svg",
      dark: "/brand/ts-monogram.svg",
      alt: "TokenSpeed"
    },
    siteTitle: "TokenSpeed",
    nav: [
      { text: "Home", link: "/" },
      { text: "Get started", link: "/guides/getting-started" },
      { text: "Model recipes", link: "/recipes/models" },
      { text: "Configuration", link: "/configuration/server" },
      { text: "Parallelism and serving", link: "/serving/parallelism" },
      { text: "GitHub", link: "https://github.com/lightseekorg/tokenspeed" }
    ],
    sidebar: [
      {
        text: "Get started",
        items: [
          { text: "Documentation home", link: "/" },
          { text: "Getting started", link: "/guides/getting-started" },
          { text: "Launching a server", link: "/guides/launching" },
          {
            text: "Install on Hopper with CUDA 12.9",
            link: "/guides/hopper-cu129"
          }
        ]
      },
      {
        text: "Model recipes",
        collapsed: true,
        items: [
          { text: "Model recipes", link: "/recipes/models" },
          { text: "Amazon Ergo", link: "/recipes/ergo" },
          { text: "Beam", link: "/recipes/beam" },
          {
            text: "DeepSeek V4.1-Flash",
            link: "/recipes/deepseek-v4-1-flash"
          },
          {
            text: "Adaptive DSpark verification for DeepSeek V4.1",
            link: "/guides/dsv41-adaptive-dspark"
          },
          { text: "GLM 5.3", link: "/recipes/glm-5-3" },
          { text: "GLM 5.3 Flash", link: "/recipes/glm-5-3-flash" },
          { text: "GLM5 / GLM5.2", link: "/recipes/glm5-glm5-2" },
          { text: "GPT-OSS 20B / 120B", link: "/recipes/gpt-oss" },
          { text: "Inkling", link: "/recipes/inkling" },
          { text: "Inkling 2", link: "/recipes/inkling-2" },
          {
            text: "Kimi K2.5 / K2.6",
            link: "/recipes/kimi-k2-5-k2-6"
          },
          { text: "Kimi K3", link: "/recipes/kimi-k3" },
          {
            text: "Kimi K3 on Hopper with PD, DeepEP, and DSpark",
            link: "/guides/kimi-k3-hopper-pd"
          },
          { text: "Kimi K3.1 Pro", link: "/recipes/kimi-k3-1-pro" },
          { text: "MiniMax M3", link: "/recipes/minimax-m3" },
          { text: "MiniMax M3.1", link: "/recipes/minimax-m3-1" },
          { text: "Muse Spark Open", link: "/recipes/muse-spark-open" },
          {
            text: "Nemotron-3 Super",
            link: "/recipes/nemotron-3-super"
          },
          {
            text: "Qwen3 dense / Qwen3 30B-A3B",
            link: "/recipes/qwen3"
          },
          { text: "Qwen3.8", link: "/recipes/qwen3-8" },
          {
            text: "Qwen3.8 Flash Next",
            link: "/recipes/qwen3-8-flash-next"
          },
          { text: "Qwen4", link: "/recipes/qwen4" }
        ]
      },
      {
        text: "Configuration",
        collapsed: true,
        items: [
          { text: "Server parameters", link: "/configuration/server" },
          {
            text: "Compatible parameters",
            link: "/configuration/compatible-parameters"
          },
          { text: "Model loading", link: "/configuration/model-loading" },
          {
            text: "Precision and quantization",
            link: "/configuration/precision"
          },
          { text: "Backend selection", link: "/configuration/backends" },
          {
            text: "Scheduler and memory",
            link: "/configuration/scheduler-memory"
          },
          { text: "KV cache tiers", link: "/configuration/cache-tiers" },
          {
            text: "Sparse KV offloading",
            link: "/configuration/kv-offloading"
          },
          { text: "Parallelism", link: "/configuration/parallelism" },
          { text: "PD transport", link: "/configuration/pd-transport" },
          {
            text: "Speculative decoding",
            link: "/configuration/speculative-decoding"
          },
          {
            text: "Reasoning and tool calling",
            link: "/configuration/reasoning-tools"
          },
          { text: "Runtime knobs", link: "/configuration/runtime" },
          { text: "Weight updates", link: "/configuration/weight-updates" },
          { text: "Observability", link: "/configuration/observability" },
          {
            text: "Plugin server arguments",
            link: "/configuration/plugins"
          },
          { text: "API surface", link: "/configuration/api" },
          { text: "Numerics", link: "/configuration/numerics" }
        ]
      },
      {
        text: "Parallelism and serving",
        items: [
          { text: "Parallelism", link: "/serving/parallelism" },
          {
            text: "Parallelism topics",
            collapsed: true,
            items: [
              {
                text: "Start with tensor parallelism",
                link: "/serving/parallelism/quick-start"
              },
              {
                text: "Configure MoE deployments",
                link: "/serving/parallelism/moe"
              },
              {
                text: "Configure KV parallelism",
                link: "/serving/parallelism/kv-parallelism"
              },
              {
                text: "Configure split parallelism",
                link: "/serving/parallelism/split-parallelism"
              },
              {
                text: "Configure query context parallelism on the prefill role",
                link: "/serving/parallelism/query-context-parallelism"
              },
              {
                text: "Deploy parallelism across multiple nodes",
                link: "/serving/parallelism/multi-node"
              },
              {
                text: "Balance MoE expert placement",
                link: "/serving/parallelism/expert-placement"
              },
              {
                text: "Store expert weights across prefill workers",
                link: "/serving/parallelism/expert-weight-sharing"
              },
              {
                text: "Emulate rank 0 on one GPU",
                link: "/serving/parallelism/emulation"
              },
              {
                text: "Plugin registration at startup",
                link: "/serving/parallelism/startup-plugins"
              },
              {
                text: "Validate a parallel deployment",
                link: "/serving/parallelism/validation"
              },
              {
                text: "Parallelism runtime notes",
                link: "/serving/parallelism/runtime-notes"
              }
            ]
          },
          {
            text: "Serving guides",
            collapsed: true,
            items: [
              {
                text: "Disaggregated serving",
                link: "/serving/disaggregation"
              },
              {
                text: "Weight memory policies",
                link: "/serving/weight-memory"
              },
              {
                text: "Ascend ACL graph memory saver",
                link: "/serving/ascend-memory-saver"
              },
              {
                text: "Configure Ascend worker CPU affinity",
                link: "/serving/ascend-cpu-affinity"
              }
            ]
          }
        ]
      },
      {
        text: "Advanced guides",
        collapsed: true,
        items: [
          {
            text: "Measure startup timing",
            link: "/guides/startup-timing"
          },
          {
            text: "Reload the forward pass during development",
            link: "/guides/forward-reload"
          },
          {
            text: "Sampling probability calibration",
            link: "/guides/sampling-calibration"
          },
          {
            text: "FP8 block storage with BF16 computation",
            link: "/w8a16-fp8-block"
          }
        ]
      },
      {
        text: "Operations",
        collapsed: true,
        items: [
          { text: "Biweekly releases", link: "/guides/weekly-release" },
          {
            text: "L3 release validation and rollback",
            link: "/operations/l3-release-validation"
          },
          {
            text: "Native Mooncake L3 serving validation",
            link: "/operations/native-l3-validation"
          },
          {
            text: "Ascend NPU ARM operator CI",
            link: "/npu-operator-ci"
          },
          { text: "Metric output plugins", link: "/metrics-plugins" }
        ]
      },
      {
        text: "Architecture and decisions",
        collapsed: true,
        items: [
          {
            text: "Design notes",
            collapsed: true,
            items: [
              {
                text: "Event loop design",
                link: "/design/event-loop"
              },
              {
                text: "Cache concepts",
                link: "/design/cache-concepts"
              },
              {
                text: "Scheduler design",
                link: "/design/scheduler"
              },
              {
                text: "Unified decode path",
                link: "/design/unified_path"
              }
            ]
          },
          {
            text: "RFCs and decision history",
            collapsed: true,
            items: [
              {
                text: "RFC 0002: Rust control plane",
                link: "/rfcs/0002-rust-control-plane"
              },
              {
                text: "RFC 0003: Forward reload",
                link: "/rfcs/0003-forward-reload"
              },
              {
                text: "RFC 0004: Peer prefix sharing",
                link: "/rfcs/0004-peer-prefix-sharing"
              },
              {
                text: "RFC 0005: Runtime PD roles",
                link: "/rfcs/0005-runtime-pd-roles"
              },
              {
                text: "RFC 0006: Disk tier",
                link: "/rfcs/0006-disk-tier"
              },
              {
                text: "RFC 0007: Dependency-aware hybrid cache management",
                link: "/rfcs/0007-dependency-aware-hybrid-cache-management"
              }
            ]
          }
        ]
      }
    ],
    search: {
      provider: "local"
    },
    editLink: {
      pattern:
        "https://github.com/lightseekorg/tokenspeed/edit/main/docs/:path",
      text: "Edit this page on GitHub"
    },
    footer: {
      message: "TokenSpeed documentation",
      copyright: "Copyright © lightseekorg"
    },
    socialLinks: [
      { icon: "github", link: "https://github.com/lightseekorg/tokenspeed" }
    ],
    outline: [2, 3],
    outlineTitle: "On this page",
    docFooter: {
      prev: "Previous page",
      next: "Next page"
    }
  }
});
