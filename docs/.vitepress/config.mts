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
      dark: "github-dark"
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
        href: "/tokenspeed/fonts/mona-sans-vf.woff2",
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
          {
            text: "Get started with TokenSpeed",
            link: "/guides/getting-started"
          },
          { text: "Launch a server", link: "/guides/launching" },
          {
            text: "Install on Hopper with CUDA 12.9",
            link: "/guides/hopper-cu129"
          }
        ]
      },
      {
        text: "Model recipes",
        items: [
          { text: "Model recipes", link: "/recipes/models" },
          { text: "Amazon Ergo", link: "/recipes/ergo" },
          { text: "Beam", link: "/recipes/beam" },
          {
            text: "DeepSeek-V4.1-Flash",
            link: "/recipes/deepseek-v4-1-flash"
          },
          { text: "GLM-5.3", link: "/recipes/glm-5-3" },
          { text: "GLM-5.3-Flash", link: "/recipes/glm-5-3-flash" },
          { text: "GLM-5.4", link: "/recipes/glm-5-4" },
          { text: "gpt-oss-20b and gpt-oss-120b", link: "/recipes/gpt-oss" },
          { text: "Inkling", link: "/recipes/inkling" },
          { text: "Inkling 2", link: "/recipes/inkling-2" },
          {
            text: "Kimi K2.5, K2.6, and K2.7 Code",
            link: "/recipes/kimi-k2-5-k2-6"
          },
          { text: "Kimi K3", link: "/recipes/kimi-k3" },
          { text: "Kimi K3.1 Pro", link: "/recipes/kimi-k3-1-pro" },
          { text: "MiniMax-M3", link: "/recipes/minimax-m3" },
          { text: "MiniMax-M3.1-Flash", link: "/recipes/minimax-m3-1" },
          { text: "Muse Spark Open", link: "/recipes/muse-spark-open" },
          {
            text: "Nemotron 3 Super",
            link: "/recipes/nemotron-3-super"
          },
          { text: "Qwen3.8", link: "/recipes/qwen3-8" },
          {
            text: "Qwen3.8-Flash-Next",
            link: "/recipes/qwen3-8-flash-next"
          },
          { text: "Qwen4", link: "/recipes/qwen4" }
        ]
      },
      {
        text: "Configuration",
        items: [
          { text: "Server parameters", link: "/configuration/server" },
          {
            text: "Compatible parameters",
            link: "/configuration/compatible-parameters"
          },
          {
            text: "Model and precision",
            collapsed: true,
            items: [
              { text: "Model loading", link: "/configuration/model-loading" },
              { text: "Precision and quantization", link: "/configuration/precision" },
              {
                text: "FP8 block storage with BF16 computation",
                link: "/configuration/w8a16-fp8-block"
              },
              { text: "Numerics", link: "/configuration/numerics" }
            ]
          },
          {
            text: "Execution and parallelism",
            collapsed: true,
            items: [
              { text: "Backend selection", link: "/configuration/backends" },
              { text: "Parallelism parameters", link: "/configuration/parallelism" },
              { text: "PD transport", link: "/configuration/pd-transport" },
              { text: "Speculative decoding", link: "/configuration/speculative-decoding" }
            ]
          },
          {
            text: "Memory and KV cache",
            collapsed: true,
            items: [
              { text: "Scheduler and memory", link: "/configuration/scheduler-memory" },
              { text: "Runtime knobs", link: "/configuration/runtime" },
              { text: "KV cache tiers", link: "/configuration/cache-tiers" },
              { text: "Sparse KV offloading", link: "/configuration/kv-offloading" }
            ]
          },
          {
            text: "API and operations",
            collapsed: true,
            items: [
              { text: "API surface", link: "/configuration/api" },
              {
                text: "Reasoning and tool calling",
                link: "/configuration/reasoning-tools"
              },
              { text: "Weight updates", link: "/configuration/weight-updates" },
              { text: "Observability", link: "/configuration/observability" },
              { text: "Plugin server arguments", link: "/configuration/plugins" }
            ]
          }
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
                text: "Validate a parallel deployment",
                link: "/serving/parallelism/validation"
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
                text: "Use Ascend ACL Graph Memory Saver",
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
        text: "Develop and extend",
        items: [
          { text: "Reload the forward pass during development", link: "/guides/forward-reload" },
          { text: "Measure startup timing", link: "/guides/startup-timing" },
          { text: "Calibrate sampling probabilities", link: "/guides/sampling-calibration" },
          { text: "Metric output plugins", link: "/guides/metrics-plugins" }
        ]
      },
      {
        text: "Operations",
        items: [
          { text: "Publish and recover releases", link: "/operations/component-release" },
          {
            text: "Troubleshoot Host memory",
            link: "/operations/host-memory-troubleshooting"
          },
          { text: "L3 release validation and rollback", link: "/operations/l3-release-validation" },
          { text: "Ascend NPU ARM operator CI", link: "/operations/npu-operator-ci" }
        ]
      },
      {
        text: "Architecture and decisions",
        items: [
          {
            text: "Scheduling and cache",
            collapsed: true,
            items: [
              { text: "Event loop", link: "/design/event-loop" },
              { text: "Scheduler", link: "/design/scheduler" },
              { text: "Cache concepts", link: "/design/cache-concepts" },
              { text: "Asynchronous global L3 cache", link: "/design/async-l3-cache" },
              { text: "Prefill delay", link: "/design/prefill-delay" },
              { text: "Cache observations", link: "/design/cache-observations" }
            ]
          },
          {
            text: "Execution path",
            collapsed: true,
            items: [
              { text: "Unified decode path", link: "/design/unified_path" },
              { text: "Attention prologue", link: "/design/attention-prologue" },
              { text: "Decode monokernels", link: "/design/monokernel" },
              { text: "Prefill row junctions", link: "/design/row-junction" },
              { text: "KDA prefill CUDA graphs", link: "/design/kda-prefill-subgraphs" },
              { text: "Draft-tree speculation", link: "/design/tree-speculation" },
              { text: "Adaptive verification", link: "/design/adaptive-verify" },
              {
                text: "Adaptive DFlash framework on Ascend",
                link: "/design/npu-adaptive-verify"
              },
              { text: "Full-vocabulary binary output", link: "/design/full-vocabulary-output" }
            ]
          },
          {
            text: "Numerics and weights",
            collapsed: true,
            items: [
              { text: "Numerics envelopes", link: "/design/numerics" },
              { text: "FlatQuant W4A4", link: "/design/w4a4" },
              { text: "Distributed immutable expert weights", link: "/design/distributed-weights" },
              {
                text: "Ascend ACL Graph Memory Saver design",
                link: "/design/ascend-acl-graph-memory-saver"
              }
            ]
          },
          {
            text: "Parallelism and disaggregation",
            collapsed: true,
            items: [
              { text: "Parallelism runtime notes", link: "/design/parallelism-runtime-notes" },
              {
                text: "DeepSeek V4.1 context parallelism",
                link: "/design/deepseek-v41-context-parallelism"
              },
              { text: "Multimodal admission with EPD", link: "/design/epd_admission" },
              { text: "EPD encode metrics", link: "/design/encoder-metrics" }
            ]
          },
          {
            text: "Plugins and observability",
            collapsed: true,
            items: [
              { text: "Plugin registration", link: "/design/plugin-registration" },
              { text: "Plugin server argument design", link: "/design/plugin-server-args" },
              { text: "Multiprocess metric ownership", link: "/design/metrics" },
              { text: "OTLP trace export", link: "/design/tracing" }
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
                text: "RFC 0003: Forward pass reload",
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
