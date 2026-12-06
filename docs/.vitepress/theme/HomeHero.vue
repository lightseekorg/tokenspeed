<script setup lang="ts">
import { withBase } from "vitepress";

const tasks = [
  {
    index: "01",
    title: "Install and launch",
    description:
      "Choose your runtime, verify the environment, and serve an OpenAI-compatible endpoint.",
    link: "/guides/getting-started",
    action: "Follow the quickstart"
  },
  {
    index: "02",
    title: "Choose a model recipe",
    description:
      "Start from validated launch patterns for your model family, hardware, and quantization.",
    link: "/recipes/models",
    action: "Browse 19 model recipes"
  },
  {
    index: "03",
    title: "Configure and scale",
    description:
      "Tune memory, backends, and parallel layouts for your hardware and serving workload.",
    link: "/serving/parallelism",
    action: "Plan your deployment"
  },
  {
    index: "04",
    title: "Operate and validate",
    description:
      "Check readiness and inference, measure startup, and follow operational release runbooks.",
    link: "/serving/parallelism/validation",
    action: "Validate your server"
  }
];
</script>

<template>
  <div class="ts-home">
    <section class="ts-hero" aria-labelledby="ts-hero-title">
      <div class="ts-hero-inner">
        <div class="ts-hero-copy">
          <div class="ts-eyebrow">
            <span class="ts-mark"><img :src="withBase('/brand/ts-monogram.svg')" alt="" /></span>
            <span>TokenSpeed documentation</span>
          </div>
          <h1 id="ts-hero-title">
            LLM inference for<br />
            <span>agentic workloads.</span>
          </h1>
          <p class="ts-hero-lede">
            Install, launch, configure, and operate production model serving with an
            OpenAI-compatible API.
          </p>
          <div class="ts-hero-actions">
            <a class="ts-button ts-button-primary" :href="withBase('/guides/getting-started')">
              Get started <span aria-hidden="true">→</span>
            </a>
            <a class="ts-button ts-button-secondary" :href="withBase('/recipes/models')">
              Choose a model recipe
            </a>
          </div>
          <ul class="ts-hero-signals" aria-label="Platform capabilities">
            <li>OpenAI-compatible</li>
            <li>Multi-GPU</li>
            <li>NVIDIA, AMD, and Ascend</li>
          </ul>
        </div>

        <div class="ts-console" aria-label="TokenSpeed quick start example">
          <div class="ts-console-header">
            <div class="ts-console-controls" aria-hidden="true"><span></span><span></span><span></span></div>
            <span>Quick start</span>
            <span class="ts-console-version">v1</span>
          </div>
          <div class="ts-console-body">
            <div class="ts-console-label">START A SERVER</div>
            <pre><code><span class="ts-prompt">$</span> tokenspeed serve <span class="ts-command">openai/gpt-oss-20b</span> \
    <span class="ts-flag">--host</span> 0.0.0.0 \
    <span class="ts-flag">--port</span> 8000 \
    <span class="ts-flag">--tensor-parallel-size</span> 1</code></pre>
            <div class="ts-console-divider"></div>
            <div class="ts-console-label">CHECK READINESS</div>
            <pre><code><span class="ts-prompt">$</span> curl http://127.0.0.1:8000/readiness</code></pre>
            <div class="ts-console-result">
              <span><span class="ts-status-dot" aria-hidden="true"></span>SERVER READY</span>
              <strong>200 OK</strong>
            </div>
          </div>
          <div class="ts-console-footer">
            <span>OpenAI-compatible API</span>
            <code>/v1</code>
          </div>
        </div>
      </div>
    </section>

    <section class="ts-tasks" aria-labelledby="ts-tasks-title">
      <div class="ts-section-heading">
        <div>
          <p class="ts-section-kicker">START WITH A TASK</p>
          <h2 id="ts-tasks-title">Find your path to production.</h2>
        </div>
        <p>Focused guides and references for each stage of your deployment.</p>
      </div>
      <div class="ts-task-grid">
        <a v-for="task in tasks" :key="task.index" class="ts-task-card" :href="withBase(task.link)">
          <div class="ts-task-topline">
            <span class="ts-task-index">{{ task.index }}</span>
            <span class="ts-task-arrow" aria-hidden="true">↗</span>
          </div>
          <h3>{{ task.title }}</h3>
          <p>{{ task.description }}</p>
          <span class="ts-task-link">{{ task.action }} <span aria-hidden="true">→</span></span>
        </a>
      </div>
    </section>
  </div>
</template>
