<script setup lang="ts">
import { withBase } from "vitepress";

const tasks = [
  {
    title: "Getting started",
    description: "Install TokenSpeed, launch a server, and make your first request.",
    link: "/guides/getting-started",
    action: "Read the getting started guide"
  },
  {
    title: "Model recipes",
    description: "Find validated launch configurations for supported models and hardware.",
    link: "/recipes/models",
    action: "Browse model recipes"
  },
  {
    title: "Server parameters",
    description: "Configure model loading, memory, backends, runtime behavior, and APIs.",
    link: "/configuration/server",
    action: "View server parameters"
  },
  {
    title: "Parallelism",
    description: "Plan tensor, expert, and multi-node parallelism for your serving workload.",
    link: "/serving/parallelism",
    action: "Explore parallelism"
  },
  {
    title: "Validation",
    description: "Check server readiness and validate your parallel deployment.",
    link: "/serving/parallelism/validation",
    action: "Run validation checks"
  },
  {
    title: "Operations",
    description: "Follow release, rollback, and operational guides for production serving.",
    link: "/operations/l3-release-validation",
    action: "Read operational runbooks"
  }
];
</script>

<template>
  <div class="ts-home">
    <header class="ts-hero" aria-labelledby="ts-hero-title">
      <div class="ts-hero-inner">
        <div class="ts-hero-copy">
          <p class="ts-eyebrow">LLM inference engine</p>
          <h1 id="ts-hero-title" class="ts-hero-title">TokenSpeed documentation</h1>
          <p class="ts-hero-lede">
            Guides and references for installing, configuring, validating, and operating
            TokenSpeed.
          </p>
        </div>
      </div>
    </header>

    <section class="ts-tasks" aria-labelledby="ts-tasks-title">
      <div class="ts-section-heading">
        <h2 id="ts-tasks-title">Explore the documentation</h2>
      </div>
      <div class="ts-task-grid">
        <article v-for="task in tasks" :key="task.title" class="ts-task-card">
          <h3>{{ task.title }}</h3>
          <p>{{ task.description }}</p>
          <a class="ts-task-link" :href="withBase(task.link)">
            {{ task.action }} <span aria-hidden="true">→</span>
          </a>
        </article>
      </div>
    </section>

    <p class="ts-help">
      <strong>Need help?</strong> If you found a documentation issue, please
      <a href="https://github.com/lightseekorg/tokenspeed/issues/new">open an issue</a>
      with as much detail as possible.
    </p>
  </div>
</template>
