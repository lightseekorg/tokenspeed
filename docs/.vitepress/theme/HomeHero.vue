<!--
 Copyright (c) 2026 LightSeek Foundation

 Permission is hereby granted, free of charge, to any person obtaining a copy
 of this software and associated documentation files (the "Software"), to deal
 in the Software without restriction, including without limitation the rights
 to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 copies of the Software, and to permit persons to whom the Software is
 furnished to do so, subject to the following conditions:

 The above copyright notice and this permission notice shall be included in
 all copies or substantial portions of the Software.

 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 SOFTWARE.
-->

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
      <h1 id="ts-hero-title" class="ts-hero-title">TokenSpeed documentation</h1>
      <p class="ts-hero-lede">
        Guides and references for installing, configuring, validating, and operating
        TokenSpeed.
      </p>
    </header>

    <section class="ts-tasks" aria-labelledby="ts-tasks-title">
      <h2 id="ts-tasks-title" class="visually-hidden">Explore the documentation</h2>
      <div class="ts-task-grid">
        <article v-for="task in tasks" :key="task.title" class="ts-task-card">
          <h3><a :href="withBase(task.link)">{{ task.title }}</a></h3>
          <p>{{ task.description }}</p>
          <span class="ts-task-action" aria-hidden="true">
            {{ task.action }}
            <svg viewBox="0 0 16 16" width="16" height="16">
              <path
                d="M6.22 3.22a.75.75 0 0 1 1.06 0l4.25 4.25a.75.75 0 0 1 0 1.06l-4.25 4.25a.751.751 0 0 1-1.042-.018.751.751 0 0 1-.018-1.042L9.94 8 6.22 4.28a.75.75 0 0 1 0-1.06Z"
              />
            </svg>
          </span>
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
