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
import { computed, onMounted, reactive, ref, watch } from "vue";
import {
  platforms,
  recipes,
  type Effect,
  type Option,
  type Platform,
  type Recipe,
  type Variant
} from "./recipes";

// `models` limits the builder to the recipes of one page, in the given order.
// Without it, the builder offers every recipe and links to its page.
// `defaultModel` selects a recipe when the URL names none; without it, the
// first one shown.
const props = defineProps<{ models?: string[]; defaultModel?: string }>();

// Alphabetical, ignoring case and comparing numbers by value (20b before 120b).
const byName = (a: string, b: string) =>
  a.localeCompare(b, "en", { numeric: true, sensitivity: "base" });

// A page lists its models in its own order; the full builder leaves out
// page-only models and sorts the rest by family and then by name.
const shown: Recipe[] = props.models
  ? props.models.map((id) => recipes.find((r) => r.id === id)!)
  : recipes
      .filter((r) => !r.pageOnly)
      .sort((a, b) => byName(a.family, b.family) || byName(a.name, b.name));

const initial = props.defaultModel
  ? shown.find((recipe) => recipe.id === props.defaultModel)!
  : shown[0];

const families = [...new Set(shown.map((recipe) => recipe.family))].map((family) => ({
  family,
  recipes: shown.filter((recipe) => recipe.family === family)
}));

const variantsOn = (r: Recipe, platform: Platform) =>
  r.variants.filter((v) => v.platforms.includes(platform));
const firstPlatform = (r: Recipe) => platforms.find((p) => variantsOn(r, p.id).length)!.id;

const state = reactive({
  recipe: initial.id,
  platform: firstPlatform(initial) as Platform,
  variant: variantsOn(initial, firstPlatform(initial))[0].id,
  values: {} as Record<string, string>,
  nodeRank: 0
});

const recipe = computed<Recipe>(() => shown.find((r) => r.id === state.recipe) ?? initial);
const configs = computed<Variant[]>(() => variantsOn(recipe.value, state.platform));
const variant = computed<Variant>(
  () => configs.value.find((v) => v.id === state.variant) ?? configs.value[0]
);
const platform = computed<{ covers: string; layout?: string; tray?: string; node?: string }>(
  () => platforms.find((p) => p.id === state.platform)!
);

// Names the selected platform's tray or node, as in "2 GB200 trays × 4 GPUs".
const topologyLabel = (v: Variant) =>
  v.topology
    .replace("{tray}", platform.value.tray ?? "")
    .replace("{node}", platform.value.node ?? "");

function optionValue(option: Option): string {
  return state.values[option.id] ?? option.default;
}

function isVisible(option: Option): boolean {
  if (option.platforms && !option.platforms.includes(state.platform)) return false;
  if (!option.when) return true;
  const options = variant.value.options ?? [];
  return Object.entries(option.when).every(([id, value]) => {
    const other = options.find((o) => o.id === id);
    return other !== undefined && optionValue(other) === value;
  });
}

const visibleOptions = computed(() => (variant.value.options ?? []).filter(isVisible));

function effectOf(option: Option): Effect | undefined {
  const value = optionValue(option);
  if (option.choices) return option.choices.find((c) => c.id === value);
  return value === "on" ? option.on : option.off;
}

const flagOf = (line: string) => line.split(" ")[0];
const matches = (flag: string, pattern: string) =>
  pattern.endsWith("*") ? flag.startsWith(pattern.slice(0, -1)) : flag === pattern;

// Applies the selected options to the variant's validated command. A set flag
// replaces the same flag in place; a new flag goes before --host, or last.
const plan = computed(() => {
  const v = variant.value;
  let args = [...v.args];
  const env = [...(v.env ?? [])];
  const setup = [...(v.setup ?? [])];
  const notes = [...(v.notes ?? [])];
  let model = v.model;
  let command: string | undefined;

  for (const option of visibleOptions.value) {
    const effect = effectOf(option);
    if (!effect) continue;
    if (effect.remove) {
      args = args.filter((line) => !effect.remove!.some((p) => matches(flagOf(line), p)));
    }
    for (const line of effect.set ?? []) {
      const index = args.findIndex((l) => flagOf(l) === flagOf(line));
      if (index >= 0) {
        args[index] = line;
      } else {
        const host = args.findIndex((l) => flagOf(l) === "--host");
        args.splice(host >= 0 ? host : args.length, 0, line);
      }
    }
    env.push(...(effect.env ?? []));
    setup.push(...(effect.setup ?? []));
    if (effect.model) model = effect.model;
    if (effect.command) command = effect.command;
    if (effect.note) notes.push(effect.note);
  }

  if (v.nodes) {
    args = args.map((line) =>
      flagOf(line) === "--node-rank" ? `--node-rank ${state.nodeRank}` : line
    );
  }

  const head = [...env, v.bin, ...(v.modelFlag ? [] : [model])].join(" ");
  const lines = [head, ...(v.modelFlag ? [`--model ${model}`] : []), ...args];
  return {
    setup: setup.join("\n"),
    command: command ?? lines.join(" \\\n  "),
    verify: v.verify,
    notes
  };
});

const pageLink = computed(() => withBase(`/recipes/${recipe.value.page}`));

function escapeHtml(text: string): string {
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

// Highlights <placeholders> that the reader must replace.
function highlight(text: string): string {
  return escapeHtml(text).replace(/&lt;[^&\s][^&]*?&gt;/g, (m) => `<span class="rb-ph">${m}</span>`);
}

const hasPlaceholder = computed(() =>
  /<[^>\s][^>]*>/.test(`${plan.value.setup}\n${plan.value.command}\n${plan.value.verify}`)
);

const copied = ref("");
async function copy(key: string, text: string) {
  await navigator.clipboard.writeText(text);
  copied.value = key;
  setTimeout(() => {
    if (copied.value === key) copied.value = "";
  }, 1500);
}

// Keeps the selected hardware when the new model has a command for it.
function selectRecipe(id: string) {
  const next = shown.find((r) => r.id === id)!;
  const keep = variantsOn(next, state.platform).length > 0;
  state.recipe = id;
  state.platform = keep ? state.platform : firstPlatform(next);
  state.variant = variantsOn(next, state.platform)[0].id;
}

// Hardware with a command for the selected model; the rest is not offered.
const availablePlatforms = computed(() =>
  platforms.filter((p) => variantsOn(recipe.value, p.id).length)
);

function selectPlatform(id: Platform) {
  state.platform = id;
  state.variant = variantsOn(recipe.value, id)[0].id;
}

function selectVariant(id: string) {
  state.variant = id;
}

// Options and the node rank belong to one configuration; reset them on change.
watch(
  () => [state.recipe, state.platform, state.variant],
  () => {
    state.values = {};
    state.nodeRank = 0;
  }
);

function setValue(option: Option, value: string) {
  state.values = { ...state.values, [option.id]: value };
}

const ready = ref(false);

// Restores a shared selection from the query string: model, hw, cfg, one
// parameter per option, and node.
onMounted(() => {
  const params = new URLSearchParams(window.location.search);
  const r = shown.find((x) => x.id === params.get("model")) ?? initial;
  const hw = platforms.find((p) => p.id === params.get("hw") && variantsOn(r, p.id).length);
  if (!params.has("model") && !hw) {
    ready.value = true;
    return;
  }
  const platformId = hw?.id ?? firstPlatform(r);
  const available = variantsOn(r, platformId);
  const v = available.find((x) => x.id === params.get("cfg")) ?? available[0];
  const values: Record<string, string> = {};
  for (const option of v.options ?? []) {
    const value = params.get(option.id);
    const valid = option.choices
      ? option.choices.some((c) => c.id === value)
      : value === "on" || value === "off";
    if (value !== null && valid) values[option.id] = value;
  }
  const node = Number(params.get("node"));
  state.recipe = r.id;
  state.platform = platformId;
  state.variant = v.id;
  // Apply after the reset watcher runs for the new selection.
  setTimeout(() => {
    state.values = values;
    state.nodeRank = v.nodes && node > 0 && node < v.nodes ? node : 0;
    ready.value = true;
  });
});

watch(
  () => [state.recipe, state.platform, state.variant, state.values, state.nodeRank],
  () => {
    if (!ready.value) return;
    const params = new URLSearchParams();
    if (shown.length > 1) params.set("model", state.recipe);
    params.set("hw", state.platform);
    if (configs.value.length > 1) params.set("cfg", variant.value.id);
    for (const [id, value] of Object.entries(state.values)) params.set(id, value);
    if (state.nodeRank) params.set("node", String(state.nodeRank));
    const url = `${window.location.pathname}?${params}${window.location.hash}`;
    window.history.replaceState(window.history.state, "", url);
  },
  { deep: true }
);
</script>

<template>
  <div class="rb">
    <div v-if="shown.length > 1" class="rb-row">
      <div class="rb-label">Model</div>
      <div class="rb-families">
        <div
          v-for="group in families"
          :key="group.family"
          :class="{ 'rb-family': families.length > 1 }"
        >
          <span v-if="families.length > 1" class="rb-family-name">{{ group.family }}</span>
          <div class="rb-choices">
            <button
              v-for="r in group.recipes"
              :key="r.id"
              type="button"
              class="rb-choice"
              :aria-pressed="r.id === state.recipe"
              @click="selectRecipe(r.id)"
            >
              {{ r.name }}
            </button>
          </div>
        </div>
      </div>
    </div>

    <div class="rb-row">
      <div class="rb-label">Hardware</div>
      <div>
        <div class="rb-choices">
          <button
            v-for="p in availablePlatforms"
            :key="p.id"
            type="button"
            class="rb-choice rb-stacked"
            :aria-pressed="p.id === state.platform"
            @click="selectPlatform(p.id)"
          >
            <span>{{ p.label }}</span>
            <span class="rb-sub">{{ p.vendor }}</span>
          </button>
        </div>
        <p class="rb-help">Applies to {{ platform.covers }}. {{ platform.layout }}</p>
      </div>
    </div>

    <div class="rb-row">
      <div class="rb-label">Configuration</div>
      <div class="rb-choices">
        <button
          v-for="v in configs"
          :key="v.id"
          type="button"
          class="rb-choice rb-stacked"
          :aria-pressed="v.id === variant.id"
          @click="selectVariant(v.id)"
        >
          <span>{{ topologyLabel(v) }}</span>
          <span class="rb-sub">{{ v.weights }}</span>
        </button>
      </div>
    </div>

    <div v-for="option in visibleOptions" :key="option.id" class="rb-row">
      <div class="rb-label">{{ option.label }}</div>
      <div>
        <div v-if="option.choices" class="rb-choices">
          <button
            v-for="choice in option.choices"
            :key="choice.id"
            type="button"
            class="rb-choice"
            :aria-pressed="optionValue(option) === choice.id"
            @click="setValue(option, choice.id)"
          >
            {{ choice.label }}
          </button>
        </div>
        <label v-else class="rb-toggle">
          <input
            type="checkbox"
            :checked="optionValue(option) === 'on'"
            @change="setValue(option, ($event.target as HTMLInputElement).checked ? 'on' : 'off')"
          />
          <span>{{ optionValue(option) === "on" ? "Enabled" : "Disabled" }}</span>
        </label>
        <p v-if="option.help" class="rb-help">{{ option.help }}</p>
      </div>
    </div>

    <div v-if="variant.nodes" class="rb-row">
      <div class="rb-label">Node</div>
      <div>
        <div class="rb-choices">
          <button
            v-for="rank in variant.nodes"
            :key="rank"
            type="button"
            class="rb-choice"
            :aria-pressed="state.nodeRank === rank - 1"
            @click="state.nodeRank = rank - 1"
          >
            Node {{ rank - 1 }}{{ rank === 1 ? " (serves the HTTP API)" : "" }}
          </button>
        </div>
        <p class="rb-help">Run the command on every node; only --node-rank differs.</p>
      </div>
    </div>

    <div class="rb-output">
      <template
        v-for="block in [
          { key: 'setup', title: 'Prepare', text: plan.setup },
          { key: 'command', title: 'Launch', text: plan.command },
          { key: 'verify', title: 'Verify', text: plan.verify }
        ]"
        :key="block.key"
      >
        <div v-if="block.text" class="rb-block">
          <div class="rb-block-head">
            <span>{{ block.title }}</span>
            <button type="button" class="rb-copy" @click="copy(block.key, block.text)">
              {{ copied === block.key ? "Copied" : "Copy" }}
            </button>
          </div>
          <pre><code v-html="highlight(block.text)"></code></pre>
        </div>
      </template>
      <ul v-if="plan.notes.length || hasPlaceholder" class="rb-notes">
        <li v-if="hasPlaceholder">Replace the highlighted placeholders with your values.</li>
        <li v-for="note in plan.notes" :key="note">{{ note }}</li>
      </ul>
      <p v-if="!props.models" class="rb-more">
        <a :href="pageLink">Full {{ recipe.name }} recipe</a>
      </p>
    </div>
  </div>
</template>

<style scoped>
.rb {
  margin: 24px 0;
  border: 1px solid var(--ts-border);
  border-radius: 6px;
  overflow: hidden;
}

.rb-row {
  display: grid;
  grid-template-columns: 160px 1fr;
  gap: 16px;
  padding: 14px 16px;
  border-bottom: 1px solid var(--ts-border);
}

.rb-label {
  padding-top: 6px;
  font-size: 14px;
  font-weight: 600;
  color: var(--ts-text);
}

.rb-families {
  display: grid;
  gap: 10px;
}

.rb-family {
  display: grid;
  grid-template-columns: 72px 1fr;
  gap: 8px;
  align-items: start;
}

.rb-family-name {
  padding-top: 6px;
  font-size: 12px;
  color: var(--ts-secondary);
}

.rb-choices {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

/* Primer secondary button; the selected choice uses the accent colors. */
.rb-choice {
  min-height: 32px;
  padding: 5px 12px;
  border: 1px solid var(--ts-border);
  border-radius: 6px;
  background: var(--ts-control-bg);
  box-shadow: var(--ts-control-shadow);
  color: var(--ts-control-fg);
  font-size: 14px;
  font-weight: 500;
  line-height: 20px;
  text-align: left;
  cursor: pointer;
}

.rb-choice:hover {
  background: var(--ts-control-bg-hover);
}

.rb-choice:focus-visible,
.rb-copy:focus-visible {
  outline: 2px solid var(--ts-link);
  outline-offset: 2px;
}

.rb-choice[aria-pressed="true"] {
  border-color: var(--ts-accent-emphasis);
  background: var(--ts-accent-muted);
  box-shadow: none;
}

.rb-stacked {
  display: flex;
  flex-direction: column;
}

.rb-sub {
  font-size: 12px;
  font-weight: 400;
  line-height: 18px;
  color: var(--ts-secondary);
}

.rb-toggle {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding-top: 6px;
  font-size: 14px;
  cursor: pointer;
}

.rb-toggle input {
  width: 16px;
  height: 16px;
  accent-color: var(--ts-link);
}

.rb-help {
  margin: 8px 0 0;
  font-size: 12px;
  line-height: 18px;
  color: var(--ts-secondary);
}

.rb-output {
  padding: 16px;
  background: var(--ts-surface-muted);
}

.rb-block + .rb-block {
  margin-top: 12px;
}

.rb-block-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 8px;
  font-size: 12px;
  font-weight: 600;
  color: var(--ts-secondary);
}

.rb-copy {
  height: 28px;
  padding: 0 8px;
  border: 1px solid var(--ts-border);
  border-radius: 6px;
  background: var(--ts-control-bg);
  box-shadow: var(--ts-control-shadow);
  color: var(--ts-control-fg);
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
}

.rb-copy:hover {
  background: var(--ts-control-bg-hover);
}

.rb-block pre {
  margin: 0;
  padding: 16px;
  border: 1px solid var(--ts-border);
  border-radius: 6px;
  background: var(--ts-bg);
  overflow-x: auto;
}

.rb-block code {
  font-family: var(--vp-font-family-mono);
  font-size: 13.6px;
  line-height: 1.45;
  color: var(--ts-text);
  background: none;
  padding: 0;
  white-space: pre;
}

.rb-block :deep(.rb-ph) {
  color: var(--ts-link);
  font-weight: 600;
}

.rb-notes {
  margin: 12px 0 0;
  padding-left: 20px;
  font-size: 14px;
  line-height: 20px;
  color: var(--ts-secondary);
}

.rb-more {
  margin: 12px 0 0;
  font-size: 14px;
}

@media (max-width: 640px) {
  .rb-row,
  .rb-family {
    grid-template-columns: 1fr;
    gap: 8px;
  }

  .rb-label,
  .rb-family-name {
    padding-top: 0;
  }
}
</style>
