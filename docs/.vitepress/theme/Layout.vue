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
import { useData, withBase } from "vitepress";
import DefaultTheme from "vitepress/theme";
import { computed, nextTick, onBeforeUnmount, onMounted } from "vue";

type SidebarItem = { text?: string; link?: string; items?: SidebarItem[] };
type Crumb = { text: string; link?: string };

const { theme, page } = useData();

function normalize(link: string) {
  return `/${link}`.replace(/^\/+/, "/").replace(/(\.md|\.html)$/, "").replace(/\/index$/, "/");
}

function firstLink(item: SidebarItem): string | undefined {
  return item.link ?? item.items?.map(firstLink).find(Boolean);
}

function findTrail(items: SidebarItem[], target: string): SidebarItem[] | null {
  for (const item of items) {
    if (item.link && normalize(item.link) === target) return [item];
    const trail = item.items && findTrail(item.items, target);
    if (trail) return [item, ...trail];
  }
  return null;
}

// Primer-style breadcrumbs: Documentation / sidebar group(s) / page.
const breadcrumbs = computed<Crumb[]>(() => {
  const target = normalize(page.value.relativePath);
  if (target === "/") return [];
  const sidebar = theme.value.sidebar;
  const trail = Array.isArray(sidebar) ? findTrail(sidebar, target) : null;
  const crumbs: Crumb[] = [{ text: "Documentation", link: "/" }];
  // Pages outside the sidebar, such as design notes, sit under the home page.
  if (!trail) return [...crumbs, { text: page.value.title }];
  for (const item of trail.slice(0, -1)) {
    const link = firstLink(item);
    if (item.text && link && normalize(link) !== target) {
      crumbs.push({ text: item.text, link });
    }
  }
  crumbs.push({ text: trail[trail.length - 1].text ?? page.value.title });
  return crumbs;
});

// The sidebar field opens the navigation bar's local search, which stays
// mounted (hidden on wide screens) and keeps its keyboard shortcuts.
function openSearch() {
  document
    .querySelector<HTMLButtonElement>(".VPNavBarSearch .DocSearch-Button")
    ?.click();
}

let lastFocusedElement: HTMLElement | null = null;
let searchReturnFocus: HTMLElement | null = null;
let searchOpen = false;
let searchObserver: MutationObserver | null = null;

function recordFocus(event: FocusEvent) {
  if (
    event.target instanceof HTMLElement &&
    !event.target.closest(".VPLocalSearchBox")
  ) {
    lastFocusedElement = event.target;
  }
}

function syncSearchFocus() {
  const isOpen = document.querySelector(".VPLocalSearchBox") !== null;
  if (isOpen === searchOpen) return;

  searchOpen = isOpen;
  if (isOpen) {
    const activeElement = document.activeElement;
    searchReturnFocus =
      activeElement instanceof HTMLElement &&
      activeElement !== document.body &&
      !activeElement.closest(".VPLocalSearchBox")
        ? activeElement
        : lastFocusedElement;
    return;
  }

  const returnFocus = searchReturnFocus;
  searchReturnFocus = null;
  if (returnFocus?.isConnected) {
    nextTick(() => {
      if (returnFocus.isConnected) returnFocus.focus({ preventScroll: true });
    });
  }
}

onMounted(() => {
  document.addEventListener("focusin", recordFocus);
  searchObserver = new MutationObserver(syncSearchFocus);
  searchObserver.observe(document.body, { childList: true, subtree: true });
});

onBeforeUnmount(() => {
  document.removeEventListener("focusin", recordFocus);
  searchObserver?.disconnect();
});
</script>

<template>
  <DefaultTheme.Layout>
    <template #sidebar-nav-before>
      <div class="ts-sidebar-head">
        <p class="ts-sidebar-title">Documentation</p>
        <button type="button" class="ts-sidebar-search" @click="openSearch">
          <svg aria-hidden="true" viewBox="0 0 16 16" width="16" height="16">
            <path
              d="M10.68 11.74a6 6 0 0 1-7.922-8.982 6 6 0 0 1 8.982 7.922l3.04 3.04a.749.749 0 0 1-.326 1.275.749.749 0 0 1-.734-.215ZM11.5 7a4.499 4.499 0 1 0-8.997 0A4.499 4.499 0 0 0 11.5 7Z"
            />
          </svg>
          Search documentation
        </button>
      </div>
    </template>
    <template #doc-before>
      <nav v-if="breadcrumbs.length" class="ts-breadcrumbs" aria-label="Breadcrumbs">
        <ol>
          <li v-for="(crumb, index) in breadcrumbs" :key="index">
            <a v-if="crumb.link" :href="withBase(crumb.link)">{{ crumb.text }}</a>
            <span v-else aria-current="page">{{ crumb.text }}</span>
          </li>
        </ol>
      </nav>
    </template>
  </DefaultTheme.Layout>
</template>
