<script setup lang="ts">
import DefaultTheme from "vitepress/theme";
import { nextTick, onBeforeUnmount, onMounted } from "vue";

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
  <DefaultTheme.Layout />
</template>
