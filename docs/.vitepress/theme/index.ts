import type { Theme } from "vitepress";
import DefaultTheme from "vitepress/theme";
import HomeHero from "./HomeHero.vue";
import Layout from "./Layout.vue";
import "./custom.css";

export default {
  extends: DefaultTheme,
  Layout,
  enhanceApp({ app }) {
    app.component("HomeHero", HomeHero);
  }
} satisfies Theme;
