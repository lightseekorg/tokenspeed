import type { Theme } from "vitepress";
import DefaultTheme from "vitepress/theme";
import HomeHero from "./HomeHero.vue";
import Layout from "./Layout.vue";
import RecipeBuilder from "./RecipeBuilder.vue";
import "./custom.css";

export default {
  extends: DefaultTheme,
  Layout,
  enhanceApp({ app }) {
    app.component("HomeHero", HomeHero);
    app.component("RecipeBuilder", RecipeBuilder);
  }
} satisfies Theme;
