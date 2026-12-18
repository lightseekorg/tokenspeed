// New locations of pages that moved or merged into another page. The layout
// consults this only for a path that has no page, so an entry never shadows
// a page that exists.
const moved: Record<string, string> = {
  "/design/cache-copy-observations":
    "/design/cache-observations#copy-completion-in-the-executor",
  "/design/epd-rvq-http": "/serving/disaggregation#optional-send-rvq-embeddings-over-http",
  "/guides/dsv41-adaptive-dspark": "/recipes/deepseek-v4-1-flash#adaptive-dspark-verification",
  "/guides/kimi-k3-hopper-pd": "/recipes/kimi-k3#deploy-on-hopper-with-pd-deepep-and-dspark",
  "/guides/w8a16-fp8-block": "/configuration/w8a16-fp8-block",
  "/guides/weekly-release": "/operations/weekly-release",
  "/metrics-plugins": "/guides/metrics-plugins",
  "/npu-operator-ci": "/operations/npu-operator-ci",
  "/operations/metrics-plugins": "/guides/metrics-plugins",
  "/recipes/qwen3": "/guides/getting-started#ascend-npu",
  "/serving/parallelism/runtime-notes": "/design/parallelism-runtime-notes",
  "/serving/parallelism/startup-plugins": "/design/plugin-registration",
  "/w8a16-fp8-block": "/configuration/w8a16-fp8-block"
};

/**
 * Finds where a moved page lives now.
 *
 * @param path The requested path without the site base, such as `/metrics-plugins`.
 * @param hash The requested fragment with its `#`, or an empty string.
 * @returns The new path and fragment, or undefined when the page did not move.
 *   A page that moved whole keeps the requested fragment; a page that became
 *   a section of another page goes to that section.
 */
export function movedTo(path: string, hash: string): string | undefined {
  const target = moved[path.replace(/(\.html|\/)$/, "")];
  if (target === undefined) return undefined;
  return target.includes("#") ? target : target + hash;
}
