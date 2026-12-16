import { defineConfig } from "vitest/config";
import { fileURLToPath } from "node:url";

/** A package of ../packages, for the alias of its name. @param {string} name */
const pkg = (name) => fileURLToPath(new URL(`../packages/${name}/`, import.meta.url));

export default defineConfig({
  // The widget and package tests live outside this folder.
  server: { fs: { allow: [".."] } },
  // The packages by name, as the page's import map and tsconfig's paths
  // name them.
  resolve: {
    alias: [
      { find: /^@hifuku\/exact\/(.*)$/, replacement: `${pkg("exact")}$1` },
      { find: /^@hifuku\/phylo\/(.*)$/, replacement: `${pkg("phylo")}$1` },
    ],
  },
  test: {
    include: ["test/**/*.test.js", "../widgets/**/*.test.js", "../packages/*/test/**/*.test.js"],
    setupFiles: ["./setup.js"], testTimeout: 120000, fileParallelism: false,
  },
});
