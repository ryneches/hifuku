import { defineConfig } from "vitest/config";
export default defineConfig({
  // The widget tests live in ../widgets, outside this folder.
  server: { fs: { allow: [".."] } },
  test: {
    include: ["test/**/*.test.js", "../widgets/**/*.test.js"],
    setupFiles: ["./setup.js"], testTimeout: 120000, fileParallelism: false,
  },
});
