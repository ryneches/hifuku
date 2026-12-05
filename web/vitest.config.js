import { defineConfig } from "vitest/config";
export default defineConfig({
  test: {
    include: ["test/**/*.test.js", "../widgets/**/*.test.js"],
    setupFiles: ["./setup.js"], testTimeout: 120000, fileParallelism: false,
  },
});
