// Copy the browser application's third-party modules from node_modules into
// docs/app/vendor/, with their versions and licenses.  Run: npm run vendor.
import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";

const out = new URL("../docs/app/vendor/", import.meta.url);
mkdirSync(out, { recursive: true });
const uplot = new URL("./node_modules/uplot/", import.meta.url);
const pkg = JSON.parse(readFileSync(new URL("package.json", uplot), "utf8"));
// The type check of the application must not check a vendored module.
writeFileSync(new URL("uPlot.esm.js", out),
  "// @ts-nocheck\n" + readFileSync(new URL("dist/uPlot.esm.js", uplot), "utf8"));
copyFileSync(new URL("dist/uPlot.min.css", uplot), new URL("uPlot.min.css", out));
const license = readFileSync(new URL("LICENSE", uplot), "utf8");
writeFileSync(new URL("VENDOR.md", out), `# Vendored libraries

These files are copied from npm packages by \`web/vendor.mjs\`; do not edit
them by hand.

## uPlot ${pkg.version}

\`uPlot.esm.js\` and \`uPlot.min.css\`, from <${pkg.homepage}>, under the
${pkg.license} license:

\`\`\`
${license.trim()}
\`\`\`
`);
console.log(`vendored uPlot ${pkg.version}`);
