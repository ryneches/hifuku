// The boundaries of the JavaScript packages (PLAN_JS_PACKAGES.md): a module of
// a package imports only modules of its own package and of the @hifuku
// packages its package.json declares, never the application, the widgets or
// a module of Node; and the application reaches a package only by its name.
import { describe, expect, test } from "vitest";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const PACKAGES = join(ROOT, "packages");

/** Every .js file under dir, but in the folders skipped. @param {string} dir @param {string[]} skip */
function jsFiles(dir, skip = []) {
  /** @type {string[]} */
  const out = [];
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) {
      if (!skip.includes(name)) out.push(...jsFiles(path, skip));
    } else if (name.endsWith(".js")) out.push(path);
  }
  return out;
}

/** The specifiers that a module imports, statically or dynamically. @param {string} path */
function imports(path) {
  const text = readFileSync(path, "utf8");
  return [...text.matchAll(/(?:^|\s)(?:import|export)\b[^;]*?\bfrom\s+"([^"]+)"|import\(\s*"([^"]+)"\s*\)/gm)]
    .map((m) => m[1] ?? m[2]);
}

const packages = readdirSync(PACKAGES).filter((n) => statSync(join(PACKAGES, n)).isDirectory());

describe("each package imports only itself and the packages it declares", () => {
  for (const name of packages) {
    test(name, () => {
      const dir = join(PACKAGES, name);
      const manifest = JSON.parse(readFileSync(join(dir, "package.json"), "utf8"));
      const declared = Object.keys(manifest.dependencies ?? {});
      for (const declaredName of declared) expect(declaredName.startsWith("@hifuku/"), declaredName).toBe(true);
      for (const file of jsFiles(dir, ["test", "node_modules"])) {
        for (const spec of imports(file)) {
          const where = `${relative(ROOT, file)} imports ${spec}`;
          if (spec.startsWith(".")) {
            const target = resolve(join(file, ".."), spec);
            expect(relative(dir, target).startsWith(".."), where).toBe(false);
          } else {
            const owner = spec.split("/").slice(0, 2).join("/");
            expect(declared.includes(owner) && spec.endsWith(".js"), where).toBe(true);
          }
        }
      }
    });
  }

  test("@hifuku/exact declares no dependency", () => {
    const manifest = JSON.parse(readFileSync(join(PACKAGES, "exact", "package.json"), "utf8"));
    expect(manifest.dependencies ?? {}).toEqual({});
  });
});

test("the application and the widgets reach a package only by its name", () => {
  for (const file of [...jsFiles(join(ROOT, "docs", "app"), ["lib", "widgets", "data"]),
                      ...jsFiles(join(ROOT, "widgets"), ["vendor"])]) {
    for (const spec of imports(file)) {
      expect(spec.includes("packages/") || spec.includes("/lib/"), `${relative(ROOT, file)} imports ${spec}`)
        .toBe(false);
    }
  }
});
