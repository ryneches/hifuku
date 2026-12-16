// Files of several Newick trees, in both of the styles that programs write.
import { expect, test } from "vitest";
import { readNewickSet, splitNewick } from "@hifuku/phylo/newick.js";

test("trees end at semicolons, wherever the lines break", () => {
  expect(splitNewick("(a,b,c);(a,(b,c));\n")).toEqual(["(a,b,c);", "(a,(b,c));"]);
  expect(splitNewick("(a,\n b,\n c);\n((a,b),\nc);")).toEqual(["(a,\n b,\n c);", "\n((a,b),\nc);"]);
});

test("a semicolon in a quoted label or a comment does not end a tree", () => {
  expect(splitNewick("('a;b',c,d);(x[;],y,z);")).toEqual(["('a;b',c,d);", "(x[;],y,z);"]);
  expect(splitNewick("('it''s;',c,d);(e,f,g);")).toEqual(["('it''s;',c,d);", "(e,f,g);"]);
});

test("a last tree without its semicolon counts, and blank space after the last does not", () => {
  expect(splitNewick("(a,b,c);(d,e,f)")).toEqual(["(a,b,c);", "(d,e,f)"]);
  expect(splitNewick("(a,b,c);\n  \n")).toEqual(["(a,b,c);"]);
});

test("without semicolons, each line that is not blank is a tree", () => {
  expect(splitNewick("(a,b,c)\n\n(a,(b,c))\r\n((a,b),c)\n")).toEqual(["(a,b,c)", "(a,(b,c))", "((a,b),c)"]);
});

test("one tree is the case of one", () => {
  expect(splitNewick("((a:1,b:2):3,c:4);")).toEqual(["((a:1,b:2):3,c:4);"]);
});

test("each tree is read in its place, and a tree that cannot be read keeps its place", () => {
  const set = readNewickSet("((a,b),c);((d));(e,f,g);");
  expect(set.length).toBe(3);
  expect("tree" in set[0] && set[0].tree.names).toEqual(["a", "b", "c"]);
  expect("error" in set[1]).toBe(true);
  expect("tree" in set[2] && set[2].tree.names).toEqual(["e", "f", "g"]);
});
