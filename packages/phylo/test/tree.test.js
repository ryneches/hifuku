// The tree and split helpers of @hifuku/phylo on small hand-made trees.  The
// application's tests compare them with Python on every exported dataset
// (web/test/inputs.test.js and host_math.test.js).
import { expect, test } from "vitest";
import { leafValue, restrictedSplits } from "@hifuku/phylo/splits.js";
import { canonicalPermutation, relabelTo, treeOf } from "@hifuku/phylo/tree.js";

// ((a:1,b:2):3,c:4); leaves 0-2, internal node 3, root 4.
const RECORD = {
  n_leaves: 3, n_nodes: 5, names: ["a", "b", "c"],
  parent: [3, 3, 4, 4, -1], left_child: [-1, -1, -1, 0, 3], right_child: [-1, -1, -1, 1, 2],
  edge_len: [1, 2, 4, 3, null],
};

test("the leaf values are SplitMix64's", () => {
  // SplitMix64 of the seeds 0 and 1: the first output of each generator.
  expect(leafValue(0)).toBe(0xe220a8397b1dcdafn);
  expect(leafValue(1)).toBe(0x910a2dec89025cc1n);
});

test("a record becomes a tree with NaN for the root's length", () => {
  const t = treeOf(RECORD);
  expect(t.edge[4]).toBeNaN();
  expect(t.left).toEqual([-1, -1, -1, 0, 3]);
});

test("relabeling moves the leaves and keeps the links", () => {
  const t = relabelTo(treeOf(RECORD), ["c", "a", "b"]);
  expect(t.names).toEqual(["c", "a", "b"]);
  expect(t.left[3]).toBe(1);
  expect(t.right[3]).toBe(2);
  expect(t.right[4]).toBe(0);
  expect(t.edge.slice(0, 3)).toEqual([4, 1, 2]);
});

test("the canonical permutation numbers internal nodes in post-order, the root last", () => {
  // The root 3 and the internal node 4 swapped against the canonical order.
  expect(canonicalPermutation([-1, -1, -1, 4, 0], [-1, -1, -1, 2, 1], 3, 3, 5)).toEqual([0, 1, 2, 4, 3]);
});

test("the splits of a rooted three-leaf tree add the two root edges", () => {
  const t = treeOf(RECORD);
  const index = new Map([["a", 0], ["b", 1], ["c", 2]]);
  const { keys, lengths } = restrictedSplits(t, new Set(["a", "b", "c"]), index);
  // Four edges: a, b, and the root's two edges, which are the split of c.
  expect(keys.length).toBe(3);
  expect(Array.from(lengths).sort((x, y) => x - y)).toEqual([1, 2, 7]);
});
