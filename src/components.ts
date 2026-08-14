/**
 * Connected components of the candidate graph, and the exact score matrix
 * for one component.
 *
 * A component is not a cluster and this module never treats it as one. It
 * is a search boundary: everything that could possibly be a near duplicate
 * of a document is inside its component, because banded minhash is the only
 * thing that ever links documents together. Clustering then happens inside
 * the component, from exact scores, with no reference to which pairs the
 * bands happened to emit.
 *
 * That distinction is the whole point. The naive pipeline builds a disjoint
 * set forest over candidate pairs that scored above the threshold and calls
 * the resulting trees clusters. Those trees are single linkage components,
 * and single linkage is transitive by construction while similarity above a
 * threshold is not. A chain of gradual rewrites welds thousands of distinct
 * documents into one tree, and every pairwise score used to build it was
 * correct.
 */

/** Union find with path halving and union by rank. */
export class DisjointSet {
  private readonly parent: Int32Array;
  private readonly rank: Uint8Array;

  constructor(size: number) {
    this.parent = new Int32Array(size);
    this.rank = new Uint8Array(size);
    for (let i = 0; i < size; i++) this.parent[i] = i;
  }

  find(node: number): number {
    let current = node;
    while (this.parent[current]! !== current) {
      const grandparent = this.parent[this.parent[current]!]!;
      this.parent[current] = grandparent;
      current = grandparent;
    }
    return current;
  }

  union(a: number, b: number): void {
    const rootA = this.find(a);
    const rootB = this.find(b);
    if (rootA === rootB) return;
    const rankA = this.rank[rootA]!;
    const rankB = this.rank[rootB]!;
    if (rankA < rankB) {
      this.parent[rootA] = rootB;
    } else if (rankA > rankB) {
      this.parent[rootB] = rootA;
    } else {
      this.parent[rootB] = rootA;
      this.rank[rootA] = rankA + 1;
    }
  }
}

/**
 * Groups documents that share at least one band bucket.
 *
 * Members of a bucket are unioned in a chain rather than as every pair. The
 * connected components come out identical and a bucket holding 5000 near
 * identical documents costs 5000 unions instead of 12.5 million pairs, so a
 * corpus with a huge duplicate blob reaches the size check that refuses it
 * instead of running out of memory before it gets there.
 */
export function componentsFromBands(perDocumentBands: readonly Uint32Array[], bands: number): number[][] {
  const forest = new DisjointSet(perDocumentBands.length);
  const firstInBucket = new Map<number, number>();

  for (let band = 0; band < bands; band++) {
    for (let doc = 0; doc < perDocumentBands.length; doc++) {
      // Band index and bucket hash are packed into one number key. The band
      // index has to be part of the key: two documents matching in band 3
      // and band 7 on the same hash value are not the same event, and a
      // shared map without it would invent links across bands.
      const key = band * 4294967296 + perDocumentBands[doc]![band]!;
      const existing = firstInBucket.get(key);
      if (existing === undefined) {
        firstInBucket.set(key, doc);
      } else {
        forest.union(existing, doc);
      }
    }
  }

  const byRoot = new Map<number, number[]>();
  for (let doc = 0; doc < perDocumentBands.length; doc++) {
    const root = forest.find(doc);
    const group = byRoot.get(root);
    if (group === undefined) byRoot.set(root, [doc]);
    else group.push(doc);
  }
  return [...byRoot.values()];
}

/**
 * Every pairwise exact score inside one component, row major, with 1 on the
 * diagonal.
 *
 * Every pair is scored, including pairs the bands never proposed. Reading
 * "these two were not candidates" as "these two are not similar" is the
 * second silent bug in the naive pipeline: banding has false negatives by
 * design, so the absence of a candidate pair is evidence about the band
 * arithmetic, not about the documents. Inside a component the pair count is
 * bounded by the size check, so the exact answer is affordable.
 */
export function scoreMatrix(
  members: readonly number[],
  shingles: readonly Float64Array[],
  score: (a: Float64Array, b: Float64Array) => number,
): Float64Array {
  const size = members.length;
  const matrix = new Float64Array(size * size);
  for (let i = 0; i < size; i++) {
    matrix[i * size + i] = 1;
    for (let j = i + 1; j < size; j++) {
      const value = score(shingles[members[i]!]!, shingles[members[j]!]!);
      matrix[i * size + j] = value;
      matrix[j * size + i] = value;
    }
  }
  return matrix;
}
