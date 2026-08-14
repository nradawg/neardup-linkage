# neardup-linkage

Cluster near duplicate documents without pretending that "similar" is transitive.

```ts
import { clusterNearDuplicates, keptIds, redundantIds } from 'neardup-linkage';

const report = clusterNearDuplicates(documents, { threshold: 0.8 });

report.stats.redundant;               // 10 documents this module would delete
report.stats.singleLinkageRedundant;  // 19 documents the usual implementation would delete
report.stats.chainingInflation;       // 9, the difference, in documents

report.nonTransitive[0];
// { hub: 'd001', first: 'd000', second: 'd002',
//   hubToFirst: 0.8148, hubToSecond: 0.8148, firstToSecond: 0.6610 }

keptIds(report);       // one representative per cluster, plus anything quarantined
redundantIds(report);  // every one of these scores at or above 0.8 against its representative
```

Every score in the report is an exact Jaccard over word shingles. Minhash is used only to decide which documents are worth comparing.

## The bug in the four line version

The usual implementation runs banded minhash, keeps every candidate pair scoring above 0.8, and unions those pairs in a disjoint set forest. Every pairwise score it computes is correct. The clustering it produces can still be catastrophic, because a disjoint set forest is transitive by construction and similarity above a threshold is not:

```
A resembles B at 0.84.  B resembles C at 0.84.  A and C share 0.66.
```

Single linkage puts all three in one cluster, and the effect compounds along a chain. A template that drifts release by release, a scraped page rewritten weekly, a document revised a hundred times: each version resembles the one before it and nothing five versions away. Twelve thousand distinct documents end up in one cluster, the caller keeps the representative and deletes 11,999 documents whose text was genuinely different, and the duplicate rate in the log looks entirely plausible. There is nothing in the output that says a chain happened.

The other common implementation, scan the corpus in order and drop any document that matches something already kept, removes the chaining and replaces it with order dependence. Take the same three documents. The order A, B, C keeps A and C. The order B, A, C keeps only B. Two runs over the same records in a different order keep different documents and disagree about the size of the surviving corpus by thousands, and neither run mentions it.

Both variants report a believable duplicate rate. Neither surfaces the triples that caused the damage.

## What this does instead

**Clusters are built by complete linkage, so cohesion is an invariant rather than a hope.** Two clusters merge only when the *minimum* score across every pair spanning them is at or above the threshold. That yields the property a caller actually relies on when deleting: every pair inside a cluster scores at or above the threshold, so no document is ever removed in favour of one it does not itself resemble. Single linkage merges on the maximum instead, which is exactly what lets A and C end up together. Maximum cliques would be the ideal partition and are NP hard; complete linkage is the greedy approximation that keeps the invariant. The invariant is re-checked on the output before the report is returned, because a violation would mean this module told you it was safe to delete something it was not.

**Connected components are a search boundary, not an answer.** Banded minhash decides which documents could possibly be related, and nothing else links documents together, so everything similar to a document is inside its component. Clustering then happens inside the component, from exact scores. The component itself is never reported as a cluster.

**Inside a component, every pair is scored, including pairs the bands never proposed.** This is the second silent bug in the four line version. Banding has false negatives by design, so "these two were never candidates" is a fact about the band arithmetic and not about the documents. Reading it as "these two are not similar" is what makes a chain look cohesive. Component size is bounded by an explicit budget, so the exact answer is affordable.

**A component too large to audit is refused rather than guessed at.** The twelve thousand document weld is not a component this module clusters badly; it is a component this module will not cluster at all. `maxComponentSize` defaults to 400, which is 79,800 exact comparisons, and going over it throws `componentTooLarge` with the size, the cost of auditing it, and three ways forward: raise the budget, raise the threshold until the chain breaks, or set `oversizedComponentPolicy: 'quarantine'` to have the component reported and left completely untouched. A quarantined component contributes zero deletions.

**Every tie is broken by sorted id, never by arrival order.** Documents are indexed by sorted id before any clustering starts, the agglomeration scans candidate merges in ascending index order and takes strictly better ones, and the representative of a cluster is its medoid (the member with the highest total similarity to the rest) with ties falling to the smallest id. Exact Jaccard is computed from integer counts, so a pair scores bit identically whichever way round it is passed. The result is that shuffling the input produces a byte identical report.

**Non transitivity that survives all of that is reported, not absorbed.** Two things get named:

- `report.nonTransitive` lists concrete triples where the hub is above the threshold against both of the others and those two are not above it against each other. These are the counterexamples in your corpus, with the actual scores. Without them, a caller comparing two runs can only see that one reported fewer duplicates, with no way to tell whether the corpus has chains in it or the threshold was simply higher.
- `report.ambiguous` lists documents that fit entirely inside a cohesive cluster other than the one they were placed in. Being above the threshold against one member of another cluster is not ambiguity, it is just non transitivity. Being above the threshold against *every* member is: the document could have gone either way and the merge order picked one. The pick is deterministic, so it does not vary between runs, but it is not implied by the data, and a caller about to delete that document deserves to know. `ambiguityPolicy` controls the outcome: `'assign'` (the default) keeps the deterministic placement and reports it, `'isolate'` pulls the document into a cluster of its own so nothing is deleted on its behalf, and `'error'` refuses the corpus outright.

**The naive answer is computed and printed next to yours.** `stats.singleLinkageClusters`, `stats.singleLinkageRedundant`, and `stats.singleLinkageLargestCluster` are what a disjoint set forest over the same exact scores would have produced, and `stats.chainingInflation` is the difference in documents. A duplicate rate on its own is not interpretable. On a corpus with chains in it, the two numbers are thousands apart, and that gap is the thing worth looking at.

## Refusals

The module throws `NearDupError` with a `code` rather than guessing, for:

- `duplicateId`: two documents share an id, so the report could not say which one survived.
- `invalidInput`: a null element, a missing id, a non string `text`. Parsed JSON is not type checked, and coercing a number to text turns it into a handful of tokens that resemble every other coerced record.
- `undefinedSimilarity`: a document too short to produce one shingle. Its similarity to anything is 0 over 0. Calling that 1 collapses every short document into one cluster and deletes all but one of them; calling it 0 hides the real duplicates among them.
- `badOption`: an out of range threshold, a banding that does not factorise the signature, a misspelled option name (ignoring it would leave the default silently in place and the only symptom would be a different set of deletions), or a banding whose detection curve inflects *above* the threshold you asked to cluster at, which would produce a low duplicate rate that is an artifact of band arithmetic rather than a fact about the corpus.
- `componentTooLarge`, `ambiguousMembership`: described above.

Banding is chosen for recall when you do not specify it. The textbook choice picks the factorisation whose inflection is nearest the threshold, which lands above it about half the time; when it does, pairs sitting just over your threshold almost never become candidates. False candidates cost time and get rejected by the exact score. Missed candidates cost correctness and are invisible. This module picks the most selective banding whose inflection is still at or below the threshold.

## Known limitations

**Candidate generation has false negatives.** Two documents that never share a band bucket land in different components and are never compared, however similar they are. Recall is governed by `signatureSize` and the banding, both reported in `stats`. Raising `signatureSize` raises recall and costs time linearly.

**Complete linkage is greedy, not optimal.** The partition it finds is always cohesive, but it is not always the coarsest cohesive partition. A genuine duplicate blob containing one weak pair splits into two clusters; both clusters are correct and a different split might have deleted more documents.

**The output is stable against input order, not against corpus edits.** Adding or removing a document can change how an existing component splits. If you need incremental stability across runs on a growing corpus, this is not that.

**`maxComponentSize` cannot tell a chain from a very large legitimate blob.** Ten thousand copies of the same press release hit the same refusal as a chain of ten thousand rewrites. Raise the budget and pay for the audit, or quarantine.

**Cost is quadratic in component size and cubic in the worst case.** Every pair inside a component is scored, and the agglomeration rescans active clusters on each merge. At the default budget of 400 that is bounded and small. Shingle sets for the whole corpus are held in memory at roughly 8 bytes per distinct shingle per document.

**Exact Jaccard is exact up to a hash collision.** Shingles are keyed by a 53 bit composite of two independent 32 bit hashes, which puts the expected collision count below 1e-4 per million distinct shingles. It is not zero.

**Tokenisation is deliberately crude.** Lowercase, split on anything that is not a letter or a digit. No stemming, no stopword removal, no language detection. Text without word separators (Chinese, Japanese) tokenises into very long runs where a five word shingle is meaningless, so set `shingleSize` accordingly or pre-segment.

**Jaccard over word shingles measures shared wording, not shared meaning.** A paraphrase, a translation, and a summary are not near duplicates here, and no threshold makes them one.

**`ambiguityPolicy: 'assign'` really does make a choice.** It is deterministic and every instance of it is listed in `report.ambiguous`, but it is not derived from the data. If that is unacceptable, use `'isolate'` or `'error'`.

## Test

```bash
npm install
npm test   # 86 tests: chaining, order independence, cohesion invariants, refusals, edge cases
```

The chaining tests build the naive single linkage answer from the same exact scores and assert on the damage: a twenty document chain that single linkage welds into one cluster containing a pair which shares no shingle at all, against ten cohesive clusters here. The order dependence tests run the scan and drop algorithm on two orderings of the same three documents, show it keeping two documents in one order and one in the other, and then assert that twelve shuffles of a twenty document corpus produce byte identical reports from this module.

## License

MIT
