/**
 * Every failure in this module is a refusal to hand back a clustering that
 * would be wrong in a way nobody would notice. Near duplicate clustering is
 * used to decide which documents get deleted, so a plausible looking answer
 * built on a guess is more expensive than a thrown error: the guess is
 * discovered months later, when the deleted text is gone.
 */

export type NearDupErrorCode =
  /** The documents argument is not the shape this module can read. */
  | 'invalidInput'
  /** Two documents claim the same id, so the report could not name them apart. */
  | 'duplicateId'
  /** An option is missing, out of range, contradictory, or misspelled. */
  | 'badOption'
  /** A pair of documents has no defined Jaccard similarity, usually 0 over 0. */
  | 'undefinedSimilarity'
  /** A connected component is too large to audit exactly, which is the chaining signature. */
  | 'componentTooLarge'
  /** A document fits inside more than one cohesive cluster and the policy says stop. */
  | 'ambiguousMembership'
  /** An invariant this module promises about its own output did not hold. */
  | 'internal';

export class NearDupError extends Error {
  readonly code: NearDupErrorCode;

  constructor(message: string, code: NearDupErrorCode) {
    super(message);
    this.name = 'NearDupError';
    this.code = code;
  }
}

/**
 * Renders a sample of ids for an error message. Errors name the documents
 * they are about, because "some documents were too short" sends the caller
 * looking through the whole corpus by hand, and a corpus is exactly the
 * thing that is too big to look through by hand.
 */
export function nameList(values: readonly string[], limit = 5): string {
  const shown = values.slice(0, limit).map((value) => JSON.stringify(value));
  if (values.length <= limit) return shown.join(', ');
  return `${shown.join(', ')} and ${values.length - limit} more`;
}

/** Formats a similarity for an error message without printing seventeen digits. */
export function showScore(score: number): string {
  return score.toFixed(4).replace(/0+$/, '').replace(/\.$/, '');
}
