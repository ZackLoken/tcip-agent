import type { ServedProposals } from "@/api/types.generated";
import type { ReviewSource } from "@/components/annotate/ReviewStrip";

/** A staged set's proposals as one bucket answered them for the photo. */
export interface StagedSet {
  bucket: string;
  answer: ServedProposals;
}

/** Who proposed a staged set: its proposals' recorded producer, else the bucket's first part, the
 *  producer it was staged under. */
function proposer({ bucket, answer }: StagedSet): string {
  return answer.proposals.find((p) => p.created_by)?.created_by ?? bucket.split("/")[0];
}

/** When a staged set was proposed, as its proposals record it, or null when none does. */
function proposedAt({ answer }: StagedSet): Date | null {
  const at = answer.proposals.find((p) => p.created_at)?.created_at;
  return at ? new Date(at) : null;
}

/** `at` in the person's own locale, to the minute or, with `seconds`, to the second. */
function readTime(at: Date, seconds: boolean): string {
  return at.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
    ...(seconds && { second: "2-digit" }),
  });
}

/** The sources a photo offers for review, each named for a person: each staged set by who
 *  proposed it and when, to the minute, or to the second where two would read alike, a set still
 *  alike numbered in order; and `chosen`, when it is none of them, by the name `offered` holds
 *  for it, else its bucket's name. */
export function reviewSources(
  staged: StagedSet[],
  chosen: string | null,
  offered: ReadonlyMap<string, string>,
): ReviewSource[] {
  const named = (seconds: boolean) =>
    staged.map((set) => {
      const at = proposedAt(set);
      return at ? `${proposer(set)}, ${readTime(at, seconds)}` : proposer(set);
    });
  const minutes = named(false);
  const precise = named(true);
  const alike = (names: string[], i: number) => names.filter((n) => n === names[i]).length > 1;
  const names = minutes.map((name, i) => (alike(minutes, i) ? precise[i] : name));
  const sources = staged.map(({ bucket }, i) => ({
    bucket,
    name: alike(names, i)
      ? `${names[i]} (${names.slice(0, i + 1).filter((n) => n === names[i]).length})`
      : names[i],
  }));
  if (chosen === null || staged.some(({ bucket }) => bucket === chosen)) return sources;
  return [...sources, { bucket: chosen, name: offered.get(chosen) ?? chosen }];
}
