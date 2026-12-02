import { describe, expect, it } from "vitest";

import { reviewSources } from "@/lib/reviewSources";
import { ANNOTATE_ANSWERS } from "@/test/annotate";

const { staged_proposals: STAGED, stagings, buckets } = ANNOTATE_ANSWERS;
const [BUCKET] = stagings.buckets;
const [{ created_by: PROPOSER, created_at: PROPOSED_AT }] = STAGED.proposals;

/** `at` read as the strip reads a time, to the minute or to the second. */
const read = (at: string, seconds: boolean) =>
  new Date(at).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
    ...(seconds && { second: "2-digit" }),
  });

describe("the review sources a photo offers", () => {
  it("names a staged set by who proposed it and when, never by its bucket", () => {
    const [source] = reviewSources([{ bucket: BUCKET, answer: STAGED }], null, new Map());
    expect(source).toEqual({ bucket: BUCKET, name: `${PROPOSER}, ${read(PROPOSED_AT!, false)}` });
    expect(source.name).not.toContain(BUCKET);
  });

  it("numbers two staged sets that read alike to the second, in order", () => {
    const sets = [
      { bucket: BUCKET, answer: STAGED },
      { bucket: `${BUCKET} again`, answer: STAGED },
    ];
    const name = `${PROPOSER}, ${read(PROPOSED_AT!, true)}`;
    expect(reviewSources(sets, null, new Map()).map((s) => s.name)).toEqual([
      `${name} (1)`,
      `${name} (2)`,
    ]);
  });

  it("keeps a chosen source the photo holds no set of, under the name it was offered by", () => {
    const offered = new Map([[buckets.review, "sam, Jan 1"]]);
    expect(reviewSources([], buckets.review, offered)).toEqual([
      { bucket: buckets.review, name: "sam, Jan 1" },
    ]);
    expect(reviewSources([{ bucket: BUCKET, answer: STAGED }], BUCKET, offered)).toHaveLength(1);
  });
});
