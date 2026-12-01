import { describe, expect, it } from "vitest";

import { SUBJECT_COLORS, subjectColor } from "@/api/subjects";
import {
  annotationSymbol,
  authorshipLabel,
  dashAt,
  dashFor,
  DOTTED_DASH,
  draftColor,
  DRAFT_DASH,
  FLAG_MARK,
  legendRows,
  lineStyleOf,
  MATCH_COLORS,
  MATCH_TYPES,
  MATCH_WORDS,
  NO_SUBJECT_DRAFT_COLOR,
  outlineColor,
  personBacked,
  proposalLabel,
  strokeWidths,
  UNSET_VALUE_COLOR,
} from "@/lib/symbology";
import { LABEL_ANSWERS, SERVED_ATTRIBUTES, storedOf } from "@/test/labels";

describe("line style says whose shape it is", () => {
  it("a shape no person stands behind is dotted; a person's, an accepted tool's and one drawn here are solid", () => {
    for (const authorship of ["tool", "unattributed"] as const) {
      expect(lineStyleOf(authorship)).toBe("dotted");
      expect(personBacked(authorship)).toBe(false);
    }
    for (const authorship of ["person", "tool_accepted", undefined] as const) {
      expect(lineStyleOf(authorship)).toBe("solid");
      expect(personBacked(authorship)).toBe(true);
    }
  });

  it("a dotted stroke's dash scales with the width and a solid stroke has none", () => {
    expect(dashFor("dotted", 2)).toEqual([4, 4]);
    expect(dashFor("solid", 2)).toBeUndefined();
  });

  it("a dash pattern is stated in stroke widths and resolved at the stroke it is drawn on", () => {
    expect(dashAt(DRAFT_DASH, 0.5)).toEqual([2, 2]);
    expect(dashFor("dotted", 3)).toEqual([6, 6]);
    expect(DOTTED_DASH).toEqual([2, 2]);
  });
});

describe("outline color says match type while reviewing and subject otherwise", () => {
  it("answers the match color for a match type and the subject color for none", () => {
    for (const match of MATCH_TYPES) {
      expect(outlineColor("fruit", match)).toBe(MATCH_COLORS[match]);
    }
    expect(outlineColor("fruit", null)).toBe(subjectColor("fruit"));
  });

  it("a shape being drawn takes the active subject's color and the neutral draft color with none", () => {
    expect(draftColor("fruit")).toBe(subjectColor("fruit"));
    expect(draftColor(null)).toBe(NO_SUBJECT_DRAFT_COLOR);
  });

  it("the match colors and the flag mark are distinct from each other", () => {
    const colors = [...Object.values(MATCH_COLORS), FLAG_MARK.color];
    expect(new Set(colors).size).toBe(colors.length);
  });
});

describe("labels", () => {
  it("names a person's shape by its subject alone and a tool's by its authorship", () => {
    expect(authorshipLabel("fruit", "person")).toBe("fruit");
    expect(authorshipLabel("fruit", "tool")).toBe("fruit, tool");
    expect(authorshipLabel("fruit", "tool_accepted")).toBe("fruit, accepted tool");
    expect(authorshipLabel("fruit", "unattributed")).toBe("fruit, unattributed");
  });

  it("labels an unpaired proposal always and a paired one only while focused", () => {
    const unpaired = { subject: "fruit", score: 0.874, paired: null };
    const paired = { subject: "fruit", score: null, paired: 3 };
    expect(proposalLabel(unpaired, false)).toBe("fruit proposal 0.87");
    expect(proposalLabel(paired, false)).toBeNull();
    expect(proposalLabel(paired, true)).toBe("fruit proposal (pairs with an annotation)");
  });
});

describe("line widths scale with zoom", () => {
  it("grows on screen with the zoom and never with the image", () => {
    const far = strokeWidths(0.25);
    const near = strokeWidths(4);
    // On-screen width (image width times scale) grows mildly between the zooms.
    expect(near.boxStroke * 4).toBeGreaterThan(far.boxStroke * 0.25);
    // In image units it shrinks as the zoom grows, so a line never thickens with magnification.
    expect(near.boxStroke).toBeLessThan(far.boxStroke);
    expect(near.pointTickOuter * 4).toBeCloseTo(far.pointTickOuter * 0.25);
  });
});

/** The registry the load route served, one subject declaring one attribute, and a registry of two
 *  subjects declaring none. */
const SERVED = storedOf(LABEL_ANSWERS.registry_loaded).subjects;
const [SERVED_SUBJECT] = Object.keys(SERVED);
const [[ATTRIBUTE, { values: VALUES }]] = Object.entries(SERVED_ATTRIBUTES);
const PLAIN = { fruit: { description: "one fruit" }, leaf: { description: "one leaf" } };

describe("an annotation colored by its attribute value", () => {
  const shape = (attributes: Record<string, string>) => ({ subject: SERVED_SUBJECT, attributes });
  const args = { registry: SERVED, colorBy: "attribute" as const, focused: false };

  it("draws each value in the palette by its place and writes the value at it", () => {
    VALUES.forEach((value, i) => {
      expect(annotationSymbol(shape({ [ATTRIBUTE]: value }), { ...args, match: null })).toEqual({
        color: SUBJECT_COLORS[i],
        label: value,
      });
    });
  });

  it("draws an unset annotation in the unset color with no label until focused", () => {
    expect(annotationSymbol(shape({}), { ...args, match: null })).toEqual({
      color: UNSET_VALUE_COLOR,
      label: null,
    });
    expect(annotationSymbol(shape({}), { ...args, match: null, focused: true }).label).toBe(
      SERVED_SUBJECT,
    );
  });

  it("names a focused annotation's subject, its authorship and its value as separate facts", () => {
    const held = { ...shape({ [ATTRIBUTE]: VALUES[1] }), authorship: "tool_accepted" as const };
    expect(annotationSymbol(held, { ...args, match: null, focused: true }).label).toBe(
      `${SERVED_SUBJECT}, accepted tool, ${VALUES[1]}`,
    );
    expect(
      annotationSymbol(shape({ [ATTRIBUTE]: VALUES[1] }), { ...args, match: null, focused: true })
        .label,
    ).toBe(`${SERVED_SUBJECT}, ${VALUES[1]}`);
  });

  it("wins over the match color, and gives way to it colored by subject", () => {
    const held = shape({ [ATTRIBUTE]: VALUES[1] });
    expect(annotationSymbol(held, { ...args, match: "matched" }).color).toBe(SUBJECT_COLORS[1]);
    expect(annotationSymbol(held, { ...args, colorBy: "subject", match: "matched" })).toEqual({
      color: MATCH_COLORS.matched,
      label: VALUES[1],
    });
  });
});

/** The served registry with its attribute grown to `count` values, as adding values in the subject
 *  menu grows it. */
function grown(count: number) {
  const def = SERVED[SERVED_SUBJECT];
  const values = [
    ...VALUES,
    ...Array.from({ length: count - VALUES.length }, (_, i) => `value ${i + VALUES.length + 1}`),
  ];
  const attributes = {
    ...def.attributes,
    [ATTRIBUTE]: { ...SERVED_ATTRIBUTES[ATTRIBUTE], values },
  };
  return { registry: { [SERVED_SUBJECT]: { ...def, attributes } }, values };
}

/** The subject palette's entries beside a match color, which a person could take for it: the
 *  yellow beside Proposed, the magenta beside Labeled, the lime beside Matched. */
const BESIDE_A_MATCH = [SUBJECT_COLORS[2], SUBJECT_COLORS[3], SUBJECT_COLORS[5]];

describe("value colors stay apart from the match colors", () => {
  it("draws no value in a match color or in the palette entry beside one", () => {
    const { registry, values } = grown(SUBJECT_COLORS.length);
    const drawn = values.map(
      (value) =>
        annotationSymbol(
          { subject: SERVED_SUBJECT, attributes: { [ATTRIBUTE]: value } },
          { match: null, registry, colorBy: "attribute", focused: false },
        ).color,
    );
    for (const color of drawn) {
      expect(Object.values(MATCH_COLORS)).not.toContain(color);
      expect(BESIDE_A_MATCH).not.toContain(color);
    }
  });

  it("lists no two legend rows in one color, nor beside a match color, with staged sets drawn", () => {
    const { registry } = grown(3);
    const rows = legendRows(registry, true, "attribute").filter((r) => r.color !== "currentColor");
    const colors = rows.map((r) => r.color);
    expect(new Set(colors).size).toBe(colors.length);
    const valueRows = rows.filter((r) => r.text.startsWith(`${ATTRIBUTE}:`));
    for (const row of valueRows) expect(BESIDE_A_MATCH).not.toContain(row.color);
  });
});

describe("the legend is drawn from the constants", () => {
  it("lists each value of the attribute colored by and its unset color, and no row for its subject", () => {
    const rows = legendRows(SERVED, false, "attribute");
    expect(rows.slice(0, VALUES.length + 1).map((r) => [r.text, r.color])).toEqual([
      ...VALUES.map((value, i) => [`${ATTRIBUTE}: ${value}`, SUBJECT_COLORS[i]]),
      [`${ATTRIBUTE}: unset`, UNSET_VALUE_COLOR],
    ]);
    expect(rows.some((r) => r.subject === SERVED_SUBJECT)).toBe(false);
    expect(legendRows(SERVED, false, "subject")[0]).toMatchObject({ subject: SERVED_SUBJECT });
  });

  it("keeps the match types beside the values while reviewing, as proposals draw in them", () => {
    const rows = legendRows(SERVED, true, "attribute");
    expect(rows.map((r) => r.text)).toEqual(
      expect.arrayContaining([`${ATTRIBUTE}: ${VALUES[0]}`, ...Object.values(MATCH_WORDS)]),
    );
  });

  it("lists the subjects when not reviewing, then the line styles and the halo", () => {
    const rows = legendRows(PLAIN, false, "attribute");
    expect(rows.slice(0, 2).map((r) => [r.text, r.color, r.subject])).toEqual([
      ["fruit", subjectColor("fruit"), "fruit"],
      ["leaf", subjectColor("leaf"), "leaf"],
    ]);
    expect(rows.slice(2).map((r) => [r.style, !!r.halo, r.color, r.text])).toEqual([
      ["solid", false, "currentColor", "Solid: confirmed"],
      ["dotted", false, "currentColor", "Dotted: proposed"],
      ["solid", true, "currentColor", "Halo: selected"],
    ]);
  });

  it("lists every match type in its color while reviewing, naming no subject", () => {
    const rows = legendRows({ fruit: PLAIN.fruit }, true, "attribute");
    expect(rows.slice(0, MATCH_TYPES.length).map((r) => [r.text, r.color])).toEqual(
      MATCH_TYPES.map((m) => [MATCH_WORDS[m], MATCH_COLORS[m]]),
    );
    expect(rows.every((r) => r.subject === undefined)).toBe(true);
  });

  it("names each match type by what each side holds, never by a verdict on the labels", () => {
    expect(Object.values(MATCH_WORDS)).toEqual(["Matched", "Proposed", "Labeled"]);
  });
});
