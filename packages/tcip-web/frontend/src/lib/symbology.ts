/**
 * The Annotate canvas' symbology, one rule per channel, stated once for the overlays, the legend
 * and the agent's canvas mirror: line style says whose shape it is, outline color says an
 * annotation's attribute value where the person colors by it and its subject declares one, else
 * match type while proposals are shown and subject otherwise, every outline sits on a dark casing,
 * focus is a halo under the item's own stroke, and line widths derive from the zoom.
 */

import { SUBJECT_COLORS, subjectColor } from "@/api/subjects";
import type { Authorship, RegistrySubjects, ServedProposal } from "@/api/types.generated";
import type { CanvasAnnotation, ColorBy } from "@/store/types";

/** Whose shape it is: a person's (or one a person accepted) draws solid, a tool's unaccepted
 *  shape, one with no recorded producer and every proposal draw dotted. */
export type LineStyle = "solid" | "dotted";

/** Whether a person stands behind a shape: the backend classifies it a person's own or a tool's
 *  that a person signed off, or it was drawn in this editor and has no classification yet
 *  (`undefined`). The one reading the line style and the review status share. */
export function personBacked(authorship: Authorship | undefined): boolean {
  return authorship === undefined || authorship === "person" || authorship === "tool_accepted";
}

export function lineStyleOf(authorship: Authorship | undefined): LineStyle {
  return personBacked(authorship) ? "solid" : "dotted";
}

/** A dash pattern as (on, off) lengths in stroke widths, so it scales with the stroke on the
 *  canvas and in the agent's render alike. */
export type DashUnits = [number, number];

/** The pattern of a dotted stroke, the owner's choice on screen (2026-10-20). */
export const DOTTED_DASH: DashUnits = [2, 2];

/** The pattern of a shape still being drawn: its rubber band and the box dragged out. */
export const DRAFT_DASH: DashUnits = [4, 4];

/** A dash pattern in the canvas's own length unit at a stroke width. */
export function dashAt(units: DashUnits, width: number): number[] {
  return units.map((u) => u * width);
}

/** The dash pattern of a style in stroke widths; none for a solid stroke. */
export function dashUnitsFor(style: LineStyle): DashUnits | undefined {
  return style === "dotted" ? DOTTED_DASH : undefined;
}

/** The dash array for a style at a stroke width; none for a solid stroke. */
export function dashFor(style: LineStyle, width: number): number[] | undefined {
  const units = dashUnitsFor(style);
  return units && dashAt(units, width);
}

/** How the labels and the shown bucket's proposals agree about one object: both hold it, only
 *  the bucket proposes it, or only the labels hold it. The names say what is on each side and
 *  nothing about which side is right, which is what the review decides. */
export const MATCH_TYPES = ["matched", "proposal_only", "annotation_only"] as const;
export type MatchType = (typeof MATCH_TYPES)[number];

/** Match colors, set by eye against the canvas surface and apart from each other; provisional. */
export const MATCH_COLORS: Record<MatchType, string> = {
  matched: "#5BD17A",
  proposal_only: "#FFD54A",
  annotation_only: "#C77DFF",
};

export const MATCH_WORDS: Record<MatchType, string> = {
  matched: "Matched",
  proposal_only: "Proposed",
  annotation_only: "Labeled",
};

/** What each match type holds, and the detection reading it has if the labels are complete. */
export const MATCH_HINTS: Record<MatchType, string> = {
  matched: "The labels and the bucket both hold it (a true positive if the labels are complete)",
  proposal_only:
    "The bucket proposes it and the labels do not hold it: a missed label or a false positive",
  annotation_only:
    "The labels hold it and the bucket does not propose it (a false negative if the label is right)",
};

/** The casing: a dark translucent rim around every outline, so a light outline stays legible
 *  over a light image. On screen it is the stroke's own shadow, blurred to `widthFactor` stroke
 *  widths; the agent's render draws it as a stroke that much wider. Set by eye, provisional. */
export const CASING = { color: "#000000", opacity: 0.6, widthFactor: 2 } as const;

/** The shadow props that draw the casing under a Konva stroke of `width`. */
export function casingShadow(width: number) {
  return {
    shadowColor: CASING.color,
    shadowOpacity: CASING.opacity,
    shadowBlur: width * CASING.widthFactor,
    shadowOffset: { x: 0, y: 0 },
    shadowForStrokeEnabled: true,
  };
}

/** The focus halo: a wider translucent stroke under the focused item's own and over its
 *  casing; set by eye, provisional. */
export const FOCUS_HALO = { color: "#FFFFFF", opacity: 0.55, widthFactor: 3 } as const;

/** The mark an open flag draws at its place; set by eye, provisional. */
export const FLAG_MARK = { color: "#FF5C8A", glyph: "⚑" } as const;

/** An item's outline color: its match type while proposals are shown, its subject otherwise. */
export function outlineColor(subject: string, match: MatchType | null): string {
  return match === null ? subjectColor(subject) : MATCH_COLORS[match];
}

/** The outline of an annotation holding no value of the attribute its color says. Its source is
 *  the `--color-tcip-muted` token in index.css, copied since no script reads the tokens. */
export const UNSET_VALUE_COLOR = "#a4a89a";

// Provisional, by eye on the legend: the yellow, lime and magenta read as Proposed, Matched, Labeled.
const BESIDE_A_MATCH_COLOR = new Set(["#FFFF00", "#00FF00", "#FF00FF"]);

/** The colors attribute values draw in, by a value's place: the subject palette less the entries
 *  a person could take for a match color. */
export const VALUE_COLORS = SUBJECT_COLORS.filter((color) => !BESIDE_A_MATCH_COLOR.has(color));

/** One attribute a subject declares: its name and its values in the registry's order. */
export interface DeclaredAttribute {
  name: string;
  values: string[];
}

/** The first attribute `subject` declares in `registry`, the one the digits set and annotations
 *  are colored and labeled by; none when it declares none. */
export function firstAttribute(
  registry: RegistrySubjects,
  subject: string,
): DeclaredAttribute | null {
  const [first] = Object.entries(registry[subject]?.attributes ?? {});
  return first ? { name: first[0], values: first[1].values } : null;
}

/** A value's color: the `VALUE_COLORS` entry at the value's place among its attribute's `values`,
 *  wrapping; a value absent or not among them draws `UNSET_VALUE_COLOR`. */
export function valueColor(values: readonly string[], value: string | undefined): string {
  const at = value === undefined ? -1 : values.indexOf(value);
  return at === -1 ? UNSET_VALUE_COLOR : VALUE_COLORS[at % VALUE_COLORS.length];
}

/** How the canvas and the agent's mirror draw one annotation: by `colorBy` "attribute", the color
 *  of its value of its subject's first attribute, else `outlineColor` by its `match`; and its
 *  label, the value it holds of that attribute, led while it is focused by its subject and
 *  authorship, each part set off by a comma. */
export function annotationSymbol(
  shape: Pick<CanvasAnnotation, "subject" | "attributes" | "authorship">,
  args: {
    match: MatchType | null;
    registry: RegistrySubjects;
    colorBy: ColorBy;
    focused: boolean;
  },
): { color: string; label: string | null } {
  const attribute = firstAttribute(args.registry, shape.subject);
  const value = attribute ? shape.attributes[attribute.name] : undefined;
  const color =
    args.colorBy === "attribute" && attribute
      ? valueColor(attribute.values, value)
      : outlineColor(shape.subject, args.match);
  const named = args.focused ? authorshipLabel(shape.subject, shape.authorship) : null;
  const label = [named, value].filter((part) => part).join(", ");
  return { color, label: label || null };
}

/** The focused item's label: the subject name, with the authorship appended for a shape no person
 *  stands behind (", tool", ", unattributed") and ", accepted tool" for one a person has since
 *  accepted. */
export function authorshipLabel(subject: string, authorship?: Authorship): string {
  if (authorship === "tool_accepted") return `${subject}, accepted tool`;
  return personBacked(authorship) ? subject : `${subject}, ${authorship}`;
}

/** The label a proposal carries, or none: the focused proposal and every unpaired one are
 *  labeled, with the subject and score, naming the pairing when there is one. */
export function proposalLabel(
  p: Pick<ServedProposal, "subject" | "score" | "paired">,
  focused: boolean,
): string | null {
  if (!focused && p.paired !== null) return null;
  const scored = p.score !== null ? ` ${p.score.toFixed(2)}` : "";
  return `${p.subject} proposal${scored}${p.paired !== null ? " (pairs with an annotation)" : ""}`;
}

/** The stroke of a shape being drawn while no subject is active. */
export const NO_SUBJECT_DRAFT_COLOR = "#FFE7B1";

/** The stroke of the polygon in progress and of the held prompts: the active subject's color, the
 *  neutral draft color while none is active. */
export function draftColor(activeSubject: string | null): string {
  return activeSubject ? subjectColor(activeSubject) : NO_SUBJECT_DRAFT_COLOR;
}

/** The line style of a held prompt point; a held prompt box draws `DRAFT_DASH` as a draft. */
export const PROMPT_POINT_STYLE: LineStyle = "dotted";

/** The line style of every proposal. */
export const PROPOSAL_STYLE: LineStyle = "dotted";

/** Screen-pixel reach of a placed point's mark, which is also its grab radius. */
export const POINT_HIT_CANVAS = 11;

/** The screen radius a vertex and a box handle are drawn from, the drawn size alone (a grab's reach
 *  is the hit test's). Provisional, set by the owner's eye at the screen. */
const VERTEX_HANDLE_RADIUS = 2;

/** Every stroke, handle and label size at zoom scale `s`, resolved in screen pixels and then
 *  divided by the scale once, so a width grows mildly with zoom on screen and never with the
 *  image. */
export function strokeWidths(s: number) {
  const scaleLineW = 1 / s;
  const vertScreen = Math.max(1.5, Math.min(VERTEX_HANDLE_RADIUS * (1.6 - s * 0.2), 6));
  const selScreen = Math.max(vertScreen + 0.5, Math.min(VERTEX_HANDLE_RADIUS * (2.2 - s * 0.2), 8));
  return {
    scaleLineW,
    boxStroke: Math.max(1, Math.min(2 + s * 0.5, 6)) * scaleLineW,
    polyStroke: Math.max(1, Math.min(2.5 + s * 0.5, 7)) * scaleLineW,
    vertR: vertScreen * scaleLineW,
    selVertR: selScreen * scaleLineW,
    labelSize: Math.max(8, Math.min(Math.round(9 * (0.6 + s * 0.4)), 18)) * scaleLineW,
    pointCoreR: 3.5 * scaleLineW,
    pointSelCoreR: 5 * scaleLineW,
    pointTickInner: 6.5 * scaleLineW,
    pointTickOuter: POINT_HIT_CANVAS * scaleLineW,
  };
}

/** One legend row: a swatch drawn with the same color and line style the canvas uses, beside the
 *  name of what draws so. */
export interface LegendRow {
  color: string;
  style: LineStyle;
  text: string;
}

/** The legend's rows, by the rules `annotationSymbol` and `outlineColor` draw with: the active
 *  subject's values while the canvas colors by an attribute it declares, else, while no review
 *  source is drawn, each shown subject; the match types the canvas draws while one is; then the
 *  drawn source's name, dotted as its proposals are. */
export function legendRows(args: {
  registry: RegistrySubjects;
  activeSubject: string | null;
  colorBy: ColorBy;
  hiddenSubjects: readonly string[];
  /** The name of the review source drawn on the canvas, or null while none is. */
  source: string | null;
}): LegendRow[] {
  const attribute =
    args.colorBy === "attribute" && args.activeSubject
      ? firstAttribute(args.registry, args.activeSubject)
      : null;
  const reviewing = args.source !== null;
  const colors: LegendRow[] = attribute
    ? attribute.values.map((value) => ({
        color: valueColor(attribute.values, value),
        style: "solid",
        text: value,
      }))
    : reviewing
      ? []
      : Object.keys(args.registry)
          .filter((subject) => !args.hiddenSubjects.includes(subject))
          .map((subject) => ({ color: subjectColor(subject), style: "solid", text: subject }));
  // Colored by an attribute, an annotation of a subject declaring one draws its value's color, so
  // while every shown subject declares one only proposals draw a match.
  const shown = Object.keys(args.registry).filter((s) => !args.hiddenSubjects.includes(s));
  const drawnMatches =
    args.colorBy === "attribute" && shown.every((s) => firstAttribute(args.registry, s))
      ? MATCH_TYPES.filter((match) => match !== "annotation_only")
      : MATCH_TYPES;
  const matches: LegendRow[] = reviewing
    ? drawnMatches.map((match) => ({
        color: MATCH_COLORS[match],
        style: "solid",
        text: MATCH_WORDS[match],
      }))
    : [];
  const source: LegendRow[] =
    args.source === null ? [] : [{ color: "currentColor", style: "dotted", text: args.source }];
  return [...colors, ...matches, ...source];
}
