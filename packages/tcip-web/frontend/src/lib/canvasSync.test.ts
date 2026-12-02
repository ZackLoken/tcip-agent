import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { SUBJECT_COLORS, subjectColor } from "@/api/subjects";
import {
  buildAnnotateShapes,
  computeViewport,
  createCanvasPusher,
  notifyCanvasStateRequest,
  onCanvasStateRequest,
  shapeVisible,
  type CanvasStateBody,
} from "@/lib/canvasSync";
import { draftStrokes } from "@/lib/draftStrokes";
import { ringsBbox } from "@/lib/polygonGeometry";
import type { MatchTypes, ReviewItem } from "@/lib/reviewItems";
import {
  CASING,
  DOTTED_DASH,
  DRAFT_DASH,
  FLAG_MARK,
  FOCUS_HALO,
  MATCH_COLORS,
  NO_SUBJECT_DRAFT_COLOR,
  UNSET_VALUE_COLOR,
} from "@/lib/symbology";
import { useStore } from "@/store";
import type { Box, PointShape, Proposal } from "@/store/types";
import { ANNOTATE_ANSWERS, loadOf } from "@/test/annotate";
import { canvasBody } from "@/test/canvasBody";
import {
  LABEL_ANSWERS,
  SERVED_ATTRIBUTES,
  servedFlag,
  servedProposal,
  storedOf,
} from "@/test/labels";
import { RAW_SELECTION } from "@/test/store";

const RED = subjectColor("subject_a");
const OTHER = subjectColor("other");
/** The store's held prompts before any is placed. */
const NO_PROMPTS = useStore.getState().annotateUi.pendingPrompts;

const focusOn = (shape: ReviewItem["shape"], ref: number): ReviewItem => ({
  kind: "annotation",
  shape,
  ref,
  annotation: { subject: "", attributes: {}, iscrowd: false },
  bbox: [0, 0, 0, 0],
  match: null,
  at: [0, 0],
  flags: [],
});

const HALO = {
  color: FOCUS_HALO.color,
  opacity: FOCUS_HALO.opacity,
  width_factor: FOCUS_HALO.widthFactor,
};

describe("computeViewport", () => {
  it("maps pan/zoom to the visible image region", () => {
    const v = computeViewport(
      { scale: 2, offset_x: -100, offset_y: -40 },
      { w: 400, h: 200 },
      1000,
      800,
    );
    expect(v).toEqual({ x: 50, y: 20, w: 200, h: 100, scale: 2 });
  });

  it("clamps to the image bounds", () => {
    const v = computeViewport(
      { scale: 1, offset_x: 50, offset_y: 50 },
      { w: 400, h: 200 },
      100,
      80,
    );
    expect(v).toEqual({ x: 0, y: 0, w: 100, h: 80, scale: 1 });
  });

  it("returns null when nothing of the image is visible", () => {
    const v = computeViewport(
      { scale: 1, offset_x: -5000, offset_y: 0 },
      { w: 400, h: 200 },
      100,
      80,
    );
    expect(v).toBeNull();
  });
});

describe("buildAnnotateShapes", () => {
  const base = {
    boxes: [] as Box[],
    points: [] as PointShape[],
    polygons: [
      {
        rings: [
          [
            [0, 0],
            [10, 0],
            [10, 10],
          ],
        ] as [number, number][][],
        subject: "subject_a",
        attributes: {},
        iscrowd: false,
      },
      {
        rings: [
          [
            [20, 20],
            [30, 20],
            [30, 30],
          ],
        ] as [number, number][][],
        subject: "other",
        attributes: {},
        iscrowd: false,
      },
    ],
    mode: "polygon",
    activeSubject: "subject_a",
    hiddenSubjects: [],
    colorFor: subjectColor,
    registry: {},
    colorBy: "attribute" as const,
    pendingPrompts: NO_PROMPTS,
  };

  it("filters polygon mode to the active subject, colors from the GUI, unlabeled at rest", () => {
    const shapes = buildAnnotateShapes(base);
    expect(shapes).toHaveLength(1); // "other" filtered out (not focused)
    expect(shapes[0]).toMatchObject({ kind: "polygon", color: RED, tag: "gt" });
    expect(shapes[0].label).toBeNull();
    expect(shapes[0].halo).toBeNull();
  });

  it("every committed shape carries the casing, focused or not", () => {
    const casing = {
      color: CASING.color,
      opacity: CASING.opacity,
      width_factor: CASING.widthFactor,
    };
    expect(buildAnnotateShapes(base)[0]).toMatchObject({ casing });
    const focused = buildAnnotateShapes({ ...base, focused: focusOn("polygon", 1) });
    expect(focused.every((s) => "casing" in s)).toBe(true);
  });

  it("a focused polygon of another subject is included, haloed and labeled, its color kept", () => {
    const shapes = buildAnnotateShapes({ ...base, focused: focusOn("polygon", 1) });
    expect(shapes).toHaveLength(2);
    expect(shapes[1]).toMatchObject({ color: OTHER, halo: HALO, label: "other" });
  });

  it("an in-progress drawing rides along as a dashed polyline in the active subject's color", () => {
    // The mirror must match the real canvas's InProgressPolygon stroke, the active subject's color:
    // a divergence here is what capture_live_canvas would show that the breeder's own screen does not.
    const draft = draftStrokes({
      mode: "polygon",
      currentPolygon: [
        [1, 1],
        [2, 2],
      ],
      polygonColor: RED,
      cutStart: null,
      cursor: null,
    });
    expect(buildAnnotateShapes({ ...base, draft }).at(-1)).toMatchObject({
      kind: "polyline",
      tag: "in_progress",
      dash: DRAFT_DASH,
      color: RED,
      label: "drawing",
    });
  });

  it("a pending cut and the cursor ride as the laid start and a tail that draws no vertex dot", () => {
    const draft = draftStrokes({
      mode: "polygon",
      currentPolygon: [],
      polygonColor: RED,
      cutStart: { point: [3, 4], color: "#123456" },
      cursor: [5, 6],
    });
    const [start, tail] = buildAnnotateShapes({ ...base, draft }).slice(-2);
    expect(start).toMatchObject({ label: "cut", points: [[3, 4]], color: "#123456" });
    expect(start).toMatchObject({ vertices: true });
    expect(tail).toMatchObject({
      points: [
        [3, 4],
        [5, 6],
      ],
      vertices: false,
    });
  });

  it("hiding every subject hides every committed shape and no draft, exactly like the canvas", () => {
    const draft = draftStrokes({
      mode: "polygon",
      currentPolygon: [[1, 1]],
      polygonColor: RED,
      cutStart: null,
      cursor: null,
    });
    expect(buildAnnotateShapes({ ...base, hiddenSubjects: ["subject_a", "other"] })).toEqual([]);
    expect(
      buildAnnotateShapes({ ...base, hiddenSubjects: ["subject_a", "other"], draft }),
    ).toHaveLength(1);
    expect(
      buildAnnotateShapes({
        ...base,
        hiddenSubjects: ["subject_a", "other"],
        mode: "box",
        drawingBox: { x1: 1, y1: 2, x2: 3, y2: 4, subject: "subject_a" },
      }),
    ).toHaveLength(1);
  });

  it("box mode renders the active-subject editable boxes solid (the 'other' subject filtered out)", () => {
    const shapes = buildAnnotateShapes({
      ...base,
      mode: "box",
      polygons: [], // isolate the editable-box behavior from the derived-box overlay
      boxes: [
        {
          x1: 12,
          y1: 7,
          x2: 41,
          y2: 23,
          subject: base.activeSubject,
          attributes: {},
          iscrowd: false,
        },
        { x1: 60, y1: 3, x2: 71, y2: 19, subject: "other", attributes: {}, iscrowd: false },
      ],
    });
    // Only the active subject's real box renders, solid (editable).
    expect(shapes).toHaveLength(1);
    expect(shapes[0]).toMatchObject({ kind: "box", xyxy: [12, 7, 41, 23] });
    expect(shapes[0].dash).toBeNull();
  });

  it("an editable box keeps x before y in the wire tuple its renderer reads", () => {
    // Pairwise-distinct coordinates so a slip in the server-consumed [x1, y1, x2, y2] order cannot hide.
    const shapes = buildAnnotateShapes({
      ...base,
      mode: "box",
      polygons: [],
      boxes: [
        {
          x1: 33.04,
          y1: 6.06,
          x2: 90.11,
          y2: 58.02,
          subject: base.activeSubject,
          attributes: {},
          iscrowd: false,
        },
      ],
    });
    expect(shapes).toHaveLength(1);
    expect(shapes[0]).toMatchObject({ xyxy: [33, 6.1, 90.1, 58] });
  });

  it("box mode adds one read-only derived box per active-subject polygon, === ringsBbox, unlabeled", () => {
    // Mirrors the canvas overlay: a polygon's detection footprint shows while boxing, and its coords
    // are exactly ringsBbox, never a stored box; it draws in the polygon's own line style.
    const shapes = buildAnnotateShapes({ ...base, mode: "box", boxes: [] });
    const derived = shapes.filter((s) => s.kind === "box");
    expect(derived).toHaveLength(1); // only the active "subject_a" polygon; "other" is filtered out
    expect(derived[0]).toMatchObject({ xyxy: ringsBbox(base.polygons[0].rings) });
    expect(derived[0].label).toBeNull();
    expect(derived[0].dash).toBeNull();
  });

  it("pushes every ring of a multi-ring polygon, sharing its color, labeled once when focused", () => {
    // The agent's view of the canvas must not drop a region either: an occlusion-split subject_a is one
    // annotation drawn as two paths (render_canvas_state draws one path per shape entry).
    const multi = {
      rings: [
        [
          [0, 0],
          [10, 0],
          [10, 10],
        ],
        [
          [40, 40],
          [60, 40],
          [60, 60],
        ],
      ] as [number, number][][],
      subject: "subject_a",
      attributes: {},
      iscrowd: false,
    };
    const shapes = buildAnnotateShapes({
      ...base,
      polygons: [multi],
      focused: focusOn("polygon", 0),
    });
    expect(shapes).toHaveLength(2);
    expect(shapes.map((s) => ("points" in s ? s.points : null))).toEqual(multi.rings);
    expect(shapes.every((s) => s.color === RED && s.tag === "gt" && s.halo)).toBe(true);
    // Labeled once: a two-part subject_a is one subject_a, not two.
    expect(shapes.filter((s) => s.label === "subject_a")).toHaveLength(1);
  });

  it("box mode derives one box spanning every ring of a multi-ring polygon", () => {
    const multi = {
      rings: [
        [
          [0, 0],
          [10, 0],
          [10, 10],
        ],
        [
          [40, 40],
          [60, 40],
          [60, 60],
        ],
      ] as [number, number][][],
      subject: "subject_a",
      attributes: {},
      iscrowd: false,
    };
    const shapes = buildAnnotateShapes({ ...base, mode: "box", boxes: [], polygons: [multi] });
    const derived = shapes.filter((s) => s.kind === "box");
    expect(derived).toHaveLength(1);
    expect(derived[0]).toMatchObject({ xyxy: [0, 0, 60, 60] });
  });

  it("point mode pushes each active-subject point as its own point shape (no box, no path)", () => {
    // The agent's view of the canvas has to include placed points, and it must not see a box the
    // annotation never claimed: a fabricated extent here is the exact hazard Point warns about.
    const shapes = buildAnnotateShapes({
      ...base,
      mode: "point",
      polygons: [],
      points: [
        { x: 5.06, y: 7.04, subject: "subject_a", attributes: {}, iscrowd: false },
        { x: 50, y: 60, subject: "other", attributes: {}, iscrowd: false },
      ],
    });
    expect(shapes).toHaveLength(1); // "other" filtered out, exactly like the box/polygon rules
    expect(shapes[0]).toMatchObject({
      kind: "point",
      points: [[5.1, 7]], // rounded like every other pushed coordinate
      color: RED,
      tag: "gt",
    });
    expect(shapes[0]).not.toHaveProperty("xyxy");
  });

  it("the focused point is pushed haloed in its own color, and no point draws outside point mode", () => {
    const points = [{ x: 5, y: 7, subject: "other", attributes: {}, iscrowd: false }];
    const focused = buildAnnotateShapes({
      ...base,
      mode: "point",
      polygons: [],
      points,
      focused: focusOn("point", 0),
    });
    expect(focused).toHaveLength(1); // included despite the subject filter, like a focused polygon
    expect(focused[0]).toMatchObject({ color: OTHER, halo: HALO, label: "other" });

    // Focus belongs to the tool: in box mode no point draws, focused or not.
    const inBoxMode = buildAnnotateShapes({
      ...base,
      mode: "box",
      boxes: [],
      polygons: [],
      points: [...points, { x: 9, y: 9, subject: "subject_a", attributes: {}, iscrowd: false }],
      focused: focusOn("point", 0),
    });
    expect(inBoxMode.filter((s) => s.kind === "point")).toHaveLength(0);
  });

  it("point mode draws no boxes and no derived boxes (nothing but its own points)", () => {
    const shapes = buildAnnotateShapes({
      ...base,
      mode: "point",
      boxes: [{ x1: 0, y1: 0, x2: 5, y2: 5, subject: "subject_a", attributes: {}, iscrowd: false }],
      points: [{ x: 1, y: 1, subject: "subject_a", attributes: {}, iscrowd: false }],
    });
    expect(shapes.filter((s) => s.kind === "box")).toHaveLength(0);
    expect(shapes.filter((s) => s.kind === "point")).toHaveLength(1);
  });

  it("hiding a subject hides its points too", () => {
    expect(
      buildAnnotateShapes({
        ...base,
        mode: "point",
        hiddenSubjects: ["subject_a"],
        points: [{ x: 1, y: 1, subject: "subject_a", attributes: {}, iscrowd: false }],
      }),
    ).toEqual([]);
  });

  it("a tool's box pushes dashed and, when focused, the authorship suffix in its label", () => {
    const boxes = [
      {
        x1: 0,
        y1: 0,
        x2: 5,
        y2: 5,
        subject: "subject_a",
        attributes: {},
        iscrowd: false,
        authorship: "tool" as const,
      },
    ];
    const atRest = buildAnnotateShapes({ ...base, mode: "box", polygons: [], boxes });
    expect(atRest).toHaveLength(1);
    expect(atRest[0]).toMatchObject({ dash: DOTTED_DASH });
    expect(atRest[0].label).toBeNull();
    const focused = buildAnnotateShapes({
      ...base,
      mode: "box",
      polygons: [],
      boxes,
      focused: focusOn("box", 0),
    });
    expect(focused[0]).toMatchObject({ dash: DOTTED_DASH, halo: HALO, label: "subject_a, tool" });
  });

  it("a person's box pushes solid", () => {
    const shapes = buildAnnotateShapes({
      ...base,
      mode: "box",
      polygons: [],
      boxes: [
        {
          x1: 0,
          y1: 0,
          x2: 5,
          y2: 5,
          subject: "subject_a",
          attributes: {},
          iscrowd: false,
          authorship: "person",
        },
      ],
    });
    expect(shapes[0].dash).toBeNull();
  });

  it("a tool's polygon and a tool's point push dashed", () => {
    const polygon = buildAnnotateShapes({
      ...base,
      polygons: [{ ...base.polygons[0], authorship: "tool" }],
    });
    expect(polygon[0].dash).toEqual(DOTTED_DASH);
    const point = buildAnnotateShapes({
      ...base,
      mode: "point",
      polygons: [],
      points: [
        { x: 1, y: 1, subject: "subject_a", attributes: {}, iscrowd: false, authorship: "tool" },
      ],
    });
    expect(point[0].dash).toEqual(DOTTED_DASH);
  });

  it("a tool's polygon's derived box draws dashed like the polygon it belongs to", () => {
    const shapes = buildAnnotateShapes({
      ...base,
      mode: "box",
      boxes: [],
      polygons: [{ ...base.polygons[0], authorship: "tool" }],
    });
    const derived = shapes.find((s) => s.kind === "box")!;
    expect(derived.dash).toEqual(DOTTED_DASH);
    expect(derived.label).toBeNull();
  });

  it("box mode draws no polygon outline, and the rubber-band box rides along", () => {
    const shapes = buildAnnotateShapes({
      ...base,
      mode: "box",
      boxes: [],
      drawingBox: { x1: 50, y1: 50, x2: 40, y2: 60, subject: "other" },
    });
    expect(shapes.some((s) => s.kind === "polygon")).toBe(false);
    const rubber = shapes.find((s) => s.tag === "in_progress")!;
    expect(rubber).toMatchObject({ kind: "box", xyxy: [40, 50, 50, 60], dash: DRAFT_DASH });
  });

  it("the rubber-band box takes its own subject's color, not the active subject's", () => {
    const shapes = buildAnnotateShapes({
      ...base,
      mode: "box",
      boxes: [],
      drawingBox: { x1: 1, y1: 2, x2: 3, y2: 4, subject: "other" },
    });
    expect(shapes.find((s) => s.tag === "in_progress")?.color).toBe(OTHER);
    expect(OTHER).not.toBe(RED);
  });

  it("pushes each placed flag as a mark carrying its comment", () => {
    const shapes = buildAnnotateShapes({
      ...base,
      flagMarks: [
        {
          at: [12.04, 30],
          flag: servedFlag({
            text: "open?",
            target: { point: [12.04, 30], subject: "subject_a" },
          }),
        },
      ],
    });
    expect(shapes.at(-1)).toMatchObject({
      kind: "point",
      points: [[12, 30]],
      color: FLAG_MARK.color,
      tag: "flag",
    });
    expect(shapes.at(-1)?.label).toContain("open?");
  });

  it("pushes a placed flag with every subject hidden beside no committed shape, as the canvas draws it", () => {
    const shapes = buildAnnotateShapes({
      ...base,
      hiddenSubjects: ["subject_a", "other"],
      flagMarks: [
        {
          at: [12.04, 30],
          flag: servedFlag({
            text: "open?",
            target: { point: [12.04, 30], subject: "subject_a" },
          }),
        },
      ],
    });
    expect(shapes).toEqual([
      expect.objectContaining({ kind: "point", points: [[12, 30]], tag: "flag" }),
    ]);
  });

  it("colors every shape by its match type while reviewing, the subject color otherwise", () => {
    const boxes = [
      {
        x1: 0,
        y1: 0,
        x2: 5,
        y2: 5,
        subject: "subject_a",
        attributes: {},
        iscrowd: false,
        index: 0,
      },
      {
        x1: 10,
        y1: 10,
        x2: 15,
        y2: 15,
        subject: "subject_a",
        attributes: {},
        iscrowd: false,
        index: 1,
      },
    ];
    const reviewing = buildAnnotateShapes({
      ...base,
      mode: "box",
      polygons: [],
      boxes,
      matches: { boxes: ["matched", "annotation_only"], polygons: [], points: [] },
    });
    expect(reviewing.map((s) => s.color)).toEqual([
      MATCH_COLORS.matched,
      MATCH_COLORS.annotation_only,
    ]);
    const plain = buildAnnotateShapes({ ...base, mode: "box", polygons: [], boxes });
    expect(plain.every((s) => s.color === RED)).toBe(true);
  });

  it("mirrors a box colored and labeled by its attribute value, as the canvas draws it", () => {
    const registry = storedOf(LABEL_ANSWERS.registry_loaded).subjects;
    const [subject] = Object.keys(registry);
    const [[attribute, { values }]] = Object.entries(SERVED_ATTRIBUTES);
    const box = (value?: string): Box => ({
      x1: 0,
      y1: 0,
      x2: 5,
      y2: 5,
      subject,
      attributes: value === undefined ? {} : { [attribute]: value },
      iscrowd: false,
    });
    const boxes = [box(values[1]), box()];
    const matches: MatchTypes = { boxes: ["matched", "annotation_only"], polygons: [], points: [] };
    const shapes = buildAnnotateShapes({
      ...base,
      registry,
      mode: "box",
      activeSubject: subject,
      polygons: [],
      boxes,
      matches,
    });
    expect(shapes.map((s) => [s.color, s.label])).toEqual([
      [SUBJECT_COLORS[1], values[1]],
      [UNSET_VALUE_COLOR, null],
    ]);
  });

  it("mirrors a tool's unaccepted box holding the third value apart from the proposal yellow", () => {
    const served = storedOf(LABEL_ANSWERS.registry_loaded).subjects;
    const [subject] = Object.keys(served);
    const [[attribute, def]] = Object.entries(SERVED_ATTRIBUTES);
    // The registry grown to a third value, as adding a value in the Subjects pane grows it.
    const third = `${def.values.at(-1)} later`;
    const registry = {
      [subject]: {
        ...served[subject],
        attributes: { [attribute]: { ...def, values: [...def.values, third] } },
      },
    };
    const [shape] = buildAnnotateShapes({
      ...base,
      registry,
      mode: "box",
      activeSubject: subject,
      polygons: [],
      boxes: [
        {
          x1: 0,
          y1: 0,
          x2: 5,
          y2: 5,
          subject,
          attributes: { [attribute]: third },
          iscrowd: false,
          authorship: "tool",
        },
      ],
    });
    expect(shape.dash).toEqual(DOTTED_DASH);
    // Proposals draw dotted in the proposal color; the palette's yellow sits beside it.
    expect([MATCH_COLORS.proposal_only, SUBJECT_COLORS[2]]).not.toContain(shape.color);
  });
});

describe("the shapes the server render is fed", () => {
  const args = {
    boxes: [],
    points: [],
    activeSubject: "subject_a",
    hiddenSubjects: [],
    colorFor: subjectColor,
    registry: {},
    colorBy: "attribute" as const,
    pendingPrompts: NO_PROMPTS,
  };

  it("are what buildAnnotateShapes produces, the records the renderer's own tests read", async () => {
    const polygon = buildAnnotateShapes({
      ...args,
      mode: "polygon",
      polygons: [
        {
          rings: [
            [
              [100, 50],
              [500, 50],
              [500, 150],
            ],
          ],
          subject: "subject_a",
          attributes: {},
          iscrowd: false,
          authorship: "tool",
        },
      ],
    });
    const point = buildAnnotateShapes({
      ...args,
      mode: "point",
      polygons: [],
      points: [
        {
          x: 700,
          y: 100,
          subject: "subject_a",
          attributes: {},
          iscrowd: false,
          authorship: "tool",
        },
      ],
    });
    const firstVertex = buildAnnotateShapes({
      ...args,
      mode: "polygon",
      polygons: [],
      draft: draftStrokes({
        mode: "polygon",
        currentPolygon: [[60, 40]],
        polygonColor: subjectColor("subject_a"),
        cutStart: null,
        cursor: null,
      }),
    });
    const record = { tool_polygon: polygon, tool_point: point, first_vertex: firstVertex };
    await expect(`${JSON.stringify(record, null, 2)}\n`).toMatchFileSnapshot(
      "../../../../../tests/fixtures/canvas_mirror_shapes.json",
    );
  });
});

describe("buildAnnotateShapes proposals", () => {
  const base = {
    boxes: [],
    polygons: [],
    points: [],
    mode: "polygon",
    activeSubject: "subject_a",
    hiddenSubjects: [],
    colorFor: subjectColor,
    registry: {},
    colorBy: "attribute" as const,
    pendingPrompts: NO_PROMPTS,
  };
  const BUCKET = ANNOTATE_ANSWERS.buckets.review;
  const proposal = (over: Partial<Proposal>): Proposal => ({
    ...servedProposal({ subject: "subject_a", score: 0.9, ...over }),
    bucket: BUCKET,
  });

  it("mirrors the shown proposals dotted in their match color, every ring, the focused one haloed", () => {
    const proposals = [
      proposal({ index: 0, bbox: [1, 2, 11, 12] }),
      proposal({
        index: 1,
        paired: 4,
        rings: [
          [
            [0, 0],
            [10, 0],
            [10, 10],
          ],
          [
            [40, 40],
            [60, 40],
            [60, 60],
          ],
        ],
      }),
    ];
    const shapes = buildAnnotateShapes({
      ...base,
      proposals,
      focused: {
        kind: "proposal",
        proposal: proposals[1],
        shape: "polygon",
        bbox: [0, 0, 60, 60],
        match: "proposal_only",
        at: [30, 30],
        flags: [],
      },
    });
    const shown = shapes.filter((s) => s.tag === "proposal");
    expect(shown).toHaveLength(3);
    expect(shown[0]).toMatchObject({ kind: "box", xyxy: [1, 2, 11, 12] });
    expect(shown.every((s) => s.dash === DOTTED_DASH)).toBe(true);
    expect(shown.map((s) => s.color)).toEqual([
      MATCH_COLORS.proposal_only,
      MATCH_COLORS.matched,
      MATCH_COLORS.matched,
    ]);
    expect(shown.slice(1).every((s) => s.kind === "polygon" && s.halo)).toBe(true);
    // One label per proposal: the unpaired one at rest, the paired one because it is focused.
    expect(shown.filter((s) => s.label)).toHaveLength(2);
    expect(shown[1].label).toContain("pairs with an annotation");
  });

  it("mirrors a point proposal as one point mark, as the canvas draws it", () => {
    const shapes = buildAnnotateShapes({
      ...base,
      proposals: [proposal({ point: [5, 7] })],
    });
    expect(shapes.filter((s) => s.tag === "proposal")).toEqual([
      expect.objectContaining({ kind: "point", points: [[5, 7]], dash: DOTTED_DASH }),
    ]);
  });

  it("a paired proposal carries no label unless focused", () => {
    const shapes = buildAnnotateShapes({
      ...base,
      proposals: [proposal({ bbox: [1, 2, 11, 12], paired: 0 })],
    });
    expect(shapes[0].label).toBeNull();
  });

  it("keeps the proposals with every subject hidden, as the canvas draws them", () => {
    expect(
      buildAnnotateShapes({
        ...base,
        hiddenSubjects: ["subject_a", "other"],
        proposals: [proposal({ bbox: [1, 2, 11, 12] })],
      }),
    ).toEqual([expect.objectContaining({ kind: "box", xyxy: [1, 2, 11, 12], tag: "proposal" })]);
  });
});

describe("buildAnnotateShapes held prompts", () => {
  const base = {
    boxes: [],
    polygons: [],
    points: [],
    mode: "box",
    activeSubject: "subject_a",
    hiddenSubjects: [],
    colorFor: subjectColor,
    registry: {},
    colorBy: "attribute" as const,
    pendingPrompts: NO_PROMPTS,
  };
  const pendingPrompts = {
    points: [[1.04, 2] as [number, number]],
    boxes: [[10, 20, 30, 40] as [number, number, number, number]],
    found: [[50, 60, 70, 80] as [number, number, number, number]],
  };

  it("pushes each held point, then each held box and found box, under one tag", () => {
    const shapes = buildAnnotateShapes({ ...base, pendingPrompts });
    expect(shapes.map((s) => [s.tag, s.kind])).toEqual([
      ["held_prompt", "point"],
      ["held_prompt", "box"],
      ["held_prompt", "box"],
    ]);
    expect(shapes[0]).toMatchObject({ points: [[1, 2]], color: RED });
    expect(shapes.slice(1).map((s) => s.kind === "box" && s.xyxy)).toEqual([
      [10, 20, 30, 40],
      [50, 60, 70, 80],
    ]);
  });

  it("strokes a held point dotted on its casing and a held box dashed as a draft, unlabeled", () => {
    const [point, box] = buildAnnotateShapes({ ...base, pendingPrompts });
    expect(point).toMatchObject({
      dash: DOTTED_DASH,
      casing: { color: CASING.color, opacity: CASING.opacity, width_factor: CASING.widthFactor },
      halo: null,
      label: null,
    });
    expect(box).toMatchObject({ dash: DRAFT_DASH, casing: null, halo: null, label: null });
  });

  it("strokes each in the neutral draft color while no subject is active", () => {
    const shapes = buildAnnotateShapes({ ...base, activeSubject: null, pendingPrompts });
    expect(shapes.map((s) => s.color)).toEqual(Array(3).fill(NO_SUBJECT_DRAFT_COLOR));
  });

  it("keeps them with every subject hidden, as the canvas draws them", () => {
    const shapes = buildAnnotateShapes({
      ...base,
      hiddenSubjects: ["subject_a", "other"],
      pendingPrompts,
    });
    expect(shapes.map((s) => s.tag)).toEqual(Array(3).fill("held_prompt"));
  });
});

describe("shapeVisible", () => {
  // The Annotate canvas imports this predicate instead of restating it, so the GUI and the agent's
  // mirror cannot disagree about which shapes are on screen.
  const at = (kind: "box" | "derived" | "polygon" | "point", mode: string, subject: string) =>
    shapeVisible({
      kind,
      mode,
      subject,
      activeSubject: "subject_a",
      focused: false,
      hiddenSubjects: [],
    });

  it("shows each kind for the active subject in its own tool mode only", () => {
    for (const kind of ["box", "polygon", "point"] as const) {
      for (const mode of ["box", "polygon", "point"]) {
        expect(at(kind, mode, "subject_a")).toBe(kind === mode);
      }
      expect(at(kind, kind, "other")).toBe(false);
    }
  });

  it("shows a polygon's derived box with the boxes", () => {
    expect(at("derived", "box", "subject_a")).toBe(true);
    expect(at("derived", "polygon", "subject_a")).toBe(false);
    expect(at("derived", "box", "other")).toBe(false);
  });

  it("shows the focused shape whatever its subject, and only in its own tool mode", () => {
    for (const kind of ["box", "polygon", "point"] as const) {
      for (const mode of ["box", "polygon", "point"]) {
        expect(
          shapeVisible({
            kind,
            mode,
            subject: "other",
            activeSubject: "subject_a",
            focused: true,
            hiddenSubjects: [],
          }),
        ).toBe(kind === mode);
      }
    }
  });

  it("hides every shape of a hidden subject, the active and the focused one too", () => {
    for (const kind of ["box", "polygon", "point"] as const) {
      for (const subject of ["subject_a", "other"]) {
        expect(
          shapeVisible({
            kind,
            mode: kind,
            subject,
            activeSubject: "subject_a",
            focused: true,
            hiddenSubjects: [subject],
          }),
        ).toBe(false);
      }
    }
  });
});

describe("createCanvasPusher", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    useStore.setState((s) => ({ gui: { ...s.gui, dataset: RAW_SELECTION } }));
    useStore.getState().loadLabelsIntoCanvas(loadOf(RAW_SELECTION.images[0].path));
    useStore.getState().setMode("box");
    useStore.getState().setActiveSubject("subject_a");
    useStore
      .getState()
      .add("boxes", { x1: 0, y1: 0, x2: 1, y2: 1, subject: "subject_a", attributes: {} });
    expect(useStore.getState().canvas.boxes).toHaveLength(1);
  });
  afterEach(() => {
    vi.useRealTimers();
    useStore.getState().clearCanvas(null);
    useStore.setState((s) => ({ gui: { ...s.gui, dataset: null } }));
  });

  /** The canvas's own full push body over the one box drawn. */
  const body = () => canvasBody(true);

  it("carries cut_armed through to the post untouched (the pusher never special-cases it)", () => {
    const posts: CanvasStateBody[] = [];
    const p = createCanvasPusher(
      (b) => {
        posts.push(b);
      },
      { debounceMs: 100, maxWaitMs: 1000 },
    );
    p.schedule(() => ({ ...body(), cut_armed: true }), true);
    vi.advanceTimersByTime(150);
    expect(posts[0].cut_armed).toBe(true);
  });

  it("coalesces bursts; a full flag anywhere in the burst keeps the geometry", () => {
    const posts: CanvasStateBody[] = [];
    const p = createCanvasPusher(
      (b) => {
        posts.push(b);
      },
      { debounceMs: 100, maxWaitMs: 1000 },
    );
    p.schedule(body, true);
    p.schedule(body, false);
    vi.advanceTimersByTime(150);
    expect(posts).toHaveLength(1);
    expect(posts[0].shapes).not.toBeNull(); // full won the burst
  });

  it("asks the builder for geometry only when the burst carries a full push", () => {
    const asked: boolean[] = [];
    const build = (full: boolean) => {
      asked.push(full);
      return body();
    };
    const p = createCanvasPusher(() => undefined, { debounceMs: 100, maxWaitMs: 1000 });
    p.schedule(build, false);
    vi.advanceTimersByTime(150);
    p.schedule(build, false);
    p.schedule(build, true);
    vi.advanceTimersByTime(150);
    expect(asked).toEqual([false, true]);
  });

  it("continuous activity still surfaces at the maxWait cadence", () => {
    const posts: CanvasStateBody[] = [];
    const p = createCanvasPusher(
      (b) => {
        posts.push(b);
      },
      { debounceMs: 100, maxWaitMs: 500 },
    );
    for (let i = 0; i < 12; i++) {
      p.schedule(body, false);
      vi.advanceTimersByTime(80); // re-schedules faster than the debounce can fire
    }
    expect(posts.length).toBeGreaterThanOrEqual(1); // maxWait forced a send mid-burst
  });

  it("flush sends immediately", () => {
    const posts: CanvasStateBody[] = [];
    const p = createCanvasPusher(
      (b) => {
        posts.push(b);
      },
      { debounceMs: 5000, maxWaitMs: 10000 },
    );
    p.schedule(body, true);
    p.flush();
    expect(posts).toHaveLength(1);
  });

  it("a failed full post re-arms the geometry so heartbeats can't mask the loss", async () => {
    const posts: CanvasStateBody[] = [];
    let fail = true;
    const p = createCanvasPusher(
      (b) => {
        if (fail) return Promise.reject(new Error("boom"));
        posts.push(b);
        return Promise.resolve(null);
      },
      { debounceMs: 100, maxWaitMs: 1000 },
    );
    p.schedule(body, true);
    vi.advanceTimersByTime(150); // fires; the post rejects
    await Promise.resolve(); // let the rejection handler run
    fail = false;
    p.schedule(body, false); // a mere heartbeat follows...
    vi.advanceTimersByTime(150);
    expect(posts).toHaveLength(1);
    expect(posts[0].shapes).not.toBeNull(); // ...but the owed geometry ships with it
  });

  it("the refresh ping reaches the registered handler and unsubscribes cleanly", () => {
    const seen: number[] = [];
    const off = onCanvasStateRequest(() => seen.push(1));
    notifyCanvasStateRequest();
    off();
    notifyCanvasStateRequest();
    expect(seen).toEqual([1]);
  });
});
