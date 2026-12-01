import { describe, expect, it } from "vitest";

import { applyEditDrag, hitTestEdit, type EditShape } from "@/lib/editGeometry";

const box = (b: [number, number, number, number]): EditShape => ({ kind: "box", box: b });
const poly = (points: [number, number][]): EditShape => ({ kind: "polygon", points });

describe("hitTestEdit", () => {
  it("grabs the nearest corner, not the first within tolerance", () => {
    // 12px box with tol 10: a click 2px from the top-right corner is also within
    // tolerance of the top-left: the nearest (top-right) must win, anchoring bottom-left.
    const drag = hitTestEdit(box([0, 0, 12, 12]), 10, 0, 10);
    expect(drag).toEqual({ mode: "corner", ax: 0, ay: 12 });
  });

  it("grabs nothing just outside a small box, where a new box starts instead", () => {
    // A 40 by 100 box at 25 percent zoom: 10 by 25 screen px, the tab's tolerance 8 screen px.
    const small = box([1000, 1000, 1040, 1100]);
    const tol = 8 / 0.25;
    expect(hitTestEdit(small, 1000 - 5 / 0.25, 1050, tol)).toBeNull();
    expect(hitTestEdit(small, 1020, 1000 - 6 / 0.25, tol)).toBeNull();
    expect(hitTestEdit(small, 1020, 1050, tol)).toBeNull();
  });

  it("grabs a corner only from inside or on the box, never from just outside it", () => {
    // 30 by 70 screen px at 25 percent zoom; its corner radius is the tolerance, 8 screen px.
    const b = box([1000, 1000, 1120, 1280]);
    const tol = 8 / 0.25;
    const out = 5 / 0.25;
    expect(hitTestEdit(b, 1120 + out, 1000, tol)).toBeNull();
    expect(hitTestEdit(b, 1120, 1000 - out, tol)).toBeNull();
    expect(hitTestEdit(b, 1120 + out, 1000 - out, tol)).toBeNull();
    expect(hitTestEdit(b, 1000 - out, 1280 + out, tol)).toBeNull();
    expect(hitTestEdit(b, 1116, 1004, tol)).toEqual({ mode: "corner", ax: 1000, ay: 1280 });
    expect(hitTestEdit(b, 1120, 1000, tol)).toEqual({ mode: "corner", ax: 1000, ay: 1280 });
  });

  it("moves a small box by a band inside its edge and keeps an interior free", () => {
    // 40 by 40 image px at 25 percent zoom, 10 screen px a side.
    const small = box([1000, 1000, 1040, 1040]);
    const tol = 8 / 0.25;
    expect(hitTestEdit(small, 1004, 1020, tol)).toEqual({ mode: "move", lastX: 1004, lastY: 1020 });
    expect(hitTestEdit(small, 1020, 1020, tol)).toBeNull();
    expect(hitTestEdit(small, 1001, 1001, tol)).toMatchObject({ mode: "corner" });
    expect(hitTestEdit(small, 990, 1020, tol)).toBeNull();
  });

  it("moves a box by its outline, and grabs nothing inside it or outside", () => {
    expect(hitTestEdit(box([0, 0, 100, 100]), 50, 3, 5)).toEqual({
      mode: "move",
      lastX: 50,
      lastY: 3,
    });
    expect(hitTestEdit(box([0, 0, 100, 100]), 97, 50, 5)).toEqual({
      mode: "move",
      lastX: 97,
      lastY: 50,
    });
    expect(hitTestEdit(box([0, 0, 100, 100]), 104, 50, 5)).toBeNull();
    expect(hitTestEdit(box([0, 0, 100, 100]), 50, 50, 5)).toBeNull();
    expect(hitTestEdit(box([0, 0, 100, 100]), 200, 200, 5)).toBeNull();
  });

  it("grabs the nearest polygon vertex, else the body, else nothing", () => {
    const p = poly([
      [0, 0],
      [20, 0],
      [20, 20],
      [0, 20],
    ]);
    expect(hitTestEdit(p, 19, 1, 10)).toEqual({ mode: "vertex", idx: 1 });
    expect(hitTestEdit(p, 10, 10, 3)).toEqual({ mode: "move", lastX: 10, lastY: 10 });
    expect(hitTestEdit(p, 100, 100, 3)).toBeNull();
  });
});

describe("applyEditDrag (box)", () => {
  it("corner drag re-anchors to the opposite corner and survives crossing over", () => {
    // Dragging the (100,100) corner (anchor 0,0) past the anchor to (-,-) still normalizes.
    const r = applyEditDrag(
      box([0, 0, 100, 100]),
      { mode: "corner", ax: 0, ay: 0 },
      40,
      60,
      500,
      500,
    );
    expect(r.shape).toEqual(box([0, 0, 40, 60]));
    const crossed = applyEditDrag(
      box([0, 0, 100, 100]),
      { mode: "corner", ax: 100, ay: 100 },
      150,
      160,
      500,
      500,
    );
    expect(crossed.shape).toEqual(box([100, 100, 150, 160]));
  });

  it("corner drag clamps to the image", () => {
    const r = applyEditDrag(
      box([0, 0, 100, 100]),
      { mode: "corner", ax: 0, ay: 0 },
      900,
      -50,
      500,
      500,
    );
    expect(r.shape).toEqual(box([0, 0, 500, 0]));
  });

  it("move clamps the shift so the box never leaves the image", () => {
    const r = applyEditDrag(
      box([300, 400, 400, 500]),
      { mode: "move", lastX: 350, lastY: 450 },
      550,
      450,
      500,
      500,
    );
    expect(r.shape).toEqual(box([400, 400, 500, 500])); // +200 requested, +100 available
    expect(r.drag).toEqual({ mode: "move", lastX: 550, lastY: 450 });
  });

  it("move returns the same shape reference when nothing moved", () => {
    const s = box([400, 400, 500, 500]);
    const r = applyEditDrag(s, { mode: "move", lastX: 450, lastY: 450 }, 700, 450, 500, 500);
    expect(r.shape).toBe(s);
  });
});

describe("applyEditDrag (polygon)", () => {
  const square: [number, number][] = [
    [10, 10],
    [30, 10],
    [30, 30],
    [10, 30],
  ];

  it("vertex drag moves only that vertex, clamped to the image", () => {
    const r = applyEditDrag(poly(square), { mode: "vertex", idx: 2 }, 600, -5, 500, 500);
    expect(r.shape).toEqual(
      poly([
        [10, 10],
        [30, 10],
        [500, 0],
        [10, 30],
      ]),
    );
  });

  it("move shifts all points, clamped by the polygon bbox", () => {
    const r = applyEditDrag(
      poly(square),
      { mode: "move", lastX: 20, lastY: 20 },
      20,
      -100,
      500,
      500,
    );
    expect(r.shape).toEqual(
      poly([
        [10, 0],
        [30, 0],
        [30, 20],
        [10, 20],
      ]),
    );
  });
});
