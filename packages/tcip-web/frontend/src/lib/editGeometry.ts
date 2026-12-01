/**
 * Pure geometry for in-place box/polygon editing. Extracted so the drag math (corner-anchored
 * resize, bounds-clamped moves, handle hit tests) is unit-testable without Konva.
 */

import { pointInPolygon, polygonBbox } from "@/lib/polygonGeometry";

export type EditShape =
  | { kind: "box"; box: [number, number, number, number] }
  | { kind: "polygon"; points: [number, number][] };

export type EditDrag =
  | { mode: "corner"; ax: number; ay: number }
  | { mode: "vertex"; idx: number }
  | { mode: "move"; lastX: number; lastY: number };

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

// Provisional shares of a box's shorter side, chosen so it keeps an interior; the owner judges them.
const CORNER_SHARE = 1 / 3;
const BAND_SHARE = 1 / 4;

/** What a mouse-down at (x, y) grabs. On a box: the nearest corner within the smaller of `tol`
 *  and a third of its shorter side, else a band inside its edge as wide as the smaller of `tol`
 *  and a quarter of that side (move), else nothing, so outside the box nothing but a corner grabs
 *  it and its interior is free for a new box. On a polygon: the nearest vertex within `tol`, else
 *  its body (move), else nothing. Nearest, not first within tolerance, so small boxes and dense
 *  polygons hand you the corner you aimed at. */
export function hitTestEdit(shape: EditShape, x: number, y: number, tol: number): EditDrag | null {
  if (shape.kind === "box") {
    const [x1, y1, x2, y2] = shape.box;
    const side = Math.min(x2 - x1, y2 - y1);
    const corners: [number, number][] = [
      [x1, y1],
      [x2, y1],
      [x2, y2],
      [x1, y2],
    ];
    let best = -1;
    let bestDist = Math.min(tol, side * CORNER_SHARE);
    for (let i = 0; i < 4; i++) {
      const d = Math.hypot(x - corners[i][0], y - corners[i][1]);
      if (d <= bestDist) {
        bestDist = d;
        best = i;
      }
    }
    if (best >= 0) {
      const [ax, ay] = corners[(best + 2) % 4]; // the opposite corner stays anchored
      return { mode: "corner", ax, ay };
    }
    const inside = x >= x1 && x <= x2 && y >= y1 && y <= y2;
    const toEdge = Math.min(x - x1, x2 - x, y - y1, y2 - y);
    const onBand = inside && toEdge <= Math.min(tol, side * BAND_SHARE);
    return onBand ? { mode: "move", lastX: x, lastY: y } : null;
  }
  let best = -1;
  let bestDist = tol;
  for (let i = 0; i < shape.points.length; i++) {
    const d = Math.hypot(x - shape.points[i][0], y - shape.points[i][1]);
    if (d <= bestDist) {
      bestDist = d;
      best = i;
    }
  }
  if (best >= 0) return { mode: "vertex", idx: best };
  if (pointInPolygon([x, y], shape.points)) return { mode: "move", lastX: x, lastY: y };
  return null;
}

/** Apply one pointer move to the dragged shape, clamped to the image. Returns the same
 *  shape reference when nothing changed so callers can skip a re-render. */
export function applyEditDrag(
  shape: EditShape,
  drag: EditDrag,
  x: number,
  y: number,
  w: number,
  h: number,
): { shape: EditShape; drag: EditDrag } {
  const cx = clamp(x, 0, w);
  const cy = clamp(y, 0, h);
  if (shape.kind === "box") {
    if (drag.mode === "corner") {
      return {
        shape: {
          kind: "box",
          box: [
            Math.min(drag.ax, cx),
            Math.min(drag.ay, cy),
            Math.max(drag.ax, cx),
            Math.max(drag.ay, cy),
          ],
        },
        drag,
      };
    }
    if (drag.mode === "move") {
      const [x1, y1, x2, y2] = shape.box;
      const dx = clamp(x - drag.lastX, -x1, w - x2);
      const dy = clamp(y - drag.lastY, -y1, h - y2);
      const next: EditDrag = { mode: "move", lastX: x, lastY: y };
      if (!dx && !dy) return { shape, drag: next };
      return { shape: { kind: "box", box: [x1 + dx, y1 + dy, x2 + dx, y2 + dy] }, drag: next };
    }
    return { shape, drag };
  }
  if (drag.mode === "vertex") {
    const pts = shape.points.map((p, i): [number, number] => (i === drag.idx ? [cx, cy] : p));
    return { shape: { kind: "polygon", points: pts }, drag };
  }
  if (drag.mode === "move") {
    const [minX, minY, maxX, maxY] = polygonBbox(shape.points);
    const dx = clamp(x - drag.lastX, -minX, w - maxX);
    const dy = clamp(y - drag.lastY, -minY, h - maxY);
    const next: EditDrag = { mode: "move", lastX: x, lastY: y };
    if (!dx && !dy) return { shape, drag: next };
    return {
      shape: { kind: "polygon", points: shape.points.map(([px, py]) => [px + dx, py + dy]) },
      drag: next,
    };
  }
  return { shape, drag };
}
