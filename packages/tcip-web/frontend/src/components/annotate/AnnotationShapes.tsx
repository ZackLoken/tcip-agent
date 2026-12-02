import { memo } from "react";

import type { RegistrySubjects } from "@/api/types.generated";
import { BoxOverlay } from "@/components/annotate/BoxOverlay";
import { PointOverlay } from "@/components/annotate/PointOverlay";
import { PolygonOverlay } from "@/components/annotate/PolygonOverlay";
import { shapeVisible } from "@/lib/canvasSync";
import { derivedBoxFromPolygon } from "@/lib/polygonGeometry";
import { focusesAnnotation, type MatchTypes, type ReviewItem } from "@/lib/reviewItems";
import { useSubjectColors } from "@/lib/subjectColors";
import { annotationSymbol, lineStyleOf, type MatchType, type strokeWidths } from "@/lib/symbology";
import type { CanvasAnnotation, ColorBy, Mode, ToolContent } from "@/store/types";

/**
 * The committed boxes, polygons and points (content layer). Memoized, and crucially, the mouse
 * cursor is not one of its props, so a mouse move that changes nothing else (which only
 * updates cursor-following overlays) does not re-render/reconcile these hundreds to thousands
 * of Konva nodes; a move that changes a prop it does read (the hovered index, the dragging
 * index) or a recolor re-renders them.
 */
interface AnnotationShapesProps extends ToolContent {
  mode: Mode;
  activeSubject: string | null;
  /** Each array's match types, aligned with it (`matchTypes`). */
  matches: MatchTypes;
  /** The one focused item; an annotation among these draws its halo, label and handles. */
  focused: ReviewItem | null;
  hoveredIdx: number | null;
  draggingIdx: number | undefined;
  /** The subjects whose shapes the Layers pane hides. */
  hiddenSubjects: readonly string[];
  widths: ReturnType<typeof strokeWidths>;
  /** The subject registry, whose attributes an annotation is colored and tagged by. */
  registry: RegistrySubjects;
  colorBy: ColorBy;
}

export const AnnotationShapes = memo(function AnnotationShapes({
  boxes,
  polygons,
  points,
  mode,
  activeSubject,
  matches,
  focused,
  hoveredIdx,
  draggingIdx,
  hiddenSubjects,
  widths,
  registry,
  colorBy,
}: AnnotationShapesProps) {
  useSubjectColors(); // re-render on a recolor: the symbols below read subjectColor fresh
  const isFocused = (shape: ReviewItem["shape"], i: number) => focusesAnnotation(focused, shape, i);
  const visible = (kind: "box" | "derived" | "polygon" | "point", subject: string, at: boolean) =>
    shapeVisible({ kind, mode, subject, activeSubject, focused: at, hiddenSubjects });
  // The legend carries the standing symbology; a shape is named on the canvas only while focused,
  // and carries the attribute value it holds.
  const drawn = (
    shape: Pick<CanvasAnnotation, "subject" | "attributes" | "authorship">,
    match: MatchType | null,
    at: boolean,
  ) => {
    const { color, label } = annotationSymbol(shape, { match, registry, colorBy, focused: at });
    return {
      style: lineStyleOf(shape.authorship),
      labelSize: widths.labelSize,
      label,
      focused: at,
      stroke: color,
    };
  };
  return (
    <>
      {boxes.map((b, i) => {
        const at = isFocused("box", i);
        if (!visible("box", b.subject, at)) return null;
        return (
          <BoxOverlay
            key={`box-${i}`}
            box={b}
            {...drawn(b, matches.boxes[i], at)}
            width={widths.boxStroke}
            handleR={widths.selVertR}
          />
        );
      })}

      {/* Read-only derived boxes: a polygon's bounding box, shown while boxing so its detection
          footprint is visible. Derived from the rings here and never added to canvas.boxes, so
          it can't be focused, edited, deleted or saved; it draws in the polygon's own style. */}
      {polygons.map((p, i) =>
        visible("derived", p.subject, false) ? (
          <BoxOverlay
            key={`derived-${i}`}
            box={derivedBoxFromPolygon(p)}
            {...drawn(p, matches.polygons[i], false)}
            label={null}
            width={widths.boxStroke}
          />
        ) : null,
      )}

      {polygons.map((p, i) => {
        const at = isFocused("polygon", i);
        if (!visible("polygon", p.subject, at)) return null;
        return (
          <PolygonOverlay
            key={`poly-${i}`}
            polygon={p}
            {...drawn(p, matches.polygons[i], at)}
            width={widths.polyStroke}
            vertexRadius={at ? widths.selVertR : widths.vertR}
            showVertices={at || hoveredIdx === i || draggingIdx === i}
          />
        );
      })}

      {points.map((p, i) => {
        const at = isFocused("point", i);
        if (!visible("point", p.subject, at)) return null;
        return (
          <PointOverlay
            key={`point-${i}`}
            point={p}
            {...drawn(p, matches.points[i], at)}
            coreR={at ? widths.pointSelCoreR : widths.pointCoreR}
            tickInner={widths.pointTickInner}
            tickOuter={widths.pointTickOuter}
            lineW={widths.scaleLineW * 1.6}
          />
        );
      })}
    </>
  );
});
