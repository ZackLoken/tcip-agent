import { useEffect, useState } from "react";

import { MenuButton, MenuItem } from "@/components/MenuButton";
import { ProjectBreadcrumb } from "@/components/ProjectBreadcrumb";
import { clampView, fitView, type HostSize } from "@/lib/viewGeometry";
import { useStore } from "@/store";
import { canvasOnPage, imageSize } from "@/store/slices/canvas";
import type { ViewState } from "@/store/types";

function fmtSeconds(totalSeconds: number): string {
  const clamped = Math.max(0, Math.floor(totalSeconds));
  const mins = Math.floor(clamped / 60);
  const secs = clamped % 60;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

// Pluralized on its own value: a count of one never borrows the other count's plural form.
function countLabel(count: number, singular: string, plural: string): string {
  return `${count} ${count === 1 ? singular : plural}`;
}

/** The scales the zoom menu offers besides the fits. Provisional: picked for the menu with no list
 *  the owner named, each a stop of the canvas's own `ZOOM_LEVELS` ladder. */
const ZOOM_SCALES = [0.25, 0.5, 1, 2, 4];

/** A zoom the menu sets: the whole image, its width or its height across the canvas, or a scale. */
type Zoom = "fit" | "fit width" | "fit height" | number;

/** The view `zoom` names over an `imgW` x `imgH` image in `host`, from `view`: a fit of the whole
 *  image as the canvas opens it, a fit of one axis keeping the other axis's center, or a scale
 *  keeping the image point at the canvas's center; every one but the whole fit is pan-clamped. */
function zoomedView(zoom: Zoom, view: ViewState, host: HostSize, imgW: number, imgH: number) {
  if (zoom === "fit") return fitView(host, imgW, imgH);
  const center = {
    x: (host.w / 2 - view.offset_x) / view.scale,
    y: (host.h / 2 - view.offset_y) / view.scale,
  };
  const scale = zoom === "fit width" ? host.w / imgW : zoom === "fit height" ? host.h / imgH : zoom;
  const centered = {
    scale,
    offset_x: zoom === "fit width" ? 0 : host.w / 2 - center.x * scale,
    offset_y: zoom === "fit height" ? 0 : host.h / 2 - center.y * scale,
  };
  return clampView(centered, host, imgW, imgH);
}

/** The status line's zoom readout, which opens the menu of fits and scales that set the canvas's
 *  view: Fit, then whichever of Fit width and Fit height sets another scale than Fit on this image
 *  in this canvas (the other sets Fit's own), then the scales; each entry is disabled while no
 *  image is measured on the canvas. */
function ZoomControl() {
  const view = useStore((s) => s.gui.view);
  const setView = useStore((s) => s.setView);
  const host = useStore((s) => s.canvasHost);
  const imgW = useStore((s) => imageSize(s.canvas).width);
  const imgH = useStore((s) => imageSize(s.canvas).height);
  const ready = host !== null && imgW > 0 && imgH > 0;
  const fitScale = ready ? fitView(host, imgW, imgH).scale : null;
  const axisFits: { zoom: Zoom; label: string; scale: number }[] = ready
    ? [
        { zoom: "fit width", label: "Fit width", scale: host.w / imgW },
        { zoom: "fit height", label: "Fit height", scale: host.h / imgH },
      ]
    : [];
  const entries: { zoom: Zoom; label: string }[] = [
    { zoom: "fit", label: "Fit" },
    ...axisFits.filter(({ scale }) => scale !== fitScale),
    ...ZOOM_SCALES.map((scale) => ({ zoom: scale, label: `${scale * 100}%` })),
  ];
  return (
    <MenuButton
      label={<span className="tabular-nums">Zoom: {(view.scale * 100).toFixed(0)}%</span>}
      title="Choose a zoom"
      above
      compact
    >
      {(close) =>
        entries.map(({ zoom, label }) => (
          <MenuItem
            key={label}
            label={label}
            disabledReason={ready ? null : "No image is on the canvas"}
            onClick={() => {
              if (host && ready) setView(zoomedView(zoom, view, host, imgW, imgH));
              close();
            }}
          />
        ))
      }
    </MenuButton>
  );
}

export function StatusBar() {
  const loaded = useStore((s) => canvasOnPage(s).loaded);
  const dirty = useStore((s) => s.canvas.dirty);
  const boxCount = useStore((s) => canvasOnPage(s).boxes.length);
  const polyCount = useStore((s) => canvasOnPage(s).polygons.length);
  const pointCount = useStore((s) => canvasOnPage(s).points.length);
  const activeTab = useStore((s) => s.gui.active_tab);
  const sessionTracking = useStore((s) => s.sessionTracking);

  // Per-image timer. Compute the elapsed seconds inside the interval (not in the
  // render body) so there's no Date.now()-during-render hack.
  const [imageSeconds, setImageSeconds] = useState(0);
  useEffect(() => {
    if (activeTab !== "annotate" || !sessionTracking.imageEnterTimeMs) {
      setImageSeconds(0);
      return;
    }
    const enter = sessionTracking.imageEnterTimeMs;
    const compute = () => setImageSeconds(Math.max(0, Math.floor((Date.now() - enter) / 1000)));
    compute();
    const id = window.setInterval(compute, 1000);
    return () => window.clearInterval(id);
  }, [activeTab, sessionTracking.imageEnterTimeMs]);

  return (
    <div className="h-statusbar flex items-center gap-4 px-3 border-t border-tcip-border bg-tcip-panel text-[12px] text-tcip-muted shrink-0">
      {activeTab === "annotate" && <ZoomControl />}
      {activeTab === "annotate" && sessionTracking.currentImageName ? (
        <span className="tabular-nums">Image time: {fmtSeconds(imageSeconds)}</span>
      ) : null}
      {activeTab === "annotate" && loaded ? (
        <span className="tabular-nums">
          Image: {loaded.img_width}×{loaded.img_height}
        </span>
      ) : null}
      {activeTab === "annotate" && (polyCount > 0 || boxCount > 0) && (
        <span className="tabular-nums">
          {polyCount > 0 && countLabel(polyCount, "polygon", "polygons")}
          {polyCount > 0 && boxCount > 0 && <span className="mx-1.5 text-tcip-border">|</span>}
          {boxCount > 0 && countLabel(boxCount, "box", "boxes")}
        </span>
      )}
      {/* Points are counted on their own: they are not detection targets, so they never fold into
          the box count. */}
      {activeTab === "annotate" && pointCount > 0 && (
        <span className="tabular-nums">{countLabel(pointCount, "point", "points")}</span>
      )}
      {activeTab === "annotate" && dirty && <span className="text-tcip-warn">Unsaved changes</span>}
      <div className="flex-1" />
      {/* Project breadcrumb, lower-right: project (recent) · date (switch) · Switch Project (all). */}
      <ProjectBreadcrumb />
    </div>
  );
}
