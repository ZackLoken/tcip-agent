/**
 * The Annotate canvas's Konva Stage wrapper, its pan + zoom state managed in the store.
 */

import Konva from "konva";
import { useEffect, useRef, useState } from "react";
import { Image as KonvaImage, Layer, Stage } from "react-konva";

import { MAX_SCALE, MIN_SCALE } from "@/components/Canvas/zoom";
import { useOverviewBuild, writtenLabel } from "@/hooks/useOverviewBuild";
import { loadImage, type LoadedImage } from "@/lib/imageLoader";
import { keydownInModal, keydownInPane } from "@/lib/modalKeydown";
import { clampView, fitView, type HostSize } from "@/lib/viewGeometry";
import { useStore } from "@/store";
import type { ViewState } from "@/store/types";

/** The size the Stage takes while the host has at most one pixel on a side. */
const UNMEASURED: HostSize = { w: 1, h: 1 };

/** One region serve drawn above the base image, positioned in image coords. */
export interface CanvasRegion {
  /** Stable identity (the serving cell name); the bitmap cache is keyed on it. */
  key: string;
  url: string;
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface CanvasStageProps {
  imageUrl: string | null;
  /** The image's own path, which the server needs to build the overviews a refused load names.
   *  Omitted, a refused load stays a plain load error. */
  imagePath?: string | null;
  imgWidth: number;
  imgHeight: number;
  /** Cell-aligned region serves rendered above the base image while it is loading and after: a
   *  region unmounts when dropped from this list; one whose URL changes keeps its last-loaded
   *  bitmap on screen until the replacement finishes loading. */
  regions?: CanvasRegion[];
  /** The base serve's read facts: null while a load is in flight, then the loader's result. */
  onBaseFacts?: (facts: LoadedImage | null) => void;
  /** The canvas host's size in whole pixels: null while the host has at most one pixel on a side;
   *  reported again whenever its whole-pixel size changes. */
  onHostSize: (size: HostSize | null) => void;
  /** Static shapes, rendered in the content layer (below the overlay). */
  children?: React.ReactNode;
  /** Cursor-following / transient shapes, rendered in a separate top layer so they
   *  can redraw on every mouse move without re-compositing the image or the shapes. */
  overlay?: React.ReactNode;
  onStageRef?: (stage: Konva.Stage | null) => void;
  onPixelClick?: (x: number, y: number, ev: Konva.KonvaEventObject<MouseEvent>) => void;
  onPixelMove?: (x: number, y: number, ev: Konva.KonvaEventObject<MouseEvent>) => void;
  onPixelDown?: (x: number, y: number, ev: Konva.KonvaEventObject<MouseEvent>) => void;
  onPixelUp?: (x: number, y: number, ev: Konva.KonvaEventObject<MouseEvent>) => void;
  onPixelDoubleClick?: (x: number, y: number, ev: Konva.KonvaEventObject<MouseEvent>) => void;
  onPixelContextMenu?: (x: number, y: number, ev: Konva.KonvaEventObject<PointerEvent>) => void;
}

export function CanvasStage(props: CanvasStageProps) {
  const wrapper = useRef<HTMLDivElement | null>(null);
  const stageRef = useRef<Konva.Stage | null>(null);
  // Null until a real measurement (below), so the one-shot fit waits instead of fitting to a
  // placeholder size: a stale-size fit leaves the image mis-scaled/off-screen on first open.
  const [host, setHost] = useState<HostSize | null>(null);
  const dims = host ?? UNMEASURED;
  const { onHostSize } = props;
  useEffect(() => {
    onHostSize(host);
  }, [host, onHostSize]);
  const view = useStore((s) => s.gui.view);
  const setView = useStore((s) => s.setView);
  const [img, setImg] = useState<HTMLImageElement | null>(null);
  const [imgError, setImgError] = useState(false);
  const [baseError, setBaseError] = useState<string | null>(null);
  const onBaseFactsRef = useRef(props.onBaseFacts);
  onBaseFactsRef.current = props.onBaseFacts;
  // A load the server refused for want of overviews is a wait, not a failure: the build runs and
  // the image is requested again once the pyramid exists.
  const overview = useOverviewBuild(props.imageUrl, props.imagePath ?? null, baseError);

  // Track wrapper size: measure synchronously on mount too, so the first fit uses the real
  // canvas size immediately rather than waiting a frame for the ResizeObserver.
  useEffect(() => {
    // The element itself, since a measure the observer queued may run after unmount clears the ref.
    const el = wrapper.current;
    if (!el) return;
    const measure = () => {
      const r = el.getBoundingClientRect();
      const w = Math.floor(r.width);
      const h = Math.floor(r.height);
      // An unchanged size keeps its object, so a repeated measure re-renders nothing.
      setHost((prev) =>
        w > 1 && h > 1 ? (prev?.w === w && prev.h === h ? prev : { w, h }) : null,
      );
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Load the base image through the shared loader so the serve facts (served size, stretch
  // provenance, refusal condition) arrive with the bitmap instead of needing a second request.
  useEffect(() => {
    if (!props.imageUrl) {
      setImg(null);
      setImgError(false);
      setBaseError(null);
      onBaseFactsRef.current?.(null);
      return;
    }
    // Drop the previous bitmap immediately, otherwise the new image's labels render
    // over the old photo for the seconds the fetch takes (misregistered symbology).
    setImg(null);
    setImgError(false);
    setBaseError(null);
    onBaseFactsRef.current?.(null);
    const ac = new AbortController();
    void loadImage(props.imageUrl, { signal: ac.signal }).then((res) => {
      if (res.aborted) return;
      setImg(res.ok ? res.image : null);
      // Distinguish a failed load (missing / access-denied / server error) from an
      // empty canvas, otherwise overlays float on a blank stage with no explanation.
      setImgError(!res.ok);
      setBaseError(res.imageError);
      onBaseFactsRef.current?.(res);
    });
    return () => ac.abort(); // cancel the abandoned download; rapid flips otherwise queue every skip
  }, [props.imageUrl, overview.reloadToken]);

  // Region bitmaps by key, each with the rect it was read for. A dropped key unmounts (aborting its
  // load); a key whose URL changed keeps its bitmap, drawn where it was read, until the next lands.
  const [regionBitmaps, setRegionBitmaps] = useState<
    Map<string, CanvasRegion & { image: HTMLImageElement }>
  >(new Map());
  const regionLoadsRef = useRef<Map<string, { url: string; ac: AbortController }>>(new Map());
  const regionUrlsRef = useRef<Map<string, string>>(new Map());
  useEffect(() => {
    const regions = props.regions ?? [];
    const keys = new Set(regions.map((r) => r.key));
    for (const [key, load] of regionLoadsRef.current) {
      if (!keys.has(key)) {
        load.ac.abort();
        regionLoadsRef.current.delete(key);
      }
    }
    setRegionBitmaps((prev) => {
      let next: typeof prev | null = null;
      for (const key of prev.keys()) {
        if (!keys.has(key)) {
          next = next ?? new Map(prev);
          next.delete(key);
          regionUrlsRef.current.delete(key);
        }
      }
      return next ?? prev;
    });
    for (const region of regions) {
      if (regionUrlsRef.current.get(region.key) === region.url) continue;
      const inflight = regionLoadsRef.current.get(region.key);
      if (inflight?.url === region.url) continue;
      inflight?.ac.abort();
      const ac = new AbortController();
      regionLoadsRef.current.set(region.key, { url: region.url, ac });
      void loadImage(region.url, { signal: ac.signal }).then((res) => {
        if (res.aborted) return;
        if (regionLoadsRef.current.get(region.key)?.url !== region.url) return;
        regionLoadsRef.current.delete(region.key);
        if (res.ok && res.image) {
          regionUrlsRef.current.set(region.key, region.url);
          setRegionBitmaps((prev) =>
            new Map(prev).set(region.key, { ...region, image: res.image! }),
          );
        }
      });
    }
  }, [props.regions]);
  useEffect(() => {
    const loads = regionLoadsRef.current;
    return () => {
      for (const load of loads.values()) load.ac.abort();
      loads.clear();
    };
  }, []);

  // Fit once per image (keyed on its identity and native size), never on a resize: a refit
  // resets the user's zoom/pan, and a reflow's near-zero height would collapse the image.
  const didFit = useRef<string | null>(null);
  useEffect(() => {
    if (!img || !props.imgWidth || !props.imgHeight) return;
    const key = `${props.imageUrl}:${props.imgWidth}x${props.imgHeight}`;
    if (didFit.current === key) return;
    if (!host) return; // wait for a real measurement before fitting
    didFit.current = key;
    setView(fitView(host, props.imgWidth, props.imgHeight));
  }, [img, props.imageUrl, props.imgWidth, props.imgHeight, host, setView]);

  // Expose stage ref
  const { onStageRef } = props;
  useEffect(() => {
    onStageRef?.(stageRef.current);
    return () => onStageRef?.(null);
  }, [onStageRef]);

  // Pan/zoom writes coalesce through one requestAnimationFrame per frame (mirrors
  // AnnotateTab's onMove): native wheel/mousemove bursts fire faster than 60/s, and an
  // un-batched setView re-rendered both tabs per event. The pending view holds the
  // accumulated target so a burst reads its own in-flight math, not the stale store,
  // keeping the zoom-about-pointer / pan deltas exact; only the commit is deferred.
  const pendingViewRef = useRef<ViewState | null>(null);
  const pendingBaseRef = useRef<ViewState | null>(null);
  const viewRafRef = useRef<number | null>(null);
  // Every interactive write (wheel pan, wheel zoom, drag pan) passes through here, so the pan
  // clamp lives at this one choke point; programmatic setView callers stay unclamped.
  const scheduleView = (raw: ViewState) => {
    const v = clampView(raw, dims, props.imgWidth, props.imgHeight);
    if (pendingViewRef.current == null) pendingBaseRef.current = useStore.getState().gui.view;
    pendingViewRef.current = v;
    if (viewRafRef.current != null) return;
    viewRafRef.current = requestAnimationFrame(() => {
      viewRafRef.current = null;
      const pending = pendingViewRef.current;
      const base = pendingBaseRef.current;
      pendingViewRef.current = null;
      pendingBaseRef.current = null;
      // An external setView (auto-fit, zoom-to-detection) landed mid-burst: it wins, the
      // queued math was computed against the pre-write view and would silently clobber it.
      if (pending && base === useStore.getState().gui.view) setView(pending);
    });
  };
  useEffect(() => {
    return () => {
      if (viewRafRef.current != null) cancelAnimationFrame(viewRafRef.current);
    };
  }, []);

  // Handlers read the live view: the pending in-flight target if a batched write is
  // queued, else the store. A stale read (trackpads burst faster than the canvas
  // re-renders) would drop accumulated deltas mid-burst.
  const liveView = () => pendingViewRef.current ?? useStore.getState().gui.view;

  const toPixel = (sx: number, sy: number): [number, number] => {
    const v = liveView();
    return [(sx - v.offset_x) / v.scale, (sy - v.offset_y) / v.scale];
  };

  // Line-mode wheel deltas (some mice/drivers) arrive in lines, not pixels.
  const normDelta = (d: number, mode: number) => (mode === 1 ? d * 16 : d);

  const handleWheel = (e: Konva.KonvaEventObject<WheelEvent>) => {
    e.evt.preventDefault();
    const v = liveView();
    const dx = normDelta(e.evt.deltaX, e.evt.deltaMode);
    const dy = normDelta(e.evt.deltaY, e.evt.deltaMode);
    if (!e.evt.ctrlKey) {
      if (e.evt.shiftKey) {
        // Shift+scroll: horizontal pan. Chromium pre-swaps the delta into deltaX.
        scheduleView({ ...v, offset_x: v.offset_x - (dx || dy) });
      } else {
        // Plain scroll pans both axes: two-finger trackpad panning in any direction.
        scheduleView({ ...v, offset_x: v.offset_x - dx, offset_y: v.offset_y - dy });
      }
      return;
    }
    const stage = stageRef.current;
    if (!stage) return;
    const pointer = stage.getPointerPosition();
    if (!pointer) return;
    const ix = (pointer.x - v.offset_x) / v.scale;
    const iy = (pointer.y - v.offset_y) / v.scale;
    // Ctrl+wheel (and precision-touchpad pinch, which browsers deliver as ctrl+wheel):
    // continuous magnitude-proportional zoom about the pointer. A touchpad pinch arrives as
    // many small deltas, a mouse notch as one large (~100) delta, so give the small deltas a
    // higher gain (pinch-zoom felt sluggish) while the mouse wheel keeps its tuned feel.
    const zoomGain = Math.abs(dy) < 40 ? 0.005 : 0.002;
    const newScale = Math.max(MIN_SCALE, Math.min(MAX_SCALE, v.scale * Math.exp(-dy * zoomGain)));
    if (newScale === v.scale) return;
    scheduleView({
      scale: newScale,
      offset_x: pointer.x - ix * newScale,
      offset_y: pointer.y - iy * newScale,
    });
  };

  // Middle-drag pans anywhere; space-hold turns left-drag into a pan (the touchpad answer).
  const panning = useRef<{ x: number; y: number; buttonsBit: number } | null>(null);
  const panMoved = useRef(false);
  const [spaceHeld, setSpaceHeld] = useState(false);

  useEffect(() => {
    const isTyping = () => {
      const el = document.activeElement as HTMLElement | null;
      return (
        !!el &&
        (el.tagName === "INPUT" ||
          el.tagName === "TEXTAREA" ||
          el.tagName === "SELECT" ||
          el.isContentEditable)
      );
    };
    const down = (e: KeyboardEvent) => {
      if (e.code !== "Space" || e.repeat || isTyping() || keydownInModal(e) || keydownInPane(e))
        return;
      e.preventDefault();
      setSpaceHeld(true);
    };
    const up = (e: KeyboardEvent) => {
      if (e.code === "Space") setSpaceHeld(false);
    };
    const reset = () => setSpaceHeld(false);
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    window.addEventListener("blur", reset);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
      window.removeEventListener("blur", reset);
    };
  }, []);

  const handleMouseDown = (e: Konva.KonvaEventObject<MouseEvent>) => {
    if (e.evt.button === 1 || (spaceHeld && e.evt.button === 0)) {
      // buttonsBit lets the move handler detect a release that happened off-canvas.
      panning.current = {
        x: e.evt.clientX,
        y: e.evt.clientY,
        buttonsBit: e.evt.button === 1 ? 4 : 1,
      };
      panMoved.current = false;
      e.evt.preventDefault();
      return;
    }
    const stage = stageRef.current;
    if (!stage) return;
    const p = stage.getPointerPosition();
    if (!p) return;
    const [ix, iy] = toPixel(p.x, p.y);
    props.onPixelDown?.(ix, iy, e);
  };

  const handleMouseMove = (e: Konva.KonvaEventObject<MouseEvent>) => {
    if (panning.current) {
      if ((e.evt.buttons & panning.current.buttonsBit) === 0) {
        panning.current = null; // button released outside the canvas: end the pan
      } else {
        const dx = e.evt.clientX - panning.current.x;
        const dy = e.evt.clientY - panning.current.y;
        panning.current = { ...panning.current, x: e.evt.clientX, y: e.evt.clientY };
        if (dx || dy) panMoved.current = true;
        const v = liveView();
        scheduleView({ ...v, offset_x: v.offset_x + dx, offset_y: v.offset_y + dy });
        return;
      }
    }
    const stage = stageRef.current;
    if (!stage) return;
    const p = stage.getPointerPosition();
    if (!p) return;
    const [ix, iy] = toPixel(p.x, p.y);
    props.onPixelMove?.(ix, iy, e);
  };

  const handleMouseUp = (e: Konva.KonvaEventObject<MouseEvent>) => {
    if (panning.current) {
      panning.current = null;
      return;
    }
    const stage = stageRef.current;
    if (!stage) return;
    const p = stage.getPointerPosition();
    if (!p) return;
    const [ix, iy] = toPixel(p.x, p.y);
    props.onPixelUp?.(ix, iy, e);
  };

  const handleClick = (e: Konva.KonvaEventObject<MouseEvent>) => {
    if (e.evt.button !== 0) return;
    // A space-pan release must not place a vertex / start a shape under the cursor.
    if (spaceHeld || panMoved.current) {
      panMoved.current = false;
      return;
    }
    const stage = stageRef.current;
    if (!stage) return;
    const p = stage.getPointerPosition();
    if (!p) return;
    const [ix, iy] = toPixel(p.x, p.y);
    props.onPixelClick?.(ix, iy, e);
  };

  const handleDoubleClick = (e: Konva.KonvaEventObject<MouseEvent>) => {
    const stage = stageRef.current;
    if (!stage) return;
    const p = stage.getPointerPosition();
    if (!p) return;
    const [ix, iy] = toPixel(p.x, p.y);
    props.onPixelDoubleClick?.(ix, iy, e);
  };

  const handleContextMenu = (e: Konva.KonvaEventObject<PointerEvent>) => {
    e.evt.preventDefault();
    const stage = stageRef.current;
    if (!stage) return;
    const p = stage.getPointerPosition();
    if (!p) return;
    const [ix, iy] = toPixel(p.x, p.y);
    props.onPixelContextMenu?.(ix, iy, e);
  };

  return (
    <div
      ref={wrapper}
      data-testid="canvas-host"
      className="relative flex-1 bg-tcip-canvas overflow-hidden"
      style={spaceHeld ? { cursor: "grab" } : undefined}
    >
      <Stage
        ref={(s) => {
          stageRef.current = s;
        }}
        width={dims.w}
        height={dims.h}
        onWheel={handleWheel}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onClick={handleClick}
        onDblClick={handleDoubleClick}
        onContextMenu={handleContextMenu}
      >
        {/* Three layers share the pan/zoom transform but redraw independently. All are
            listening={false}: every interaction goes through the Stage-level pixel
            handlers (getPointerPosition + toPixel), never per-shape Konva hit-testing,
            so Konva skips building a hit graph for hundreds/thousands of shapes.
            Isolating the image means a cursor move (overlay only) never re-composites
            the 20MP bitmap. */}
        <Layer
          listening={false}
          x={view.offset_x}
          y={view.offset_y}
          scaleX={view.scale}
          scaleY={view.scale}
        >
          {img ? (
            <KonvaImage image={img} x={0} y={0} width={props.imgWidth} height={props.imgHeight} />
          ) : null}
          {/* Region serves ride the same transform above the base bitmap, so cold loads
              sharpen progressively while the base keeps rendering underneath. */}
          {(props.regions ?? []).map((region) => {
            const read = regionBitmaps.get(region.key);
            return read ? (
              <KonvaImage
                key={region.key}
                image={read.image}
                x={read.x}
                y={read.y}
                width={read.width}
                height={read.height}
              />
            ) : null;
          })}
        </Layer>
        <Layer
          listening={false}
          x={view.offset_x}
          y={view.offset_y}
          scaleX={view.scale}
          scaleY={view.scale}
        >
          {props.children}
        </Layer>
        {props.overlay != null && (
          <Layer
            listening={false}
            x={view.offset_x}
            y={view.offset_y}
            scaleX={view.scale}
            scaleY={view.scale}
          >
            {props.overlay}
          </Layer>
        )}
      </Stage>
      {overview.building && (
        <div
          className="absolute inset-0 flex items-center justify-center pointer-events-none p-4"
          data-testid="overview-building"
        >
          <div className="max-w-sm rounded-md border border-tcip-border bg-tcip-panel/95 px-4 py-3 text-center text-[13px] text-tcip-fg">
            <p className="font-semibold">Preparing this image for display</p>
            <p className="mt-1 text-tcip-muted">
              It is larger than the server serves in one read, so a reduced-resolution copy is being
              built. This runs once per image; it opens normally afterwards.
            </p>
            <p className="mt-2 font-mono text-tcip-muted">{writtenLabel(overview.bytesWritten)}</p>
          </div>
        </div>
      )}
      {imgError && !overview.building && (
        <div className="absolute inset-0 flex items-center justify-center pointer-events-none p-4">
          <div className="max-w-sm rounded-md border border-tcip-fp/50 bg-tcip-panel/95 px-4 py-3 text-center text-[13px] tcip-problem">
            {overview.error ? (
              <>Could not prepare this image for display: {overview.error}</>
            ) : (
              <>
                Could not load this image: it may be missing, or its path is outside the location(s)
                this server is configured to serve images from. Check the path, or ask whoever set
                up this project where its images should live.
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
