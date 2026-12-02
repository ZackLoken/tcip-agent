import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { api } from "@/api/client";
import { CanvasStage, type CanvasRegion } from "@/components/Canvas/CanvasStage";
import { ConfirmDialog } from "@/components/ConfirmDialog";
import type { LoadedImage } from "@/lib/imageLoader";
import { useStore } from "@/store";
import { dockWithNotificationsOpen, measureWindow, PANE_FOCUS } from "@/test/dock";

// Stage/Layer/Image render as divs but keep Konva's event surface: `evt` is the native event.
vi.mock("konva", () => ({ default: {} }));
vi.mock("react-konva", async () => {
  const React = await import("react");
  type StageEvent = { evt: MouseEvent };
  type StageHandler = (e: StageEvent) => void;
  interface StageProps {
    children?: React.ReactNode;
    onWheel?: StageHandler;
    onMouseDown?: StageHandler;
    onMouseMove?: StageHandler;
    onMouseUp?: StageHandler;
    onClick?: StageHandler;
    onDblClick?: StageHandler;
    onContextMenu?: StageHandler;
  }
  interface StageHandle {
    getPointerPosition: () => { x: number; y: number } | null;
  }
  return {
    Stage: React.forwardRef<StageHandle, StageProps>(function Stage(props, ref) {
      const pointer = React.useRef<{ x: number; y: number } | null>(null);
      React.useImperativeHandle(ref, () => ({ getPointerPosition: () => pointer.current }));
      const forward = (handler?: StageHandler) => (e: React.SyntheticEvent) => {
        const evt = e.nativeEvent as MouseEvent;
        pointer.current = { x: evt.clientX, y: evt.clientY };
        handler?.({ evt });
      };
      return (
        <div
          data-testid="k-stage"
          role="presentation"
          onWheel={forward(props.onWheel)}
          onMouseDown={forward(props.onMouseDown)}
          onMouseMove={forward(props.onMouseMove)}
          onMouseUp={forward(props.onMouseUp)}
          onClick={forward(props.onClick)}
          onDoubleClick={forward(props.onDblClick)}
          onContextMenu={forward(props.onContextMenu)}
        >
          {props.children}
        </div>
      );
    }),
    Layer: (props: { children?: React.ReactNode }) => (
      <div data-testid="k-layer">{props.children}</div>
    ),
    Image: (props: { x?: number; y?: number; width?: number; height?: number }) => (
      <div
        data-testid="k-image"
        data-x={props.x}
        data-y={props.y}
        data-width={props.width}
        data-height={props.height}
      />
    ),
  };
});

// Controllable stand-in for the shared loader: each call parks until a test resolves it.
const loader = vi.hoisted(() => {
  const pending: { url: string; resolve: (r: unknown) => void }[] = [];
  return { pending };
});
vi.mock("@/lib/imageLoader", () => ({
  loadImage: (url: string) => {
    const { promise, resolve } = Promise.withResolvers();
    loader.pending.push({ url, resolve });
    return promise;
  },
}));

function makeLoaded(over: Partial<LoadedImage> = {}): LoadedImage {
  return {
    image: {} as HTMLImageElement,
    ok: true,
    aborted: false,
    servedSize: null,
    imageError: null,
    ...over,
  };
}

async function resolveLoad(url: string, result: LoadedImage) {
  const entry = loader.pending.find((p) => p.url === url);
  expect(entry, `no pending load for ${url}`).toBeDefined();
  await act(() => Promise.resolve(entry!.resolve(result)));
}

/** The display pixel count of the 1920x1080 screen src/test/setup.ts installs. */
const DISPLAY = 1920 * 1080;

const REGION: CanvasRegion = {
  key: "B3",
  url: api.images.url("m.tif", DISPLAY, { region: [100, 200, 150, 240] }),
  x: 100,
  y: 200,
  width: 50,
  height: 40,
};

const BASE_URL = api.images.url("orchard.tif", DISPLAY);

const ignoreSize = () => {};

function stageProps(regions: CanvasRegion[]) {
  return { imageUrl: null, imgWidth: 1000, imgHeight: 800, regions, onHostSize: ignoreSize };
}

/** A bounding rect of `width` x `height` at the origin. */
function rectOf(width: number, height: number): DOMRect {
  return {
    width,
    height,
    top: 0,
    left: 0,
    right: width,
    bottom: height,
    x: 0,
    y: 0,
    toJSON: () => ({}),
  };
}

function putView(view: { scale: number; offset_x: number; offset_y: number }) {
  act(() => {
    useStore.getState().setView(view);
  });
}

afterEach(() => {
  cleanup();
  loader.pending.length = 0;
});

describe("CanvasStage regions", () => {
  it("renders a region at its image-coord rect once its serve loads", async () => {
    render(<CanvasStage {...stageProps([REGION])} />);
    expect(screen.queryAllByTestId("k-image")).toHaveLength(0);

    await resolveLoad(REGION.url, makeLoaded({ servedSize: { w: 50, h: 40 } }));
    const node = screen.getByTestId("k-image");
    expect(node).toHaveAttribute("data-x", "100");
    expect(node).toHaveAttribute("data-y", "200");
    expect(node).toHaveAttribute("data-width", "50");
    expect(node).toHaveAttribute("data-height", "40");
  });

  it("unmounts a region dropped from the prop (no longer intersecting the viewport)", async () => {
    const { rerender } = render(<CanvasStage {...stageProps([REGION])} />);
    await resolveLoad(REGION.url, makeLoaded());
    expect(screen.queryAllByTestId("k-image")).toHaveLength(1);

    rerender(<CanvasStage {...stageProps([])} />);
    expect(screen.queryAllByTestId("k-image")).toHaveLength(0);
  });

  it("keeps the last-loaded bitmap on screen while the same cell refetches for a new display", async () => {
    const { rerender } = render(<CanvasStage {...stageProps([REGION])} />);
    await resolveLoad(REGION.url, makeLoaded());
    expect(screen.queryAllByTestId("k-image")).toHaveLength(1);

    const sharper = {
      ...REGION,
      url: api.images.url("m.tif", 2 * DISPLAY, { region: [100, 200, 150, 240] }),
    };
    rerender(<CanvasStage {...stageProps([sharper])} />);
    // The replacement is still in flight: the previous bitmap stays, never a blank cell.
    expect(screen.queryAllByTestId("k-image")).toHaveLength(1);

    await resolveLoad(sharper.url, makeLoaded());
    expect(screen.queryAllByTestId("k-image")).toHaveLength(1);
  });

  it("draws a kept bitmap at the rect it was read for while a moved read of the same name loads", async () => {
    const { rerender } = render(<CanvasStage {...stageProps([REGION])} />);
    await resolveLoad(REGION.url, makeLoaded());

    const panned = {
      ...REGION,
      url: api.images.url("m.tif", DISPLAY, { region: [300, 200, 350, 240] }),
      x: 300,
    };
    rerender(<CanvasStage {...stageProps([panned])} />);
    expect(screen.getByTestId("k-image")).toHaveAttribute("data-x", "100");

    await resolveLoad(panned.url, makeLoaded());
    expect(screen.getByTestId("k-image")).toHaveAttribute("data-x", "300");
  });

  it("ignores a failed region serve (no bitmap installed)", async () => {
    render(<CanvasStage {...stageProps([REGION])} />);
    await resolveLoad(REGION.url, makeLoaded({ ok: false, image: null }));
    expect(screen.queryAllByTestId("k-image")).toHaveLength(0);
  });
});

describe("CanvasStage pointer geometry", () => {
  it("reports a press, a move and a release in image space, not in screen space", () => {
    putView({ scale: 2, offset_x: 30, offset_y: 70 });
    const onPixelDown = vi.fn();
    const onPixelMove = vi.fn();
    const onPixelUp = vi.fn();
    render(
      <CanvasStage
        imageUrl={null}
        imgWidth={1000}
        imgHeight={800}
        onPixelDown={onPixelDown}
        onPixelMove={onPixelMove}
        onPixelUp={onPixelUp}
        onHostSize={ignoreSize}
      />,
    );
    const stage = screen.getByTestId("k-stage");
    fireEvent.mouseDown(stage, { button: 0, clientX: 210, clientY: 470 });
    fireEvent.mouseMove(stage, { clientX: 330, clientY: 250 });
    fireEvent.mouseUp(stage, { button: 0, clientX: 90, clientY: 610 });

    expect(onPixelDown).toHaveBeenCalledTimes(1);
    expect(onPixelMove).toHaveBeenCalledTimes(1);
    expect(onPixelUp).toHaveBeenCalledTimes(1);
    // Each screen point runs back through its own axis of the view (offset 30, 70 at scale 2).
    expect(onPixelDown.mock.calls[0].slice(0, 2)).toEqual([90, 200]);
    expect(onPixelMove.mock.calls[0].slice(0, 2)).toEqual([150, 90]);
    expect(onPixelUp.mock.calls[0].slice(0, 2)).toEqual([30, 270]);
  });

  it("reports clicks, double-clicks and context menus through the same transform", () => {
    putView({ scale: 0.5, offset_x: -40, offset_y: 25 });
    const onPixelClick = vi.fn();
    const onPixelDoubleClick = vi.fn();
    const onPixelContextMenu = vi.fn();
    render(
      <CanvasStage
        imageUrl={null}
        imgWidth={1000}
        imgHeight={800}
        onPixelClick={onPixelClick}
        onPixelDoubleClick={onPixelDoubleClick}
        onPixelContextMenu={onPixelContextMenu}
        onHostSize={ignoreSize}
      />,
    );
    const stage = screen.getByTestId("k-stage");
    fireEvent.click(stage, { button: 0, clientX: 260, clientY: 145 });
    fireEvent.doubleClick(stage, { clientX: 110, clientY: 305 });
    fireEvent.contextMenu(stage, { clientX: 60, clientY: 85 });

    expect(onPixelClick).toHaveBeenCalledTimes(1);
    expect(onPixelDoubleClick).toHaveBeenCalledTimes(1);
    expect(onPixelContextMenu).toHaveBeenCalledTimes(1);
    expect(onPixelClick.mock.calls[0].slice(0, 2)).toEqual([600, 240]);
    expect(onPixelDoubleClick.mock.calls[0].slice(0, 2)).toEqual([300, 560]);
    expect(onPixelContextMenu.mock.calls[0].slice(0, 2)).toEqual([200, 120]);
  });
});

describe("CanvasStage wheel zoom", () => {
  const START = { scale: 1, offset_x: -400, offset_y: -300 };

  async function pinchWheel(deltaY: number) {
    await act(async () => {
      fireEvent.wheel(screen.getByTestId("k-stage"), {
        deltaY,
        ctrlKey: true,
        clientX: 300,
        clientY: 120,
      });
      // The view write is batched into one animation frame.
      await new Promise((resolve) => requestAnimationFrame(() => resolve(null)));
    });
  }

  it("zooms in about the pointer when the wheel scrolls up", async () => {
    putView(START);
    render(<CanvasStage imageUrl={null} imgWidth={1000} imgHeight={800} onHostSize={ignoreSize} />);
    await pinchWheel(-100);

    const view = useStore.getState().gui.view;
    // A 100-unit notch at wheel gain 0.002 scales by e^0.2 about the cursor's image point.
    expect(view.scale).toBeCloseTo(1.2214028, 6);
    expect(view.offset_x).toBeCloseTo(-554.98193, 4);
    expect(view.offset_y).toBeCloseTo(-392.98916, 4);
  });

  it("zooms out about the pointer when the wheel scrolls down", async () => {
    putView(START);
    render(<CanvasStage imageUrl={null} imgWidth={1000} imgHeight={800} onHostSize={ignoreSize} />);
    await pinchWheel(100);

    const view = useStore.getState().gui.view;
    expect(view.scale).toBeCloseTo(0.8187308, 6);
    expect(view.offset_x).toBeCloseTo(-273.11153, 4);
    expect(view.offset_y).toBeCloseTo(-223.86692, 4);
  });
});

describe("CanvasStage auto-fit", () => {
  it("fits the whole image inside the canvas when the image first loads", async () => {
    putView({ scale: 1, offset_x: 0, offset_y: 0 });
    vi.spyOn(Element.prototype, "getBoundingClientRect").mockReturnValue(rectOf(800, 300));
    render(
      <CanvasStage imageUrl={BASE_URL} imgWidth={1000} imgHeight={1200} onHostSize={ignoreSize} />,
    );
    await resolveLoad(BASE_URL, makeLoaded());

    const view = useStore.getState().gui.view;
    // An 800x300 canvas holds a 1000x1200 image only at its height ratio, 300/1200.
    expect(view.scale).toBe(0.25);
    expect(view.offset_x).toBe(275);
    expect(view.offset_y).toBe(0);
  });
});

describe("CanvasStage host size", () => {
  /** Stand in for the observer the stage registers; the returned function fires every callback. */
  function observedResizes() {
    const callbacks: ResizeObserverCallback[] = [];
    vi.stubGlobal(
      "ResizeObserver",
      class {
        constructor(callback: ResizeObserverCallback) {
          callbacks.push(callback);
        }
        observe() {}
        unobserve() {}
        disconnect() {}
      },
    );
    return () => act(() => callbacks.forEach((callback) => callback([], {} as ResizeObserver)));
  }

  it("reports the size the stage measured, and again after a resize", () => {
    const resize = observedResizes();
    const rect = vi
      .spyOn(Element.prototype, "getBoundingClientRect")
      .mockReturnValue(rectOf(800.7, 300.2));
    const onHostSize = vi.fn();
    render(<CanvasStage imageUrl={null} imgWidth={1000} imgHeight={800} onHostSize={onHostSize} />);
    expect(onHostSize).toHaveBeenLastCalledWith({ w: 800, h: 300 });

    rect.mockReturnValue(rectOf(640, 360));
    resize();
    expect(onHostSize).toHaveBeenLastCalledWith({ w: 640, h: 360 });
  });

  it("does not report again for a resize that leaves the whole-pixel size as it was", () => {
    const resize = observedResizes();
    const rect = vi
      .spyOn(Element.prototype, "getBoundingClientRect")
      .mockReturnValue(rectOf(800, 300));
    const onHostSize = vi.fn();
    render(<CanvasStage imageUrl={null} imgWidth={1000} imgHeight={800} onHostSize={onHostSize} />);
    const reported = onHostSize.mock.calls.length;

    rect.mockReturnValue(rectOf(800.4, 300.9));
    resize();
    expect(onHostSize).toHaveBeenCalledTimes(reported);
  });

  it("reports no size for a host with none to measure", () => {
    const onHostSize = vi.fn();
    render(<CanvasStage imageUrl={null} imgWidth={1000} imgHeight={800} onHostSize={onHostSize} />);
    expect(onHostSize).toHaveBeenLastCalledWith(null);
  });
});

describe("CanvasStage Space-to-pan", () => {
  const host = () => screen.getByTestId("canvas-host");
  const space = { key: " ", code: "Space" };

  it("turns the cursor to a grab hand while Space is held, and back on release", () => {
    render(<CanvasStage imageUrl={null} imgWidth={1000} imgHeight={800} onHostSize={ignoreSize} />);
    fireEvent.keyDown(document.body, space);
    expect(host().style.cursor).toBe("grab");
    fireEvent.keyUp(document.body, space);
    expect(host().style.cursor).toBe("");
  });

  it("does not start a pan while a modal dialog is open", () => {
    render(
      <>
        <CanvasStage imageUrl={null} imgWidth={1000} imgHeight={800} onHostSize={ignoreSize} />
        <ConfirmDialog heading="Remove?" onClose={() => {}}>
          <p>Removing cannot be undone.</p>
        </ConfirmDialog>
      </>,
    );
    expect(screen.getByRole("dialog")).toBeInTheDocument();

    const notPrevented = fireEvent.keyDown(document.body, space);
    expect(notPrevented).toBe(true);
    expect(host().style.cursor).toBe("");
  });

  it.each(Object.keys(PANE_FOCUS) as (keyof typeof PANE_FOCUS)[])(
    "does not start a pan with focus on the notifications pane's %s, and still starts one on the canvas",
    async (target) => {
      measureWindow();
      render(
        <>
          <CanvasStage imageUrl={null} imgWidth={1000} imgHeight={800} onHostSize={ignoreSize} />
          {dockWithNotificationsOpen()}
        </>,
      );
      const focused = await PANE_FOCUS[target]();
      focused.focus();
      expect(focused).toHaveFocus();

      const notPrevented = fireEvent.keyDown(focused, space);
      expect(notPrevented).toBe(true);
      expect(host().style.cursor).toBe("");

      fireEvent.keyDown(document.body, space);
      expect(host().style.cursor).toBe("grab");
    },
  );
});
