// Auto-cleanup needs vitest globals (not enabled here), so clean up explicitly.
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi, type MockInstance } from "vitest";

import { api, loadedLabels, type LoadedLabels, type LoadedSave } from "@/api/client";
import { sessionsApi } from "@/api/sessions";
import { SUBJECT_COLORS, subjectColor, subjectsApi } from "@/api/subjects";
import { CONF_REFUSED, type ImageBands, PLAIN } from "@/api/types.generated";
import { stateSocket } from "@/api/ws";
import { Dock } from "@/components/Dock";
import { NotificationsPane } from "@/components/Notifications";
import { StatusBar } from "@/components/StatusBar";
import { useHelpKey } from "@/hooks/useHelpKey";
import type { BandChoice } from "@/lib/bandSelection";
import { notifyCanvasStateRequest } from "@/lib/canvasSync";
import { dismissLabel } from "@/lib/dismissLabel";
import { closePane, HELP, NOTIFICATIONS, openPane } from "@/lib/dock";
import type { LoadedImage } from "@/lib/imageLoader";
import { CUT_MISSES_REFUSAL } from "@/lib/polygonGeometry";
import { refusedRegistryKey, saveRegistry, SUBJECT_CONTROL_ID } from "@/lib/registrySave";
import {
  CASING,
  FLAG_MARK,
  FOCUS_HALO,
  MATCH_COLORS,
  MATCH_TYPES,
  MATCH_WORDS,
  proposalLabel,
  valueColor,
} from "@/lib/symbology";
import type { HostSize } from "@/lib/viewGeometry";
import { useStore } from "@/store";
import { AnnotateTab } from "@/tabs/AnnotateTab";
import {
  acceptedProposal,
  ANNOTATE_ANSWERS,
  answerAnnotateMount,
  LANDED,
  importedInView,
  LOADED,
  loadHolding,
  loadOf,
  POINT_SUBJECT,
  registryOf,
  SECOND_SUBJECT,
  TOOL_SELECTION,
} from "@/test/annotate";
import { BAND_ANSWERS } from "@/test/bands";
import {
  closeEveryPane,
  dockWithNotificationsOpen,
  measureWindow,
  mountCommandRow,
  mountLayersHost,
  mountReviewRow,
  PANE_FOCUS,
} from "@/test/dock";
import {
  LABEL_ANSWERS,
  SERVED_ATTRIBUTES,
  servedAnnotation,
  storedOf,
  UNSTORED,
} from "@/test/labels";
import { areaEntrySaying, metaLine, onlyAreaEntry } from "@/test/notifications";
import { PANEL_EVENTS } from "@/test/panelEvents";
import { openedAs, PICKER, PROJECT_FIXTURES } from "@/test/projectRecords";
import { thrown } from "@/test/refusals";
import { SESSION_ANSWERS, sessionOf } from "@/test/sessions";
import {
  changeSelection,
  LATER_SELECTION,
  openTestProject,
  RAW_SELECTION,
  SELECTED_SUBJECT as SUBJECT,
  selected,
  type SelectionChange,
  TEST_PROJECT,
  testProject,
} from "@/test/store";

// Konva needs a real 2D canvas; these tests exercise label I/O ordering and
// store->canvas prop flow, not drawing. Render Konva shapes as inspectable divs
// and CanvasStage as a passthrough so AnnotationShapes' memo behavior is intact.
// How many times the toolbar and the dotted (proposal) rectangles have rendered, for a test that
// reads what a pointer move re-renders.
const renders = vi.hoisted(() => ({ toolbar: 0, dottedRect: 0 }));
vi.mock("konva", () => ({ default: {} }));
vi.mock("react-konva", () => ({
  Group: (props: { children?: React.ReactNode }) => <>{props.children}</>,
  Rect: (props: {
    stroke?: string;
    dash?: number[];
    fill?: string;
    opacity?: number;
    shadowColor?: string;
    width?: number;
  }) => {
    if (props.dash) renders.dottedRect += 1;
    return (
      <div
        data-testid="k-rect"
        data-width={props.width}
        data-stroke={props.stroke}
        data-dash={props.dash ? "true" : undefined}
        data-fill={props.fill}
        data-opacity={props.opacity}
        data-shadow={props.shadowColor}
      />
    );
  },
  Line: (props: {
    stroke?: string;
    points?: number[];
    closed?: boolean;
    dash?: number[];
    opacity?: number;
    shadowColor?: string;
  }) => (
    <div
      data-testid="k-line"
      data-stroke={props.stroke}
      data-closed={props.closed ? "true" : undefined}
      data-dash={props.dash ? "true" : undefined}
      data-points={props.points?.join(",")}
      data-opacity={props.opacity}
      data-shadow={props.shadowColor}
    />
  ),
  Circle: (props: { x?: number; y?: number; fill?: string; radius?: number }) => (
    <div
      data-testid="k-circle"
      data-x={props.x}
      data-y={props.y}
      data-fill={props.fill}
      data-radius={props.radius}
    />
  ),
  Text: (props: { text?: string; fill?: string }) => (
    <div data-testid="k-text" data-text={props.text} data-fill={props.fill} />
  ),
}));
// Pixel handlers are forwarded as plain mouse events (clientX/Y stand in for image-pixel coords;
// the real screen<->image conversion is CanvasStage's own concern) so tests can drive the drawing
// tools without a real Konva stage.
// What the stand-in stage measures and serves, for a test to set before it renders or to report
// anew once it has: `size` is the host size it reports, `facts` the base serve's facts.
const stage = vi.hoisted(() => ({
  size: null as HostSize | null,
  facts: null as LoadedImage | null,
  reportSize: (_size: HostSize | null) => {},
}));
vi.mock("@/components/Canvas/CanvasStage", async () => {
  const { useEffect } = await import("react");
  return {
    CanvasStage: (props: {
      children?: React.ReactNode;
      overlay?: React.ReactNode;
      imageUrl?: string | null;
      onHostSize: (size: HostSize | null) => void;
      onBaseFacts: (facts: LoadedImage | null) => void;
      onPixelDown?: (x: number, y: number, ev: unknown) => void;
      onPixelMove?: (x: number, y: number, ev: unknown) => void;
      onPixelUp?: (x: number, y: number, ev: unknown) => void;
      onPixelClick?: (x: number, y: number, ev: unknown) => void;
      onPixelDoubleClick?: (x: number, y: number, ev: unknown) => void;
      onPixelContextMenu?: (x: number, y: number, ev: unknown) => void;
    }) => {
      const { onHostSize, onBaseFacts } = props;
      useEffect(() => {
        stage.reportSize = onHostSize;
        onHostSize(stage.size);
        onBaseFacts(stage.facts);
      }, [onHostSize, onBaseFacts]);
      return (
        <div
          data-testid="canvas-stage"
          role="presentation"
          data-image-url={props.imageUrl ?? ""}
          onMouseDown={(e) =>
            props.onPixelDown?.(e.clientX, e.clientY, { evt: { button: e.button } })
          }
          onMouseMove={(e) => props.onPixelMove?.(e.clientX, e.clientY, { evt: { buttons: 1 } })}
          onMouseUp={(e) => props.onPixelUp?.(e.clientX, e.clientY, { evt: {} })}
          onClick={(e) => props.onPixelClick?.(e.clientX, e.clientY, { evt: { button: e.button } })}
          onDoubleClick={(e) => props.onPixelDoubleClick?.(e.clientX, e.clientY, { evt: {} })}
          onContextMenu={(e) =>
            props.onPixelContextMenu?.(e.clientX, e.clientY, {
              evt: { button: 2, preventDefault: () => {} },
            })
          }
        >
          {props.children}
          {props.overlay}
        </div>
      );
    },
  };
});
vi.mock("@/components/AnnotateToolbar", () => {
  return {
    AnnotateToolbar: (props: {
      bandChoice: BandChoice;
      saveDisabled: boolean;
      subjectState: string | null;
      onComplete: (next: boolean) => void;
      onCancelSave: () => void;
      proposing: boolean;
      onPhrase: (phrase: string) => void;
      onPropose: () => void;
    }) => {
      renders.toolbar += 1;
      return (
        <div
          data-testid="toolbar"
          data-band-choice={props.bandChoice.kind}
          data-band-count={
            props.bandChoice.kind === "banded" ? props.bandChoice.info.band_count : ""
          }
          data-save-disabled={props.saveDisabled}
          data-subject-state={props.subjectState ?? ""}
          data-proposing={props.proposing}
        >
          <button onClick={() => props.onComplete(true)}>toolbar-complete</button>
          <button onClick={props.onCancelSave}>toolbar-cancel-save</button>
          <button onClick={() => props.onPhrase("open bud")}>toolbar-phrase</button>
          <button onClick={props.onPropose}>toolbar-propose</button>
          <button>toolbar-control</button>
        </div>
      );
    },
  };
});

// The key that hides or shows the review source drawn.
const toggleProposals = () => fireEvent.keyDown(window, { key: "h" });

const initialStoreState = useStore.getState();

// Each photograph's produced load carries its own token, so a save's echoed token identifies
// which image's load it came from.
const [IMG1, IMG2] = RAW_SELECTION.images.map((image) => image.path);
const IMG1_NAME = RAW_SELECTION.images[0].name;

/** A one-ring triangle near the frame's corner. */
const TRIANGLE: [number, number][][] = [
  [
    [0, 0],
    [10, 0],
    [10, 10],
  ],
];

/** The save's refusal of a document that changed since it was loaded, as the client throws it. */
const versionConflict = () => thrown(LABEL_ANSWERS.version_conflict);

/** The sentence that refusal states, which the tab shows. */
const CONFLICT_SENTENCE = LABEL_ANSWERS.version_conflict.body.detail.message;

function setupDataset() {
  openTestProject(selected({ subject: SUBJECT, count: 2 }), {
    mode: "box",
    active_subject: SUBJECT,
  });
}

function addBox() {
  useStore
    .getState()
    .add("boxes", { x1: 10, y1: 10, x2: 50, y2: 50, subject: SUBJECT, attributes: {} });
}

const flush = () => act(async () => {});

// Save now lives in the (mocked-out) toolbar's Editor shelf; drive it via its Ctrl+S shortcut.
const pressSave = () => fireEvent.keyDown(window, { key: "s", ctrlKey: true });

/** The entries the canvas shows in place, for the image in view. */
const onCanvas = () => screen.queryAllByTestId("entry-in-place");

/** The path of the image the canvas stage shows. */
const imageInView = () =>
  new URLSearchParams(
    screen.getByTestId("canvas-stage").getAttribute("data-image-url")?.split("?")[1],
  ).get("path");

/** The boxes the canvas draws. */
const drawnBoxes = () => screen.queryAllByTestId("k-rect");

/** Press and release the canvas at (`x`, `y`) without moving, as a click on it. */
function clickCanvas(x: number, y: number) {
  const stage = screen.getByTestId("canvas-stage");
  fireEvent.mouseDown(stage, { clientX: x, clientY: y, button: 0 });
  fireEvent.mouseUp(stage, { clientX: x, clientY: y });
}

/** Step to the next image by its key, as a person does. */
const pressNext = () => fireEvent.keyDown(window, { key: "ArrowRight" });

/** The entries the notifications area lists. */
const listed = () => useStore.getState().notifications;

let loadSpy: MockInstance<typeof api.annotate.load>;
let saveSpy: MockInstance<typeof api.annotate.save>;

/** Hold every save until the test answers it; each save joins the list, oldest first. */
function heldSaves(): PromiseWithResolvers<LoadedSave>[] {
  const pending: PromiseWithResolvers<LoadedSave>[] = [];
  saveSpy.mockImplementation(() => {
    const save = Promise.withResolvers<LoadedSave>();
    pending.push(save);
    return save.promise;
  });
  return pending;
}

beforeEach(() => {
  useStore.setState(initialStoreState, true);
  useStore.getState().setUser("grower");
  mountCommandRow();
  mountReviewRow();
  mountLayersHost();
  setupDataset();
  loadSpy = answerAnnotateMount();
  saveSpy = vi.spyOn(api.annotate, "save").mockResolvedValue(LANDED.box);
  // jsdom lays nothing out, so the stand-in stage reports the host size the viewport math needs.
  stage.size = { w: 1000, h: 800 };
  stage.facts = null;
  // One jsdom instance per file, not per test: a recolor left by an earlier test must not leak
  // into a later one's derived-color assertions.
  try {
    localStorage.removeItem("tcip.annotate.subjectColors");
  } catch {
    /* not available in this environment, nothing to clear */
  }
});

afterEach(cleanup);

describe("AnnotateTab session contributions", () => {
  async function leaveFirstImage() {
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    act(() => {
      changeSelection({ current_image_index: 1 });
    });
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(2));
    await flush();
  }

  it("posts a named visit with its person and activity, and retires it once accepted", async () => {
    useStore.setState({ user: "jordan" });
    await leaveFirstImage();

    expect(sessionsApi.imageEvent).toHaveBeenCalledTimes(1);
    expect(vi.mocked(sessionsApi.imageEvent).mock.calls[0][0]).toMatchObject({
      image_name: IMG1_NAME,
      activity: "review",
      user: "jordan",
    });
    expect(useStore.getState().heldContributions).toEqual([]);
  });

  it("posts the open visit when the tab unmounts, and retires it once accepted", async () => {
    useStore.setState({ user: "jordan" });
    const view = render(<AnnotateTab />);
    await waitFor(() =>
      expect(useStore.getState().sessionTracking.currentImageName).toBe(IMG1_NAME),
    );
    expect(sessionsApi.imageEvent).not.toHaveBeenCalled();

    view.unmount();
    await flush();

    expect(sessionsApi.imageEvent).toHaveBeenCalledTimes(1);
    expect(vi.mocked(sessionsApi.imageEvent).mock.calls[0][0]).toMatchObject({
      image_name: IMG1_NAME,
      user: "jordan",
    });
    expect(useStore.getState().heldContributions).toEqual([]);
  });

  it("opens a visit of the image whose edits a remount keeps, and posts it when the tab unmounts again", async () => {
    useStore.setState({ user: "jordan" });
    const first = render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    act(addBox);
    saveSpy.mockRejectedValueOnce(await versionConflict());
    first.unmount();
    await flush();
    const second = render(<AnnotateTab />);
    await flush();
    expect(loadSpy).toHaveBeenCalledTimes(1);
    expect(sessionsApi.imageEvent).toHaveBeenCalledTimes(1);

    second.unmount();
    await flush();

    expect(sessionsApi.imageEvent).toHaveBeenCalledTimes(2);
    expect(vi.mocked(sessionsApi.imageEvent).mock.calls[1][0]).toMatchObject({
      image_name: IMG1_NAME,
      user: "jordan",
    });
  });

  it("records the session an accepted visit landed in, by the project and the answered stamp", async () => {
    useStore.setState({ user: "jordan" });
    await leaveFirstImage();

    expect(useStore.getState().recordedSession).toEqual({
      project_id: useStore.getState().openProject!.id,
      started: sessionOf(SESSION_ANSWERS.landed).started,
      user: "jordan",
    });
  });

  it("records no session for a visit the backend recorded nothing of", async () => {
    useStore.setState({ user: "jordan" });
    vi.mocked(sessionsApi.imageEvent).mockResolvedValueOnce(SESSION_ANSWERS.empty);
    await leaveFirstImage();

    expect(useStore.getState().heldContributions).toEqual([]);
    expect(useStore.getState().recordedSession).toBeNull();
  });

  it("holds a visit the backend did not accept", async () => {
    useStore.setState({ user: "jordan" });
    vi.mocked(sessionsApi.imageEvent).mockRejectedValueOnce(new Error("backend down"));
    await leaveFirstImage();

    expect(useStore.getState().heldContributions).toHaveLength(1);
  });

  it("posts a held visit to its own project once another is open", async () => {
    useStore.setState({ user: "jordan" });
    vi.mocked(sessionsApi.imageEvent).mockRejectedValueOnce(new Error("backend down"));
    await leaveFirstImage();
    const own = useStore.getState().openProject!.id;

    act(() =>
      useStore.setState({ openProject: testProject({ id: "other0000000", path: "C:/other" }) }),
    );
    await flush();

    expect(sessionsApi.imageEvent).toHaveBeenCalledTimes(2);
    expect(vi.mocked(sessionsApi.imageEvent).mock.calls[1][0].project_id).toBe(own);
  });

  it("retires a visit the backend committed without its line, adopting the session it answered", async () => {
    useStore.setState({ user: "jordan" });
    const gap = SESSION_ANSWERS.audit_gap;
    vi.mocked(sessionsApi.imageEvent).mockRejectedValueOnce(await thrown(gap));
    await leaveFirstImage();
    act(() => useStore.setState({ openProject: { ...useStore.getState().openProject! } }));
    await flush();

    expect(sessionsApi.imageEvent).toHaveBeenCalledTimes(1);
    expect(useStore.getState().heldContributions).toEqual([]);
    expect(useStore.getState().recordedSession).toEqual({
      project_id: useStore.getState().openProject!.id,
      started: sessionOf(gap.body.detail.what).started,
      user: "jordan",
    });
  });
});

describe("AnnotateTab save/load race", () => {
  it("saves to the loaded path and re-echoes the returned mtime on the next save", async () => {
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    saveSpy.mockResolvedValueOnce(LANDED.box);
    act(addBox);
    pressSave();
    await flush();

    expect(saveSpy).toHaveBeenCalledTimes(1);
    expect(saveSpy.mock.calls[0][0].image_path).toBe(IMG1);
    expect(saveSpy.mock.calls[0][0].base_mtime).toBe(loadOf(IMG1).base_mtime);
    expect(useStore.getState().canvas.dirty).toBe(false);

    // Second save on the same image must echo the mtime the first save returned.
    act(addBox);
    pressSave();
    await flush();
    expect(saveSpy).toHaveBeenCalledTimes(2);
    expect(LANDED.box.document.base_mtime).not.toBe(loadOf(IMG1).base_mtime);
    expect(saveSpy.mock.calls[1][0].base_mtime).toBe(LANDED.box.document.base_mtime);
  });

  it("a flush save resolving after navigation holds the next image's document until it lands, and the next save writes that image", async () => {
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    // Dirty img1, then navigate with the leave's save held, so the img2 load answers first (slow
    // label write vs cached read): this interleaving must never corrupt cross-image GT.
    act(addBox);
    const flushSave = Promise.withResolvers<LoadedSave>();
    saveSpy.mockReturnValueOnce(flushSave.promise);
    pressNext();
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(2));
    await flush();
    expect(saveSpy).toHaveBeenCalledTimes(1);
    expect(saveSpy.mock.calls[0][0].image_path).toBe(IMG1);
    expect(saveSpy.mock.calls[0][0].base_mtime).toBe(loadOf(IMG1).base_mtime);

    // While the img1 save is in flight img2 is in view with nothing of img1's document drawn,
    // and that document takes no edit.
    expect(imageInView()).toBe(IMG2);
    expect(drawnBoxes()).toHaveLength(0);
    act(addBox);
    expect(loadOf(IMG2).boxes).toEqual([]);
    await act(() => Promise.resolve(flushSave.resolve(LANDED.box)));
    expect(drawnBoxes()).toHaveLength(0);

    // The next save targets img2 with img2's loaded mtime, not img1's file with the earlier
    // save's echoed mtime.
    act(addBox);
    pressSave();
    await flush();
    expect(saveSpy).toHaveBeenCalledTimes(2);
    expect(saveSpy.mock.calls[1][0].image_path).toBe(IMG2);
    expect(saveSpy.mock.calls[1][0].annotations).toHaveLength(1);
    expect(loadOf(IMG2).base_mtime).not.toBe(loadOf(IMG1).base_mtime);
    expect(saveSpy.mock.calls[1][0].base_mtime).toBe(loadOf(IMG2).base_mtime);
  });

  it("a canceled save's late answer does not release the hold of the save taken after it", async () => {
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    act(addBox);
    const pending = heldSaves();
    pressSave();
    await flush();
    fireEvent.click(screen.getByRole("button", { name: "toolbar-cancel-save" }));
    act(addBox);
    pressSave();
    await flush();
    expect(pending).toHaveLength(2);

    // The late answer adopts nothing, and the later save still holds the canvas against an edit.
    await act(() => Promise.resolve(pending[0].resolve(LANDED.box)));
    expect(drawnBoxes()).toHaveLength(2);
    act(addBox);
    expect(drawnBoxes()).toHaveLength(2);

    await act(() => Promise.resolve(pending[1].resolve(LANDED.cleared)));
    expect(drawnBoxes()).toHaveLength(0);
    act(addBox);
    expect(drawnBoxes()).toHaveLength(1);
  });

  describe("a save in flight when the editor unmounts and a new one mounts", () => {
    async function departing() {
      const first = render(<AnnotateTab />);
      await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
      await flush();
      act(addBox);
      const save = Promise.withResolvers<LoadedSave>();
      let signal!: AbortSignal;
      saveSpy.mockImplementationOnce((_body, s) => {
        signal = s as AbortSignal;
        return save.promise;
      });
      pressSave();
      await flush();
      first.unmount();
      render(<AnnotateTab />);
      await flush();
      return { answer: save.resolve, signal };
    }

    it("is kept by the new editor, which sends no save and loads nothing over it", async () => {
      await departing();
      expect(loadSpy).toHaveBeenCalledTimes(1);
      expect(saveSpy).toHaveBeenCalledTimes(1);
      expect(useStore.getState().canvas.saving).not.toBeNull();
      expect(useStore.getState().canvas.boxes).toHaveLength(1);
    });

    it("is canceled by the toolbar of the new editor, which keeps the edits", async () => {
      const { signal } = await departing();
      expect(useStore.getState().canvas.saving).not.toBeNull();
      fireEvent.click(screen.getByRole("button", { name: "toolbar-cancel-save" }));
      expect(signal.aborted).toBe(true);
      expect(useStore.getState().canvas.saving).toBeNull();
      expect(useStore.getState().canvas.boxes).toHaveLength(1);
      expect(useStore.getState().canvas.dirty).toBe(true);
    });

    it("lands into the canvas the new editor kept, which adopts its answer", async () => {
      const { answer } = await departing();
      await act(() => Promise.resolve(answer(LANDED.box)));
      expect(useStore.getState().canvas.saving).toBeNull();
      expect(useStore.getState().canvas.dirty).toBe(false);
      expect(useStore.getState().canvas.loaded?.base_mtime).toBe(LANDED.box.document.base_mtime);
    });
  });

  it("canceling reports nothing over an image loaded after the save began", async () => {
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    act(addBox);
    const save = Promise.withResolvers<LoadedSave>();
    saveSpy.mockReturnValueOnce(save.promise);
    pressSave();
    await flush();
    fireEvent.click(screen.getByRole("button", { name: "toolbar-cancel-save" }));
    act(() => {
      changeSelection({ current_image_index: 1 });
    });
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(2));
    await flush();
    await act(() => Promise.resolve(save.reject(new DOMException("aborted", "AbortError"))));
    expect(screen.queryByText(/Save canceled/)).not.toBeInTheDocument();
    expect(listed()).toEqual([]);
  });

  describe("a save from an editor that has since unmounted", () => {
    /** Unmount over a save held in flight, mount again, and try an edit there. */
    async function remountedWithEdit() {
      const first = render(<AnnotateTab />);
      await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
      await flush();
      act(addBox);
      const pending = heldSaves();
      pressSave();
      await flush();
      first.unmount();
      render(<AnnotateTab />);
      await flush();
      act(addBox);
      return pending;
    }

    it("leaves the remounted editor no edit while it holds the canvas, and one once it is adopted", async () => {
      const pending = await remountedWithEdit();
      expect(useStore.getState().canvas.boxes).toHaveLength(1);
      await act(() => Promise.resolve(pending[0].resolve(LANDED.box)));
      expect(useStore.getState().canvas.dirty).toBe(false);
      act(addBox);
      expect(useStore.getState().canvas.boxes).toHaveLength(2);
      expect(useStore.getState().canvas.dirty).toBe(true);
    });

    it("sends no save of the remounted editor while it holds the canvas, and the next save carries its answer's version", async () => {
      const pending = await remountedWithEdit();
      pressSave();
      await flush();
      expect(pending).toHaveLength(1);
      await act(() => Promise.resolve(pending[0].resolve(LANDED.box)));
      act(addBox);
      pressSave();
      await flush();
      expect(pending).toHaveLength(2);
      expect(saveSpy.mock.calls[1][0].base_mtime).toBe(LANDED.box.document.base_mtime);
    });
  });

  it("canceling a save in flight releases the canvas, keeps the edits and drops a late answer", async () => {
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    act(addBox);
    const late = Promise.withResolvers<LoadedSave>();
    let signal: AbortSignal | undefined;
    saveSpy.mockImplementationOnce((_body, s) => {
      signal = s;
      return late.promise;
    });
    pressSave();
    await flush();
    fireEvent.click(screen.getByRole("button", { name: "toolbar-cancel-save" }));
    await flush();

    expect(signal?.aborted).toBe(true);
    expect(useStore.getState().canvas.saving).toBeNull();
    act(addBox);
    expect(useStore.getState().canvas.boxes).toHaveLength(2);
    await act(() => Promise.resolve(late.resolve(LANDED.cleared)));
    expect(useStore.getState().canvas.boxes).toHaveLength(2);
    expect(useStore.getState().canvas.dirty).toBe(true);
  });

  it("a save whose request fails releases the canvas", async () => {
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    act(addBox);
    saveSpy.mockRejectedValueOnce(new Error("network down"));
    pressSave();
    await flush();
    expect(useStore.getState().canvas.saving).toBeNull();
    act(addBox);
    expect(useStore.getState().canvas.boxes).toHaveLength(2);
  });

  it("a pressed save refused as changed after a move puts its image back in view with its edits and the choice on its line", async () => {
    render(
      <>
        <AnnotateTab />
        <NotificationsPane />
      </>,
    );
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    // Interactive Ctrl+S save held in flight, then the user navigates away.
    act(addBox);
    const pending = heldSaves();
    pressSave();
    pressNext();
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(2));
    await flush();

    // The interactive save 409s late; the navigation's leave sent none while it held the canvas.
    expect(pending).toHaveLength(1);
    const conflict = await versionConflict();
    await act(() => {
      for (const save of pending) save.reject(conflict);
      return Promise.resolve();
    });
    const choice = `${CONFLICT_SENTENCE}. Reload to load the latest (discards your unsaved edits), or keep editing.`;
    expect(imageInView()).toBe(IMG1);
    expect(drawnBoxes()).toHaveLength(1);
    expect(onCanvas()).toHaveLength(1);
    expect(onCanvas()[0]).toHaveTextContent(choice);
    const entry = onlyAreaEntry();
    expect(entry).toHaveTextContent(choice);
    expect(metaLine(entry)).toContain(`Error, failure, ${IMG1_NAME}, `);
    // The area shows no entry's project.
    expect(listed().map((entry) => entry.context.project)).toEqual([TEST_PROJECT.id]);
  });

  it.each([
    [
      "failing",
      () => Promise.resolve(new Error("network down")),
      `Save failed: ${IMG1_NAME}'s edits were not written.`,
    ],
    ["refused as changed", versionConflict, `Save failed for ${IMG1_NAME}: ${CONFLICT_SENTENCE}`],
  ])(
    "a save %s after its own image was reloaded is listed naming that image, with nothing on the canvas",
    async (_case, failure, sentence) => {
      render(<AnnotateTab />);
      await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
      await flush();
      act(addBox);
      saveSpy.mockRejectedValueOnce(await versionConflict());
      pressSave();
      await flush();

      // A second save goes out under the conflict's entry, then its Reload re-reads the same image.
      const pending = heldSaves();
      pressSave();
      await flush();
      expect(pending).toHaveLength(1);
      fireEvent.click(screen.getByRole("button", { name: "Reload" }));
      await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(2));
      await flush();
      expect(loadSpy.mock.calls[1][0]).toBe(IMG1);

      const error = await failure();
      await act(() => Promise.resolve(pending[0].reject(error)));
      expect(screen.queryByText(/Could not save annotations/)).not.toBeInTheDocument();
      expect(onCanvas()).toHaveLength(0);
      expect(listed().at(-1)).toMatchObject({
        kind: "failure",
        level: "error",
        sentence,
        key: undefined,
        context: { target: IMG1_NAME },
      });
    },
  );

  it("names the person the app is set to on the save, and sends no provenance of its own", async () => {
    act(() => useStore.getState().setUser("breeder"));
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    act(addBox);
    pressSave();
    await flush();

    const body = saveSpy.mock.calls[0][0];
    expect(body.user).toBe("breeder");
    for (const a of body.annotations) {
      expect(Object.keys(a).filter((k) => /_(by|at)$/.test(k))).toEqual([]);
    }
  });
});

describe("AnnotateTab subject rendering", () => {
  it("renders a box with the subject-derived color, named on selection", async () => {
    useStore.getState().setRegistry(registryOf(POINT_SUBJECT), UNSTORED);
    useStore.setState((s) => ({ gui: { ...s.gui, active_subject: POINT_SUBJECT } }));
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    act(() =>
      useStore
        .getState()
        .add("boxes", { x1: 10, y1: 10, x2: 50, y2: 50, subject: POINT_SUBJECT, attributes: {} }),
    );
    // Color is GUI-local (name-derived); the label is the subject name, no integer id, and
    // appears on selection (labels are hover/selection-only; the legend is the standing key).
    expect(screen.getByTestId("k-rect")).toHaveAttribute(
      "data-stroke",
      subjectColor(POINT_SUBJECT),
    );
    clickCanvas(30, 30);
    expect(screen.getAllByTestId("k-text")[0]).toHaveAttribute("data-text", POINT_SUBJECT);
  });

  it("box mode draws an active-subject polygon's read-only derived box (no handles), never a stored box", async () => {
    useStore.getState().setRegistry(registryOf(SUBJECT), UNSTORED);
    const poly = servedAnnotation({ subject: SUBJECT, rings: TRIANGLE, index: 0 });
    loadSpy.mockImplementation((imagePath) => Promise.resolve(loadHolding(imagePath, [poly])));
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    // Box mode (setupDataset). The polygon shows only its derived box: a single Rect with no corner
    // handles (handles are extra Rects), never in canvas.boxes, so unsaveable; read-only is structural.
    const rects = screen.getAllByTestId("k-rect");
    expect(rects).toHaveLength(1);
    expect(rects[0]).not.toHaveAttribute("data-dash");
    expect(rects[0]).toHaveAttribute("data-stroke", subjectColor(SUBJECT));
    expect(useStore.getState().canvas.boxes).toHaveLength(0);
    expect(useStore.getState().canvas.polygons).toHaveLength(1);
  });

  it("a tool-authored polygon's derived box draws in the polygon's own line style, unlabeled", async () => {
    useStore.getState().setRegistry(registryOf(SUBJECT), UNSTORED);
    const [poly] = LOADED.tool_polygon.polygons;
    expect(poly.authorship).toBe("tool");
    openTestProject(
      selected({ subject: SUBJECT }, importedInView(LOADED.tool_polygon.image_path)),
      {
        mode: "box",
        active_subject: SUBJECT,
      },
    );
    loadSpy.mockImplementation(() => Promise.resolve(LOADED.tool_polygon));
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    // Line style says whose shape it is: the derived box is the tool's polygon's, so it draws
    // dotted like the polygon; it is no item of its own, so nothing labels it.
    const rects = screen.getAllByTestId("k-rect");
    expect(rects).toHaveLength(1);
    expect(rects[0]).toHaveAttribute("data-dash", "true");
    expect(screen.queryAllByTestId("k-text")).toHaveLength(0);
  });

  it("box mode draws a person's editable box solid and a person's polygon's derived box solid too", async () => {
    useStore.getState().setRegistry(registryOf(SUBJECT), UNSTORED);
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    act(addBox);
    const rects = screen.getAllByTestId("k-rect");
    expect(rects).toHaveLength(1);
    expect(rects[0]).not.toHaveAttribute("data-dash");
  });

  it("point mode draws a placed point as its reticle mark, never a box or a closed outline", async () => {
    // A point asserts a location and no extent: rendering it as a box (or letting it render as a
    // degenerate polygon) would show the annotator an extent the annotation does not claim.
    useStore.getState().setRegistry(registryOf(POINT_SUBJECT), UNSTORED);
    useStore.setState((s) => ({
      gui: { ...s.gui, mode: "point" as const, active_subject: POINT_SUBJECT },
    }));
    const point = servedAnnotation({ subject: POINT_SUBJECT, point: [100, 200], index: 0 });
    loadSpy.mockImplementation((imagePath) => Promise.resolve(loadHolding(imagePath, [point])));
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    // The core sits exactly on the coordinate, in the subject's color...
    const core = screen.getByTestId("k-circle");
    expect(core).toHaveAttribute("data-x", "100");
    expect(core).toHaveAttribute("data-y", "200");
    expect(core).toHaveAttribute("data-fill", subjectColor(POINT_SUBJECT));
    // ...with four radial ticks (the mark that reads as a location, not a tiny shape)...
    expect(screen.getAllByTestId("k-line")).toHaveLength(4);
    // ...and no box of any kind. (Naming on selection/hover is covered by the label tests.)
    expect(screen.queryAllByTestId("k-rect")).toHaveLength(0);
  });

  it("polygon mode draws every ring of an occlusion-split shape, labeled once", async () => {
    // An organ behind a branch loads as one annotation with two disjoint regions. Drawing only
    // the first would show the breeder part of the object and let them confirm it as the whole.
    useStore.getState().setRegistry(registryOf(POINT_SUBJECT), UNSTORED);
    useStore.setState((s) => ({
      gui: { ...s.gui, mode: "polygon" as const, active_subject: POINT_SUBJECT },
    }));
    const rings: [number, number][][] = [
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
    ];
    const shape = servedAnnotation({ subject: POINT_SUBJECT, rings, index: 0 });
    loadSpy.mockImplementation((imagePath) => Promise.resolve(loadHolding(imagePath, [shape])));
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    const lines = screen.getAllByTestId("k-line");
    expect(lines).toHaveLength(2);
    expect(lines.map((l) => l.getAttribute("data-points"))).toEqual([
      "0,0,10,0,10,10",
      "40,40,60,40,60,60",
    ]);
    // Both parts wear the annotation's own color...
    expect(lines.every((l) => l.getAttribute("data-stroke") === subjectColor(POINT_SUBJECT))).toBe(
      true,
    );
    // ...and selecting it names the annotation once, not once per ring (HaloLabel = halo + fill).
    fireEvent.click(screen.getByTestId("canvas-stage"), { clientX: 8, clientY: 5 });
    expect(
      screen.getAllByTestId("k-text").filter((t) => t.getAttribute("data-text") === POINT_SUBJECT),
    ).toHaveLength(2);
  });
});

describe("AnnotateTab authorship symbology", () => {
  it("a tool's box and an unattributed one draw dotted, a person's and an accepted tool's solid; focus names the tool's", async () => {
    useStore.getState().setRegistry(registryOf(SUBJECT), UNSTORED);
    const { boxes } = LOADED.authored;
    expect(boxes.map((box) => box.authorship)).toEqual([
      "tool",
      "person",
      "tool_accepted",
      "unattributed",
    ]);
    openTestProject(selected({ subject: SUBJECT }, importedInView(LOADED.authored.image_path)), {
      mode: "box",
      active_subject: SUBJECT,
    });
    loadSpy.mockImplementation(() => Promise.resolve(LOADED.authored));
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    const rects = screen.getAllByTestId("k-rect");
    expect(rects).toHaveLength(4);
    expect(rects[0]).toHaveAttribute("data-dash", "true"); // tool: dotted
    expect(rects[1]).not.toHaveAttribute("data-dash"); // person: solid
    expect(rects[2]).not.toHaveAttribute("data-dash"); // tool_accepted: solid
    expect(rects[3]).toHaveAttribute("data-dash", "true"); // unattributed: no person behind it

    // Focusing the tool box (a click inside it) names it with the authorship it draws with.
    const [tool] = boxes;
    clickCanvas((tool.x1 + tool.x2) / 2, (tool.y1 + tool.y2) / 2);
    await flush();
    expect(
      screen
        .getAllByTestId("k-text")
        .some((t) => t.getAttribute("data-text") === `${SUBJECT}, tool`),
    ).toBe(true);
  });

  it("the legend names each subject drawn beside its swatch, its name alone", async () => {
    useStore.getState().setRegistry(registryOf(SUBJECT), UNSTORED);
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    fireEvent.click(screen.getByRole("button", { name: "Legend" }));
    const legend = screen.getByRole("region", { name: "Legend" });
    expect(
      within(legend)
        .getAllByRole("listitem")
        .map((row) => row.textContent),
    ).toEqual([SUBJECT]);
  });
});

describe("AnnotateTab point tool", () => {
  const stage = () => screen.getByTestId("canvas-stage");
  // The move handler is rAF-throttled; jsdom fires rAF off a timer, so let one frame land.
  const frame = () => act(async () => void (await new Promise((r) => setTimeout(r, 25))));

  async function mountPointMode(points: { x: number; y: number }[] = []) {
    useStore.getState().setRegistry(registryOf(POINT_SUBJECT), UNSTORED);
    useStore.setState((s) => ({
      gui: { ...s.gui, mode: "point" as const, active_subject: POINT_SUBJECT },
    }));
    const placed = points.map(({ x, y }, index) =>
      servedAnnotation({ subject: POINT_SUBJECT, point: [x, y], index }),
    );
    loadSpy.mockImplementation((imagePath) => Promise.resolve(loadHolding(imagePath, placed)));
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
  }

  it("a single click commits one point at the clicked coordinate", async () => {
    await mountPointMode();
    fireEvent.click(stage(), { clientX: 120, clientY: 340 });
    await flush();

    // One click is the whole gesture: no drag-out, no second click to close.
    expect(useStore.getState().canvas.points).toEqual([
      { x: 120, y: 340, subject: POINT_SUBJECT, attributes: {}, iscrowd: false },
    ]);
    expect(useStore.getState().canvas.dirty).toBe(true);
  });

  it("refuses to place a point with no subject selected, and says so once on the canvas", async () => {
    await mountPointMode();
    act(() => useStore.getState().setActiveSubject(null));
    fireEvent.click(stage(), { clientX: 10, clientY: 10 });
    fireEvent.click(stage(), { clientX: 30, clientY: 30 });
    await flush();

    expect(useStore.getState().canvas.points).toHaveLength(0);
    const [entry] = onCanvas();
    expect(entry).toHaveTextContent("Choose a subject first.");
    expect(listed()).toEqual([
      expect.objectContaining({ kind: "failure", sentence: "Choose a subject first.", count: 1 }),
    ]);
  });

  it("a press-drag repositions a placed point, with one undo snapshot for the whole drag", async () => {
    await mountPointMode([{ x: 100, y: 100 }]);
    expect(useStore.getState().canvas.undoStack).toHaveLength(0);

    fireEvent.mouseDown(stage(), { clientX: 102, clientY: 101, button: 0 });
    expect(useStore.getState().canvas.focus).toEqual({ kind: "point", index: 0 });
    fireEvent.mouseMove(stage(), { clientX: 300, clientY: 250 });
    await frame();
    fireEvent.mouseMove(stage(), { clientX: 310, clientY: 260 });
    await frame();
    fireEvent.mouseUp(stage(), { clientX: 310, clientY: 260 });
    await flush();

    expect(useStore.getState().canvas.points[0]).toMatchObject({ x: 310, y: 260 });
    // One snapshot for the gesture: a per-move push would evict the whole 30-entry history.
    expect(useStore.getState().canvas.undoStack).toHaveLength(1);
    act(() => useStore.getState().undo());
    expect(useStore.getState().canvas.points[0]).toMatchObject({ x: 100, y: 100 });
  });

  it("a drag in progress when a save starts ends there and does not resume on the adopted document", async () => {
    await mountPointMode([{ x: 100, y: 100 }]);
    fireEvent.mouseDown(stage(), { clientX: 100, clientY: 100, button: 0 });
    fireEvent.mouseMove(stage(), { clientX: 200, clientY: 200 });
    await frame();
    const answer = Promise.withResolvers<LoadedSave>();
    saveSpy.mockReturnValueOnce(answer.promise);
    pressSave();
    await flush();
    // The save's answer holds the point where the drag left it.
    const [moved] = LANDED.point.document.points;
    await act(() => Promise.resolve(answer.resolve(LANDED.point)));

    fireEvent.mouseMove(stage(), { clientX: 400, clientY: 400 });
    await frame();
    expect(useStore.getState().canvas.points[0]).toMatchObject({ x: moved.x, y: moved.y });
    expect(useStore.getState().canvas.undoStack).toHaveLength(0);
  });

  describe("with the canvas held by a save", () => {
    const hold = () => act(() => void useStore.getState().holdForSave("x"));
    const unhold = () =>
      act(() => {
        const held = useStore.getState().canvas.saving;
        if (held) useStore.getState().releaseSave(held);
      });

    it("a click leaves the focus where it was", async () => {
      await mountPointMode([{ x: 100, y: 100 }]);
      act(() => useStore.getState().setFocus({ kind: "point", index: 0 }));
      hold();
      fireEvent.click(stage(), { clientX: 500, clientY: 500 });
      expect(useStore.getState().canvas.focus).toEqual({ kind: "point", index: 0 });
    });

    it("a right-click leaves the focus where it was", async () => {
      await mountPointMode([{ x: 100, y: 100 }]);
      act(() => useStore.getState().setFocus({ kind: "point", index: 0 }));
      hold();
      fireEvent.contextMenu(stage(), { clientX: 500, clientY: 500 });
      expect(useStore.getState().canvas.focus).toEqual({ kind: "point", index: 0 });
    });

    it("a move queued before the hold does nothing when its frame fires", async () => {
      useStore.getState().setRegistry(registryOf(POINT_SUBJECT), UNSTORED);
      useStore.setState((s) => ({
        gui: { ...s.gui, mode: "polygon" as const, active_subject: POINT_SUBJECT },
      }));
      const rings: [number, number][][] = [
        [
          [100, 100],
          [200, 100],
          [200, 200],
        ],
      ];
      const shape = servedAnnotation({ subject: POINT_SUBJECT, rings, index: 0 });
      loadSpy.mockImplementation((imagePath) => Promise.resolve(loadHolding(imagePath, [shape])));
      render(<AnnotateTab />);
      await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
      await flush();
      fireEvent.mouseMove(stage(), { clientX: 180, clientY: 150 });
      hold();
      await frame();
      expect(useStore.getState().annotateUi.hoveredPolygonIdx).toBeNull();
    });

    it("Escape ends a point drag in progress, which later movement does not resume", async () => {
      await mountPointMode([{ x: 100, y: 100 }]);
      fireEvent.mouseDown(stage(), { clientX: 100, clientY: 100, button: 0 });
      fireEvent.keyDown(window, { key: "Escape" });
      fireEvent.mouseMove(stage(), { clientX: 300, clientY: 300 });
      await frame();
      expect(useStore.getState().canvas.points[0]).toMatchObject({ x: 100, y: 100 });
    });

    it("a double-click leaves a freehand stream running", async () => {
      useStore.getState().setRegistry(registryOf(POINT_SUBJECT), UNSTORED);
      useStore.setState((s) => ({
        gui: { ...s.gui, mode: "polygon" as const, active_subject: POINT_SUBJECT },
      }));
      useStore.getState().setStream(true);
      render(<AnnotateTab />);
      await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
      await flush();
      fireEvent.click(stage(), { clientX: 300, clientY: 300 });
      expect(useStore.getState().canvas.currentPolygon).toHaveLength(1);
      hold();
      fireEvent.doubleClick(stage(), { clientX: 300, clientY: 300 });
      unhold();
      fireEvent.mouseMove(stage(), { clientX: 500, clientY: 500 });
      await frame();
      expect(useStore.getState().canvas.currentPolygon).toHaveLength(2);
    });

    it("a release leaves the drag in progress for the save that ends it", async () => {
      await mountPointMode([{ x: 100, y: 100 }]);
      fireEvent.mouseDown(stage(), { clientX: 100, clientY: 100, button: 0 });
      hold();
      fireEvent.mouseUp(stage(), { clientX: 100, clientY: 100 });
      unhold();
      fireEvent.mouseMove(stage(), { clientX: 300, clientY: 300 });
      await frame();
      expect(useStore.getState().canvas.points[0]).toMatchObject({ x: 300, y: 300 });
    });
  });

  it("the click that ends a drag does not place a second point on top of the moved one", async () => {
    await mountPointMode([{ x: 100, y: 100 }]);
    fireEvent.mouseDown(stage(), { clientX: 100, clientY: 100, button: 0 });
    fireEvent.mouseMove(stage(), { clientX: 150, clientY: 150 });
    await frame();
    fireEvent.mouseUp(stage(), { clientX: 150, clientY: 150 });
    fireEvent.click(stage(), { clientX: 150, clientY: 150 }); // the release's trailing click
    await flush();

    expect(useStore.getState().canvas.points).toHaveLength(1);
  });

  it("right-click removes the point under the cursor and leaves a neighbor alone", async () => {
    await mountPointMode([
      { x: 100, y: 100 },
      { x: 400, y: 400 },
    ]);
    fireEvent.contextMenu(stage(), { clientX: 103, clientY: 100 });
    await flush();

    expect(useStore.getState().canvas.points).toHaveLength(1);
    expect(useStore.getState().canvas.points[0]).toMatchObject({ x: 400, y: 400 });
  });

  it("Delete removes the selected point", async () => {
    await mountPointMode([{ x: 100, y: 100 }]);
    fireEvent.mouseDown(stage(), { clientX: 100, clientY: 100, button: 0 });
    fireEvent.mouseUp(stage(), { clientX: 100, clientY: 100 });
    await flush();
    expect(useStore.getState().canvas.focus).toEqual({ kind: "point", index: 0 });

    fireEvent.keyDown(window, { key: "Delete" });
    await flush();
    expect(useStore.getState().canvas.points).toHaveLength(0);
    expect(useStore.getState().canvas.focus).toBeNull();
  });

  it("saves a placed point as a `point` payload the save route can author", async () => {
    await mountPointMode();
    fireEvent.click(stage(), { clientX: 12, clientY: 34 });
    await flush();
    pressSave();
    await flush();

    expect(saveSpy).toHaveBeenCalledTimes(1);
    expect(saveSpy.mock.calls[0][0].annotations).toEqual([
      {
        subject: POINT_SUBJECT,
        bbox: null,
        points: null,
        rings: null,
        point: [12, 34],
        attributes: {},
        iscrowd: false,
      },
    ]);
  });

  it("m cycles Box -> Polygon -> Point -> Box", async () => {
    await mountPointMode();
    fireEvent.keyDown(window, { key: "m" });
    expect(useStore.getState().gui.mode).toBe("box");
    fireEvent.keyDown(window, { key: "m" });
    expect(useStore.getState().gui.mode).toBe("polygon");
    fireEvent.keyDown(window, { key: "m" });
    expect(useStore.getState().gui.mode).toBe("point");
  });
});

describe("AnnotateTab casing", () => {
  it("draws every outline on the dark casing, the focus halo without one", async () => {
    await mountTab();
    act(addBox);
    clickCanvas(30, 30);
    const rects = screen.getAllByTestId("k-rect");
    const cased = rects.filter((r) => r.getAttribute("data-shadow") === CASING.color);
    expect(cased.map((r) => r.getAttribute("data-stroke"))).toEqual([subjectColor(SUBJECT)]);
    expect(
      rects.find((r) => r.getAttribute("data-stroke") === FOCUS_HALO.color),
    ).not.toHaveAttribute("data-shadow");
  });
});

describe("AnnotateTab image states", () => {
  it("reads every image's state for the selection, then follows each load and save", async () => {
    const { states, complete } = ANNOTATE_ANSWERS;
    const statesSpy = vi.spyOn(api.annotate, "states").mockResolvedValue(states);
    loadSpy.mockImplementation((imagePath) =>
      Promise.resolve(imagePath === IMG1 ? loadedLabels(complete) : loadOf(imagePath)),
    );
    await mountTab();
    expect(statesSpy).toHaveBeenCalledWith(SUBJECT);
    // The read says unannotated; the document the load answered says complete.
    expect(states.states[IMG1_NAME]).toBe("unannotated");
    expect(useStore.getState().annotateUi.imageStates).toEqual({
      ...states.states,
      [IMG1_NAME]: complete.completion[SUBJECT],
    });

    saveSpy.mockResolvedValueOnce(LANDED.negative);
    fireEvent.click(screen.getByText("toolbar-complete"));
    await flush();
    expect(useStore.getState().annotateUi.imageStates[IMG1_NAME]).toBe(
      LANDED.negative.document.completion[SUBJECT],
    );
  });
});

describe("AnnotateTab legend keyboard access", () => {
  it("opens the legend by keyboard onto its minimize control, which closes it back to the button", async () => {
    useStore.getState().setRegistry(registryOf(SUBJECT), UNSTORED);
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    const legendButton = screen.getByRole("button", { name: "Legend" });
    expect(legendButton).toHaveAttribute("aria-expanded", "false");
    legendButton.focus();
    fireEvent.click(legendButton);
    const minimize = screen.getByRole("button", { name: "Minimize legend" });
    await waitFor(() => expect(minimize).toHaveFocus());

    fireEvent.click(minimize);
    expect(screen.queryByRole("region", { name: "Legend" })).not.toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("button", { name: "Legend" })).toHaveFocus());
  });

  it("closes the legend on a press in the canvas, and keeps it on a press inside it", async () => {
    useStore.getState().setRegistry(registryOf(SUBJECT), UNSTORED);
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    fireEvent.click(screen.getByRole("button", { name: "Legend" }));
    const legend = screen.getByRole("region", { name: "Legend" });
    fireEvent.pointerDown(within(legend).getByRole("listitem"));
    expect(legend).toBeInTheDocument();
    fireEvent.pointerDown(screen.getByTestId("canvas-stage"));
    expect(screen.queryByRole("region", { name: "Legend" })).not.toBeInTheDocument();
  });

  it("opens a subject's color picker from the Subjects pane as a labeled dialog with a named hex input", async () => {
    useStore.getState().setRegistry(registryOf(SUBJECT), UNSTORED);
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    fireEvent.click(screen.getByRole("button", { name: `Change ${SUBJECT} color` }));

    const dialog = screen.getByRole("dialog");
    expect(dialog).toHaveAttribute("aria-modal", "true");
    expect(dialog).toHaveAccessibleName(`${SUBJECT} color`);
    expect(screen.getByRole("textbox", { name: "hex color" })).toBeInTheDocument();
  });
});

describe("AnnotateTab entries on the canvas", () => {
  const unreadable = ANNOTATE_ANSWERS.unreadable;

  /** Draw the box mounted in the first image, and answer its save with `refusal`. */
  async function refusedSave(refusal: unknown) {
    render(
      <>
        <AnnotateTab />
        <NotificationsPane />
      </>,
    );
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    act(addBox);
    saveSpy.mockRejectedValueOnce(refusal);
    pressSave();
    await flush();
  }

  it("names why the labels failed to load", async () => {
    loadSpy.mockRejectedValueOnce(await thrown(unreadable));

    render(<AnnotateTab />);

    const entry = await screen.findByTestId("entry-in-place");
    expect(entry).toHaveTextContent(
      `Could not load this image's labels: ${unreadable.body.detail}. Saving is off.`,
    );
  });

  it("a version conflict offers Reload on the canvas, which reloads the image, and none in the area", async () => {
    await refusedSave(await versionConflict());

    const [entry] = onCanvas();
    expect(entry).toHaveTextContent(CONFLICT_SENTENCE);
    const area = onlyAreaEntry();
    expect(area).toHaveTextContent(CONFLICT_SENTENCE);
    expect(within(area).queryByRole("button", { name: "Reload" })).toBeNull();

    fireEvent.click(within(entry).getByRole("button", { name: "Reload" }));
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(2));
    await flush();
    expect(loadSpy.mock.calls[1][0]).toBe(IMG1);
    expect(onCanvas()).toHaveLength(0);
    expect(onlyAreaEntry()).toHaveTextContent(CONFLICT_SENTENCE);
  });

  it("another save failure stands on the canvas offering no Reload", async () => {
    await refusedSave(new Error("network down"));

    const [entry] = onCanvas();
    expect(entry).toHaveTextContent("Could not save annotations (network down)");
    expect(within(entry).queryByRole("button", { name: "Reload" })).toBeNull();
  });

  it("a failure standing for one image is gone from the canvas as the next is stepped to, before its load lands", async () => {
    await refusedSave(new Error("network down"));
    expect(onCanvas()).toHaveLength(1);

    loadSpy.mockImplementation(() => new Promise(() => {}));
    act(() => changeSelection({ current_image_index: 1 }));
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(2));

    expect(onCanvas()).toHaveLength(0);
    expect(onlyAreaEntry()).toHaveTextContent("Could not save annotations");
  });

  it("reads a failed image once, stepping back to it before the next image lands", async () => {
    loadSpy.mockRejectedValueOnce(await thrown(unreadable));
    render(<AnnotateTab />);
    await screen.findByText(/Saving is off/);

    loadSpy.mockImplementation(() => new Promise(() => {}));
    act(() => changeSelection({ current_image_index: 1 }));
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(2));
    act(() => changeSelection({ current_image_index: 0 }));
    await flush();

    expect(loadSpy).toHaveBeenCalledTimes(2);
    expect(useStore.getState().canvas.failedLoad).toBe(IMG1);
  });

  it("shows a refused new subject in the Layers pane, the save's failure on the canvas, and dismissed puts focus on the pane's subject control", async () => {
    await refusedSave(new Error("network down"));
    const stale = LABEL_ANSWERS.registry_stale;
    vi.spyOn(subjectsApi, "save").mockRejectedValue(await thrown(stale));
    vi.spyOn(subjectsApi, "load").mockResolvedValue(LABEL_ANSWERS.registry_loaded);
    const root = useStore.getState().gui.dataset!.dataset_root;
    await act(() =>
      saveRegistry(
        { husk: { description: "one husk" } },
        "Could not add the subject",
        refusedRegistryKey("new subject", root),
      ),
    );

    const layers = screen.getByRole("region", { name: "Layers" });
    const subjectEntry = within(layers).getByTestId("entry-in-place");
    expect(subjectEntry).toHaveTextContent(`Could not add the subject: ${stale.body.detail}`);
    const [saveEntry] = onCanvas().filter((entry) => !layers.contains(entry));
    expect(saveEntry).toHaveTextContent("Could not save annotations (network down)");
    fireEvent.click(
      within(subjectEntry).getByRole("button", { name: /^Dismiss: Could not add the subject/ }),
    );
    expect(onCanvas()).toEqual([saveEntry]);
    const control = document.getElementById(SUBJECT_CONTROL_ID);
    expect(control).toHaveFocus();
    expect(layers).toContainElement(control);
  });

  it("is dismissed by a control named from its text, taking Reload with it", async () => {
    await refusedSave(await versionConflict());

    const [entry] = onCanvas();
    fireEvent.click(
      within(entry).getByRole("button", {
        name: (name) =>
          name.startsWith(
            dismissLabel(
              `${CONFLICT_SENTENCE}. Reload to load the latest (discards your unsaved edits), or keep editing.`,
            ),
          ),
      }),
    );
    expect(onCanvas()).toHaveLength(0);
    expect(screen.queryByText("Reload")).not.toBeInTheDocument();
    expect(listed()).toEqual([]);
  });

  it("dismissed in place, puts focus on the canvas column", async () => {
    await refusedSave(new Error("network down"));

    const [entry] = onCanvas();
    const column = entry.closest<HTMLElement>('[tabindex="-1"]')!;
    fireEvent.click(
      within(entry).getByRole("button", { name: /^Dismiss: Could not save annotations/ }),
    );
    expect(onCanvas()).toHaveLength(0);
    expect(column).toHaveFocus();
  });

  it("shows a save canceled while its image is still loaded on the canvas, as a warning notice", async () => {
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    act(addBox);
    const save = Promise.withResolvers<LoadedSave>();
    saveSpy.mockReturnValueOnce(save.promise);
    pressSave();
    await flush();
    fireEvent.click(screen.getByRole("button", { name: "toolbar-cancel-save" }));
    await act(() => Promise.resolve(save.reject(new DOMException("aborted", "AbortError"))));

    const [entry] = onCanvas();
    expect(entry).toHaveTextContent("Save canceled.");
    expect(listed()).toEqual([
      expect.objectContaining({
        kind: "notice",
        level: "warning",
        context: { project: TEST_PROJECT.id, target: IMG1_NAME },
      }),
    ]);
  });

  it("puts a failed reload on the canvas and keeps Reload offered", async () => {
    await refusedSave(await versionConflict());
    loadSpy.mockRejectedValueOnce(new Error("network down"));
    fireEvent.click(within(onCanvas()[0]).getByRole("button", { name: "Reload" }));
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(2));
    await flush();

    const [failure, conflict] = onCanvas();
    expect(failure).toHaveTextContent("Reload failed: network down");
    expect(conflict).toHaveTextContent(CONFLICT_SENTENCE);
    expect(within(conflict).getByRole("button", { name: "Reload" })).toBeInTheDocument();
  });

  it("takes Reload over the edits a remount kept as a reload, keeping them when it fails", async () => {
    const first = render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    act(addBox);
    saveSpy.mockRejectedValueOnce(await versionConflict());
    first.unmount();
    await flush();
    render(<AnnotateTab />);
    await flush();
    loadSpy.mockRejectedValueOnce(await thrown(unreadable));
    expect(onCanvas()).toHaveLength(1);

    fireEvent.click(within(onCanvas()[0]).getByRole("button", { name: "Reload" }));
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(2));
    await flush();

    expect(onCanvas()[0]).toHaveTextContent(`Reload failed: ${unreadable.body.detail}`);
    expect(useStore.getState().canvas.boxes).toHaveLength(1);
    expect(useStore.getState().canvas.dirty).toBe(true);
  });

  it("puts a failed proposals read on the canvas", async () => {
    vi.spyOn(api.annotate, "stagings").mockRejectedValue(new Error("network down"));
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    const [entry] = onCanvas();
    expect(entry).toHaveTextContent("Could not load proposals: network down");
    expect(listed()).toEqual([
      expect.objectContaining({
        kind: "failure",
        level: "error",
        context: { project: TEST_PROJECT.id, target: IMG1_NAME },
      }),
    ]);
  });

  it("puts a refused find on the canvas", async () => {
    vi.spyOn(api.annotate, "find").mockRejectedValue(new Error("network down"));
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    fireEvent.click(screen.getByRole("button", { name: "toolbar-phrase" }));
    await flush();

    const [entry] = onCanvas();
    expect(entry).toHaveTextContent("Could not find: network down");
    expect(listed()).toEqual([expect.objectContaining({ kind: "failure", level: "error" })]);
  });

  it("lists found boxes answered after the image changed as an information notice naming the image, holding none", async () => {
    const answer = Promise.withResolvers<Awaited<ReturnType<typeof api.annotate.find>>>();
    vi.spyOn(api.annotate, "find").mockReturnValue(answer.promise);
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    fireEvent.click(screen.getByRole("button", { name: "toolbar-phrase" }));
    await flush();
    act(() => changeSelection({ current_image_index: 1 }));
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(2));
    await flush();
    await act(() => Promise.resolve(answer.resolve(ANNOTATE_ANSWERS.found)));

    expect(useStore.getState().annotateUi.pendingPrompts.found).toEqual([]);
    expect(onCanvas()).toHaveLength(0);
    expect(listed()).toEqual([
      expect.objectContaining({
        kind: "notice",
        level: "info",
        sentence: `${ANNOTATE_ANSWERS.found.boxes.length} found on ${IMG1_NAME}, not held.`,
        context: { project: TEST_PROJECT.id, target: IMG1_NAME },
      }),
    ]);
  });

  it("lists a failed read of the images' states naming the capture, with nothing on the canvas", async () => {
    vi.spyOn(api.annotate, "states").mockRejectedValue(new Error("network down"));
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    expect(onCanvas()).toHaveLength(0);
    expect(listed()).toEqual([
      expect.objectContaining({
        kind: "failure",
        level: "error",
        sentence: "Could not read the images' states: network down",
        key: undefined,
        context: { project: TEST_PROJECT.id, target: useStore.getState().gui.dataset!.date },
      }),
    ]);
  });
});

describe("AnnotateTab host size", () => {
  const { img_width: IMG_W, img_height: IMG_H } = loadOf(IMG1);
  const SMALLER = { w: Math.floor(IMG_W * 0.6), h: Math.floor(IMG_H * 0.5) };
  const SMALLEST = { w: Math.floor(IMG_W * 0.3), h: Math.floor(IMG_H * 0.25) };

  /** Mount over the first image at scale 1, in a host smaller than the image. */
  async function mountInHost(size: HostSize) {
    stage.size = size;
    useStore.getState().setView({ scale: 1, offset_x: 0, offset_y: 0 });
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
  }

  it("plans the region reads for the size the stage reports, and again when it reports another", async () => {
    // The base bitmap is served at half size, so the view at scale 1 holds more than it carries.
    stage.facts = {
      ok: true,
      image: null,
      aborted: false,
      servedSize: { w: IMG_W / 2, h: IMG_H / 2 },
      imageError: null,
    };
    const reads = vi.spyOn(api.images, "viewReads").mockResolvedValue({ reads: [] });
    await mountInHost(SMALLER);
    await waitFor(() =>
      expect(reads).toHaveBeenLastCalledWith(IMG1, expect.any(Number), {
        x0: 0,
        y0: 0,
        x1: SMALLER.w,
        y1: SMALLER.h,
      }),
    );

    act(() => stage.reportSize(SMALLEST));
    await waitFor(() =>
      expect(reads).toHaveBeenLastCalledWith(IMG1, expect.any(Number), {
        x0: 0,
        y0: 0,
        x1: SMALLEST.w,
        y1: SMALLEST.h,
      }),
    );
  });

  it("sets the view from the status line's zoom menu: Fit, the one axis fit that is not Fit, and a scale, with no Fit on the canvas", async () => {
    useStore.getState().setActiveTab("annotate");
    stage.size = SMALLER;
    useStore.getState().setView({ scale: 2, offset_x: 0, offset_y: 0 });
    render(
      <>
        <AnnotateTab />
        <StatusBar />
      </>,
    );
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    expect(screen.queryByRole("button", { name: "Fit" })).toBeNull();
    const view = () => useStore.getState().gui.view;
    const choose = (entry: string) => {
      fireEvent.click(screen.getByRole("button", { name: /^Zoom: \d+%$/ }));
      fireEvent.click(screen.getByRole("menuitem", { name: entry }));
    };

    choose("Fit");
    const fit = Math.min(SMALLER.w / IMG_W, SMALLER.h / IMG_H);
    expect(view()).toEqual({
      scale: fit,
      offset_x: (SMALLER.w - IMG_W * fit) / 2,
      offset_y: (SMALLER.h - IMG_H * fit) / 2,
    });
    expect(screen.getByRole("button", { name: /^Zoom: / })).toHaveTextContent(
      `Zoom: ${(fit * 100).toFixed(0)}%`,
    );

    choose("Fit width");
    expect(view().scale).toBe(SMALLER.w / IMG_W);
    expect(view().offset_x).toBe(0);
    expect(view().offset_y + (IMG_H * view().scale) / 2).toBeCloseTo(SMALLER.h / 2);

    // The canvas is shorter than wide for the image, so fitting its height is Fit itself.
    fireEvent.click(screen.getByRole("button", { name: /^Zoom: \d+%$/ }));
    expect(screen.queryByRole("menuitem", { name: "Fit height" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /^Zoom: \d+%$/ }));

    choose("200%");
    expect(view().scale).toBe(2);
    expect((SMALLER.w / 2 - view().offset_x) / 2).toBeCloseTo(IMG_W / 2);
    expect((SMALLER.h / 2 - view().offset_y) / 2).toBeCloseTo(IMG_H / 2);
  });

  it("pushes the viewport the stage's size shows to the agent", async () => {
    const pushSpy = vi.spyOn(api.canvas, "pushState").mockResolvedValue(null);
    await mountInHost(SMALLER);
    act(() => notifyCanvasStateRequest());
    await flush();

    expect(pushSpy.mock.calls.at(-1)?.[0].viewport).toEqual({
      x: 0,
      y: 0,
      w: SMALLER.w,
      h: SMALLER.h,
      scale: 1,
    });
  });

  it("schedules a push of the new viewport when the stage reports another size", async () => {
    const pushSpy = vi.spyOn(api.canvas, "pushState").mockResolvedValue(null);
    await mountInHost(SMALLER);
    // Settle the pushes the mount scheduled, so any push after this is the resize's own.
    act(() => notifyCanvasStateRequest());
    await flush();
    pushSpy.mockClear();

    vi.useFakeTimers();
    try {
      act(() => stage.reportSize(SMALLEST));
      await act(() => vi.advanceTimersByTimeAsync(2000));
    } finally {
      vi.useRealTimers();
    }

    expect(pushSpy.mock.calls.at(-1)?.[0].viewport).toEqual({
      x: 0,
      y: 0,
      w: SMALLEST.w,
      h: SMALLEST.h,
      scale: 1,
    });
  });
});

describe("AnnotateTab labels written by the agent", () => {
  // The produced saves, each naming the first photograph of the produced capture, the image in
  // view: one declaring no client, and one declaring the agent's.
  const { labels_written: written, labels_written_declared: declared } = PANEL_EVENTS;
  // Another project than the one each save was posted for.
  const ridge = openedAs(PICKER.ridge).project;

  /** Render the tab with `ridge` open and wait for the image in view to load. */
  async function renderOpenOnRidge() {
    expect(ridge.id).not.toBe(written.project_id);
    useStore.setState({ openProject: ridge });
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
  }

  it("names the declared harness that wrote the current image's labels, under the save's project", async () => {
    expect(declared.event.image_path).toBe(IMG1);
    const { agent_client_name: name, agent_client_version: version } = declared.identity;
    await renderOpenOnRidge();

    act(addBox);
    act(() => {
      useStore.getState().pushAgentActivity(declared);
    });

    const [entry] = onCanvas();
    expect(entry).toHaveTextContent(
      `${name} ${version} just updated this image's labels. Reload to load them (discards your unsaved edits), or keep editing.`,
    );
    expect(within(entry).getByRole("button", { name: "Reload" })).toBeInTheDocument();
    expect(listed()).toEqual([
      expect.objectContaining({
        kind: "notice",
        level: "warning",
        context: { project: declared.project_id, target: IMG1_NAME },
      }),
    ]);
  });

  it("names a process when the write declared no actor, under the save's project", async () => {
    await renderOpenOnRidge();

    act(addBox);
    act(() => {
      useStore.getState().pushAgentActivity(written);
    });

    expect(
      screen.getByText(
        "A process just updated this image's labels. Reload to load them (discards your unsaved edits), or keep editing.",
      ),
    ).toBeInTheDocument();
    expect(listed()).toEqual([
      expect.objectContaining({ context: { project: written.project_id, target: IMG1_NAME } }),
    ]);
  });

  it("lists its warning over unsaved edits as resolved once the Reload it offers lands", async () => {
    render(
      <>
        <AnnotateTab />
        <NotificationsPane />
      </>,
    );
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    act(addBox);
    act(() => {
      useStore.getState().pushAgentActivity(written);
    });
    const warning = "A process just updated this image's labels.";
    expect(metaLine(areaEntrySaying(warning))).not.toMatch(/resolved/);

    fireEvent.click(within(onCanvas()[0]).getByRole("button", { name: "Reload" }));
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(2));
    await flush();

    expect(onCanvas()).toHaveLength(0);
    expect(metaLine(areaEntrySaying(warning))).toMatch(/^Warning, notice, .+, resolved$/);
  });

  it("loads the image in view again over a clean canvas", async () => {
    expect(written.event.image_path).toBe(IMG1);
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    act(() => {
      useStore.getState().pushAgentActivity(written);
    });

    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(2));
    expect(loadSpy).toHaveBeenLastCalledWith(IMG1);
    expect(listed()).toEqual([]);
  });
});

describe("AnnotateTab legend", () => {
  it("lists the match types and the source by its name while a source is drawn, and the subjects once it is hidden", async () => {
    const valued = storedOf(LABEL_ANSWERS.registry_loaded).subjects;
    useStore.getState().setRegistry({ ...registryOf(SUBJECT), ...valued }, UNSTORED);
    const proposalsSpy = withBucket();
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    await waitFor(() => expect(proposalsSpy).toHaveBeenCalled());
    await flush();

    fireEvent.click(screen.getByRole("button", { name: "Legend" }));
    const panel = screen.getByRole("region", { name: "Legend" });
    const legend = within(panel);
    const rowTexts = () => Array.from(panel.querySelectorAll("li"), (li) => li.textContent);
    const source = within(screen.getByRole("combobox", { name: "Review source" }));
    const sourceName = source.getByRole<HTMLOptionElement>("option", { selected: true }).text;
    expect(rowTexts()).toEqual([...MATCH_TYPES.map((match) => MATCH_WORDS[match]), sourceName]);
    expect(legend.queryByRole("group", { name: "Color by" })).toBeNull();

    toggleProposals();
    await flush();
    expect(rowTexts()).toEqual(Object.keys(useStore.getState().registry.subjects));
  });

  it("a recolored subject's box stroke and the pushed canvas_meta swatch both follow", async () => {
    useStore.getState().setRegistry(registryOf(SUBJECT), UNSTORED);
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    act(addBox);
    expect(screen.getByTestId("k-rect")).toHaveAttribute("data-stroke", subjectColor(SUBJECT));

    fireEvent.click(screen.getByRole("button", { name: `Change ${SUBJECT} color` }));
    const hexInput = screen.getByRole("textbox", { name: "hex color" });
    fireEvent.change(hexInput, { target: { value: "#123456" } });
    fireEvent.keyDown(hexInput, { key: "Enter" });
    fireEvent.click(screen.getByRole("button", { name: "OK" }));
    await flush();

    expect(subjectColor(SUBJECT)).toBe("#123456");
    expect(screen.getByTestId("k-rect")).toHaveAttribute("data-stroke", "#123456");

    const pushSpy = vi.spyOn(api.canvas, "pushState").mockResolvedValue(null);
    act(() => notifyCanvasStateRequest());
    await flush();
    const pushed = pushSpy.mock.calls.at(-1)?.[0];
    expect(pushed?.classes).toEqual(expect.arrayContaining([{ name: SUBJECT, color: "#123456" }]));
  });
});

describe("AnnotateTab canvas push refused", () => {
  it("resyncs to the backend's open project when it holds another one open", async () => {
    vi.spyOn(api.canvas, "pushState").mockRejectedValue(
      await thrown(PROJECT_FIXTURES.project_not_open),
    );
    const resync = vi.spyOn(stateSocket, "resync").mockImplementation(() => {});
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    act(() => notifyCanvasStateRequest());
    await flush();
    expect(resync).toHaveBeenCalled();
  });
});

describe("AnnotateTab band-composite wiring", () => {
  it("offers the toolbar no band choice for a plain photograph", async () => {
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    expect(BAND_ANSWERS.plain.read.kind).toBe(PLAIN);
    expect(screen.getByTestId("toolbar")).toHaveAttribute("data-band-choice", "none");
    // No bands/stretch param for a frame the server displays plain: the canvas URL is unaffected.
    const url = screen.getByTestId("canvas-stage").getAttribute("data-image-url") ?? "";
    expect(url).not.toContain("bands=");
    expect(url).not.toContain("stretch=");
  });

  it("carries a >3-band dataset's picked bands/stretch into the canvas image URL", async () => {
    vi.spyOn(api.images, "bands").mockResolvedValue(BAND_ANSWERS.four_spectral);
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    await waitFor(() =>
      expect(screen.getByTestId("toolbar")).toHaveAttribute(
        "data-band-count",
        String(BAND_ANSWERS.four_spectral.band_count),
      ),
    );
    const url = screen.getByTestId("canvas-stage").getAttribute("data-image-url") ?? "";
    const params = new URLSearchParams(url.split("?")[1]);
    // Defaulted to the server's default bands and its default stretch.
    expect(params.getAll("bands")).toEqual(BAND_ANSWERS.four_spectral.default_bands);
    expect(params.get("stretch")).toBe(BAND_ANSWERS.four_spectral.default_stretch);
  });

  it("requests the next image without the previous image's bands until its own answer arrives", async () => {
    const nextAnswer = Promise.withResolvers<ImageBands>();
    vi.spyOn(api.images, "bands").mockImplementation((path) =>
      path === IMG1 ? Promise.resolve(BAND_ANSWERS.four_spectral) : nextAnswer.promise,
    );
    render(<AnnotateTab />);
    await waitFor(() =>
      expect(screen.getByTestId("toolbar")).toHaveAttribute("data-band-choice", "banded"),
    );

    act(() => changeSelection({ current_image_index: 1 }));
    await flush();
    const url = screen.getByTestId("canvas-stage").getAttribute("data-image-url") ?? "";
    expect(url).toContain(encodeURIComponent(IMG2));
    expect(url).not.toContain("bands=");
    expect(screen.getByTestId("toolbar")).toHaveAttribute("data-band-choice", "none");

    await act(() => Promise.resolve(nextAnswer.resolve(BAND_ANSWERS.four_spectral)));
    expect(screen.getByTestId("toolbar")).toHaveAttribute("data-band-choice", "banded");
  });
});

// The CanvasStage mock forwards clientX/Y as image-pixel coords, so these drive the real
// pointer state machine against a 1000x800 image.
const POLY_A = {
  rings: [
    [
      [10, 10],
      [200, 10],
      [200, 200],
      [10, 200],
    ] as [number, number][],
  ],
  subject: SUBJECT,
  attributes: {},
  iscrowd: false,
};
const POLY_B = {
  rings: [
    [
      [300, 300],
      [400, 300],
      [400, 400],
      [300, 400],
    ] as [number, number][],
  ],
  subject: SUBJECT,
  attributes: {},
  iscrowd: false,
};

function seedPolygons(polygons: (typeof POLY_A)[]) {
  useStore.getState().loadLabelsIntoCanvas(
    loadHolding(
      IMG1,
      polygons.map(({ subject, rings }, index) => servedAnnotation({ subject, rings, index })),
    ),
  );
}

const nextFrame = () =>
  act(() => new Promise<void>((resolve) => requestAnimationFrame(() => resolve())));

async function renderPolygonCanvas(
  polygons: (typeof POLY_A)[] = [POLY_A, POLY_B],
  alongside: React.ReactNode = null,
) {
  render(
    <>
      <AnnotateTab />
      {alongside}
    </>,
  );
  await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
  await flush();
  act(() => {
    useStore.getState().setMode("polygon");
    seedPolygons(polygons);
  });
  return screen.getByTestId("canvas-stage");
}

describe("click-selection parity across the Snap/Stream toggles", () => {
  it("a click on a polygon selects it with Stream on, never starts a new one", async () => {
    const stage = await renderPolygonCanvas();
    act(() => useStore.getState().setStream(true));
    fireEvent.click(stage, { clientX: 50, clientY: 50 });
    expect(useStore.getState().canvas.focus).toEqual({ kind: "polygon", index: 0 });
    expect(useStore.getState().canvas.currentPolygon).toHaveLength(0);
  });

  it("a click on another polygon switches the selection with Stream on", async () => {
    const stage = await renderPolygonCanvas();
    act(() => {
      useStore.getState().setStream(true);
      useStore.getState().setFocus({ kind: "polygon", index: 0 });
    });
    fireEvent.click(stage, { clientX: 350, clientY: 350 });
    expect(useStore.getState().canvas.focus).toEqual({ kind: "polygon", index: 1 });
    expect(useStore.getState().canvas.currentPolygon).toHaveLength(0);
  });

  it("with Stream on, empty space deselects first and a later click still streams", async () => {
    const stage = await renderPolygonCanvas();
    act(() => {
      useStore.getState().setStream(true);
      useStore.getState().setFocus({ kind: "polygon", index: 0 });
    });
    fireEvent.click(stage, { clientX: 600, clientY: 600 });
    expect(useStore.getState().canvas.focus).toBeNull();
    expect(useStore.getState().canvas.currentPolygon).toHaveLength(0);
    fireEvent.click(stage, { clientX: 600, clientY: 600 });
    expect(useStore.getState().canvas.currentPolygon).toEqual([[600, 600]]);
  });

  it("a click on a polygon selects it with Snap on", async () => {
    const stage = await renderPolygonCanvas();
    act(() => useStore.getState().setSnap(true));
    fireEvent.click(stage, { clientX: 50, clientY: 50 });
    expect(useStore.getState().canvas.focus).toEqual({ kind: "polygon", index: 0 });
    expect(useStore.getState().canvas.currentPolygon).toHaveLength(0);
  });
});

describe("AnnotateTab with the help pane open", () => {
  beforeEach(measureWindow);
  /** The dock over the store's arrangement with the Help pane open beside the canvas. */
  function HelpOpen() {
    useHelpKey();
    const model = useStore((s) => s.dockModel);
    return <Dock model={model} work={null} />;
  }
  const openHelp = async () => {
    fireEvent.keyDown(document.body, { key: "?" });
    expect(await screen.findByRole("region", { name: "Help" })).toBeInTheDocument();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  };

  it("leaves Delete, Escape and Ctrl+S to the canvas, since the pane is no dialog", async () => {
    closeEveryPane();
    const stage = await renderPolygonCanvas([POLY_A, POLY_B], <HelpOpen />);
    await openHelp();
    fireEvent.click(stage, { clientX: 50, clientY: 50 });
    expect(useStore.getState().canvas.focus).toEqual({ kind: "polygon", index: 0 });

    fireEvent.keyDown(document.body, { key: "Escape" });
    expect(useStore.getState().canvas.focus).toBeNull();
    fireEvent.click(stage, { clientX: 50, clientY: 50 });
    fireEvent.keyDown(document.body, { key: "Delete" });
    expect(useStore.getState().canvas.polygons).toHaveLength(1);
    fireEvent.keyDown(document.body, { key: "s", ctrlKey: true });
    await flush();
    expect(saveSpy).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("region", { name: "Help" })).toBeInTheDocument();
  });

  it("opens no help for a ? typed on the notifications pane's heading, and opens it for one on the page", async () => {
    closeEveryPane();
    act(() => openPane(useStore.getState().dockModel, NOTIFICATIONS));
    await renderPolygonCanvas([POLY_A, POLY_B], <HelpOpen />);
    const heading = await PANE_FOCUS.heading();
    heading.focus();

    fireEvent.keyDown(heading, { key: "?" });
    expect(screen.queryByRole("region", { name: "Help" })).not.toBeInTheDocument();
    await openHelp();
  });
});

describe("AnnotateTab with the notifications pane open", () => {
  beforeEach(measureWindow);
  const openPane = dockWithNotificationsOpen;
  /** A polygon begun on empty space, then the first polygon selected with the review-path key. */
  const selectWithPolygonInProgress = (stage: HTMLElement) => {
    fireEvent.click(stage, { clientX: 600, clientY: 600 });
    fireEvent.keyDown(document.body, { key: "ArrowDown" });
    expect(useStore.getState().canvas.focus).toEqual({ kind: "polygon", index: 0 });
    expect(useStore.getState().canvas.currentPolygon).toHaveLength(1);
  };

  const where = Object.keys(PANE_FOCUS) as (keyof typeof PANE_FOCUS)[];
  it.each(where.flatMap((target) => ["Delete", "Escape"].map((key) => [key, target] as const)))(
    "%s with focus on the pane's %s keeps the selection and the polygon in progress",
    async (key, target) => {
      const stage = await renderPolygonCanvas([POLY_A, POLY_B], openPane());
      selectWithPolygonInProgress(stage);
      const focused = await PANE_FOCUS[target]();
      focused.focus();
      expect(focused).toHaveFocus();

      fireEvent.keyDown(focused, { key });
      expect(useStore.getState().canvas.polygons).toHaveLength(2);
      expect(useStore.getState().canvas.focus).toEqual({ kind: "polygon", index: 0 });
      expect(useStore.getState().canvas.currentPolygon).toHaveLength(1);
    },
  );

  it("the same keys on the canvas, pane open, still delete the selection and cancel the polygon", async () => {
    const stage = await renderPolygonCanvas([POLY_A, POLY_B], openPane());
    await PANE_FOCUS.heading();
    selectWithPolygonInProgress(stage);

    fireEvent.keyDown(document.body, { key: "Delete" });
    expect(useStore.getState().canvas.polygons).toHaveLength(1);
    fireEvent.keyDown(document.body, { key: "Escape" });
    expect(useStore.getState().canvas.currentPolygon).toHaveLength(0);
  });
});

describe("AnnotateTab as the dock's work area", () => {
  beforeEach(measureWindow);

  it("keeps the canvas's edits, focus and view, its labels read once, as panes open and close beside it", async () => {
    act(() => closeEveryPane());
    function Docked() {
      const model = useStore((s) => s.dockModel);
      return <Dock model={model} work={<AnnotateTab />} />;
    }
    render(<Docked />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    act(() => {
      const s = useStore.getState();
      s.add("boxes", {
        x1: 10,
        y1: 10,
        x2: 50,
        y2: 50,
        subject: s.gui.active_subject!,
        attributes: {},
      });
      s.setFocus({ kind: "box", index: useStore.getState().canvas.boxes.length - 1 });
      s.setView({ scale: 2, offset_x: 5, offset_y: 7 });
    });
    const kept = () => {
      const { canvas, gui } = useStore.getState();
      return { boxes: canvas.boxes, dirty: canvas.dirty, focus: canvas.focus, view: gui.view };
    };
    const before = kept();
    expect(before.dirty).toBe(true);
    const model = () => useStore.getState().dockModel;

    act(() => openPane(model(), NOTIFICATIONS));
    await PANE_FOCUS.heading();
    act(() => openPane(model(), HELP));
    act(() => closePane(model(), NOTIFICATIONS));
    act(() => openPane(model(), NOTIFICATIONS));
    act(() => closeEveryPane());
    await flush();

    const after = kept();
    expect(after).toEqual(before);
    expect(after.boxes).toBe(before.boxes);
    expect(loadSpy).toHaveBeenCalledTimes(1);
  });
});

describe("a polygon gesture is one undo step", () => {
  const undo = () => act(() => useStore.getState().undo());
  const polygons = () => useStore.getState().canvas.polygons;
  /** The loaded polygon, and it with a value set on it. */
  const seededAndHealthy = () => {
    const [seeded] = polygons();
    return [seeded, { ...seeded, attributes: { health: "good" } }] as const;
  };

  it("one undo restores a right-click-deleted vertex, the next reaches the edit before it", async () => {
    const stage = await renderPolygonCanvas([POLY_A]);
    const [seeded, healthy] = seededAndHealthy();
    act(() => useStore.getState().update("polygons", 0, healthy));
    act(() => useStore.getState().setFocus({ kind: "polygon", index: 0 }));
    fireEvent.contextMenu(stage, { clientX: 10, clientY: 10 });
    expect(polygons()[0].rings[0]).toHaveLength(3);

    undo();
    expect(polygons()[0]).toEqual(healthy);
    undo();
    expect(polygons()[0]).toEqual(seeded);
  });

  it("one undo removes a streamed polygon, the next reaches the edit before it", async () => {
    const stage = await renderPolygonCanvas([POLY_A]);
    const [seeded, healthy] = seededAndHealthy();
    act(() => {
      useStore.getState().update("polygons", 0, healthy);
      useStore.getState().setStream(true);
    });
    fireEvent.click(stage, { clientX: 600, clientY: 600 });
    act(() => {
      useStore.getState().setCurrentPolygon([
        [600, 600],
        [700, 600],
        [700, 700],
      ]);
      useStore.getState().commitCurrentPolygon();
    });
    expect(polygons()).toHaveLength(2);

    undo();
    expect(polygons()).toEqual([healthy]);
    undo();
    expect(polygons()).toEqual([seeded]);
  });
});

describe("Cut tool arming", () => {
  it("x arms and disarms the cut flag in polygon mode", async () => {
    await renderPolygonCanvas();
    expect(useStore.getState().annotateUi.cut).toBe(false);
    fireEvent.keyDown(window, { key: "x" });
    expect(useStore.getState().annotateUi.cut).toBe(true);
    fireEvent.keyDown(window, { key: "x" });
    expect(useStore.getState().annotateUi.cut).toBe(false);
  });

  it("x does nothing outside polygon mode", async () => {
    await renderPolygonCanvas();
    act(() => useStore.getState().setMode("box"));
    fireEvent.keyDown(window, { key: "x" });
    expect(useStore.getState().annotateUi.cut).toBe(false);
  });

  it("arming and disarming each schedule a push carrying the current cut_armed value", async () => {
    await renderPolygonCanvas();
    const pushSpy = vi.spyOn(api.canvas, "pushState").mockResolvedValue(null);
    pushSpy.mockClear();

    vi.useFakeTimers();
    try {
      act(() => useStore.getState().setCut(true));
      act(() => {
        vi.advanceTimersByTime(1600);
      });
      expect(pushSpy.mock.calls.at(-1)?.[0].cut_armed).toBe(true);

      pushSpy.mockClear();
      act(() => useStore.getState().setCut(false));
      act(() => {
        vi.advanceTimersByTime(1600);
      });
      expect(pushSpy.mock.calls.at(-1)?.[0].cut_armed).toBe(false);
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("Cut gesture", () => {
  function armOnPolyA(): void {
    act(() => {
      useStore.getState().setFocus({ kind: "polygon", index: 0 });
      useStore.getState().setCut(true);
    });
  }

  it("with a polygon selected, the two clicks produce two polygons and the flag stays set", async () => {
    const stage = await renderPolygonCanvas();
    armOnPolyA();
    fireEvent.click(stage, { clientX: 105, clientY: 0, button: 0 });
    expect(useStore.getState().canvas.polygons).toHaveLength(2); // only the start is pending so far
    fireEvent.click(stage, { clientX: 105, clientY: 250, button: 0 });
    expect(useStore.getState().canvas.polygons).toHaveLength(3);
    expect(useStore.getState().annotateUi.cut).toBe(true);
  });

  it("a first click near the selected outline places the start and inserts no vertex", async () => {
    const stage = await renderPolygonCanvas();
    armOnPolyA();
    // 2px outside POLY_A's top edge: within the edge-insert threshold, so without the cut guard
    // onDown would splice a new vertex into the ring here instead of arming the start.
    fireEvent.mouseDown(stage, { clientX: 100, clientY: 8, button: 0 });
    fireEvent.click(stage, { clientX: 100, clientY: 8, button: 0 });
    expect(useStore.getState().canvas.polygons[0].rings[0]).toHaveLength(4);
    fireEvent.click(stage, { clientX: 100, clientY: 250, button: 0 }); // the start was real
    expect(useStore.getState().canvas.polygons).toHaveLength(3);
  });

  /** The refusal the canvas shows in place for the image in view. */
  const refusalOnCanvas = () => screen.getByTestId("entry-in-place");

  it("with none selected, the first click is refused on the canvas", async () => {
    const stage = await renderPolygonCanvas();
    act(() => useStore.getState().setCut(true));
    fireEvent.click(stage, { clientX: 500, clientY: 500, button: 0 });
    expect(refusalOnCanvas()).toHaveTextContent(
      "Select a polygon to cut, then click two points on either side of it.",
    );
  });

  it("Escape clears the start and the flag", async () => {
    const stage = await renderPolygonCanvas();
    armOnPolyA();
    fireEvent.click(stage, { clientX: 105, clientY: 0, button: 0 });
    fireEvent.keyDown(window, { key: "Escape" });
    expect(useStore.getState().annotateUi.cut).toBe(false);
    // and the start really cleared: re-arming and clicking once is a fresh first click, not a cut
    act(() => useStore.getState().setCut(true));
    fireEvent.click(stage, { clientX: 105, clientY: 250, button: 0 });
    expect(useStore.getState().canvas.polygons).toHaveLength(2);
  });

  it("right-click clears the start alone and deletes nothing", async () => {
    const stage = await renderPolygonCanvas();
    armOnPolyA();
    fireEvent.click(stage, { clientX: 105, clientY: 0, button: 0 });
    fireEvent.contextMenu(stage, { clientX: 105, clientY: 0 });
    expect(useStore.getState().canvas.polygons).toHaveLength(2);
    expect(useStore.getState().annotateUi.cut).toBe(true);
    fireEvent.click(stage, { clientX: 105, clientY: 250, button: 0 }); // a fresh first click, not a cut
    expect(useStore.getState().canvas.polygons).toHaveLength(2);
  });

  it("an image change clears the start and the flag", async () => {
    const stage = await renderPolygonCanvas();
    armOnPolyA();
    fireEvent.click(stage, { clientX: 105, clientY: 0, button: 0 });
    act(() => {
      changeSelection({ current_image_index: 1 });
    });
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(2));
    await flush();
    expect(useStore.getState().annotateUi.cut).toBe(false);
  });

  const POLYGON_CHANGED_SENTENCE =
    "The polygon changed since the first click; the cut was canceled. Select it and place both " +
    "points again.";

  it("a selection change between the clicks refuses with the polygon-changed sentence", async () => {
    const stage = await renderPolygonCanvas();
    armOnPolyA();
    fireEvent.click(stage, { clientX: 105, clientY: 0, button: 0 });
    act(() => useStore.getState().setFocus({ kind: "polygon", index: 1 }));
    fireEvent.click(stage, { clientX: 105, clientY: 250, button: 0 });
    expect(useStore.getState().canvas.polygons).toHaveLength(2);
    expect(refusalOnCanvas()).toHaveTextContent(POLYGON_CHANGED_SENTENCE);
  });

  it("an attribute edit between the clicks does not cancel the cut", async () => {
    const stage = await renderPolygonCanvas();
    armOnPolyA();
    fireEvent.click(stage, { clientX: 105, clientY: 0, button: 0 });
    act(() => {
      const poly = useStore.getState().canvas.polygons[0];
      useStore.getState().update("polygons", 0, { ...poly, attributes: { health: "good" } });
    });
    fireEvent.click(stage, { clientX: 105, clientY: 250, button: 0 });
    expect(useStore.getState().canvas.polygons).toHaveLength(3); // the cut still landed
  });

  it("a vertex edit between the clicks refuses with the polygon-changed sentence", async () => {
    const stage = await renderPolygonCanvas();
    armOnPolyA();
    fireEvent.click(stage, { clientX: 105, clientY: 0, button: 0 });
    act(() => useStore.getState().dragVertex(0, 0, 0, [11, 11]));
    fireEvent.click(stage, { clientX: 105, clientY: 250, button: 0 });
    expect(useStore.getState().canvas.polygons).toHaveLength(2); // unchanged: the cut was canceled
    expect(refusalOnCanvas()).toHaveTextContent(POLYGON_CHANGED_SENTENCE);
  });

  it("a refused cut leaves the polygons unchanged and the flag set", async () => {
    const stage = await renderPolygonCanvas();
    armOnPolyA();
    fireEvent.click(stage, { clientX: 105, clientY: 0, button: 0 });
    fireEvent.click(stage, { clientX: 105, clientY: 5, button: 0 }); // never reaches the outline
    expect(useStore.getState().canvas.polygons).toHaveLength(2);
    expect(useStore.getState().canvas.polygons[0].rings[0]).toHaveLength(4);
    expect(useStore.getState().annotateUi.cut).toBe(true);
    expect(refusalOnCanvas()).toHaveTextContent(CUT_MISSES_REFUSAL);
  });

  it("after cutting one polygon, a click inside another selects it with no start placed", async () => {
    const stage = await renderPolygonCanvas();
    armOnPolyA();
    fireEvent.click(stage, { clientX: 105, clientY: 0, button: 0 });
    fireEvent.click(stage, { clientX: 105, clientY: 250, button: 0 });
    expect(useStore.getState().canvas.polygons).toHaveLength(3); // POLY_A split, POLY_B untouched
    expect(useStore.getState().annotateUi.cut).toBe(true);

    // POLY_B now sits at index 2 (POLY_A's two pieces occupy 0 and 1).
    fireEvent.click(stage, { clientX: 350, clientY: 350, button: 0 });
    expect(useStore.getState().canvas.focus).toEqual({ kind: "polygon", index: 2 });
    expect(useStore.getState().canvas.polygons).toHaveLength(3); // the click authored nothing

    fireEvent.click(stage, { clientX: 305, clientY: 250, button: 0 });
    fireEvent.click(stage, { clientX: 305, clientY: 450, button: 0 });
    expect(useStore.getState().canvas.polygons).toHaveLength(4); // POLY_B cut too
  });

  it("disarming via setCut clears a pending start (the toolbar button's own action)", async () => {
    const stage = await renderPolygonCanvas();
    armOnPolyA();
    fireEvent.click(stage, { clientX: 105, clientY: 0, button: 0 });
    act(() => useStore.getState().setCut(false));
    act(() => useStore.getState().setCut(true));
    fireEvent.click(stage, { clientX: 105, clientY: 250, button: 0 }); // a fresh first click, not a cut
    expect(useStore.getState().canvas.polygons).toHaveLength(2);
  });

  it("disarming via x clears a pending start", async () => {
    const stage = await renderPolygonCanvas();
    armOnPolyA();
    fireEvent.click(stage, { clientX: 105, clientY: 0, button: 0 });
    fireEvent.keyDown(window, { key: "x" });
    act(() => useStore.getState().setCut(true));
    fireEvent.click(stage, { clientX: 105, clientY: 250, button: 0 }); // a fresh first click, not a cut
    expect(useStore.getState().canvas.polygons).toHaveLength(2);
  });

  it("a mode change away from polygon clears the flag and the pending start", async () => {
    const stage = await renderPolygonCanvas();
    armOnPolyA();
    fireEvent.click(stage, { clientX: 105, clientY: 0, button: 0 });
    act(() => useStore.getState().setMode("box"));
    expect(useStore.getState().annotateUi.cut).toBe(false);
    act(() => {
      useStore.getState().setMode("polygon");
      useStore.getState().setCut(true);
    });
    fireEvent.click(stage, { clientX: 105, clientY: 250, button: 0 }); // a fresh first click, not a cut
    expect(useStore.getState().canvas.polygons).toHaveLength(2);
  });
});

describe("clicks outside the image extent are inert", () => {
  it("box mode: a press-drag from outside authors no box", async () => {
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    const stage = screen.getByTestId("canvas-stage");
    fireEvent.mouseDown(stage, { clientX: 1200, clientY: -50 });
    fireEvent.mouseMove(stage, { clientX: -100, clientY: 900 });
    await nextFrame();
    fireEvent.mouseUp(stage, { clientX: -100, clientY: 900 });
    expect(useStore.getState().canvas.boxes).toHaveLength(0);
  });

  it("point mode: an outside click places no point", async () => {
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    act(() => useStore.getState().setMode("point"));
    fireEvent.click(screen.getByTestId("canvas-stage"), { clientX: 1200, clientY: 400 });
    expect(useStore.getState().canvas.points).toHaveLength(0);
  });

  it("polygon mode: an outside click starts no polygon", async () => {
    const stage = await renderPolygonCanvas([]);
    fireEvent.click(stage, { clientX: 1200, clientY: 400 });
    expect(useStore.getState().canvas.currentPolygon).toHaveLength(0);
  });

  it("polygon mode: an outside click adds no vertex to a polygon in progress", async () => {
    const stage = await renderPolygonCanvas([]);
    fireEvent.click(stage, { clientX: 600, clientY: 600 });
    expect(useStore.getState().canvas.currentPolygon).toHaveLength(1);
    fireEvent.click(stage, { clientX: 1200, clientY: 400 });
    expect(useStore.getState().canvas.currentPolygon).toHaveLength(1);
  });

  it("Escape drops the focus", async () => {
    const stage = await renderPolygonCanvas();
    fireEvent.click(stage, { clientX: 50, clientY: 50 });
    expect(useStore.getState().canvas.focus).toEqual({ kind: "polygon", index: 0 });

    fireEvent.keyDown(window, { key: "Escape" });
    expect(useStore.getState().canvas.focus).toBeNull();
  });

  it("an outside click does not drop an existing selection", async () => {
    const stage = await renderPolygonCanvas();
    fireEvent.click(stage, { clientX: 50, clientY: 50 });
    expect(useStore.getState().canvas.focus).toEqual({ kind: "polygon", index: 0 });
    fireEvent.click(stage, { clientX: 1050, clientY: 400 });
    expect(useStore.getState().canvas.focus).toEqual({ kind: "polygon", index: 0 });
  });

  it("with Stream on, an outside click starts no stream and later moves lay nothing", async () => {
    const stage = await renderPolygonCanvas([]);
    act(() => useStore.getState().setStream(true));
    fireEvent.click(stage, { clientX: 1200, clientY: 400 });
    expect(useStore.getState().canvas.currentPolygon).toHaveLength(0);
    fireEvent.mouseMove(stage, { clientX: 500, clientY: 400 });
    await nextFrame();
    expect(useStore.getState().canvas.currentPolygon).toHaveLength(0);
  });
});

describe("AnnotateTab authoring writes what the annotator meant", () => {
  it("bounds a new point by the image's own height on a taller-than-wide frame", async () => {
    // Only a portrait frame separates the bounds: a y past the width but inside the height.
    useStore.getState().setRegistry(registryOf(POINT_SUBJECT), UNSTORED);
    const portrait = RAW_SELECTION.images.findIndex(({ path }) => {
      const { img_width: width, img_height: height } = loadOf(path);
      return height > width;
    });
    openTestProject(selected({ subject: SUBJECT, current_image_index: portrait }), {
      mode: "point",
      active_subject: POINT_SUBJECT,
    });
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    const { img_width: width, img_height: height } = loadOf(RAW_SELECTION.images[portrait].path);
    // A point below the frame's width and within its height, so only a portrait frame holds it.
    const y = Math.round((width + height) / 2);
    expect(y).toBeGreaterThan(width);
    expect(y).toBeLessThan(height);

    fireEvent.click(screen.getByTestId("canvas-stage"), { clientX: 420, clientY: y });
    await flush();

    expect(useStore.getState().canvas.points).toEqual([
      { x: 420, y, subject: POINT_SUBJECT, attributes: {}, iscrowd: false },
    ]);
  });

  it("addresses the save by the image alone, naming no place its labels are kept", async () => {
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    act(addBox);
    pressSave();
    await flush();

    expect(saveSpy).toHaveBeenCalledTimes(1);
    expect(saveSpy.mock.calls[0][0].image_path).toBe(IMG1);
    expect(Object.keys(saveSpy.mock.calls[0][0])).not.toContain("label_path");
  });

  it("commits a drawn box under the subject the drag started on, not the one active at release", async () => {
    useStore.getState().setRegistry(registryOf(SUBJECT, SECOND_SUBJECT), UNSTORED);
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    act(() => useStore.getState().setActiveSubject(SUBJECT));
    const stage = screen.getByTestId("canvas-stage");

    fireEvent.mouseDown(stage, { clientX: 120, clientY: 60, button: 0 });
    act(() => useStore.getState().setActiveSubject(SECOND_SUBJECT));
    fireEvent.mouseMove(stage, { clientX: 470, clientY: 330 });
    await nextFrame();
    fireEvent.mouseUp(stage, { clientX: 470, clientY: 330 });
    await flush();

    expect(useStore.getState().canvas.boxes).toEqual([
      { x1: 120, y1: 60, x2: 470, y2: 330, subject: SUBJECT, attributes: {}, iscrowd: false },
    ]);
  });

  it("keeps a freshly drawn box exactly at the minimum side", async () => {
    useStore.getState().setRegistry(registryOf(SUBJECT), UNSTORED);
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    const stage = screen.getByTestId("canvas-stage");

    fireEvent.mouseDown(stage, { clientX: 100, clientY: 100, button: 0 });
    fireEvent.mouseMove(stage, { clientX: 103, clientY: 103 });
    await nextFrame();
    fireEvent.mouseUp(stage, { clientX: 103, clientY: 103 });
    await flush();

    expect(useStore.getState().canvas.boxes).toEqual([
      { x1: 100, y1: 100, x2: 103, y2: 103, subject: SUBJECT, attributes: {}, iscrowd: false },
    ]);
    expect(listed()).toHaveLength(0);
  });

  describe("a box and its attribute value", () => {
    /** The served registry's subject, which declares one attribute, and that attribute. */
    const VALUED = storedOf(LABEL_ANSWERS.registry_loaded).subjects;
    const [VALUED_SUBJECT] = Object.keys(VALUED);
    const [[ATTRIBUTE, { values: VALUES }]] = Object.entries(SERVED_ATTRIBUTES);

    /** Mount over the first image beside the notifications area, `registry` held and the valued
     *  subject active. */
    async function mountValued(registry = VALUED) {
      useStore.getState().setRegistry(registry, UNSTORED);
      useStore.getState().setActiveSubject(VALUED_SUBJECT);
      render(
        <>
          <AnnotateTab />
          <NotificationsPane />
        </>,
      );
      await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
      await flush();
    }

    /** Press at (`x0`, `y0`), move to (`x1`, `y1`) a frame later and release there. */
    async function dragOnCanvas(x0: number, y0: number, x1: number, y1: number) {
      const stage = screen.getByTestId("canvas-stage");
      fireEvent.mouseDown(stage, { clientX: x0, clientY: y0, button: 0 });
      fireEvent.mouseMove(stage, { clientX: x1, clientY: y1 });
      await nextFrame();
      fireEvent.mouseUp(stage, { clientX: x1, clientY: y1 });
      await flush();
    }

    /** Press a key where the keyboard focus now is, as a person does. */
    const pressHere = (key: string) =>
      fireEvent.keyDown(document.activeElement ?? document.body, { key });

    const boxes = () => useStore.getState().canvas.boxes;
    const focus = () => useStore.getState().canvas.focus;

    it("takes the active value and is focused on release", async () => {
      await mountValued();
      pressHere("2");
      await dragOnCanvas(100, 100, 160, 220);

      expect(boxes().at(-1)).toMatchObject({
        x1: 100,
        y1: 100,
        x2: 160,
        y2: 220,
        subject: VALUED_SUBJECT,
        attributes: { [ATTRIBUTE]: VALUES[1] },
      });
      expect(focus()).toEqual({ kind: "box", index: boxes().length - 1 });
    });

    it("is unset with no active value chosen", async () => {
      await mountValued();
      await dragOnCanvas(100, 100, 160, 220);
      expect(boxes().at(-1)?.attributes).toEqual({});
    });

    it("takes a digit's value when focused, which becomes the active value, keeps it pressed again, and loses it to 0", async () => {
      await mountValued();
      await dragOnCanvas(100, 100, 160, 220);
      pressHere("1");
      expect(boxes().at(-1)?.attributes).toEqual({ [ATTRIBUTE]: VALUES[0] });
      expect(useStore.getState().activeValues[VALUED_SUBJECT]).toEqual({
        [ATTRIBUTE]: VALUES[0],
      });
      expect(useStore.getState().gui.active_subject).toBe(VALUED_SUBJECT);

      pressHere("1");
      expect(boxes().at(-1)?.attributes).toEqual({ [ATTRIBUTE]: VALUES[0] });

      pressHere("0");
      expect(boxes().at(-1)?.attributes).toEqual({});
      expect(useStore.getState().activeValues[VALUED_SUBJECT]).toEqual({});
      expect(useStore.getState().gui.active_subject).toBe(VALUED_SUBJECT);
    });

    it("takes a digit pressed after a toolbar control was clicked and then the canvas", async () => {
      await mountValued();
      const control = screen.getByRole("button", { name: "toolbar-control" });
      fireEvent.click(control);
      control.focus();
      await dragOnCanvas(100, 100, 160, 220);
      expect(document.activeElement).not.toBe(control);

      pressHere("2");
      expect(boxes().at(-1)?.attributes).toEqual({ [ATTRIBUTE]: VALUES[1] });
    });

    it("drops a drag too small to keep with nothing said, clearing the focus", async () => {
      await mountValued();
      await dragOnCanvas(100, 100, 160, 220);
      const kept = boxes().length;
      await dragOnCanvas(400, 400, 401, 401);

      expect(boxes()).toHaveLength(kept);
      expect(focus()).toBeNull();
      expect(onCanvas()).toHaveLength(0);
      expect(listed()).toEqual([]);
    });

    it("focuses a box by a click inside it, and starts a new box inside the focused one", async () => {
      await mountValued();
      await dragOnCanvas(100, 100, 300, 300);
      const outer = boxes().length - 1;
      await dragOnCanvas(500, 500, 501, 501);
      expect(focus()).toBeNull();

      await dragOnCanvas(200, 200, 200, 200);
      expect(focus()).toEqual({ kind: "box", index: outer });

      await dragOnCanvas(150, 150, 250, 260);
      expect(boxes()).toHaveLength(outer + 2);
      expect(boxes().at(-1)).toMatchObject({ x1: 150, y1: 150, x2: 250, y2: 260 });
      expect(boxes()[outer]).toMatchObject({ x1: 100, y1: 100, x2: 300, y2: 300 });
    });

    it("moves the focused box by its outline", async () => {
      await mountValued();
      await dragOnCanvas(100, 100, 300, 300);
      const at = boxes().length - 1;
      await dragOnCanvas(200, 100, 230, 140);

      expect(boxes()).toHaveLength(at + 1);
      expect(boxes()[at]).toMatchObject({ x1: 130, y1: 140, x2: 330, y2: 340 });
    });

    describe("at 25 percent zoom, where 1 screen px is 4 image px", () => {
      const px = (screen: number) => screen / 0.25;

      async function mountZoomedOut() {
        await mountValued();
        act(() => useStore.getState().setView({ scale: 0.25, offset_x: 0, offset_y: 0 }));
      }

      it("draws a new box from a drag starting just outside the box just drawn", async () => {
        await mountZoomedOut();
        await dragOnCanvas(100, 100, 140, 200);
        const first = boxes().length - 1;
        await dragOnCanvas(100 - px(5), 150, 100 - px(5) - px(10), 150 + px(10));
        await dragOnCanvas(120, 150, 120, 150);
        expect(focus()).toEqual({ kind: "box", index: first });
        await dragOnCanvas(120, 100 - px(6), 120 + px(10), 100 - px(6) - px(10));

        expect(boxes()).toHaveLength(first + 3);
        expect(boxes()[first]).toMatchObject({ x1: 100, y1: 100, x2: 140, y2: 200 });
      });

      it("draws a new box from a drag starting 5 screen px right of the focused box, level with its top", async () => {
        await mountZoomedOut();
        await dragOnCanvas(100, 100, 100 + px(30), 100 + px(70));
        const first = boxes().length - 1;
        expect(focus()).toEqual({ kind: "box", index: first });
        const right = 100 + px(30);
        await dragOnCanvas(right + px(5), 100, right + px(15), 100 + px(20));

        expect(boxes()).toHaveLength(first + 2);
        expect(boxes()[first]).toMatchObject({ x1: 100, y1: 100, x2: right, y2: 100 + px(70) });
        expect(boxes().at(-1)).toMatchObject({ x1: right + px(5), y1: 100 });
      });

      it("starts a new box at the center of a focused box 10 screen px a side, and focuses it by a click there", async () => {
        await mountZoomedOut();
        await dragOnCanvas(100, 100, 140, 140);
        const small = boxes().length - 1;
        await dragOnCanvas(120, 120, 120 + px(10), 120 + px(10));
        expect(boxes()).toHaveLength(small + 2);
        expect(boxes()[small]).toMatchObject({ x1: 100, y1: 100, x2: 140, y2: 140 });

        await dragOnCanvas(500, 500, 500, 500);
        await dragOnCanvas(110, 110, 110, 110);
        expect(focus()).toEqual({ kind: "box", index: small });
      });

      it("moves a focused box 10 screen px a side by a drag on its inner band", async () => {
        await mountZoomedOut();
        await dragOnCanvas(100, 100, 140, 140);
        const small = boxes().length - 1;
        await dragOnCanvas(104, 120, 104 + px(10), 120 + px(10));

        expect(boxes()).toHaveLength(small + 1);
        expect(boxes()[small]).toMatchObject({ x1: 140, y1: 140, x2: 180, y2: 180 });
      });
    });

    it("steps to a box with the review strip's item button and takes a digit's value there", async () => {
      await mountValued();
      await dragOnCanvas(100, 100, 160, 220);
      await dragOnCanvas(600, 300, 660, 420);
      await dragOnCanvas(500, 500, 500, 500);
      expect(focus()).toBeNull();

      const next = screen.getByRole("button", { name: "Next item" });
      fireEvent.click(next);
      next.focus();
      const stepped = focus();
      expect(stepped).toMatchObject({ kind: "box" });

      pressHere("2");
      const index = stepped?.kind === "box" ? stepped.index : -1;
      expect(boxes()[index].attributes).toEqual({ [ATTRIBUTE]: VALUES[1] });
    });

    it("draws each box in its value's color with the value written at it", async () => {
      await mountValued();
      pressHere("2");
      await dragOnCanvas(100, 100, 160, 220);
      await dragOnCanvas(500, 500, 500, 500);

      const strokes = drawnBoxes().map((r) => r.getAttribute("data-stroke"));
      expect(strokes).toContain(SUBJECT_COLORS[1]);
      expect(strokes).not.toContain(subjectColor(VALUED_SUBJECT));
      expect(screen.getAllByTestId("k-text").map((t) => t.getAttribute("data-text"))).toContain(
        VALUES[1],
      );
    });

    /** The Layers pane beside the canvas. */
    const pane = () => within(screen.getByRole("region", { name: "Layers" }));

    /** The accessible names of the pane's value buttons of `attribute`, in their order. */
    const valueNames = (attribute: string) =>
      Array.from(pane().getByRole("group", { name: attribute }).querySelectorAll("button"))
        .map((b) => b.getAttribute("aria-label"))
        .filter((name) => !name?.startsWith("Add "));

    /** How many of the canvas's boxes of the valued subject hold `value` of the attribute. */
    const holding = (value: string | undefined) =>
      boxes().filter((b) => b.subject === VALUED_SUBJECT && b.attributes[ATTRIBUTE] === value)
        .length;

    it("lists every subject with its count in the Layers pane, and under the active one its attribute's values, unset first, each with its digit, color and count", async () => {
      const both = { ...VALUED, ...registryOf(SECOND_SUBJECT) };
      await mountValued(both);
      await dragOnCanvas(100, 100, 160, 220);
      pressHere("1");
      await dragOnCanvas(300, 100, 360, 220);
      await dragOnCanvas(500, 100, 560, 220);
      pressHere("0");

      expect(
        pane()
          .getAllByRole("button", { name: /on this image$/ })
          .map((b) => [b.getAttribute("aria-label"), b.getAttribute("aria-pressed")]),
      ).toEqual(
        Object.keys(both).map((name) => [
          `${name}, ${boxes().filter((b) => b.subject === name).length} on this image`,
          String(name === VALUED_SUBJECT),
        ]),
      );
      expect(valueNames(ATTRIBUTE)).toEqual(
        [undefined, ...VALUES].map(
          (value, i) =>
            `${i} ${value ?? "unset"}, ${holding(value)} on this image, ${ATTRIBUTE} of the selected shape`,
        ),
      );
      const unset = pane().getByRole("button", { name: /^0 unset,/ });
      expect(unset).toHaveAttribute("aria-pressed", "true");
      VALUES.forEach((value, i) => {
        const row = pane().getByRole("button", { name: new RegExp(`^${i + 1} ${value},`) });
        expect(row.querySelector("span[aria-hidden]")).toHaveStyle({
          background: valueColor(VALUES, value),
        });
      });
    });

    it("makes a subject active by a click on it in the Layers pane, listing that subject's attributes alone", async () => {
      await mountValued({ ...VALUED, ...registryOf(SECOND_SUBJECT) });
      fireEvent.click(pane().getByRole("button", { name: new RegExp(`^${SECOND_SUBJECT},`) }));
      expect(useStore.getState().gui.active_subject).toBe(SECOND_SUBJECT);
      expect(pane().queryByRole("group", { name: ATTRIBUTE })).toBeNull();

      fireEvent.click(pane().getByRole("button", { name: new RegExp(`^${VALUED_SUBJECT},`) }));
      expect(useStore.getState().gui.active_subject).toBe(VALUED_SUBJECT);
      expect(pane().getByRole("group", { name: ATTRIBUTE })).toBeInTheDocument();
    });

    it("sets the focused box's value and the active value by a click on a value in the Layers pane, and with nothing focused the active value alone", async () => {
      await mountValued();
      await dragOnCanvas(100, 100, 160, 220);
      fireEvent.click(pane().getByRole("button", { name: new RegExp(`^2 ${VALUES[1]},`) }));
      expect(boxes().at(-1)?.attributes).toEqual({ [ATTRIBUTE]: VALUES[1] });
      expect(useStore.getState().activeValues[VALUED_SUBJECT]).toEqual({ [ATTRIBUTE]: VALUES[1] });

      await dragOnCanvas(500, 500, 500, 500);
      expect(focus()).toBeNull();
      fireEvent.click(pane().getByRole("button", { name: new RegExp(`^1 ${VALUES[0]},`) }));
      expect(boxes().at(-1)?.attributes).toEqual({ [ATTRIBUTE]: VALUES[1] });
      expect(useStore.getState().activeValues[VALUED_SUBJECT]).toEqual({ [ATTRIBUTE]: VALUES[0] });
      expect(pane().getByRole("button", { name: new RegExp(`^1 ${VALUES[0]},`) })).toHaveAttribute(
        "aria-pressed",
        "true",
      );
    });

    it("lists a further attribute's values in the Layers pane without digits, a click setting them as the first's do", async () => {
      vi.spyOn(subjectsApi, "save").mockResolvedValue(LABEL_ANSWERS.registry_saved);
      await mountValued();
      fireEvent.click(pane().getByRole("button", { name: "Add attribute" }));
      fireEvent.change(pane().getByLabelText("attribute name"), { target: { value: "size" } });
      for (const value of ["small", "large"]) {
        const input = pane().getByLabelText("attribute value");
        fireEvent.change(input, { target: { value } });
        fireEvent.keyDown(input, { key: "Enter" });
      }
      await act(() =>
        Promise.resolve(fireEvent.click(pane().getByRole("button", { name: "Add" }))),
      );

      expect(valueNames("size")).toEqual(
        ["unset", "small", "large"].map((word) => `${word}, 0 on this image, size new boxes take`),
      );
      fireEvent.click(pane().getByRole("button", { name: /^large,/ }));
      expect(useStore.getState().activeValues[VALUED_SUBJECT]).toEqual({ size: "large" });
    });

    it("reaches each command that grows the registry from the Layers pane by its name", async () => {
      await mountValued();
      for (const name of [
        "New subject",
        "Add attribute",
        new RegExp(`^Add an? ${ATTRIBUTE} value$`),
      ]) {
        expect(pane().getByRole("button", { name })).toBeEnabled();
      }
      fireEvent.click(pane().getByRole("button", { name: `Change ${VALUED_SUBJECT} color` }));
      expect(screen.getByRole("dialog")).toHaveAccessibleName(`${VALUED_SUBJECT} color`);
    });

    it("hides a subject's shapes by its row's visibility box, keeping the row, and shows them again for a shape drawn of it", async () => {
      await mountValued();
      await dragOnCanvas(100, 100, 160, 220);
      await dragOnCanvas(500, 500, 500, 500);
      expect(drawnBoxes()).toHaveLength(1);
      const show = pane().getByRole("checkbox", { name: `Show ${VALUED_SUBJECT}` });

      fireEvent.click(show);
      expect(show).not.toBeChecked();
      expect(drawnBoxes()).toHaveLength(0);
      expect(
        pane().getByRole("button", { name: new RegExp(`^${VALUED_SUBJECT}, 1 on this image$`) }),
      ).toBeInTheDocument();

      await dragOnCanvas(300, 100, 360, 220);
      await dragOnCanvas(500, 500, 500, 500);
      expect(show).toBeChecked();
      expect(drawnBoxes()).toHaveLength(2);
    });

    it("switches the outlines between subject and attribute value from the Layers pane's Color by", async () => {
      await mountValued();
      pressHere("2");
      await dragOnCanvas(100, 100, 160, 220);
      await dragOnCanvas(500, 500, 500, 500);
      const strokes = () => drawnBoxes().map((r) => r.getAttribute("data-stroke"));
      const colorBy = pane().getByRole("group", { name: "Color by" });

      fireEvent.click(within(colorBy).getByRole("button", { name: "Subject" }));
      expect(strokes()).toContain(subjectColor(VALUED_SUBJECT));
      expect(strokes()).not.toContain(SUBJECT_COLORS[1]);

      fireEvent.click(within(colorBy).getByRole("button", { name: ATTRIBUTE }));
      expect(within(colorBy).getByRole("button", { name: ATTRIBUTE })).toHaveAttribute(
        "aria-pressed",
        "true",
      );
      expect(strokes()).toContain(SUBJECT_COLORS[1]);
    });
  });

  it("undoes a resize that shrinks a box below the minimum, refused on the canvas", async () => {
    useStore.getState().setRegistry(registryOf(SUBJECT), UNSTORED);
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    act(addBox); // {x1:10, y1:10, x2:50, y2:50}
    const stage = screen.getByTestId("canvas-stage");

    fireEvent.mouseDown(stage, { clientX: 30, clientY: 30, button: 0 }); // press inside selects
    fireEvent.mouseUp(stage, { clientX: 30, clientY: 30 });
    await flush();

    fireEvent.mouseDown(stage, { clientX: 50, clientY: 50, button: 0 }); // bottom-right corner
    fireEvent.mouseMove(stage, { clientX: 11, clientY: 11 });
    await nextFrame();
    fireEvent.mouseUp(stage, { clientX: 11, clientY: 11 });
    await flush();

    expect(useStore.getState().canvas.boxes).toEqual([
      { x1: 10, y1: 10, x2: 50, y2: 50, subject: SUBJECT, attributes: {}, iscrowd: false },
    ]);
    expect(screen.getByTestId("entry-in-place")).toHaveTextContent(
      "Box too small to keep; the resize was undone.",
    );
  });

  describe("a save pressed while a box resize is still being dragged", () => {
    async function dragCornerTo(x: number, y: number) {
      useStore.getState().setRegistry(registryOf(SUBJECT), UNSTORED);
      render(<AnnotateTab />);
      await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
      await flush();
      act(addBox); // {x1:10, y1:10, x2:50, y2:50}
      const stage = screen.getByTestId("canvas-stage");
      fireEvent.mouseDown(stage, { clientX: 30, clientY: 30, button: 0 });
      fireEvent.mouseUp(stage, { clientX: 30, clientY: 30 });
      await flush();
      fireEvent.mouseDown(stage, { clientX: 50, clientY: 50, button: 0 });
      fireEvent.mouseMove(stage, { clientX: x, clientY: y });
      await nextFrame();
    }

    it("undoes one below the minimum side and saves the box as it was", async () => {
      await dragCornerTo(11, 11);
      pressSave();
      await flush();
      expect(saveSpy.mock.calls[0][0].annotations[0]).toMatchObject({ bbox: [10, 10, 50, 50] });
      expect(listed()).toEqual([
        expect.objectContaining({ sentence: "Box too small to keep; the resize was undone." }),
      ]);
    });

    it("reverts the resize, not a vertex of a polygon being drawn, and leaves the draft whole", async () => {
      await dragCornerTo(11, 11);
      const draft: [number, number][] = [
        [200, 200],
        [260, 200],
        [260, 260],
      ];
      act(() => useStore.getState().setCurrentPolygon(draft));
      let draftWhenSent: unknown;
      saveSpy.mockImplementationOnce(() => {
        draftWhenSent = useStore.getState().canvas.currentPolygon;
        return Promise.resolve(LANDED.box);
      });
      pressSave();
      await flush();
      expect(saveSpy.mock.calls[0][0].annotations[0]).toMatchObject({ bbox: [10, 10, 50, 50] });
      expect(draftWhenSent).toEqual(draft);
    });

    it("is settled before the image changes, and the next image inherits no focus from it", async () => {
      await dragCornerTo(11, 11);
      expect(useStore.getState().canvas.focus).toEqual({ kind: "box", index: 0 });
      const other = servedAnnotation({ subject: "other", bbox: [300, 300, 340, 340], index: 0 });
      loadSpy.mockImplementation((imagePath) => Promise.resolve(loadHolding(imagePath, [other])));
      act(() => {
        changeSelection({ current_image_index: 1 });
      });
      await flush();
      expect(saveSpy.mock.calls[0][0].annotations[0]).toMatchObject({ bbox: [10, 10, 50, 50] });
      await waitFor(() => expect(useStore.getState().canvas.boxes[0]?.subject).toBe("other"));
      expect(useStore.getState().canvas.focus).toBeNull();
    });

    it("saves one at or above it as dragged", async () => {
      await dragCornerTo(30, 30);
      pressSave();
      await flush();
      expect(saveSpy.mock.calls[0][0].annotations[0]).toMatchObject({ bbox: [10, 10, 30, 30] });
    });
  });

  it("carries a geometry-less image rating into the save payload", async () => {
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    act(() => {
      const s = useStore.getState();
      s.add("imageAnnotations", { subject: SUBJECT, attributes: {} });
      s.update("imageAnnotations", 0, {
        subject: SUBJECT,
        attributes: { canopy_cover: "sparse" },
        iscrowd: false,
      });
    });
    pressSave();
    await flush();

    expect(saveSpy).toHaveBeenCalledTimes(1);
    expect(saveSpy.mock.calls[0][0].annotations).toEqual([
      {
        subject: SUBJECT,
        bbox: null,
        points: null,
        rings: null,
        point: null,
        attributes: { canopy_cover: "sparse" },
        iscrowd: false,
      },
    ]);
  });
});

describe("AnnotateTab labels show on the focused item only", () => {
  // The legend is the standing symbology reference; a committed shape is named on the canvas
  // only while it is the focused item, never on hover, for every shape kind.
  const stage = () => screen.getByTestId("canvas-stage");
  const frame = () => act(async () => void (await new Promise((r) => setTimeout(r, 25))));
  const labelsNamed = (name: string) =>
    screen.queryAllByTestId("k-text").filter((t) => t.getAttribute("data-text") === name);

  function setupSubject(mode: "box" | "polygon" | "point") {
    useStore.getState().setRegistry(registryOf(POINT_SUBJECT), UNSTORED);
    useStore.setState((s) => ({ gui: { ...s.gui, mode, active_subject: POINT_SUBJECT } }));
  }

  it("a box is unlabeled at rest and under the cursor, labeled while focused", async () => {
    setupSubject("box");
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    act(() =>
      useStore
        .getState()
        .add("boxes", { x1: 10, y1: 10, x2: 50, y2: 50, subject: POINT_SUBJECT, attributes: {} }),
    );

    expect(labelsNamed(POINT_SUBJECT)).toHaveLength(0);

    fireEvent.mouseMove(stage(), { clientX: 30, clientY: 30 });
    await frame();
    expect(labelsNamed(POINT_SUBJECT)).toHaveLength(0);

    clickCanvas(30, 30); // a click inside focuses
    await flush();
    expect(labelsNamed(POINT_SUBJECT).length).toBeGreaterThan(0);
  });

  it("a polygon is unlabeled at rest and under the cursor, labeled while focused", async () => {
    setupSubject("polygon");
    const rings: [number, number][][] = [
      [
        [100, 100],
        [300, 100],
        [300, 300],
        [100, 300],
      ],
    ];
    const shape = servedAnnotation({ subject: POINT_SUBJECT, rings, index: 0 });
    loadSpy.mockImplementation((imagePath) => Promise.resolve(loadHolding(imagePath, [shape])));
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    expect(labelsNamed(POINT_SUBJECT)).toHaveLength(0);

    fireEvent.mouseMove(stage(), { clientX: 200, clientY: 200 });
    await frame();
    expect(labelsNamed(POINT_SUBJECT)).toHaveLength(0);

    fireEvent.click(stage(), { clientX: 200, clientY: 200 }); // click inside focuses
    await flush();
    expect(labelsNamed(POINT_SUBJECT).length).toBeGreaterThan(0);
  });

  it("a point is unlabeled at rest and under the cursor, labeled while focused", async () => {
    setupSubject("point");
    loadSpy.mockImplementation((imagePath) =>
      Promise.resolve(
        loadHolding(imagePath, [
          servedAnnotation({ subject: POINT_SUBJECT, point: [100, 100], index: 0 }),
        ]),
      ),
    );
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    expect(labelsNamed(POINT_SUBJECT)).toHaveLength(0);

    fireEvent.mouseMove(stage(), { clientX: 102, clientY: 101 });
    await frame();
    expect(labelsNamed(POINT_SUBJECT)).toHaveLength(0);

    fireEvent.mouseDown(stage(), { clientX: 100, clientY: 100, button: 0 }); // press focuses
    fireEvent.mouseUp(stage(), { clientX: 100, clientY: 100 });
    await flush();
    expect(labelsNamed(POINT_SUBJECT).length).toBeGreaterThan(0);
  });
});

describe("AnnotateTab canvas push names its project", () => {
  it("pushes nothing while the backend has no project open", async () => {
    const pushSpy = vi.spyOn(api.canvas, "pushState").mockResolvedValue(null);
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    useStore.setState({ openProject: null });

    act(() => notifyCanvasStateRequest());
    await flush();

    expect(pushSpy).not.toHaveBeenCalled();
  });

  it("pushes carrying the open project's id", async () => {
    const pushSpy = vi.spyOn(api.canvas, "pushState").mockResolvedValue(null);
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();

    act(() => notifyCanvasStateRequest());
    await flush();

    expect(pushSpy).toHaveBeenCalled();
    expect(pushSpy.mock.calls[0][0].project_id).toBe(TEST_PROJECT.id);
  });
});

/** The selected bucket of one undecided proposal, over a document holding nothing. */
function withBucket() {
  changeSelection({ bucket: ANNOTATE_ANSWERS.buckets.single });
  return vi.spyOn(api.annotate, "proposals").mockResolvedValue(ANNOTATE_ANSWERS.single_proposals);
}

async function mountTab() {
  render(<AnnotateTab />);
  await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
  await flush();
}

const dottedRects = () =>
  screen.queryAllByTestId("k-rect").filter((r) => r.getAttribute("data-dash") === "true");

describe("AnnotateTab completion marks", () => {
  it("marks the subject through the save door and shows the state the answered document derives", async () => {
    await mountTab();
    saveSpy.mockResolvedValueOnce(LANDED.negative);

    fireEvent.click(screen.getByText("toolbar-complete"));
    await flush();

    expect(saveSpy.mock.calls[0][0]).toMatchObject({
      gestures: { complete: { [SUBJECT]: true }, rect: null, proposals_hidden: false },
    });
    await waitFor(() =>
      expect(screen.getByTestId("toolbar")).toHaveAttribute(
        "data-subject-state",
        LANDED.negative.document.completion[SUBJECT],
      ),
    );
  });

  it("records on the mark that proposals were hidden while it was made", async () => {
    withBucket();
    await mountTab();

    toggleProposals();
    await flush();
    fireEvent.click(screen.getByText("toolbar-complete"));
    await flush();

    expect(saveSpy.mock.calls[0][0].gestures.proposals_hidden).toBe(true);
  });

  it("records on the mark that proposals were hidden while a staged set is served and none drawn", async () => {
    vi.spyOn(api.annotate, "stagings").mockResolvedValue(ANNOTATE_ANSWERS.stagings);
    const proposalsSpy = vi
      .spyOn(api.annotate, "proposals")
      .mockResolvedValue(ANNOTATE_ANSWERS.staged_proposals);
    await mountTab();
    await waitFor(() => expect(proposalsSpy).toHaveBeenCalled());
    await flush();
    expect(useStore.getState().gui.dataset?.bucket).toBeNull();

    fireEvent.click(screen.getByText("toolbar-complete"));
    await flush();

    expect(saveSpy.mock.calls[0][0].gestures.proposals_hidden).toBe(true);
  });
});

describe("AnnotateTab proposals", () => {
  it("shows the bucket's undecided proposals and requests none while they are hidden", async () => {
    const proposalsSpy = withBucket();
    await mountTab();
    await waitFor(() => expect(dottedRects()).toHaveLength(1));
    expect(proposalsSpy).toHaveBeenCalledWith(IMG1, ANNOTATE_ANSWERS.buckets.single);

    toggleProposals();
    await flush();
    expect(dottedRects()).toHaveLength(0);
    act(() => {
      changeSelection({});
    });
    await flush();
    expect(proposalsSpy).toHaveBeenCalledTimes(1);
  });

  it.each([
    ["a", "accepted"],
    ["r", "rejected"],
  ] as const)(
    "%s adjudicates the selected proposal through the save door and adopts its answer",
    async (key, verdict) => {
      withBucket();
      await mountTab();
      await waitFor(() => expect(dottedRects()).toHaveLength(1));

      fireEvent.keyDown(window, { key });
      await flush();

      expect(saveSpy.mock.calls[0][0]).toMatchObject({
        gestures: {
          decide: { bucket: ANNOTATE_ANSWERS.buckets.single, verdicts: { 0: verdict } },
        },
      });
      expect(loadSpy).toHaveBeenCalledTimes(1);
    },
  );
});

describe("AnnotateTab pointer moves", () => {
  const stageNow = () => screen.getByTestId("canvas-stage");

  it("re-renders no toolbar for a pointer that draws, drags and drafts nothing", async () => {
    await mountTab();
    const before = renders.toolbar;

    for (const x of [100, 120, 140, 160]) {
      fireEvent.mouseMove(stageNow(), { clientX: x, clientY: 80 });
      await nextFrame();
    }

    expect(renders.toolbar).toBe(before);
  });

  it("leaves the proposals as drawn while a box is dragged", async () => {
    withBucket();
    await mountTab();
    await waitFor(() => expect(dottedRects()).toHaveLength(1));
    act(addBox); // {x1:10, y1:10, x2:50, y2:50}
    fireEvent.mouseDown(stageNow(), { clientX: 30, clientY: 30, button: 0 });
    fireEvent.mouseUp(stageNow(), { clientX: 30, clientY: 30 });
    await flush();
    expect(useStore.getState().canvas.focus).toEqual({ kind: "box", index: 0 });
    fireEvent.mouseDown(stageNow(), { clientX: 50, clientY: 50, button: 0 });
    const before = renders.dottedRect;

    for (const at of [60, 70, 80]) {
      fireEvent.mouseMove(stageNow(), { clientX: at, clientY: at });
      await nextFrame();
    }

    expect(useStore.getState().canvas.boxes[0]).toMatchObject({ x2: 80, y2: 80 });
    expect(renders.dottedRect).toBe(before);
  });

  it("draws the polygon in progress to the pointer", async () => {
    await renderPolygonCanvas([]);
    fireEvent.click(stageNow(), { clientX: 100, clientY: 100 });
    fireEvent.mouseMove(stageNow(), { clientX: 150, clientY: 160 });
    await nextFrame();

    expect(
      screen.getAllByTestId("k-line").map((line) => line.getAttribute("data-points")),
    ).toContain("100,100,150,160");
  });

  it("rings the vertex under a pointer that moved before polygon mode began", async () => {
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    act(() => {
      useStore.getState().setSnap(true);
      seedPolygons([POLY_B]);
    });
    const rings = () => screen.queryAllByTestId("k-circle").length;
    fireEvent.mouseMove(stageNow(), { clientX: 305, clientY: 302 });
    await nextFrame();
    const before = rings();

    act(() => useStore.getState().setMode("polygon"));

    expect(rings()).toBe(before + 1);
  });
});

describe("AnnotateTab review symbology", () => {
  // The review bucket's proposals: one accepted and one undecided each pairing with a box, and two
  // undecided pairing with nothing, one scored below the rest; it validates no operating point.
  const BUCKET = ANNOTATE_ANSWERS.buckets.review;
  const served = () => ANNOTATE_ANSWERS.review_proposals;
  const boxes = () => LOADED.review.boxes;
  // What the review's items count, read off the produced document and proposals: its shapes,
  // each with the proposal paired with it, and every undecided proposal no shape pairs with.
  const SHAPES = ANNOTATE_ANSWERS.review.annotations.length;
  const UNDECIDED = served().proposals.filter((p) => p.decision === null);
  const LOOSE = UNDECIDED.filter((p) => p.paired === null);
  // The unpaired proposal scored below the rest, which the review path reaches fourth, as the
  // strip names it.
  const [unpaired] = [...LOOSE].sort((a, b) => (a.score ?? 0) - (b.score ?? 0));
  const UNPAIRED_PROPOSAL = proposalLabel(unpaired, true)!;
  const PAIRED = new Set(
    served()
      .proposals.map((p) => p.paired)
      .filter((i) => i !== null),
  );
  const PAIRED_SHAPES = PAIRED.size;
  const [UNDECIDED_PAIRED] = UNDECIDED.filter((p) => p.paired !== null);
  const atLeast = (floor: number) => (p: { score: number | null }) => (p.score ?? 0) >= floor;
  const scoped = (all: number, unreviewed: number) => [
    `all (${all})`,
    `unreviewed (${unreviewed})`,
    "flagged (0)",
  ];
  const strokes = () => screen.getAllByTestId("k-rect").map((r) => r.getAttribute("data-stroke"));
  const position = () => screen.getByRole("textbox", { name: "Item position" });
  const scopes = () =>
    Array.from(
      screen.getByRole("combobox", { name: "Review" }).querySelectorAll("option"),
      (o) => o.textContent,
    );
  const down = async () => {
    fireEvent.keyDown(window, { key: "ArrowDown" });
    await flush();
  };

  /** Mount over the review document, flagged on its first box when `flagged`, its bucket's
   *  proposals served. */
  async function mountReviewing(flagged = false) {
    const loaded = flagged ? LOADED.review_flagged : LOADED.review;
    loadSpy.mockImplementation(() => Promise.resolve(loaded));
    changeSelection({ bucket: BUCKET });
    const proposalsSpy = vi.spyOn(api.annotate, "proposals").mockResolvedValue(served());
    await mountTab();
    await waitFor(() => expect(proposalsSpy).toHaveBeenCalled());
    await flush();
    return proposalsSpy;
  }

  it("outline color says match type while proposals are shown and subject otherwise", async () => {
    await mountReviewing();
    // The undecided proposals draw first, the unpaired then the paired, then each annotation's
    // box in its order, matched where a proposal pairs with it.
    expect(strokes()).toEqual([
      ...LOOSE.map(() => MATCH_COLORS.proposal_only),
      ...UNDECIDED.filter((p) => p.paired !== null).map(() => MATCH_COLORS.matched),
      ...ANNOTATE_ANSWERS.review.annotations.map((a) =>
        PAIRED.has(a.index) ? MATCH_COLORS.matched : MATCH_COLORS.annotation_only,
      ),
    ]);

    toggleProposals();
    await flush();
    expect(strokes()).toEqual(Array(SHAPES).fill(subjectColor(SUBJECT)));
  });

  it("the confidence floor starts at the operating point and the person moves it", async () => {
    await mountReviewing();
    const floor = screen.getByRole("spinbutton", { name: "Confidence floor" });
    expect(served().operating_point.kind).toBe(CONF_REFUSED);
    expect(floor).toHaveValue(null);
    // The shapes and the unpaired proposals; a shape with its undecided paired proposal, and the
    // unpaired proposals, await a decision.
    expect(scopes()).toEqual(scoped(SHAPES + LOOSE.length, UNDECIDED.length));

    fireEvent.change(floor, { target: { value: "0.5" } });
    await flush();
    const held = UNDECIDED.filter(atLeast(0.5));
    expect(scopes()).toEqual(scoped(SHAPES + LOOSE.filter(atLeast(0.5)).length, held.length));
    expect(dottedRects()).toHaveLength(held.length);
  });

  it("a floor the person moved belongs to its bucket; another bucket starts at its own", async () => {
    await mountReviewing();
    const floor = () => screen.getByRole("spinbutton", { name: "Confidence floor" });
    fireEvent.change(floor(), { target: { value: "0.1" } });
    await flush();
    expect(floor()).toHaveValue(0.1);

    act(() => changeSelection({ bucket: ANNOTATE_ANSWERS.buckets.shaped }));
    await flush();
    expect(floor()).toHaveValue(null);
  });

  it("the match filter keeps one match type on the canvas and in the path", async () => {
    await mountReviewing();
    const filter = screen.getByRole("combobox", { name: "Show" });

    fireEvent.change(filter, { target: { value: "annotation_only" } });
    await flush();
    expect(scopes()).toEqual(scoped(SHAPES - PAIRED_SHAPES, 0));
    expect(dottedRects()).toHaveLength(0);

    fireEvent.change(filter, { target: { value: "proposal_only" } });
    await flush();
    expect(scopes()).toEqual(scoped(LOOSE.length, LOOSE.length));
    expect(dottedRects()).toHaveLength(LOOSE.length);
  });

  it("a match filter applies only while proposals are shown", async () => {
    await mountReviewing();
    fireEvent.change(screen.getByRole("combobox", { name: "Show" }), {
      target: { value: "annotation_only" },
    });
    await flush();
    expect(scopes()).toEqual(scoped(SHAPES - PAIRED_SHAPES, 0));

    toggleProposals();
    await flush();
    expect(scopes()).toEqual(scoped(SHAPES, 0));
  });

  it("the items span every shape, and the tool follows the focused item", async () => {
    await mountReviewing();
    await down();
    expect(position()).toHaveValue("1");
    expect(strokes()).toContain(FOCUS_HALO.color);

    act(() => useStore.getState().setMode("polygon"));
    await flush();
    // The path keeps every item whatever the tool; a tool change drops the focus as before.
    expect(scopes()).toEqual(scoped(SHAPES + LOOSE.length, UNDECIDED.length));
    expect(position()).toHaveValue("");

    await down();
    expect(position()).toHaveValue("1");
    expect(useStore.getState().gui.mode).toBe("box");

    const jump = position();
    fireEvent.focus(jump);
    fireEvent.change(jump, { target: { value: String(SHAPES + LOOSE.length) } });
    fireEvent.keyDown(jump, { key: "Enter" });
    await flush();
    expect(screen.getByText(`${SUBJECT} polygon`)).toBeInTheDocument();
    expect(useStore.getState().gui.mode).toBe("polygon");
  });

  it("focus is a halo under the item's own stroke, never a recolor", async () => {
    await mountReviewing();
    clickCanvas(30, 30);
    await flush();
    const rects = screen.getAllByTestId("k-rect");
    const halo = rects.find((r) => r.getAttribute("data-stroke") === FOCUS_HALO.color)!;
    expect(halo).toBeDefined();
    expect(Number(halo.getAttribute("data-opacity"))).toBe(FOCUS_HALO.opacity);
    // The focused box keeps its match color on its own stroke and its corner handles.
    expect(strokes()).toContain(MATCH_COLORS.matched);
    expect(strokes()).not.toContain("#00BFFF");
  });

  it("the down and up arrows step the nearest-neighbor path, set the subject and zoom", async () => {
    await mountReviewing();
    useStore.getState().setActiveSubject(null);
    const before = useStore.getState().gui.view;

    // The path starts nearest the top-left: box 0. Its subject becomes active and the view lands
    // on it (zoomed in past the fitted view).
    await down();
    expect(position()).toHaveValue("1");
    expect(screen.getByText(`${SUBJECT} box`)).toBeInTheDocument();
    expect(useStore.getState().gui.active_subject).toBe(SUBJECT);
    expect(useStore.getState().gui.view.scale).toBeGreaterThan(before.scale);

    await down();
    await down();
    expect(position()).toHaveValue("3");
    await down();
    expect(position()).toHaveValue("4");
    expect(screen.getByText(UNPAIRED_PROPOSAL)).toBeInTheDocument();

    fireEvent.keyDown(window, { key: "ArrowUp" });
    await flush();
    expect(position()).toHaveValue("3");
    // The left and right arrows still step images, never items.
    expect(useStore.getState().gui.dataset?.current_image_index).toBe(0);

    fireEvent.change(screen.getByRole("combobox", { name: "Review" }), {
      target: { value: "unreviewed" },
    });
    await flush();
    expect(screen.getByText(`/ ${UNDECIDED.length}`)).toBeInTheDocument();
  });

  it("a decides the focused matched annotation's own proposal", async () => {
    await mountReviewing();
    await down();
    await down();
    expect(position()).toHaveValue("2");

    fireEvent.keyDown(window, { key: "a" });
    await flush();
    expect(saveSpy.mock.calls[0][0]).toMatchObject({
      gestures: {
        decide: { bucket: BUCKET, verdicts: { [UNDECIDED_PAIRED.index]: "accepted" } },
      },
    });
  });

  it("a on a focused item decides it and steps to the next item in the order", async () => {
    await mountReviewing();
    saveSpy.mockResolvedValueOnce(LANDED.accept_paired);
    await down();
    await down();
    expect(position()).toHaveValue("2");

    fireEvent.keyDown(window, { key: "a" });
    await flush();
    await flush();
    expect(saveSpy).toHaveBeenCalledTimes(1);
    expect(position()).toHaveValue("3");
  });

  it("Accept all accepts every undecided proposal the canvas shows in one save", async () => {
    await mountReviewing();
    // No floor is in force, so the canvas draws every undecided proposal.
    expect(screen.getByRole("spinbutton", { name: "Confidence floor" })).toHaveValue(null);
    expect(dottedRects()).toHaveLength(UNDECIDED.length);

    fireEvent.click(screen.getByRole("button", { name: /^Accept all/ }));
    await flush();

    expect(saveSpy).toHaveBeenCalledTimes(1);
    expect(saveSpy.mock.calls[0][0].gestures.decide).toEqual({
      bucket: BUCKET,
      verdicts: Object.fromEntries(UNDECIDED.map((p) => [p.index, "accepted"])),
    });
  });

  it("Accept all accepts the drawn source's proposals alone, never a staged set's beside it", async () => {
    vi.spyOn(api.annotate, "stagings").mockResolvedValue(ANNOTATE_ANSWERS.stagings);
    const [staged] = ANNOTATE_ANSWERS.stagings.buckets;
    const proposalsSpy = await mountReviewing();
    proposalsSpy.mockImplementation((_, bucket) =>
      Promise.resolve(bucket === BUCKET ? served() : ANNOTATE_ANSWERS.staged_proposals),
    );
    act(() => useStore.getState().rereadProposals());
    await waitFor(() => expect(proposalsSpy).toHaveBeenCalledWith(IMG1, staged));
    await flush();

    fireEvent.click(screen.getByRole("button", { name: /^Accept all/ }));
    await flush();

    expect(saveSpy).toHaveBeenCalledTimes(1);
    expect(saveSpy.mock.calls[0][0].gestures.decide).toEqual({
      bucket: BUCKET,
      verdicts: Object.fromEntries(UNDECIDED.map((p) => [p.index, "accepted"])),
    });
  });

  it("keeps the chosen review source and the floor the person set when the photo changes", async () => {
    const proposalsSpy = await mountReviewing();
    const source = () => screen.getByRole("combobox", { name: "Review source" });
    const floor = () => screen.getByRole("spinbutton", { name: "Confidence floor" });
    const chosen = source().querySelector("option:checked")?.textContent;
    expect(chosen).toBeTruthy();
    fireEvent.change(floor(), { target: { value: "0.1" } });
    await flush();

    const second = loadHolding(IMG2, ANNOTATE_ANSWERS.review.annotations);
    loadSpy.mockImplementation((path) => Promise.resolve(path === IMG2 ? second : LOADED.review));
    act(() => changeSelection({ current_image_index: 1 }));
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(proposalsSpy).toHaveBeenCalledWith(IMG2, BUCKET));
    await flush();

    expect(useStore.getState().gui.dataset?.bucket).toBe(BUCKET);
    expect(source().querySelector("option:checked")?.textContent).toBe(chosen);
    expect(floor()).toHaveValue(0.1);
  });

  it("a with nothing focused decides the first unreviewed item and focuses nothing", async () => {
    await mountReviewing();
    expect(useStore.getState().canvas.focus).toBeNull();

    fireEvent.keyDown(window, { key: "a" });
    await flush();
    expect(saveSpy).toHaveBeenCalledTimes(1);
    expect(useStore.getState().canvas.focus).toBeNull();
  });

  it("e accepts the focused unpaired proposal so it can be corrected as an annotation", async () => {
    await mountReviewing();
    for (let i = 0; i < 4; i++) await down();
    expect(screen.getByText(UNPAIRED_PROPOSAL)).toBeInTheDocument();

    fireEvent.keyDown(window, { key: "e" });
    await flush();
    expect(saveSpy.mock.calls[0][0]).toMatchObject({
      gestures: { decide: { bucket: BUCKET, verdicts: { [unpaired.index]: "accepted" } } },
    });
  });

  /** The focus of the shape a landed save says `proposal` resolved to, among the `kind` shapes of
   *  the document it wrote. */
  const resolvedFocus = (landed: LoadedSave, proposal: number, kind: "box" | "polygon") => ({
    kind,
    index: landed.document[kind === "box" ? "boxes" : "polygons"].findIndex(
      (shape) => shape.index === landed.accepted[proposal],
    ),
  });

  /** The tool document's box a tool wrote, and its position among the canvas's boxes. */
  const TOOL_REF = LOADED.tool_two.boxes.findIndex((b) => b.authorship === "tool");
  const TOOL_BOX = LOADED.tool_two.boxes[TOOL_REF];
  /** Click the middle of the box a tool wrote. */
  const pressToolBox = async () => {
    const { x1, y1, x2, y2 } = TOOL_BOX;
    clickCanvas((x1 + x2) / 2, (y1 + y2) / 2);
    await flush();
  };
  /** Mount over the tool's document with its own photograph in view, so its saves are adopted. */
  const mountToolDocument = async (change: SelectionChange = {}) => {
    openTestProject(selected({ subject: SUBJECT, ...change }, TOOL_SELECTION), {
      mode: "box",
      active_subject: SUBJECT,
    });
    loadSpy.mockImplementation(() => Promise.resolve(LOADED.tool_two));
    await mountTab();
  };

  it("a confirms a focused annotation no proposal pairs with when a tool left it unconfirmed", async () => {
    // The tool's document holds the review document's boxes, so the review's pairings stand.
    vi.spyOn(api.annotate, "proposals").mockResolvedValue(served());
    await mountToolDocument({ bucket: BUCKET });
    await flush();
    const { annotations, flags } = ANNOTATE_ANSWERS.tool_two;
    const unconfirmed = annotations.filter((a) => a.authorship === "tool");
    expect(scopes()).toEqual([
      `all (${annotations.length + LOOSE.length})`,
      `unreviewed (${UNDECIDED.length + unconfirmed.length})`,
      `flagged (${flags.length})`,
    ]);

    await pressToolBox();
    fireEvent.keyDown(window, { key: "a" });
    await flush();

    expect(saveSpy.mock.calls[0][0]).toMatchObject({
      gestures: { confirm: [TOOL_BOX.index] },
    });
    expect(saveSpy.mock.calls[0][0].gestures.decide).toBeNull();
  });

  it("a confirms an unconfirmed annotation with no bucket selected", async () => {
    await mountToolDocument();
    await flush();
    await pressToolBox();
    expect(screen.getByRole("button", { name: "Accept" })).not.toHaveAttribute("aria-disabled");
    expect(screen.getByRole("button", { name: "Reject" })).toHaveAttribute("aria-disabled", "true");

    fireEvent.keyDown(window, { key: "r" });
    await flush();
    expect(saveSpy).not.toHaveBeenCalled();

    fireEvent.keyDown(window, { key: "a" });
    await flush();
    expect(saveSpy.mock.calls[0][0]).toMatchObject({
      gestures: { confirm: [TOOL_BOX.index] },
    });
  });

  it("a reject on a focused annotation with no proposal never reaches another item's proposal", async () => {
    await mountReviewing();
    const unpairedBox = boxes().findIndex((b) => b.index === undefined || !PAIRED.has(b.index));
    expect(unpairedBox).not.toBe(-1);
    act(() => useStore.getState().setFocus({ kind: "box", index: unpairedBox }));
    await flush();
    fireEvent.keyDown(window, { key: "r" });
    await flush();
    expect(saveSpy).not.toHaveBeenCalled();
  });

  it("the pointer handlers act on the item the canvas draws handles on, a paired proposal's annotation", async () => {
    await mountReviewing();
    act(() =>
      useStore
        .getState()
        .setFocus({ kind: "proposal", index: UNDECIDED_PAIRED.index, bucket: BUCKET }),
    );
    await flush();
    expect(useStore.getState().canvas.undoStack).toHaveLength(0);

    const handle = boxes().find((b) => b.index === UNDECIDED_PAIRED.paired)!;
    fireEvent.mouseDown(screen.getByTestId("canvas-stage"), {
      clientX: handle.x1,
      clientY: handle.y1,
      button: 0,
    });
    // A press on a handle of the focused annotation picks it up, one undo snapshot per drag.
    expect(useStore.getState().canvas.undoStack).toHaveLength(1);
  });

  it("a gesture's answer is adopted whole: its document and the token that names it together", async () => {
    saveSpy.mockResolvedValueOnce(LANDED.confirmed);
    await mountToolDocument();
    await pressToolBox();
    fireEvent.keyDown(window, { key: "a" });
    await flush();

    expect(useStore.getState().canvas.boxes[TOOL_REF].authorship).toBe("tool_accepted");
    expect(loadSpy).toHaveBeenCalledTimes(1);
    addBox();
    pressSave();
    await flush();
    expect(saveSpy.mock.calls[1][0].base_mtime).toBe(LANDED.confirmed.document.base_mtime);
  });

  it("e on a proposal whose save the canvas did not adopt focuses no annotation", async () => {
    const [loose] = LOOSE;
    await mountReviewing();
    act(() =>
      useStore.getState().setFocus({ kind: "proposal", index: loose.index, bucket: BUCKET }),
    );
    saveSpy.mockRejectedValueOnce(await versionConflict());
    fireEvent.keyDown(window, { key: "e" });
    await flush();
    expect(useStore.getState().canvas.focus).toEqual({
      kind: "proposal",
      index: loose.index,
      bucket: BUCKET,
    });
  });

  it("e whose answer arrives after another image was selected focuses nothing there", async () => {
    const [loose] = LOOSE;
    await mountReviewing();
    act(() =>
      useStore.getState().setFocus({ kind: "proposal", index: loose.index, bucket: BUCKET }),
    );
    const answer = Promise.withResolvers<LoadedSave>();
    saveSpy.mockReturnValueOnce(answer.promise);
    fireEvent.keyDown(window, { key: "e" });
    await flush();

    loadSpy.mockImplementation(() => new Promise(() => {}));
    act(() => {
      changeSelection({ current_image_index: 1 });
    });
    await flush();
    await act(() => Promise.resolve(answer.resolve(LANDED.accept_unpaired)));

    expect(useStore.getState().canvas.focus).toBeNull();
  });

  it("e focuses the annotation the answer says the proposal resolved to, a new one", async () => {
    const proposal = acceptedProposal(LANDED.accept_unpaired);
    await mountReviewing();
    act(() => useStore.getState().setFocus({ kind: "proposal", index: proposal, bucket: BUCKET }));
    saveSpy.mockResolvedValueOnce(LANDED.accept_unpaired);
    fireEvent.keyDown(window, { key: "e" });
    await flush();
    expect(useStore.getState().canvas.focus).toEqual(
      resolvedFocus(LANDED.accept_unpaired, proposal, "box"),
    );
  });

  it("e focuses the annotation the answer says the proposal resolved to, one already drawn", async () => {
    const proposal = acceptedProposal(LANDED.accept_drawn);
    await mountReviewing();
    act(() => useStore.getState().setFocus({ kind: "proposal", index: proposal, bucket: BUCKET }));
    saveSpy.mockResolvedValueOnce(LANDED.accept_drawn);
    fireEvent.keyDown(window, { key: "e" });
    await flush();
    // The save drew a box over the proposal first, so the proposal resolved to that box.
    expect(useStore.getState().canvas.focus).toEqual(
      resolvedFocus(LANDED.accept_drawn, proposal, "box"),
    );
  });

  it("e's focus is cleared by a navigation that follows its adoption, and the next image keeps none", async () => {
    const proposal = acceptedProposal(LANDED.accept_unpaired);
    await mountReviewing();
    act(() => useStore.getState().setFocus({ kind: "proposal", index: proposal, bucket: BUCKET }));
    const answer = Promise.withResolvers<LoadedSave>();
    saveSpy.mockReturnValueOnce(answer.promise);
    fireEvent.keyDown(window, { key: "e" });
    await flush();
    let armed = true;
    const stop = useStore.subscribe((now, prev) => {
      if (!armed || now.canvas.boxes === prev.canvas.boxes) return;
      armed = false;
      queueMicrotask(() => {
        changeSelection({ current_image_index: 1 });
      });
    });
    loadSpy.mockImplementation((imagePath) =>
      Promise.resolve(
        loadHolding(imagePath, [servedAnnotation({ subject: "other", bbox: [10, 10, 50, 50] })]),
      ),
    );
    await act(() => Promise.resolve(answer.resolve(LANDED.accept_unpaired)));
    stop();
    await waitFor(() => expect(useStore.getState().canvas.boxes[0]?.subject).toBe("other"));
    expect(useStore.getState().canvas.focus).toBeNull();
  });

  it("e sets the tool from the tool in use when the answer lands, not when e was pressed", async () => {
    const proposal = acceptedProposal(LANDED.accept_unpaired);
    await mountReviewing();
    act(() => useStore.getState().setFocus({ kind: "proposal", index: proposal, bucket: BUCKET }));
    const answer = Promise.withResolvers<LoadedSave>();
    saveSpy.mockReturnValueOnce(answer.promise);
    fireEvent.keyDown(window, { key: "e" });
    await flush();
    act(() => useStore.getState().setMode("polygon"));
    await act(() => Promise.resolve(answer.resolve(LANDED.accept_unpaired)));
    expect(useStore.getState().gui.mode).toBe("box");
    expect(useStore.getState().canvas.focus).toEqual(
      resolvedFocus(LANDED.accept_unpaired, proposal, "box"),
    );
  });

  it("e focuses a polygon the proposal resolved to, switching to its tool", async () => {
    const shaped = ANNOTATE_ANSWERS.buckets.shaped;
    const accepted = acceptedProposal(LANDED.accept_polygon);
    const polygon = ANNOTATE_ANSWERS.shaped_proposals.proposals.find((p) => p.index === accepted);
    if (polygon === undefined) throw new Error("the shaped bucket served no accepted proposal");
    // The second bucket's proposals were served over the document the unpaired acceptance wrote.
    loadSpy.mockImplementation(() => Promise.resolve(LANDED.accept_unpaired.document));
    changeSelection({ bucket: shaped });
    vi.spyOn(api.annotate, "proposals").mockResolvedValue(ANNOTATE_ANSWERS.shaped_proposals);
    await mountTab();
    await flush();
    act(() =>
      useStore.getState().setFocus({ kind: "proposal", index: polygon.index, bucket: shaped }),
    );
    saveSpy.mockResolvedValueOnce(LANDED.accept_polygon);
    fireEvent.keyDown(window, { key: "e" });
    await flush();
    expect(useStore.getState().gui.mode).toBe("polygon");
    expect(useStore.getState().canvas.focus).toEqual(
      resolvedFocus(LANDED.accept_polygon, polygon.index, "polygon"),
    );
  });

  describe("an adopted save, ordinary or gesture", () => {
    const editedToolBox = async () => {
      await mountToolDocument();
      act(() => useStore.getState().update("boxes", TOOL_REF, { ...TOOL_BOX, x2: 541 }));
      expect(useStore.getState().canvas.undoStack).toHaveLength(1);
    };

    it("gives the canvas the answer's authorship and drops the undo history", async () => {
      await editedToolBox();
      saveSpy.mockResolvedValueOnce(LANDED.person_boxes);
      pressSave();
      await flush();
      const { canvas } = useStore.getState();
      expect(canvas.boxes[TOOL_REF].authorship).toBe("person");
      expect([canvas.dirty, canvas.undoStack.length]).toEqual([false, 0]);
    });

    it("does the same for a gesture's answer", async () => {
      await editedToolBox();
      await pressToolBox();
      saveSpy.mockResolvedValueOnce(LANDED.confirmed);
      fireEvent.keyDown(window, { key: "a" });
      await flush();
      const { canvas } = useStore.getState();
      expect(canvas.boxes[TOOL_REF].authorship).toBe("tool_accepted");
      expect([canvas.dirty, canvas.undoStack.length]).toEqual([false, 0]);
    });

    it("serves the bucket's proposals again, dropping the pairings the old document gave", async () => {
      const proposalsSpy = await mountReviewing();
      act(() => useStore.getState().update("boxes", 0, { ...boxes()[0], x2: 51 }));
      saveSpy.mockResolvedValueOnce(LANDED.review_saved);
      pressSave();
      await flush();
      expect(proposalsSpy).toHaveBeenCalledTimes(2);
    });

    it("serves the bucket's proposals again once Reload loads the document anew", async () => {
      const proposalsSpy = await mountReviewing();
      act(() => useStore.getState().update("boxes", 0, { ...boxes()[0], x2: 51 }));
      saveSpy.mockRejectedValueOnce(await versionConflict());
      pressSave();
      await flush();
      expect(proposalsSpy).toHaveBeenCalledTimes(1);

      fireEvent.click(screen.getByRole("button", { name: "Reload" }));
      await flush();

      expect(proposalsSpy).toHaveBeenCalledTimes(2);
    });

    it("serves no proposals again for an answer adopted while another image is in view", async () => {
      const [loose] = LOOSE;
      const proposalsSpy = await mountReviewing();
      act(() =>
        useStore.getState().setFocus({ kind: "proposal", index: loose.index, bucket: BUCKET }),
      );
      const answer = Promise.withResolvers<LoadedSave>();
      saveSpy.mockReturnValueOnce(answer.promise);
      fireEvent.keyDown(window, { key: "e" });
      await flush();
      loadSpy.mockImplementation(() => new Promise(() => {}));
      act(() => {
        changeSelection({ current_image_index: 1 });
      });
      await flush();
      const reads = proposalsSpy.mock.calls.length;

      await act(() => Promise.resolve(answer.resolve(LANDED.accept_unpaired)));

      expect(proposalsSpy).toHaveBeenCalledTimes(reads);
    });

    it("refuses an edit made while it is in flight, then adopts the answer whole", async () => {
      await editedToolBox();
      const answer = Promise.withResolvers<LoadedSave>();
      saveSpy.mockReturnValueOnce(answer.promise);
      pressSave();
      await flush();
      expect(useStore.getState().canvas.saving).not.toBeNull();

      act(() => useStore.getState().add("boxes", { ...boxes()[0], index: undefined }));
      await pressToolBox();
      const rectsBefore = screen.getAllByTestId("k-rect").length;
      fireEvent.mouseDown(screen.getByTestId("canvas-stage"), {
        clientX: 100,
        clientY: 100,
        button: 0,
      });
      await flush();
      expect(screen.getAllByTestId("k-rect")).toHaveLength(rectsBefore);
      expect(useStore.getState().canvas.boxes).toHaveLength(LOADED.tool_two.boxes.length);
      expect(useStore.getState().canvas.focus).toBeNull();

      await act(() => Promise.resolve(answer.resolve(LANDED.person_boxes)));
      const { canvas } = useStore.getState();
      expect(canvas.saving).toBeNull();
      expect(canvas.boxes[TOOL_REF].authorship).toBe("person");
      expect(canvas.dirty).toBe(false);
    });

    it("cancels a box being drawn when it starts, and counts no box it did not take", async () => {
      await editedToolBox();
      const baseline = () => useStore.getState().sessionTracking.annotationsAddedDelta;
      const added = baseline();
      const rectsBefore = screen.getAllByTestId("k-rect").length;
      const stage = screen.getByTestId("canvas-stage");
      fireEvent.mouseDown(stage, { clientX: 100, clientY: 100, button: 0 });
      fireEvent.mouseMove(stage, { clientX: 200, clientY: 200 });
      await act(async () => void (await new Promise((r) => setTimeout(r, 25))));
      expect(screen.getAllByTestId("k-rect").length).toBe(rectsBefore + 1);

      saveSpy.mockImplementationOnce(() => new Promise<LoadedSave>(() => {}));
      pressSave();
      await flush();
      expect(screen.getAllByTestId("k-rect")).toHaveLength(rectsBefore);
      fireEvent.mouseUp(stage, { clientX: 200, clientY: 200 });
      await flush();
      expect(useStore.getState().canvas.boxes).toHaveLength(LOADED.tool_two.boxes.length);
      expect(baseline()).toBe(added);
    });

    it("proposals are dropped when the answer is adopted, before they are served again", async () => {
      const proposalsSpy = await mountReviewing();
      expect(strokes()).toContain(MATCH_COLORS.proposal_only);
      act(() => useStore.getState().update("boxes", 0, { ...boxes()[0], x2: 51 }));
      proposalsSpy.mockImplementation(() => new Promise(() => {}));
      saveSpy.mockResolvedValueOnce(LANDED.review_saved);
      pressSave();
      await flush();
      expect(strokes()).not.toContain(MATCH_COLORS.proposal_only);
    });
  });

  describe("the agent's mirror and the canvas", () => {
    /** One item as either side states it: its kind, stroke, whether it draws dashed, whether the
     *  focus halo is under it, and its label. */
    interface Mark {
      kind: string;
      stroke: string | null;
      dashed: boolean;
      halo: boolean;
      label: string | null;
    }

    /** The items the mocked canvas draws, in draw order: each Konva node folded into the item it
     *  belongs to (a halo into the item it sits under, a point's four ticks and core into one
     *  point, the polygon in progress's line and vertex dots into one polyline, a label's two
     *  copies into one label), the corner handles and vertex dots dropped. A node that fits no
     *  item is refused. */
    const drawnMarks = (): Mark[] => {
      const marks: Mark[] = [];
      let halo = false;
      const nodes = Array.from(
        screen.getByTestId("canvas-stage").querySelectorAll<HTMLElement>('[data-testid^="k-"]'),
      );
      for (let i = 0; i < nodes.length; i++) {
        const { testid, stroke, fill, dash, closed, text } = nodes[i].dataset;
        const item = (kind: string, color: string | undefined, dashed: boolean) => {
          marks.push({ kind, stroke: color ?? null, dashed, halo, label: null });
          halo = false;
        };
        if (testid === "k-rect") {
          if (fill) continue;
          if (stroke === FOCUS_HALO.color) halo = true;
          else item("box", stroke, !!dash);
        } else if (testid === "k-line" && closed) {
          if (stroke === FOCUS_HALO.color) halo = true;
          else item("polygon", stroke, !!dash);
        } else if (testid === "k-line") {
          const ticks = nodes.slice(i, i + 4);
          const isPoint =
            ticks.length === 4 &&
            ticks.every((t) => t.dataset.testid === "k-line" && !t.dataset.closed) &&
            nodes[i + 4]?.dataset.testid === "k-circle";
          if (isPoint) {
            item("point", stroke, !!dash);
            i += 4;
          } else {
            // The polygon in progress: one open line, then a dot on each vertex laid.
            item("polyline", stroke, !!dash);
            while (nodes[i + 1]?.dataset.testid === "k-circle") i++;
          }
        } else if (testid === "k-circle") {
          if (!fill) halo = true;
        } else if (testid === "k-text") {
          const labeled = nodes[++i].dataset;
          if (labeled.text === FLAG_MARK.glyph && labeled.fill === FLAG_MARK.color) {
            item("point", FLAG_MARK.color, false);
            marks[marks.length - 1].label = FLAG_MARK.glyph;
          } else if (marks.length > 0) {
            marks[marks.length - 1].label = labeled.text ?? null;
          } else {
            throw new Error(`the canvas draws the label ${text} over nothing`);
          }
        } else {
          throw new Error(`the canvas draws a ${testid} this reading does not place`);
        }
      }
      return marks;
    };

    /** The items the last full push states, in its order; a flag's label is its glyph on the
     *  canvas and the glyph with its comment in the mirror, so a flag is read by its glyph, and
     *  the mirror names a polyline ("drawing", "cut") where the canvas draws no label. */
    const pushedMarks = (pushed: ReturnType<typeof canvasPushes>): Mark[] =>
      pushed.map((s) => ({
        kind: s.kind,
        stroke: s.color,
        dashed: !!s.dash,
        halo: !!s.halo,
        label:
          s.kind === "polyline"
            ? null
            : s.tag === "flag" && s.label?.startsWith(`${FLAG_MARK.glyph} `)
              ? FLAG_MARK.glyph
              : (s.label ?? null),
      }));

    let pushSpy: MockInstance<typeof api.canvas.pushState>;
    const canvasPushes = () => pushSpy.mock.calls.at(-1)?.[0].shapes ?? [];

    /** Mount over the flagged review document with its bucket as the review source beside a
     *  staged set of polygon proposals that is not drawn, its first box focused. */
    async function mountWithBoth() {
      pushSpy = vi.spyOn(api.canvas, "pushState").mockResolvedValue(null);
      loadSpy.mockImplementation(() => Promise.resolve(LOADED.review_flagged));
      changeSelection({ bucket: BUCKET });
      vi.spyOn(api.annotate, "stagings").mockResolvedValue(ANNOTATE_ANSWERS.stagings);
      const proposalsSpy = vi
        .spyOn(api.annotate, "proposals")
        .mockImplementation((_, bucket) =>
          Promise.resolve(bucket === BUCKET ? served() : ANNOTATE_ANSWERS.staged_proposals),
        );
      await mountTab();
      await waitFor(() => expect(proposalsSpy).toHaveBeenCalledTimes(2));
      await flush();
      act(() => useStore.getState().setFocus({ kind: "box", index: 0 }));
      await flush();
    }

    const hold = () =>
      act(() => {
        const { setPrompt, addPromptPoint, addPromptBox, setFoundBoxes } = useStore.getState();
        setPrompt(true);
        addPromptPoint([120, 130]);
        addPromptBox([200, 200, 260, 280]);
        setFoundBoxes([[400, 400, 440, 450]]);
      });
    const labelsOff = () => act(() => useStore.getState().setLayers({ hiddenSubjects: [SUBJECT] }));

    const dotted = (marks: Mark[], kind: string) =>
      marks.filter((m) => m.dashed && m.kind === kind);
    const HELD = { stroke: subjectColor(SUBJECT), dashed: true, halo: false, label: null };
    const held = [
      { kind: "point", ...HELD },
      { kind: "box", ...HELD },
      { kind: "box", ...HELD },
    ];

    // Each case names the state it sets and what the canvas then holds, so a state that drew
    // nothing could not pass for agreement.
    const CASES: [string, () => void | Promise<void>, (drawn: Mark[]) => void][] = [
      [
        "every layer shown",
        () => {},
        (drawn) => {
          expect(dotted(drawn, "polygon")).toHaveLength(0);
          expect(dotted(drawn, "box").length).toBeGreaterThan(0);
          expect(drawn.some((m) => !m.dashed && m.kind === "box")).toBe(true);
          expect(drawn.some((m) => m.stroke === FLAG_MARK.color)).toBe(true);
        },
      ],
      [
        "the subject hidden",
        labelsOff,
        (drawn) => {
          expect(dotted(drawn, "box").length).toBeGreaterThan(0);
          expect(drawn.some((m) => !m.dashed && m.stroke !== FLAG_MARK.color)).toBe(false);
          expect(drawn.some((m) => m.stroke === FLAG_MARK.color)).toBe(true);
        },
      ],
      [
        "the review source hidden",
        () => act(() => useStore.getState().setLayers({ source: false })),
        (drawn) => {
          expect(drawn.some((m) => m.dashed)).toBe(false);
          expect(drawn.some((m) => !m.dashed && m.kind === "box")).toBe(true);
        },
      ],
      [
        "the flags hidden",
        () => act(() => useStore.getState().setLayers({ flags: false })),
        (drawn) => {
          expect(drawn.some((m) => m.stroke === FLAG_MARK.color)).toBe(false);
          expect(dotted(drawn, "box").length).toBeGreaterThan(0);
        },
      ],
      [
        "a held prompt point and boxes",
        hold,
        (drawn) => expect(drawn.slice(-held.length)).toEqual(held),
      ],
      [
        "the subject hidden over a held prompt",
        () => {
          labelsOff();
          hold();
        },
        (drawn) => {
          expect(drawn.slice(-held.length)).toEqual(held);
          expect(drawn.some((m) => !m.dashed && m.stroke !== FLAG_MARK.color)).toBe(false);
        },
      ],
      [
        "the polygon tool",
        () => act(() => useStore.getState().setMode("polygon")),
        (drawn) => expect(drawn.some((m) => !m.dashed && m.kind === "polygon")).toBe(true),
      ],
      [
        "a laid polygon vertex beside a held prompt",
        () => {
          act(() => useStore.getState().setMode("polygon"));
          act(() => useStore.getState().setCurrentPolygon([[50, 50]]));
          hold();
        },
        (drawn) =>
          expect(drawn.slice(-held.length - 1)).toEqual([
            { kind: "polyline", ...HELD, label: null },
            ...held,
          ]),
      ],
      [
        "a box mid-drag beside a held prompt",
        async () => {
          hold();
          const stage = screen.getByTestId("canvas-stage");
          fireEvent.mouseDown(stage, { clientX: 100, clientY: 100, button: 0 });
          fireEvent.mouseMove(stage, { clientX: 200, clientY: 200 });
          await act(async () => void (await new Promise((r) => setTimeout(r, 25))));
        },
        (drawn) =>
          expect(drawn.slice(-held.length - 1)).toEqual([...held, { kind: "box", ...HELD }]),
      ],
    ];

    it.each(CASES)("state the same items in the same order under %s", async (_, apply, holds) => {
      await mountWithBoth();
      await apply();
      await flush();
      act(() => notifyCanvasStateRequest());
      await flush();

      const drawn = drawnMarks();
      holds(drawn);
      expect(pushedMarks(canvasPushes())).toEqual(drawn);
    });

    it("the mirror states the flag's place and comment beside the canvas's glyph", async () => {
      await mountWithBoth();
      act(() => notifyCanvasStateRequest());
      await flush();
      const [flag] = canvasPushes().filter((s) => s.tag === "flag");
      const [{ text, target }] = ANNOTATE_ANSWERS.review_flagged.flags.map((f) => f.request);
      const point = target && "point" in target ? target.point : undefined;
      expect(flag).toMatchObject({ points: [point], label: `${FLAG_MARK.glyph} ${text}` });
    });

    it("a prompt placed on a settled canvas is pushed without the agent asking", async () => {
      await mountWithBoth();
      act(() => notifyCanvasStateRequest());
      await flush();
      expect(canvasPushes().some((s) => s.tag === "held_prompt")).toBe(false);

      hold();
      await waitFor(
        () => expect(canvasPushes().filter((s) => s.tag === "held_prompt")).toHaveLength(3),
        { timeout: 3000 },
      );
    });
  });
});

describe("AnnotateTab flags", () => {
  /** Mount over `loaded`, a produced document holding one box, unflagged when omitted. */
  async function mountWith(loaded: LoadedLabels = LANDED.box.document) {
    loadSpy.mockImplementation(() => Promise.resolve(loaded));
    await mountTab();
  }
  const comment = () => screen.getByRole("textbox", { name: "New flag comment" });

  it("f flags the image as a whole when nothing is focused", async () => {
    await mountWith();
    fireEvent.keyDown(window, { key: "f" });
    await flush();
    expect(screen.getByRole("dialog", { name: "Flags on this image" })).toBeInTheDocument();

    fireEvent.change(comment(), { target: { value: "glare" } });
    fireEvent.keyDown(comment(), { key: "Enter" });
    await flush();
    expect(saveSpy.mock.calls[0][0].gestures.flag).toEqual([{ text: "glare", target: null }]);
    expect(comment()).toHaveValue("");
  });

  it("keeps what was typed after a flag was submitted, when that submission lands", async () => {
    await mountWith();
    fireEvent.keyDown(window, { key: "f" });
    await flush();
    const answer = Promise.withResolvers<LoadedSave>();
    saveSpy.mockReturnValueOnce(answer.promise);
    fireEvent.change(comment(), { target: { value: "first" } });
    fireEvent.keyDown(comment(), { key: "Enter" });
    await flush();
    fireEvent.change(comment(), { target: { value: "second, not submitted" } });
    await act(() => Promise.resolve(answer.resolve(LANDED.flag_raised)));
    expect(comment()).toHaveValue("second, not submitted");
  });

  it("keeps the typed comment when its save was not taken, and clears it once one is", async () => {
    await mountWith();
    fireEvent.keyDown(window, { key: "f" });
    await flush();
    fireEvent.change(comment(), { target: { value: "glare" } });
    saveSpy.mockRejectedValueOnce(await versionConflict());
    fireEvent.keyDown(comment(), { key: "Enter" });
    await flush();
    expect(comment()).toHaveValue("glare");

    fireEvent.keyDown(comment(), { key: "Enter" });
    await flush();
    expect(comment()).toHaveValue("");
  });

  it("flags the focused annotation at a place inside it, through the save door", async () => {
    const [{ x1, y1, x2, y2 }] = LANDED.box.document.boxes;
    await mountWith();
    fireEvent.keyDown(window, { key: "ArrowDown" });
    await flush();
    fireEvent.click(screen.getByRole("button", { name: /Flag/ }));
    expect(screen.getByRole("dialog", { name: `Flags on ${SUBJECT} box` })).toBeInTheDocument();

    fireEvent.change(comment(), { target: { value: "open or closed?" } });
    fireEvent.keyDown(comment(), { key: "Enter" });
    await flush();
    expect(saveSpy.mock.calls[0][0]).toMatchObject({
      image_path: IMG1,
      gestures: { flag: [{ text: "open or closed?", target: { subject: SUBJECT } }] },
    });
    const { target } = saveSpy.mock.calls[0][0].gestures.flag[0];
    if (target === null || !("point" in target)) throw new Error("the flag targets no point");
    const [px, py] = target.point;
    expect(px).toBeGreaterThanOrEqual(x1);
    expect(px).toBeLessThanOrEqual(x2);
    expect(py).toBeGreaterThanOrEqual(y1);
    expect(py).toBeLessThanOrEqual(y2);
    expect(loadSpy).toHaveBeenCalledTimes(1);
  });

  it("counts open flags, marks them on the canvas and steps to the flagged items", async () => {
    // Two flags removed with their boxes, one open and one resolved.
    await mountWith(LOADED.flags_mixed);
    const open = LOADED.flags_mixed.flags.filter((f) => f.resolution === null).length;
    expect(
      screen.getByRole("button", { name: new RegExp(`Flag \\(${open}\\)`) }),
    ).toBeInTheDocument();
    expect(
      screen
        .getAllByTestId("k-text")
        .filter((t) => t.getAttribute("data-text") === FLAG_MARK.glyph),
    ).not.toHaveLength(0);

    fireEvent.change(screen.getByRole("combobox", { name: "Review" }), {
      target: { value: "flagged" },
    });
    await flush();
    expect(screen.getByText(`/ ${open}`)).toBeInTheDocument();
  });

  it("resolves the focused item's flag with a reply, through the save door", async () => {
    await mountWith(LOADED.flagged);
    const [open] = LOADED.flagged.flags.filter((f) => f.resolution === null);
    const { text } = open.request;
    fireEvent.keyDown(window, { key: "ArrowDown" });
    await flush();
    fireEvent.keyDown(window, { key: "f" });
    await flush();
    expect(screen.getByText(text)).toBeInTheDocument();

    fireEvent.change(screen.getByRole("textbox", { name: `Reply to "${text}"` }), {
      target: { value: "open" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Resolve" }));
    await flush();
    expect(saveSpy.mock.calls[0][0].gestures?.resolve).toEqual({ [open.id]: "open" });
  });

  it("adopts the flags a plain save answers, so a removal's resolution shows at once", async () => {
    await mountWith(LOADED.flagged);
    saveSpy.mockResolvedValue(LANDED.flag_removed);
    act(() => useStore.getState().remove("boxes", 0));
    pressSave();
    await flush();
    expect(screen.getByRole("button", { name: /^.?Flag$/ })).toBeInTheDocument();
  });
});

describe("AnnotateTab engine prompt", () => {
  const stage = () => screen.getByTestId("canvas-stage");
  const STAGED = ANNOTATE_ANSWERS.staged;
  const BUCKET = STAGED.bucket;

  async function mountArmed(mode: "point" | "box") {
    useStore.setState((s) => ({ gui: { ...s.gui, mode } }));
    useStore.getState().setPrompt(true);
    const propose = vi.spyOn(api.annotate, "propose").mockResolvedValue(STAGED);
    const stagings = vi
      .spyOn(api.annotate, "stagings")
      .mockResolvedValue(ANNOTATE_ANSWERS.no_stagings);
    const proposals = vi
      .spyOn(api.annotate, "proposals")
      .mockResolvedValue(ANNOTATE_ANSWERS.staged_proposals);
    // The backend moves the selection's bucket to the source asked for, the rest staying.
    const select = vi.spyOn(api.dataset, "select").mockImplementation(({ bucket }) => {
      const held = useStore.getState().gui.dataset;
      if (!held) throw new Error("the store holds no selection to move");
      return Promise.resolve({
        selection: { ...held, bucket },
        annotations_present: true,
        predictions_present: false,
        label_problem: null,
      });
    });
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    return { propose, stagings, proposals, select };
  }

  it("armed, clicks in point mode hold point prompts and place no point until Propose sends them", async () => {
    const { propose } = await mountArmed("point");
    fireEvent.click(stage(), { clientX: 120, clientY: 340 });
    fireEvent.click(stage(), { clientX: 200, clientY: 100 });
    await flush();

    expect(propose).not.toHaveBeenCalled();
    expect(useStore.getState().annotateUi.pendingPrompts.points).toEqual([
      [120, 340],
      [200, 100],
    ]);
    expect(useStore.getState().canvas.points).toEqual([]);

    fireEvent.click(screen.getByRole("button", { name: "toolbar-propose" }));
    await flush();

    expect(propose).toHaveBeenCalledWith({
      image_path: IMG1,
      subject: SUBJECT,
      user: "grower",
      prompt: {
        points: [
          [120, 340],
          [200, 100],
        ],
        boxes: [],
      },
    });
    expect(useStore.getState().annotateUi.pendingPrompts).toEqual({
      points: [],
      boxes: [],
      found: [],
    });
  });

  it("armed, a box drawn in box mode is held as a prompt and adds no box", async () => {
    const { propose } = await mountArmed("box");
    fireEvent.mouseDown(stage(), { clientX: 10, clientY: 20, button: 0 });
    fireEvent.mouseUp(stage(), { clientX: 90, clientY: 80 });
    await flush();
    fireEvent.click(screen.getByRole("button", { name: "toolbar-propose" }));
    await flush();

    expect(propose).toHaveBeenCalledWith({
      image_path: IMG1,
      subject: SUBJECT,
      user: "grower",
      prompt: { points: [], boxes: [[10, 20, 90, 80]] },
    });
    expect(useStore.getState().canvas.boxes).toEqual([]);
  });

  it("armed, a click with no subject holds nothing and says so", async () => {
    const { propose } = await mountArmed("point");
    act(() => useStore.getState().setActiveSubject(null));
    fireEvent.click(stage(), { clientX: 120, clientY: 340 });
    await flush();

    expect(propose).not.toHaveBeenCalled();
    expect(useStore.getState().annotateUi.pendingPrompts.points).toEqual([]);
    expect(screen.getByTestId("entry-in-place")).toHaveTextContent("Choose a subject first.");
  });

  it("held prompts are dropped when the image changes", async () => {
    await mountArmed("point");
    fireEvent.click(stage(), { clientX: 120, clientY: 340 });
    act(() => {
      changeSelection({ current_image_index: 1 });
    });
    await flush();

    expect(useStore.getState().annotateUi.pendingPrompts.points).toEqual([]);
  });

  it("Find holds the detector's boxes as prompts, stages nothing, and a right-click drops one", async () => {
    const { propose } = await mountArmed("box");
    const find = vi.spyOn(api.annotate, "find").mockResolvedValue(ANNOTATE_ANSWERS.found);
    fireEvent.click(screen.getByRole("button", { name: "toolbar-phrase" }));
    await flush();

    expect(find).toHaveBeenCalledWith({
      image_path: IMG1,
      phrase: "open bud",
      user: "grower",
    });
    expect(propose).not.toHaveBeenCalled();
    const [dropped, kept] = ANNOTATE_ANSWERS.found.boxes;
    expect(useStore.getState().annotateUi.pendingPrompts.found).toEqual([dropped, kept]);
    // The held boxes are drawn on the canvas, so the find raises no message.
    expect(listed()).toEqual([]);

    fireEvent.contextMenu(stage(), { clientX: dropped[0] + 10, clientY: dropped[1] + 10 });
    await flush();

    expect(useStore.getState().annotateUi.pendingPrompts.found).toEqual([kept]);
    fireEvent.click(screen.getByRole("button", { name: "toolbar-propose" }));
    await flush();
    expect(propose).toHaveBeenCalledWith(
      expect.objectContaining({ prompt: { points: [], boxes: [kept] } }),
    );
  });

  it("a second Find replaces what the first found and keeps the boxes the person drew", async () => {
    const { propose } = await mountArmed("box");
    fireEvent.mouseDown(stage(), { clientX: 10, clientY: 20, button: 0 });
    fireEvent.mouseUp(stage(), { clientX: 90, clientY: 80 });
    await flush();
    const find = vi.spyOn(api.annotate, "find").mockResolvedValueOnce(ANNOTATE_ANSWERS.found);
    fireEvent.click(screen.getByRole("button", { name: "toolbar-phrase" }));
    await flush();
    find.mockResolvedValueOnce(ANNOTATE_ANSWERS.found_other);
    fireEvent.click(screen.getByRole("button", { name: "toolbar-phrase" }));
    await flush();

    expect(useStore.getState().annotateUi.pendingPrompts).toEqual({
      points: [],
      boxes: [[10, 20, 90, 80]],
      found: ANNOTATE_ANSWERS.found_other.boxes,
    });
    fireEvent.click(screen.getByRole("button", { name: "toolbar-propose" }));
    await flush();
    expect(propose).toHaveBeenCalledWith(
      expect.objectContaining({
        prompt: { points: [], boxes: [[10, 20, 90, 80], ...ANNOTATE_ANSWERS.found_other.boxes] },
      }),
    );
  });

  it("Find with nothing found says so and holds nothing", async () => {
    await mountArmed("box");
    vi.spyOn(api.annotate, "find").mockResolvedValue(ANNOTATE_ANSWERS.found_none);
    fireEvent.click(screen.getByRole("button", { name: "toolbar-phrase" }));
    await flush();

    expect(useStore.getState().annotateUi.pendingPrompts.found).toEqual([]);
    expect(listed()).toEqual([
      expect.objectContaining({
        kind: "notice",
        level: "info",
        sentence: 'Nothing found for "open bud".',
        context: { project: TEST_PROJECT.id, target: IMG1_NAME },
      }),
    ]);
  });

  it("draws the answered proposals as the review source under their shape's tool and focuses the first, raising no message", async () => {
    const { stagings, proposals } = await mountArmed("point");
    stagings.mockResolvedValue(ANNOTATE_ANSWERS.stagings);
    fireEvent.click(stage(), { clientX: 120, clientY: 340 });
    fireEvent.click(screen.getByRole("button", { name: "toolbar-propose" }));
    await flush();
    await flush();

    await waitFor(() => expect(proposals).toHaveBeenCalledWith(IMG1, BUCKET));
    await waitFor(() => expect(useStore.getState().gui.dataset?.bucket).toBe(BUCKET));
    expect(useStore.getState().annotateUi.layers.source).toBe(true);
    expect(listed()).toEqual([]);
    await waitFor(() =>
      expect(useStore.getState().canvas.focus).toEqual({
        kind: "proposal",
        index: 0,
        bucket: BUCKET,
      }),
    );
    // The engine staged each candidate's outline, so its proposals are polygons.
    expect(useStore.getState().gui.mode).toBe("polygon");
  });

  it("draws the chosen source's proposals alone beside a staged set, deciding them in their bucket", async () => {
    const { stagings, proposals } = await mountArmed("box");
    const selected = ANNOTATE_ANSWERS.buckets.single;
    changeSelection({ bucket: selected });
    stagings.mockResolvedValue(ANNOTATE_ANSWERS.stagings);
    proposals.mockImplementation((_image, bucket) =>
      Promise.resolve(
        bucket === BUCKET ? ANNOTATE_ANSWERS.staged_proposals : ANNOTATE_ANSWERS.single_proposals,
      ),
    );
    await waitFor(() => expect(proposals).toHaveBeenCalledWith(expect.any(String), BUCKET));
    await flush();

    // The chosen source's box proposal draws as a dotted box, and focus never reaches the staged set.
    expect(dottedRects()).toHaveLength(1);
    fireEvent.keyDown(window, { key: "ArrowDown" });
    await flush();
    expect(useStore.getState().canvas.focus).toEqual({
      kind: "proposal",
      index: 0,
      bucket: selected,
    });
    fireEvent.keyDown(window, { key: "a" });
    await flush();
    expect(saveSpy.mock.calls[0][0]).toMatchObject({
      gestures: { decide: { bucket: selected, verdicts: { 0: "accepted" } } },
    });
  });

  it("refuses a second send while one is in flight", async () => {
    const { propose } = await mountArmed("point");
    propose.mockReturnValue(new Promise(() => {}));
    fireEvent.click(stage(), { clientX: 120, clientY: 340 });
    fireEvent.click(screen.getByRole("button", { name: "toolbar-propose" }));
    await flush();
    fireEvent.click(stage(), { clientX: 200, clientY: 200 });
    fireEvent.click(screen.getByRole("button", { name: "toolbar-propose" }));
    await flush();

    expect(propose).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId("toolbar")).toHaveAttribute("data-proposing", "true");
  });

  it("an answer arriving after the person moved on serves nothing and names its bucket", async () => {
    const { propose, proposals } = await mountArmed("point");
    const answer = Promise.withResolvers<Awaited<ReturnType<typeof api.annotate.propose>>>();
    propose.mockReturnValue(answer.promise);
    fireEvent.click(stage(), { clientX: 120, clientY: 340 });
    fireEvent.click(screen.getByRole("button", { name: "toolbar-propose" }));
    await flush();
    act(() => {
      changeSelection({ current_image_index: 1 });
    });
    await flush();
    act(() => answer.resolve(STAGED));
    await flush();

    expect(useStore.getState().gui.dataset?.current_image_index).toBe(1);
    expect(proposals).not.toHaveBeenCalledWith(expect.any(String), BUCKET);
    expect(listed()).toEqual([
      expect.objectContaining({
        kind: "notice",
        level: "info",
        sentence: `${STAGED.proposal_count} proposals for ${IMG1_NAME}, staged under ${BUCKET}.`,
        context: { project: TEST_PROJECT.id, target: IMG1_NAME },
      }),
    ]);
  });

  it("a refused prompt is refused on the canvas, carrying the route's text", async () => {
    const { propose } = await mountArmed("point");
    const refusal = ANNOTATE_ANSWERS.engine_refusal;
    propose.mockRejectedValue(await thrown(refusal));
    fireEvent.click(stage(), { clientX: 120, clientY: 340 });
    fireEvent.click(screen.getByRole("button", { name: "toolbar-propose" }));
    await flush();

    expect(screen.getByTestId("entry-in-place")).toHaveTextContent(refusal.body.detail);
    expect(listed()).toEqual([expect.objectContaining({ kind: "failure", level: "error" })]);
  });

  it("a prompt the engine answers with nothing serves nothing and says so", async () => {
    const { propose, proposals } = await mountArmed("point");
    propose.mockResolvedValue(ANNOTATE_ANSWERS.nothing_proposed);
    fireEvent.click(stage(), { clientX: 120, clientY: 340 });
    fireEvent.click(screen.getByRole("button", { name: "toolbar-propose" }));
    await flush();

    expect(proposals).not.toHaveBeenCalled();
    expect(listed()).toEqual([
      expect.objectContaining({
        kind: "notice",
        level: "info",
        sentence: `No proposal for ${IMG1_NAME}.`,
        context: { project: TEST_PROJECT.id, target: IMG1_NAME },
      }),
    ]);
  });

  it("disarmed, a click in point mode places a point and sends no prompt", async () => {
    const { propose } = await mountArmed("point");
    act(() => useStore.getState().setPrompt(false));
    fireEvent.click(stage(), { clientX: 120, clientY: 340 });
    await flush();

    expect(propose).not.toHaveBeenCalled();
    expect(useStore.getState().canvas.points).toEqual([
      { x: 120, y: 340, subject: SUBJECT, attributes: {}, iscrowd: false },
    ]);
  });
});

describe("AnnotateTab refusals on the canvas, each kind on its own line", () => {
  const GESTURE = "Select a polygon to cut, then click two points on either side of it.";
  const RESIZED = "Box too small to keep; the resize was undone.";
  const PROMPT = "Could not propose: network down";
  const FIND = "Could not find: network down";
  const PROPOSALS = "Could not load proposals: network down";
  const stage = () => screen.getByTestId("canvas-stage");
  const propose = () => fireEvent.click(screen.getByRole("button", { name: "toolbar-propose" }));
  const find = () => fireEvent.click(screen.getByRole("button", { name: "toolbar-phrase" }));
  const rereadProposals = () => act(() => useStore.getState().rereadProposals());

  /** The sentence of each entry the canvas shows in place, in the order it shows them. */
  const standing = () =>
    onCanvas().map((entry) => entry.querySelector("p")?.firstChild?.textContent);

  /** Mount over the first image, its document holding `placed`. */
  async function mount(placed: ReturnType<typeof servedAnnotation>[] = []) {
    useStore.getState().setRegistry(registryOf(SUBJECT), UNSTORED);
    if (placed.length) {
      loadSpy.mockImplementation((imagePath) => Promise.resolve(loadHolding(imagePath, placed)));
    }
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
  }

  /** Drag a box out from (`x`, `y`) by `side` on each axis, in the tool in use. */
  async function dragBox(x: number, y: number, side: number) {
    fireEvent.mouseDown(stage(), { clientX: x, clientY: y, button: 0 });
    fireEvent.mouseMove(stage(), { clientX: x + side, clientY: y + side });
    await nextFrame();
    fireEvent.mouseUp(stage(), { clientX: x + side, clientY: y + side });
    await flush();
  }

  /** Refuse a cut started with no polygon selected, returning to the tool in use, disarmed. */
  async function refuseGesture() {
    const tool = useStore.getState().gui.mode;
    act(() => {
      useStore.getState().setMode("polygon");
      useStore.getState().setCut(true);
    });
    fireEvent.click(stage(), { clientX: 500, clientY: 500, button: 0 });
    await flush();
    act(() => {
      useStore.getState().setCut(false);
      useStore.getState().setMode(tool);
    });
  }

  /** Add a box, select it, and drag its bottom-right corner to (`to`, `to`), not released. */
  async function dragAddedCorner(to: number) {
    act(addBox); // {x1:10, y1:10, x2:50, y2:50}
    fireEvent.mouseDown(stage(), { clientX: 30, clientY: 30, button: 0 });
    fireEvent.mouseUp(stage(), { clientX: 30, clientY: 30 });
    await flush();
    fireEvent.mouseDown(stage(), { clientX: 50, clientY: 50, button: 0 });
    fireEvent.mouseMove(stage(), { clientX: to, clientY: to });
    await nextFrame();
  }

  /** Step to the image at `index`, once its load has been asked for `loads` times. */
  async function stepTo(index: number, loads: number) {
    act(() => changeSelection({ current_image_index: index }));
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(loads));
    await flush();
  }

  it("a failed proposals read leaves the canvas once a later read lands, and stays listed", async () => {
    const stagings = vi
      .spyOn(api.annotate, "stagings")
      .mockRejectedValue(new Error("network down"));
    await mount();
    expect(standing()).toEqual([PROPOSALS]);

    stagings.mockResolvedValue(ANNOTATE_ANSWERS.no_stagings);
    rereadProposals();
    await flush();

    expect(standing()).toEqual([]);
    expect(listed()).toEqual([expect.objectContaining({ sentence: PROPOSALS, key: undefined })]);
  });

  it("a resize undone by a save stays on the canvas once that save is adopted", async () => {
    const stagings = vi
      .spyOn(api.annotate, "stagings")
      .mockResolvedValue(ANNOTATE_ANSWERS.no_stagings);
    await mount();
    await dragAddedCorner(11);
    pressSave();
    // The adopted save reads the proposals again, and that read lands.
    await waitFor(() => expect(stagings).toHaveBeenCalledTimes(2));
    await flush();

    expect(standing()).toEqual([RESIZED]);
  });

  it("a failed proposals read stays on the canvas when a box is kept", async () => {
    vi.spyOn(api.annotate, "stagings").mockRejectedValue(new Error("network down"));
    await mount();
    await dragBox(100, 100, 60);

    expect(useStore.getState().canvas.boxes).toHaveLength(1);
    expect(standing()).toEqual([PROPOSALS]);
  });

  describe("a refused gesture as the notifications area lists it", () => {
    /** Mount over the first image beside the notifications area and refuse a gesture there. */
    async function mountAndRefuse() {
      useStore.getState().setRegistry(registryOf(SUBJECT), UNSTORED);
      render(
        <>
          <AnnotateTab />
          <NotificationsPane />
        </>,
      );
      await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
      await flush();
      await refuseGesture();
    }

    it("is listed as resolved once the next box is kept", async () => {
      await mountAndRefuse();
      expect(metaLine(areaEntrySaying(GESTURE))).not.toMatch(/resolved/);

      await dragBox(100, 100, 60);

      expect(metaLine(areaEntrySaying(GESTURE))).toMatch(/^Error, failure, .+, resolved$/);
    });

    it("is listed counted twice and no longer resolved once a gesture is refused after a box was kept", async () => {
      await mountAndRefuse();
      await dragBox(100, 100, 60);
      expect(metaLine(areaEntrySaying(GESTURE))).toMatch(/^Error, failure, .+, resolved$/);

      await refuseGesture();

      expect(useStore.getState().canvas.boxes).toHaveLength(1);
      expect(onCanvas()[0]).toHaveTextContent(GESTURE);
      expect(metaLine(areaEntrySaying(GESTURE))).toMatch(/^Error, failure, .+, 2 times$/);
    });

    it("is listed saying nothing of being resolved once the image changes", async () => {
      await mountAndRefuse();

      await stepTo(1, 2);

      expect(onCanvas()).toHaveLength(0);
      expect(metaLine(areaEntrySaying(GESTURE))).not.toMatch(/resolved/);
    });
  });

  describe("a refused gesture leaves the canvas, and stays listed, when a gesture is kept", () => {
    const expectGestureEnded = () => {
      expect(standing()).toEqual([]);
      expect(listed()).toEqual([expect.objectContaining({ sentence: GESTURE, key: undefined })]);
    };

    it("by a committed polygon", async () => {
      await renderPolygonCanvas();
      await refuseGesture();
      expect(standing()).toEqual([GESTURE]);

      fireEvent.click(stage(), { clientX: 600, clientY: 600 });
      fireEvent.click(stage(), { clientX: 700, clientY: 600 });
      fireEvent.click(stage(), { clientX: 700, clientY: 700 });
      fireEvent.doubleClick(stage(), { clientX: 700, clientY: 700 });
      await flush();
      expect(useStore.getState().canvas.polygons).toHaveLength(3);
      expectGestureEnded();
    });

    it("by a kept resize", async () => {
      await mount();
      await refuseGesture();
      expect(standing()).toEqual([GESTURE]);

      await dragAddedCorner(30);
      fireEvent.mouseUp(stage(), { clientX: 30, clientY: 30 });
      await flush();
      expect(useStore.getState().canvas.boxes[0]).toMatchObject({ x2: 30, y2: 30 });
      expectGestureEnded();
    });

    it("by a held prompt box", async () => {
      await mount();
      await refuseGesture();
      expect(standing()).toEqual([GESTURE]);

      act(() => useStore.getState().setPrompt(true));
      await dragBox(10, 20, 70);
      expect(useStore.getState().annotateUi.pendingPrompts.boxes).toEqual([[10, 20, 80, 90]]);
      expectGestureEnded();
    });

    it("by a held prompt point", async () => {
      await mount();
      await refuseGesture();
      expect(standing()).toEqual([GESTURE]);

      act(() => {
        useStore.getState().setMode("point");
        useStore.getState().setPrompt(true);
      });
      fireEvent.click(stage(), { clientX: 120, clientY: 340 });
      await flush();
      expect(useStore.getState().annotateUi.pendingPrompts.points).toEqual([[120, 340]]);
      expectGestureEnded();
    });

    it("by a point drag ended on release", async () => {
      await mount([servedAnnotation({ subject: SUBJECT, point: [400, 400], index: 0 })]);
      await refuseGesture();
      expect(standing()).toEqual([GESTURE]);

      act(() => useStore.getState().setMode("point"));
      fireEvent.mouseDown(stage(), { clientX: 400, clientY: 400, button: 0 });
      fireEvent.mouseMove(stage(), { clientX: 450, clientY: 450 });
      await nextFrame();
      fireEvent.mouseUp(stage(), { clientX: 450, clientY: 450 });
      await flush();
      expect(useStore.getState().canvas.points[0]).toMatchObject({ x: 450, y: 450 });
      expectGestureEnded();
    });

    it("by a vertex drag ended on release", async () => {
      await renderPolygonCanvas();
      await refuseGesture();
      expect(standing()).toEqual([GESTURE]);

      act(() => useStore.getState().setFocus({ kind: "polygon", index: 0 }));
      fireEvent.mouseDown(stage(), { clientX: 10, clientY: 10, button: 0 });
      fireEvent.mouseMove(stage(), { clientX: 20, clientY: 20 });
      await nextFrame();
      fireEvent.mouseUp(stage(), { clientX: 20, clientY: 20 });
      await flush();
      expect(useStore.getState().canvas.polygons[0].rings[0][0]).toEqual([20, 20]);
      expectGestureEnded();
    });
  });

  it("a refused prompt leaves the canvas once a prompt is answered, and stays listed", async () => {
    const proposeSpy = vi
      .spyOn(api.annotate, "propose")
      .mockRejectedValueOnce(new Error("network down"));
    await mount();
    act(() => useStore.getState().addPromptPoint([120, 340]));
    propose();
    await flush();
    expect(standing()).toEqual([PROMPT]);

    proposeSpy.mockResolvedValueOnce(ANNOTATE_ANSWERS.nothing_proposed);
    propose();
    await flush();

    expect(standing()).toEqual([]);
    expect(listed()).toContainEqual(expect.objectContaining({ sentence: PROMPT, key: undefined }));
  });

  it("a refused find leaves the canvas once a find is answered, and stays listed", async () => {
    const findSpy = vi.spyOn(api.annotate, "find").mockRejectedValueOnce(new Error("network down"));
    await mount();
    find();
    await flush();
    expect(standing()).toEqual([FIND]);

    findSpy.mockResolvedValueOnce(ANNOTATE_ANSWERS.found_none);
    find();
    await flush();

    expect(standing()).toEqual([]);
    expect(listed()).toContainEqual(expect.objectContaining({ sentence: FIND, key: undefined }));
  });

  describe("with a refused gesture, prompt, find and proposals read standing at once", () => {
    let proposeSpy: MockInstance<typeof api.annotate.propose>;
    let findSpy: MockInstance<typeof api.annotate.find>;
    let stagings: MockInstance<typeof api.annotate.stagings>;

    beforeEach(async () => {
      stagings = vi.spyOn(api.annotate, "stagings").mockRejectedValue(new Error("network down"));
      proposeSpy = vi.spyOn(api.annotate, "propose").mockRejectedValue(new Error("network down"));
      findSpy = vi.spyOn(api.annotate, "find").mockRejectedValue(new Error("network down"));
      await mount();
      act(() => useStore.getState().addPromptPoint([120, 340]));
      propose();
      await flush();
      find();
      await flush();
      await refuseGesture();
      expect(standing()).toEqual([GESTURE, PROMPT, FIND, PROPOSALS]);
    });

    it("another refused gesture and a kept one touch no other kind's", async () => {
      act(() => useStore.getState().setActiveSubject(null));
      fireEvent.mouseDown(stage(), { clientX: 300, clientY: 300, button: 0 });
      fireEvent.mouseUp(stage(), { clientX: 300, clientY: 300 });
      await flush();
      expect(standing()).toEqual(["Choose a subject first.", PROMPT, FIND, PROPOSALS]);

      act(() => useStore.getState().setActiveSubject(SUBJECT));
      await dragBox(100, 100, 60);
      expect(standing()).toEqual([PROMPT, FIND, PROPOSALS]);
    });

    it("another refused prompt and an answered one touch no other kind's", async () => {
      proposeSpy.mockRejectedValueOnce(new Error("engine down"));
      propose();
      await flush();
      expect(standing()).toEqual([GESTURE, "Could not propose: engine down", FIND, PROPOSALS]);

      proposeSpy.mockResolvedValueOnce(ANNOTATE_ANSWERS.nothing_proposed);
      propose();
      await flush();
      expect(standing()).toEqual([GESTURE, FIND, PROPOSALS]);
    });

    it("another refused find and an answered one touch no other kind's", async () => {
      findSpy.mockRejectedValueOnce(new Error("detector down"));
      find();
      await flush();
      expect(standing()).toEqual([GESTURE, PROMPT, "Could not find: detector down", PROPOSALS]);

      findSpy.mockResolvedValueOnce(ANNOTATE_ANSWERS.found_none);
      find();
      await flush();
      expect(standing()).toEqual([GESTURE, PROMPT, PROPOSALS]);
    });

    it("a landed proposals read and another failed one touch no other kind's", async () => {
      stagings.mockResolvedValue(ANNOTATE_ANSWERS.no_stagings);
      rereadProposals();
      await flush();
      expect(standing()).toEqual([GESTURE, PROMPT, FIND]);

      stagings.mockRejectedValue(new Error("disk busy"));
      rereadProposals();
      await flush();
      expect(standing()).toEqual([GESTURE, PROMPT, FIND, "Could not load proposals: disk busy"]);
    });

    /** Keep a box in the box tool, a gesture that succeeds. */
    async function keepBox() {
      act(() => useStore.getState().setMode("box"));
      await dragBox(600, 600, 60);
    }

    /** Lay `polygons` on the canvas in the polygon tool, the one at `focus` selected, cut armed. */
    function armCut(polygons: (typeof POLY_A)[], focus: number | null) {
      act(() => {
        useStore.getState().setMode("polygon");
        seedPolygons(polygons);
        if (focus !== null) useStore.getState().setFocus({ kind: "polygon", index: focus });
        useStore.getState().setCut(true);
      });
    }

    it("a Propose with no subject replaces the refused prompt alone", async () => {
      act(() => useStore.getState().setActiveSubject(null));
      propose();
      await flush();
      expect(standing()).toEqual([GESTURE, "Choose a subject first.", FIND, PROPOSALS]);
    });

    it("a Find with no subject replaces the refused find alone", async () => {
      act(() => useStore.getState().setActiveSubject(null));
      find();
      await flush();
      expect(standing()).toEqual([GESTURE, PROMPT, "Choose a subject first.", PROPOSALS]);
    });

    it("an undone resize replaces the refused gesture alone, and a kept box ends it alone", async () => {
      await dragAddedCorner(11);
      fireEvent.mouseUp(stage(), { clientX: 11, clientY: 11 });
      await flush();
      expect(standing()).toEqual([RESIZED, PROMPT, FIND, PROPOSALS]);

      await keepBox();
      expect(standing()).toEqual([PROMPT, FIND, PROPOSALS]);
    });

    it("a cut with no polygon selected replaces the refused gesture alone, and a kept box ends it alone", async () => {
      armCut([POLY_A, POLY_B], null);
      fireEvent.click(stage(), { clientX: 500, clientY: 500, button: 0 });
      expect(standing()).toEqual([
        expect.stringMatching(/^Select a polygon to cut/),
        PROMPT,
        FIND,
        PROPOSALS,
      ]);

      await keepBox();
      expect(standing()).toEqual([PROMPT, FIND, PROPOSALS]);
    });

    it("a cut whose polygon changed replaces the refused gesture alone, and a kept box ends it alone", async () => {
      armCut([POLY_A, POLY_B], 0);
      fireEvent.click(stage(), { clientX: 105, clientY: 0, button: 0 });
      act(() => useStore.getState().setFocus({ kind: "polygon", index: 1 }));
      fireEvent.click(stage(), { clientX: 105, clientY: 250, button: 0 });
      expect(standing()).toEqual([
        expect.stringMatching(/^The polygon changed since the first click/),
        PROMPT,
        FIND,
        PROPOSALS,
      ]);

      await keepBox();
      expect(standing()).toEqual([PROMPT, FIND, PROPOSALS]);
    });

    it("a cut across a shape of two parts replaces the refused gesture alone, and a kept box ends it alone", async () => {
      armCut([{ ...POLY_A, rings: [POLY_A.rings[0], POLY_B.rings[0]] }], 0);
      fireEvent.click(stage(), { clientX: 250, clientY: 250, button: 0 });
      fireEvent.click(stage(), { clientX: 250, clientY: 450, button: 0 });
      expect(standing()).toEqual([
        expect.stringMatching(/^This shape covers 2 separate parts/),
        PROMPT,
        FIND,
        PROPOSALS,
      ]);

      await keepBox();
      expect(standing()).toEqual([PROMPT, FIND, PROPOSALS]);
    });

    it("a cut that misses its polygon replaces the refused gesture alone, and a kept box ends it alone", async () => {
      armCut([POLY_A, POLY_B], 0);
      fireEvent.click(stage(), { clientX: 105, clientY: 0, button: 0 });
      fireEvent.click(stage(), { clientX: 105, clientY: 5, button: 0 });
      expect(standing()).toEqual([CUT_MISSES_REFUSAL, PROMPT, FIND, PROPOSALS]);

      await keepBox();
      expect(standing()).toEqual([PROMPT, FIND, PROPOSALS]);
    });
  });

  it("a refused gesture, prompt and find leave the canvas with their image, and stay listed on return", async () => {
    const stagings = vi
      .spyOn(api.annotate, "stagings")
      .mockResolvedValue(ANNOTATE_ANSWERS.no_stagings);
    vi.spyOn(api.annotate, "propose").mockRejectedValue(new Error("network down"));
    vi.spyOn(api.annotate, "find").mockRejectedValue(new Error("network down"));
    await mount();
    act(() => useStore.getState().addPromptPoint([120, 340]));
    propose();
    await flush();
    find();
    await flush();
    await refuseGesture();
    expect(standing()).toEqual([GESTURE, PROMPT, FIND]);

    await stepTo(1, 2);
    expect(standing()).toEqual([]);
    await stepTo(0, 3);
    // The returned-to image's proposals read lands, which ends nothing but its own kind.
    await waitFor(() => expect(stagings).toHaveBeenLastCalledWith(IMG1));
    await flush();

    expect(standing()).toEqual([]);
    for (const sentence of [GESTURE, PROMPT, FIND]) {
      expect(listed()).toContainEqual(expect.objectContaining({ sentence, key: undefined }));
    }
  });

  it("a refused gesture stays off its image's canvas when that image left the view while the tab was away", async () => {
    await mount();
    await refuseGesture();
    expect(standing()).toEqual([GESTURE]);
    cleanup();
    act(() => changeSelection({ current_image_index: 1 }));
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(2));
    await flush();
    await stepTo(0, 3);

    expect(standing()).toEqual([]);
    expect(listed()).toEqual([expect.objectContaining({ sentence: GESTURE, key: undefined })]);
  });

  it("a refused gesture stays on the canvas when the tab is left and its image is in view on return", async () => {
    await mount();
    await refuseGesture();
    cleanup();
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(2));
    await flush();

    expect(standing()).toEqual([GESTURE]);
  });

  it("a refused gesture leaves the canvas when another capture's image of the same name is stepped to", async () => {
    const [twin] = LATER_SELECTION.images;
    expect(twin.name).toBe(IMG1_NAME);
    expect(twin.path).not.toBe(IMG1);
    await mount();
    await refuseGesture();
    const raw = useStore.getState().gui.dataset!;
    act(() => useStore.setState((s) => ({ gui: { ...s.gui, dataset: LATER_SELECTION } })));
    await waitFor(() => expect(loadSpy).toHaveBeenLastCalledWith(twin.path));
    await flush();
    act(() => useStore.setState((s) => ({ gui: { ...s.gui, dataset: raw } })));
    await waitFor(() => expect(loadSpy).toHaveBeenLastCalledWith(IMG1));
    await flush();

    expect(standing()).toEqual([]);
    expect(listed()).toEqual([expect.objectContaining({ sentence: GESTURE, key: undefined })]);
  });

  it("says a subject is needed on another capture's image of the same name, once said on the first", async () => {
    const [twin] = LATER_SELECTION.images;
    await mount();
    act(() => useStore.getState().setActiveSubject(null));
    fireEvent.mouseDown(stage(), { clientX: 300, clientY: 300, button: 0 });
    fireEvent.mouseUp(stage(), { clientX: 300, clientY: 300 });
    await flush();
    expect(standing()).toEqual(["Choose a subject first."]);

    act(() => useStore.setState((s) => ({ gui: { ...s.gui, dataset: LATER_SELECTION } })));
    await waitFor(() => expect(loadSpy).toHaveBeenLastCalledWith(twin.path));
    await flush();
    expect(standing()).toEqual([]);
    fireEvent.mouseDown(stage(), { clientX: 4, clientY: 4, button: 0 });
    fireEvent.mouseUp(stage(), { clientX: 4, clientY: 4 });
    await flush();

    expect(standing()).toEqual(["Choose a subject first."]);
  });

  it("a prompt refused after its image was left is listed naming that image, on neither canvas", async () => {
    const answer = Promise.withResolvers<Awaited<ReturnType<typeof api.annotate.propose>>>();
    vi.spyOn(api.annotate, "propose").mockReturnValue(answer.promise);
    await mount();
    act(() => useStore.getState().addPromptPoint([120, 340]));
    propose();
    await flush();
    await stepTo(1, 2);
    act(() => answer.reject(new Error("network down")));
    await flush();

    expect(standing()).toEqual([]);
    expect(listed()).toEqual([
      expect.objectContaining({
        sentence: PROMPT,
        key: undefined,
        context: { project: TEST_PROJECT.id, target: IMG1_NAME },
      }),
    ]);
    await stepTo(0, 3);
    expect(standing()).toEqual([]);
  });

  it("a resize undone by leaving its image is listed naming that image, not on the next one's canvas", async () => {
    await mount();
    await dragAddedCorner(11);
    await stepTo(1, 2);

    expect(saveSpy.mock.calls[0][0]).toMatchObject({ image_path: IMG1 });
    expect(saveSpy.mock.calls[0][0].annotations[0]).toMatchObject({ bbox: [10, 10, 50, 50] });
    expect(standing()).toEqual([]);
    expect(listed()).toEqual([
      expect.objectContaining({
        sentence: RESIZED,
        key: undefined,
        context: { project: TEST_PROJECT.id, target: IMG1_NAME },
      }),
    ]);
  });

  it("a refused save leaves the canvas once a later save is adopted", async () => {
    await mount();
    act(addBox);
    saveSpy.mockRejectedValueOnce(new Error("network down"));
    pressSave();
    await flush();
    expect(standing()).toEqual([
      "Could not save annotations (network down). Your edits are kept in the editor; press Save to retry.",
    ]);

    pressSave();
    await flush();

    expect(saveSpy).toHaveBeenCalledTimes(2);
    expect(standing()).toEqual([]);
  });

  it("the Reload a conflict offers leaves the canvas when its image's next load fails", async () => {
    await mount();
    act(addBox);
    saveSpy.mockRejectedValueOnce(await versionConflict());
    pressSave();
    await flush();
    expect(screen.getByRole("button", { name: "Reload" })).toBeInTheDocument();

    await stepTo(1, 2);
    loadSpy.mockRejectedValueOnce(new Error("network down"));
    await stepTo(0, 3);

    expect(standing()).toEqual([
      "Could not load this image's labels: network down. Saving is off.",
    ]);
    expect(screen.queryByRole("button", { name: "Reload" })).toBeNull();
  });
});

describe("AnnotateTab while the canvas holds no document of the image in view", () => {
  /** A box a tool wrote, which an accept confirms, on the first image. */
  const TOOL_WRITTEN = servedAnnotation({
    subject: SUBJECT,
    bbox: [100, 100, 200, 200],
    index: 0,
    authorship: "tool",
  });
  /** The second image's two boxes, apart from the first image's one. */
  const ON_SECOND = [
    servedAnnotation({ subject: SUBJECT, bbox: [400, 300, 480, 380], index: 0 }),
    servedAnnotation({ subject: SUBJECT, bbox: [600, 300, 680, 380], index: 1 }),
  ];
  /** A polygon each image holds in the same place. */
  const POLYGON = servedAnnotation({
    subject: SUBJECT,
    rings: [
      [
        [100, 100],
        [300, 100],
        [300, 300],
      ],
    ],
    index: 0,
  });

  /** Drag a box out on the stage from (`x`, `y`) by `side` on each axis, as a person does. */
  async function dragBox(x: number, y: number, side: number) {
    const stage = screen.getByTestId("canvas-stage");
    fireEvent.mouseDown(stage, { clientX: x, clientY: y, button: 0 });
    fireEvent.mouseMove(stage, { clientX: x + side, clientY: y + side });
    await nextFrame();
    fireEvent.mouseUp(stage, { clientX: x + side, clientY: y + side });
    await flush();
  }

  /** Mount the tab beside the status bar over the first image's `first` document, the tool's box
   *  by default, its labels landed, then move from that clean canvas to the second image with its
   *  load held; returns the answer to give that load, the `second` document. */
  async function moveWithNextLoadHeld(
    first = loadHolding(IMG1, [TOOL_WRITTEN]),
    second = loadHolding(IMG2, ON_SECOND),
  ): Promise<() => Promise<void>> {
    const next = Promise.withResolvers<LoadedLabels>();
    loadSpy.mockImplementation((imagePath) =>
      imagePath === IMG1 ? Promise.resolve(first) : next.promise,
    );
    useStore.getState().setActiveTab("annotate");
    render(
      <>
        <AnnotateTab />
        <StatusBar />
      </>,
    );
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    act(() => changeSelection({ current_image_index: 1 }));
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(2));
    await flush();
    return () => act(() => Promise.resolve(next.resolve(second)));
  }

  /** The item counts the strip's step control names, scope by scope. */
  const scopeCounts = () =>
    Array.from(
      screen.getByRole("combobox", { name: "Review" }).querySelectorAll("option"),
      (o) => o.textContent,
    );

  it("draws none of the image left's shapes until the next image's labels land, then that image's", async () => {
    const answerNext = await moveWithNextLoadHeld();
    expect(imageInView()).toBe(IMG2);

    expect(drawnBoxes()).toEqual([]);

    await answerNext();
    expect(drawnBoxes()).toHaveLength(ON_SECOND.length);
  });

  it("draws the image left's unsaved shapes again at a step back made while its leaving save is held", async () => {
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    act(addBox);
    heldSaves();
    pressNext();
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(2));
    await flush();
    expect(drawnBoxes()).toEqual([]);

    act(() => changeSelection({ current_image_index: 0 }));
    await flush();

    expect(imageInView()).toBe(IMG1);
    expect(drawnBoxes()).toHaveLength(1);
  });

  it("pushes no canvas to the agent before the next image's labels land, then that image's", async () => {
    const answerNext = await moveWithNextLoadHeld();
    const pushSpy = vi.spyOn(api.canvas, "pushState").mockResolvedValue(null);

    act(() => notifyCanvasStateRequest());
    await flush();
    expect(pushSpy).not.toHaveBeenCalled();

    await answerNext();
    act(() => notifyCanvasStateRequest());
    await flush();
    expect(pushSpy.mock.calls.at(-1)?.[0].image_path).toBe(IMG2);
  });

  it("draws and adds no box dragged out on the stage before the next image's labels land", async () => {
    await moveWithNextLoadHeld();

    await dragBox(500, 500, 60);

    expect(drawnBoxes()).toEqual([]);
    expect(screen.queryByText("Unsaved changes")).toBeNull();
  });

  it("draws and holds no prompt box dragged out on the stage before the next image's labels land", async () => {
    useStore.getState().setPrompt(true);
    const answerNext = await moveWithNextLoadHeld();

    await dragBox(500, 500, 60);
    expect(drawnBoxes()).toEqual([]);

    await answerNext();
    expect(drawnBoxes()).toHaveLength(ON_SECOND.length);
  });

  it("drops a box found on the next image by a right-click on it before its labels land", async () => {
    vi.spyOn(api.annotate, "find").mockResolvedValue(ANNOTATE_ANSWERS.found);
    useStore.getState().setPrompt(true);
    await moveWithNextLoadHeld(loadHolding(IMG1, []));
    fireEvent.click(screen.getByRole("button", { name: "toolbar-phrase" }));
    await flush();
    expect(drawnBoxes()).toHaveLength(ANNOTATE_ANSWERS.found.boxes.length);

    const [x1, y1, x2, y2] = ANNOTATE_ANSWERS.found.boxes[0];
    fireEvent.contextMenu(screen.getByTestId("canvas-stage"), {
      clientX: (x1 + x2) / 2,
      clientY: (y1 + y2) / 2,
    });
    await flush();

    expect(drawnBoxes()).toHaveLength(ANNOTATE_ANSWERS.found.boxes.length - 1);
  });

  it("offers no Accept and counts no item of the image left before the next image's labels land", async () => {
    await moveWithNextLoadHeld();

    expect(screen.getByRole("button", { name: "Accept" })).toHaveAttribute("aria-disabled", "true");
    expect(scopeCounts()).toEqual(["all (0)", "unreviewed (0)", "flagged (0)"]);
  });

  it("draws no proposal served for the next image before its labels land, then pairs them with its labels", async () => {
    changeSelection({ bucket: ANNOTATE_ANSWERS.buckets.review });
    const proposalsSpy = vi
      .spyOn(api.annotate, "proposals")
      .mockResolvedValue(ANNOTATE_ANSWERS.review_proposals);
    const answerNext = await moveWithNextLoadHeld();
    await waitFor(() => expect(proposalsSpy.mock.calls.at(-1)?.[0]).toBe(IMG2));
    await flush();

    expect(drawnBoxes()).toEqual([]);
    expect(screen.queryByRole("button", { name: /^Accept all/ })).toBeNull();

    await answerNext();
    expect(screen.getByRole("button", { name: /^Accept all/ })).toBeInTheDocument();
  });

  it("asks for no region of the next image before its labels land, then for that image's", async () => {
    const { img_width: width, img_height: height } = loadOf(IMG1);
    stage.size = { w: Math.floor(width * 0.6), h: Math.floor(height * 0.5) };
    stage.facts = {
      ok: true,
      image: null,
      aborted: false,
      servedSize: { w: width / 2, h: height / 2 },
      imageError: null,
    };
    useStore.getState().setView({ scale: 1, offset_x: 0, offset_y: 0 });
    const reads = vi.spyOn(api.images, "viewReads").mockResolvedValue({ reads: [] });
    const readsOf = (path: string) => reads.mock.calls.filter(([p]) => p === path);
    const answerNext = await moveWithNextLoadHeld();
    expect(readsOf(IMG1)).not.toEqual([]);

    expect(readsOf(IMG2)).toEqual([]);

    await answerNext();
    await waitFor(() => expect(readsOf(IMG2)).not.toEqual([]));
  });

  it("shows no vertex of the next image's polygon for a pointer moved over the image left's before its labels land", async () => {
    act(() => useStore.getState().setMode("polygon"));
    const answerNext = await moveWithNextLoadHeld(
      loadHolding(IMG1, [POLYGON]),
      loadHolding(IMG2, [POLYGON]),
    );

    fireEvent.mouseMove(screen.getByTestId("canvas-stage"), { clientX: 250, clientY: 150 });
    await nextFrame();
    await answerNext();

    expect(screen.queryAllByTestId("k-line")).not.toEqual([]);
    expect(screen.queryAllByTestId("k-circle")).toEqual([]);
  });

  it("counts none of the image left's open flags on Flag before the next image's labels land", async () => {
    const flagged = LOADED.flagged;
    expect(flagged.image_path).toBe(IMG1);
    expect(flagged.flags.filter((f) => f.resolution === null)).not.toEqual([]);
    await moveWithNextLoadHeld(flagged);

    expect(screen.getByRole("button", { name: "Flag" })).toHaveAttribute("aria-disabled", "true");
  });

  it("draws none of the polygon left in progress on the image left before the next image's labels land", async () => {
    act(() => useStore.getState().setMode("polygon"));
    const next = Promise.withResolvers<LoadedLabels>();
    loadSpy.mockImplementation((imagePath) =>
      imagePath === IMG1 ? Promise.resolve(loadHolding(IMG1, [])) : next.promise,
    );
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    await flush();
    const stage = screen.getByTestId("canvas-stage");
    fireEvent.click(stage, { clientX: 100, clientY: 100 });
    fireEvent.click(stage, { clientX: 300, clientY: 100 });
    await flush();
    expect(screen.queryAllByTestId("k-line")).not.toEqual([]);

    act(() => changeSelection({ current_image_index: 1 }));
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(2));
    await flush();

    expect(screen.queryAllByTestId("k-line")).toEqual([]);
  });

  it("opens no flag panel for the flag key pressed before the next image's labels land", async () => {
    const answerNext = await moveWithNextLoadHeld();

    fireEvent.keyDown(window, { key: "f" });
    await flush();
    await answerNext();

    expect(screen.queryByRole("dialog", { name: /^Flags on / })).toBeNull();
  });

  it("sends no save for the accept key before the next image's labels land", async () => {
    await moveWithNextLoadHeld();

    fireEvent.keyDown(window, { key: "a" });
    await flush();

    expect(saveSpy).not.toHaveBeenCalled();
  });

  it("sends no save for the Complete box before the next image's labels land", async () => {
    await moveWithNextLoadHeld();

    fireEvent.click(screen.getByRole("button", { name: "toolbar-complete" }));
    await flush();

    expect(saveSpy).not.toHaveBeenCalled();
  });

  it("focuses nothing of the next image from a click made on the image left's polygon before its labels land", async () => {
    act(() => useStore.getState().setMode("polygon"));
    const answerNext = await moveWithNextLoadHeld(
      loadHolding(IMG1, [POLYGON]),
      loadHolding(IMG2, [POLYGON]),
    );

    fireEvent.click(screen.getByTestId("canvas-stage"), { clientX: 250, clientY: 150 });
    await flush();
    await answerNext();

    expect(screen.queryAllByTestId("k-line")).not.toEqual([]);
    expect(useStore.getState().canvas.focus).toBeNull();
  });

  it("states none of the image left's subject state before the next image's labels land", async () => {
    const complete = loadedLabels(ANNOTATE_ANSWERS.complete);
    expect(complete.image_path).toBe(IMG1);
    expect(complete.completion[SUBJECT]).toBe("complete");
    await moveWithNextLoadHeld(complete);

    expect(screen.getByTestId("toolbar")).toHaveAttribute("data-subject-state", "");
  });

  it("disables Save and Flag, Flag saying why, before the next image's labels land", async () => {
    await moveWithNextLoadHeld();

    expect(screen.getByTestId("toolbar")).toHaveAttribute("data-save-disabled", "true");
    const flag = screen.getByRole("button", { name: "Flag" });
    expect(flag).toHaveAttribute("aria-disabled", "true");
    expect(flag).toHaveAccessibleDescription("Loading this image's labels");
  });

  it("adds no box drawn on an image whose first load was refused, and states no unsaved work", async () => {
    loadSpy.mockRejectedValueOnce(await thrown(ANNOTATE_ANSWERS.unreadable));
    useStore.getState().setActiveTab("annotate");
    render(
      <>
        <AnnotateTab />
        <StatusBar />
      </>,
    );
    await screen.findByText(/Saving is off/);

    await dragBox(500, 500, 60);

    expect(drawnBoxes()).toEqual([]);
    expect(screen.queryByText("Unsaved changes")).toBeNull();
  });
});

describe("AnnotateTab heading", () => {
  it("renders exactly one top-level heading naming the tab", async () => {
    render(<AnnotateTab />);
    await waitFor(() => expect(loadSpy).toHaveBeenCalledTimes(1));
    const headings = screen.getAllByRole("heading", { level: 1 });
    expect(headings).toHaveLength(1);
    expect(headings[0]).toHaveTextContent("Annotate");
  });
});
