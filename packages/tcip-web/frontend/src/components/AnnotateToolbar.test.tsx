import {
  act,
  cleanup,
  fireEvent,
  render,
  renderHook,
  screen,
  waitFor,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
// Auto-cleanup needs vitest globals (not enabled here), so clean up explicitly.

import { api } from "@/api/client";
import { resultsApi } from "@/api/inference";
import { subjectsApi } from "@/api/subjects";
import type { ImageBands, ScorerEntry } from "@/api/types.generated";
import { AnnotateToolbar } from "@/components/AnnotateToolbar";
import { HelpOverlay } from "@/components/HelpOverlay";
import { useBandSelection } from "@/hooks/useBandSelection";
import { NO_BAND_CHOICE, type BandChoice } from "@/lib/bandSelection";
import { adoptLoad, refusedRegistryKey, SUBJECT_CONTROL_ID } from "@/lib/registrySave";
import { NO_MATCHES, reviewItems, type ReviewItem } from "@/lib/reviewItems";
import { useStore } from "@/store";
import type { AnnotateView, SubjectState } from "@/store/types";
import { ANNOTATE_ANSWERS, loadOf, registryOf, SECOND_SUBJECT } from "@/test/annotate";
import { BAND_ANSWERS } from "@/test/bands";
import { REGISTERED_MODELS } from "@/test/deliveryRecords";
import {
  BARE_REGISTRY,
  LABEL_ANSWERS,
  SERVED_ATTRIBUTES,
  storedOf,
  tokenOf,
  UNSTORED,
} from "@/test/labels";
import { QUEUE_ANSWERS } from "@/test/queue";
import { thrown } from "@/test/refusals";
import { openTestProject, RAW_SELECTION, SELECTED_SUBJECT, selected } from "@/test/store";

const initialStoreState = useStore.getState();

const { registry_saved: REGISTRY_SAVED, registry_loaded: REGISTRY_LOADED } = LABEL_ANSWERS;
const LOADED = storedOf(REGISTRY_LOADED);

/** The subjects the load route served, and the one subject they declare, by name. */
const SERVED = LOADED.subjects;
const [SERVED_NAME] = Object.keys(SERVED);

/** The subject menu's entry of the served subject, and the pill naming it or nothing. */
const SERVED_PILL = new RegExp(`^${SERVED_NAME}`);
const SUBJECT_PILL = new RegExp(`${SERVED_NAME}|select subject`);

const modeButton = (name: "Box" | "Polygon" | "Point") =>
  screen.getByRole("button", { name: new RegExp(`^${name}$`) });

beforeEach(() => {
  useStore.setState(initialStoreState, true);
});

afterEach(cleanup);

/** The band choice `useBandSelection` answers for `bandsInfo`. */
function bandChoiceOf(bandsInfo: ImageBands | null): BandChoice {
  return renderHook(() => useBandSelection(bandsInfo)).result.current;
}

function renderToolbar(
  bandChoice: BandChoice = NO_BAND_CHOICE,
  extra?: {
    subjectState?: SubjectState | null;
    onComplete?: (next: boolean) => void;
    onCancelSave?: () => void;
    proposing?: boolean;
    onPhrase?: (phrase: string) => void;
    onPropose?: () => void;
    view?: AnnotateView;
    onView?: (next: AnnotateView) => void;
    predictionsAvailable?: boolean;
    focused?: ReviewItem | null;
  },
) {
  render(
    <AnnotateToolbar
      view={extra?.view ?? { proposals: true, predictions: true }}
      onView={extra?.onView ?? (() => {})}
      predictionsAvailable={extra?.predictionsAvailable ?? false}
      focused={extra?.focused ?? null}
      onSave={() => {}}
      onCancelSave={extra?.onCancelSave ?? (() => {})}
      saveDisabled={false}
      dirty={false}
      bandChoice={bandChoice}
      subjectState={extra?.subjectState ?? null}
      onComplete={extra?.onComplete ?? (() => {})}
      proposing={extra?.proposing ?? false}
      onPhrase={extra?.onPhrase ?? (() => {})}
      onPropose={extra?.onPropose ?? (() => {})}
    />,
  );
}

/** Open the test project on the produced capture's first photograph, the canvas holding that
 *  photograph's produced document, which an edit lands on. */
function openOnLoadedPhotograph() {
  openTestProject(selected({ count: 1 }));
  useStore.getState().loadLabelsIntoCanvas(loadOf(RAW_SELECTION.images[0].path));
}

function openEdit() {
  const btn = screen.getByRole("button", { name: "Edit" });
  if (btn.getAttribute("aria-expanded") !== "true") fireEvent.click(btn);
}

const FOUR_BANDS = BAND_ANSWERS.four_spectral;

const PLAIN = BAND_ANSWERS.plain;

describe("AnnotateToolbar save state", () => {
  it("shows a save in flight, and the button then cancels it rather than saving again", () => {
    const onCancelSave = vi.fn();
    renderToolbar(NO_BAND_CHOICE, { onCancelSave });
    const save = () => screen.getByRole("button", { name: /^Saved$|^Saving$/ });
    expect(save()).toHaveTextContent("Saved");
    act(() => void useStore.getState().holdForSave("x"));
    expect(save()).toHaveTextContent("Saving");
    fireEvent.click(save());
    expect(onCancelSave).toHaveBeenCalledOnce();
  });
});

describe("AnnotateToolbar engine prompt", () => {
  const promptToggle = () => screen.getByRole("button", { name: /^(Prompt|Proposing)$/ });

  it("arms the next point or box as a prompt, and disarmed shows no phrase", () => {
    renderToolbar();
    expect(promptToggle()).toHaveAttribute("aria-pressed", "false");
    expect(screen.queryByRole("textbox", { name: "Phrase" })).toBeNull();
    fireEvent.click(promptToggle());
    expect(useStore.getState().annotateUi.prompt).toBe(true);
    expect(screen.getByRole("textbox", { name: "Phrase" })).toBeInTheDocument();
  });

  it("sends the phrase alone, with no threshold, tiling or merge control", () => {
    const onPhrase = vi.fn();
    renderToolbar(NO_BAND_CHOICE, { onPhrase });
    fireEvent.click(promptToggle());
    fireEvent.change(screen.getByRole("textbox", { name: "Phrase" }), {
      target: { value: "open bud" },
    });
    expect(screen.queryByRole("spinbutton")).toBeNull();
    expect(screen.queryByRole("button", { name: "Tiling" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Find" }));

    expect(onPhrase).toHaveBeenCalledWith("open bud");
  });

  it("counts the held prompts on Propose and sends them together once asked", () => {
    const onPropose = vi.fn();
    renderToolbar(NO_BAND_CHOICE, { onPropose });
    fireEvent.click(promptToggle());
    expect(screen.getByRole("button", { name: "Propose" })).toBeDisabled();
    act(() => {
      useStore.getState().addPromptPoint([10, 10]);
      useStore.getState().addPromptBox([20, 20, 40, 40]);
    });
    fireEvent.click(screen.getByRole("button", { name: "Propose 2" }));

    expect(onPropose).toHaveBeenCalledTimes(1);
  });

  it("disarming drops the held prompts", () => {
    renderToolbar();
    fireEvent.click(promptToggle());
    act(() => useStore.getState().addPromptPoint([10, 10]));
    fireEvent.click(promptToggle());

    expect(useStore.getState().annotateUi.pendingPrompts).toEqual({
      points: [],
      boxes: [],
      found: [],
    });
  });

  it("while a prompt is in flight, says so and refuses another send", () => {
    const onPhrase = vi.fn();
    renderToolbar(NO_BAND_CHOICE, { onPhrase, proposing: true });
    fireEvent.click(promptToggle());
    fireEvent.change(screen.getByRole("textbox", { name: "Phrase" }), {
      target: { value: "open bud" },
    });

    expect(promptToggle()).toHaveTextContent("Proposing");
    expect(screen.getByRole("button", { name: "Find" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Find" }));
    expect(onPhrase).not.toHaveBeenCalled();
  });
});

describe("AnnotateToolbar draw mode", () => {
  it("offers all three geometry kinds, with the active one pressed", () => {
    renderToolbar();
    expect(modeButton("Box")).toHaveAttribute("aria-pressed", "true"); // the default mode
    expect(modeButton("Polygon")).toHaveAttribute("aria-pressed", "false");
    expect(modeButton("Point")).toHaveAttribute("aria-pressed", "false");
  });

  it("switching to Point sets the store's mode and moves the pressed state", () => {
    renderToolbar();
    fireEvent.click(modeButton("Point"));
    expect(useStore.getState().gui.mode).toBe("point");
    expect(modeButton("Point")).toHaveAttribute("aria-pressed", "true");
    expect(modeButton("Box")).toHaveAttribute("aria-pressed", "false");

    // ...and back out again, so Point is a mode like the others rather than a trap.
    fireEvent.click(modeButton("Box"));
    expect(useStore.getState().gui.mode).toBe("box");
    expect(modeButton("Point")).toHaveAttribute("aria-pressed", "false");
  });

  it("counts points in the subject pill alongside boxes, polygons and ratings", () => {
    openOnLoadedPhotograph();
    renderToolbar();
    fireEvent.click(modeButton("Point"));
    act(() => {
      const s = useStore.getState();
      s.setActiveSubject("tip");
      s.add("points", { x: 1, y: 2, subject: "tip", attributes: {} });
      s.add("points", { x: 3, y: 4, subject: "tip", attributes: {} });
      s.add("points", { x: 5, y: 6, subject: "other", attributes: {} });
    });
    // The pill shows the active subject's own count: a placed point is an annotation like any other.
    expect(screen.getByText("(2)")).toBeInTheDocument();
  });

  it("Snap and Stream stay polygon-only in point mode (they have no meaning for a point)", () => {
    renderToolbar();
    fireEvent.click(modeButton("Point"));
    openEdit();
    expect(screen.getByRole("menuitemcheckbox", { name: "Snap" })).toBeDisabled();
    expect(screen.getByRole("menuitemcheckbox", { name: "Stream" })).toBeDisabled();
  });

  it("the Edit menu holds the five editing tools and nothing else", () => {
    renderToolbar();
    openEdit();
    const items = screen.getByRole("menu").querySelectorAll("button");
    expect(Array.from(items, (item) => item.textContent)).toEqual([
      "Snap",
      "Stream",
      "Cut",
      "Undo",
      "Redo",
    ]);
    expect(screen.queryByRole("button", { name: "Editor" })).toBeNull();
  });

  it("the View menu toggles labels, proposals and predictions, the last only with a bucket", () => {
    const onView = vi.fn();
    renderToolbar(NO_BAND_CHOICE, { onView });
    fireEvent.click(screen.getByRole("button", { name: "View" }));
    const items = screen.getByRole("menu").querySelectorAll("button");
    expect(Array.from(items, (item) => item.textContent)).toEqual([
      "Labels",
      "Proposals",
      "Predictions",
    ]);
    expect(screen.getByRole("menuitemcheckbox", { name: "Predictions" })).toBeDisabled();

    fireEvent.click(screen.getByRole("menuitemcheckbox", { name: "Labels" }));
    expect(useStore.getState().annotateUi.visible).toBe(false);
    fireEvent.click(screen.getByRole("menuitemcheckbox", { name: "Proposals" }));
    expect(onView).toHaveBeenCalledWith({ proposals: false, predictions: true });

    cleanup();
    renderToolbar(NO_BAND_CHOICE, { onView, predictionsAvailable: true });
    fireEvent.click(screen.getByRole("button", { name: "View" }));
    fireEvent.click(screen.getByRole("menuitemcheckbox", { name: "Predictions" }));
    expect(onView).toHaveBeenLastCalledWith({ proposals: true, predictions: false });
  });

  it("groups the tools and prompt, the editing menus and Save, and the image controls", () => {
    renderToolbar();
    const row = screen.getByRole("group", { name: "Tool" }).parentElement!;
    const order = Array.from(
      row.querySelectorAll('div[aria-hidden="true"], button, label'),
      (el) => (el.getAttribute("aria-hidden") === "true" ? "|" : (el.textContent ?? "")),
    );
    expect(order.filter((o) => o === "|")).toHaveLength(2);
    expect(order.indexOf("|")).toBeGreaterThan(order.findIndex((o) => o.includes("Point")));
    expect(order.lastIndexOf("|")).toBeLessThan(order.findIndex((o) => o.includes("Complete")));
  });

  it("renders Point immediately to the left of Box (Point, Box, Polygon)", () => {
    renderToolbar();
    const group = screen.getByRole("group", { name: "Tool" });
    const labels = Array.from(group.querySelectorAll("button")).map((b) => b.textContent);
    expect(labels).toEqual(["Point", "Box", "Polygon"]);
  });

  it("Box and Polygon describe themselves, the same as Point does", () => {
    renderToolbar();
    expect(screen.getByRole("button", { name: "Box" })).toHaveAttribute(
      "title",
      expect.stringMatching(/box/i),
    );
    expect(screen.getByRole("button", { name: "Polygon" })).toHaveAttribute(
      "title",
      expect.stringMatching(/polygon/i),
    );
  });

  it("the image-position textbox has an accessible name, not just a visible counter beside it", () => {
    renderToolbar();
    expect(screen.getByRole("textbox", { name: "Image position" })).toBeInTheDocument();
  });
});

describe("AnnotateToolbar Cut item", () => {
  it("states the disabled reason outside polygon mode", () => {
    renderToolbar();
    openEdit();
    const cutItem = screen.getByRole("menuitemcheckbox", { name: "Cut" });
    expect(cutItem).toBeDisabled();
    expect(cutItem).toHaveAttribute("title", "Cut: in polygon mode only");
  });

  it("states the how-to once enabled, in polygon mode", () => {
    renderToolbar();
    fireEvent.click(modeButton("Polygon"));
    openEdit();
    const cutItem = screen.getByRole("menuitemcheckbox", { name: "Cut" });
    expect(cutItem).not.toBeDisabled();
    expect(cutItem).toHaveAttribute(
      "title",
      "Click two points on either side of the selected polygon to split it (x)",
    );
  });
});

describe("AnnotateToolbar subject authoring", () => {
  function seedDataset() {
    openTestProject(selected({ count: 0 }));
  }

  function openSubjectMenu() {
    fireEvent.click(screen.getByRole("button", { name: /select subject/ }));
  }

  /** Answer the name prompt, then the description prompt, each with the next of `answers`. */
  function answerPrompt(...answers: (string | null)[]) {
    const spy = vi.spyOn(window, "prompt");
    for (const answer of answers) spy.mockReturnValueOnce(answer);
    return spy;
  }

  it("registers a typed name with its surrounding whitespace stripped and its description", async () => {
    // An untrimmed registry key would open a second subject that reads as the first.
    seedDataset();
    act(() => useStore.getState().setRegistry(SERVED, UNSTORED));
    const saveSpy = vi.spyOn(subjectsApi, "save").mockResolvedValue(REGISTRY_SAVED);
    answerPrompt("  husk  ", "one husk");
    renderToolbar();

    openSubjectMenu();
    await act(() => Promise.resolve(fireEvent.click(screen.getByText("New subject"))));

    expect(Object.keys(useStore.getState().registry.subjects)).toEqual([SERVED_NAME, "husk"]);
    expect(useStore.getState().gui.active_subject).toBe("husk");
    expect(saveSpy).toHaveBeenCalledTimes(1);
    expect(saveSpy.mock.calls[0][0].subjects).toEqual({
      ...SERVED,
      husk: { description: "one husk" },
    });
  });

  it("adds nothing when the description prompt is dismissed", async () => {
    seedDataset();
    act(() => useStore.getState().setRegistry(SERVED, UNSTORED));
    const saveSpy = vi.spyOn(subjectsApi, "save").mockResolvedValue(REGISTRY_SAVED);
    answerPrompt("husk", null);
    renderToolbar();

    openSubjectMenu();
    await act(() => Promise.resolve(fireEvent.click(screen.getByText("New subject"))));

    expect(Object.keys(useStore.getState().registry.subjects)).toEqual([SERVED_NAME]);
    expect(saveSpy).not.toHaveBeenCalled();
  });

  it("selects an existing subject rather than resetting its attribute definitions", async () => {
    seedDataset();
    const both = { ...SERVED, ...registryOf(SECOND_SUBJECT) };
    act(() => useStore.getState().setRegistry(both, UNSTORED));
    const saveSpy = vi.spyOn(subjectsApi, "save").mockResolvedValue(REGISTRY_SAVED);
    answerPrompt(SERVED_NAME);
    renderToolbar();

    openSubjectMenu();
    await act(() => Promise.resolve(fireEvent.click(screen.getByText("New subject"))));

    expect(useStore.getState().registry.subjects).toEqual(both);
    expect(useStore.getState().gui.active_subject).toBe(SERVED_NAME);
    expect(saveSpy).not.toHaveBeenCalled();
  });

  it("adds nothing when the prompt is dismissed or answered with only whitespace", async () => {
    seedDataset();
    act(() => useStore.getState().setRegistry(SERVED, UNSTORED));
    const saveSpy = vi.spyOn(subjectsApi, "save").mockResolvedValue(REGISTRY_SAVED);
    const promptSpy = answerPrompt(null);
    renderToolbar();

    openSubjectMenu();
    await act(() => Promise.resolve(fireEvent.click(screen.getByText("New subject"))));
    expect(Object.keys(useStore.getState().registry.subjects)).toEqual([SERVED_NAME]);

    promptSpy.mockReturnValue("   ");
    openSubjectMenu();
    await act(() => Promise.resolve(fireEvent.click(screen.getByText("New subject"))));

    expect(Object.keys(useStore.getState().registry.subjects)).toEqual([SERVED_NAME]);
    expect(useStore.getState().gui.active_subject).toBeNull();
    expect(saveSpy).not.toHaveBeenCalled();
  });

  it("posts the loaded registry version and stores the version the save returns", async () => {
    seedDataset();
    act(() => adoptLoad(REGISTRY_LOADED));
    const saveSpy = vi.spyOn(subjectsApi, "save").mockResolvedValue(REGISTRY_SAVED);
    answerPrompt("husk", "one husk");
    renderToolbar();

    openSubjectMenu();
    await act(() => Promise.resolve(fireEvent.click(screen.getByText("New subject"))));

    expect(tokenOf(saveSpy.mock.calls[0][0].version)).toBe(LOADED.version);
    expect(tokenOf(useStore.getState().registry.version)).toBe(REGISTRY_SAVED.version);
  });

  it("reloads the registry from the server when the save is refused", async () => {
    seedDataset();
    act(() => adoptLoad(REGISTRY_LOADED));
    vi.spyOn(subjectsApi, "save").mockRejectedValue(await thrown(LABEL_ANSWERS.registry_stale));
    vi.spyOn(subjectsApi, "load").mockResolvedValue(REGISTRY_LOADED);
    answerPrompt("husk", "one husk");
    renderToolbar();

    openSubjectMenu();
    await act(() => Promise.resolve(fireEvent.click(screen.getByText("New subject"))));

    // The refused optimistic add is discarded in favor of what the server actually holds.
    expect(useStore.getState().registry.subjects).toEqual(LOADED.subjects);
    expect(tokenOf(useStore.getState().registry.version)).toBe(LOADED.version);
  });

  it("stands a refused new subject on the dataset's new-subject key, shown by the canvas and not the toolbar, until the next add lands", async () => {
    seedDataset();
    act(() => adoptLoad(REGISTRY_LOADED));
    const stale = LABEL_ANSWERS.registry_stale;
    const saveSpy = vi.spyOn(subjectsApi, "save").mockRejectedValueOnce(await thrown(stale));
    vi.spyOn(subjectsApi, "load").mockResolvedValue(REGISTRY_LOADED);
    answerPrompt("husk", "one husk", "husk", "one husk");
    renderToolbar();

    openSubjectMenu();
    await act(() => Promise.resolve(fireEvent.click(screen.getByText("New subject"))));

    const key = refusedRegistryKey("new subject", useStore.getState().gui.dataset!.dataset_root);
    expect(useStore.getState().notifications).toEqual([
      expect.objectContaining({
        kind: "failure",
        level: "error",
        sentence: `Could not add the subject: ${stale.body.detail}`,
        key,
      }),
    ]);
    expect(screen.queryByTestId("entry-in-place")).toBeNull();

    saveSpy.mockResolvedValue(REGISTRY_SAVED);
    openSubjectMenu();
    await act(() => Promise.resolve(fireEvent.click(screen.getByText("New subject"))));
    expect(useStore.getState().notifications).toEqual([
      expect.objectContaining({ key: undefined }),
    ]);
  });

  it("gives the subject control the id focus returns to once a refused new subject is dismissed", () => {
    seedDataset();
    renderToolbar();
    expect(screen.getByRole("button", { name: /select subject/ })).toHaveAttribute(
      "id",
      SUBJECT_CONTROL_ID,
    );
  });

  it("reverts the optimistically set active subject when the save is refused", async () => {
    seedDataset();
    act(() => {
      adoptLoad(REGISTRY_LOADED);
      useStore.getState().setActiveSubject(SERVED_NAME);
    });
    vi.spyOn(subjectsApi, "save").mockRejectedValue(await thrown(LABEL_ANSWERS.registry_stale));
    vi.spyOn(subjectsApi, "load").mockResolvedValue(REGISTRY_LOADED);
    answerPrompt("husk", "one husk");
    renderToolbar();

    // The served subject is already active, so the pill reads its name rather than the default
    // placeholder.
    fireEvent.click(screen.getByRole("button", { name: SUBJECT_PILL }));
    await act(() => Promise.resolve(fireEvent.click(screen.getByText("New subject"))));

    // "husk" was set optimistically as active; the refusal must not leave it active.
    expect(useStore.getState().gui.active_subject).toBe(SERVED_NAME);
  });

  it("adopts the committed registry and keeps the active subject when the save's audit line is lost", async () => {
    seedDataset();
    act(() => {
      adoptLoad(REGISTRY_LOADED);
      useStore.getState().setActiveSubject(SERVED_NAME);
    });
    const gap = LABEL_ANSWERS.registry_audit_gap;
    vi.spyOn(subjectsApi, "save").mockRejectedValue(await thrown(gap));
    answerPrompt("husk", "one husk");
    renderToolbar();

    // The served subject is already active, so the pill reads its name rather than the default
    // placeholder.
    fireEvent.click(screen.getByRole("button", { name: SUBJECT_PILL }));
    await act(() => Promise.resolve(fireEvent.click(screen.getByText("New subject"))));

    // The committed body is adopted as though the save had answered 200, and the optimistic
    // active subject is kept rather than reverted (unlike an ordinary refusal above).
    expect(tokenOf(useStore.getState().registry.version)).toBe(gap.body.detail.what.version);
    expect(useStore.getState().gui.active_subject).toBe("husk");
  });
});

describe("AnnotateToolbar subject menu attributes", () => {
  it("holds the active subject's attributes under the subject list, absent with no subject", () => {
    openTestProject(selected({ count: 0 }));
    act(() => useStore.getState().setRegistry(SERVED, UNSTORED));
    renderToolbar();
    fireEvent.click(screen.getByRole("button", { name: /select subject/ }));
    expect(screen.queryByTestId("subject-attributes")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: SERVED_PILL }));
    fireEvent.click(screen.getByRole("button", { name: SERVED_PILL }));
    expect(screen.getByTestId("subject-attributes")).toBeInTheDocument();
    expect(screen.getByText(`${SERVED_NAME} attributes`)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Add attribute" })).toBeInTheDocument();
  });

  it("holds no per-shape value select inside the menu", () => {
    const [declared] = Object.keys(SERVED_ATTRIBUTES);
    openOnLoadedPhotograph();
    act(() => {
      useStore.getState().setRegistry(SERVED, UNSTORED);
      useStore.getState().setActiveSubject(SERVED_NAME);
    });
    renderToolbar(NO_BAND_CHOICE, { focused: focusedNewBox() });
    fireEvent.click(screen.getByRole("button", { name: SERVED_PILL }));
    expect(screen.queryByRole("combobox", { name: declared })).toBeNull();
  });
});

/** Put a box of the served subject holding no value on the canvas, and answer it as the focused
 *  item. */
function focusedNewBox(): ReviewItem {
  act(() =>
    useStore
      .getState()
      .add("boxes", { x1: 0, y1: 0, x2: 5, y2: 5, subject: SERVED_NAME, attributes: {} }),
  );
  const { canvas } = useStore.getState();
  const item = reviewItems({
    canvas,
    proposals: [],
    matches: NO_MATCHES,
    reviewing: false,
    flags: canvas.flags,
  }).at(-1);
  if (!item) throw new Error("the canvas holds no item");
  return item;
}

describe("AnnotateToolbar attribute value row", () => {
  const [[DECLARED, { values: VALUES }]] = Object.entries(SERVED_ATTRIBUTES);
  /** The row's button for the `i`th value, by the digit it is chosen with. */
  const valueButton = (i: number) =>
    screen.getByRole("button", { name: new RegExp(`^${i + 1} ${VALUES[i]},`) });

  beforeEach(() => {
    openOnLoadedPhotograph();
    act(() => {
      useStore.getState().setRegistry(SERVED, UNSTORED);
      useStore.getState().setActiveSubject(SERVED_NAME);
    });
  });

  /** The row's control that clears a value, chosen with 0. */
  const unsetButton = () => screen.getByRole("button", { name: /^0 unset,/ });

  it("shows 0 unset then the active subject's values, each with its digit, unset pressed until a value is chosen", () => {
    renderToolbar();
    const row = screen.getByRole("group", { name: DECLARED });
    expect(Array.from(row.querySelectorAll("button"), (b) => b.getAttribute("aria-label"))).toEqual(
      ["0 unset", ...VALUES.map((v, i) => `${i + 1} ${v}`)].map(
        (text) => `${text}, ${DECLARED} new boxes take`,
      ),
    );
    expect(unsetButton()).toHaveAttribute("aria-pressed", "true");
    VALUES.forEach((_, i) => expect(valueButton(i)).toHaveAttribute("aria-pressed", "false"));
  });

  it("is absent on a subject that declares no attribute", () => {
    act(() => useStore.getState().setRegistry(BARE_REGISTRY, UNSTORED));
    renderToolbar();
    expect(screen.queryByRole("group", { name: DECLARED })).toBeNull();
  });

  it("with nothing focused, chooses the active value, keeps it pressed again, and clears it by 0 unset", () => {
    renderToolbar();
    fireEvent.click(valueButton(1));
    expect(useStore.getState().activeValues[SERVED_NAME]).toEqual({ [DECLARED]: VALUES[1] });
    expect(valueButton(1)).toHaveAttribute("aria-pressed", "true");

    fireEvent.click(valueButton(1));
    expect(useStore.getState().activeValues[SERVED_NAME]).toEqual({ [DECLARED]: VALUES[1] });

    fireEvent.click(unsetButton());
    expect(useStore.getState().activeValues[SERVED_NAME]).toEqual({});
    expect(unsetButton()).toHaveAttribute("aria-pressed", "true");
  });

  it("keeps the focused box's value when it is pressed again, and clears it by 0 unset", () => {
    const focused = focusedNewBox();
    renderToolbar(NO_BAND_CHOICE, { focused });
    fireEvent.click(valueButton(0));
    fireEvent.click(valueButton(0));
    expect(useStore.getState().canvas.boxes.at(-1)?.attributes).toEqual({
      [DECLARED]: VALUES[0],
    });

    fireEvent.click(unsetButton());
    expect(useStore.getState().canvas.boxes.at(-1)?.attributes).toEqual({});
    expect(useStore.getState().activeValues[SERVED_NAME]).toEqual({});
  });

  it("sets the focused box's value with one click, which becomes the active value", () => {
    const focused = focusedNewBox();
    renderToolbar(NO_BAND_CHOICE, { focused });
    fireEvent.click(valueButton(0));

    expect(useStore.getState().canvas.boxes.at(-1)?.attributes).toEqual({
      [DECLARED]: VALUES[0],
    });
    expect(useStore.getState().activeValues[SERVED_NAME]).toEqual({ [DECLARED]: VALUES[0] });
    expect(valueButton(0)).toHaveAttribute("aria-pressed", "true");
  });

  it("opens help from its Help button", () => {
    render(<HelpOverlay activeTab="annotate" />);
    renderToolbar();
    fireEvent.click(screen.getByRole("button", { name: "Help" }));
    expect(useStore.getState().helpOpen).toBe(true);
    expect(screen.getByRole("dialog", { name: "Shortcuts" })).toHaveTextContent(
      "Draw a box (box mode)",
    );
  });
});

describe("AnnotateToolbar band picker (progressive disclosure)", () => {
  it("is absent with no bandsInfo at all (a project with no channel-count fact yet)", () => {
    renderToolbar(bandChoiceOf(null));
    expect(screen.queryByLabelText("R band")).not.toBeInTheDocument();
  });

  it("is hidden for a frame the server displays plain", () => {
    renderToolbar(bandChoiceOf(PLAIN));
    expect(screen.queryByLabelText("R band")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Band")).not.toBeInTheDocument();
  });

  it("is shown for a >3-band (multispectral) dataset", () => {
    renderToolbar(bandChoiceOf(FOUR_BANDS));
    expect(screen.getByLabelText("R band")).toBeInTheDocument();
    expect(screen.getByLabelText("G band")).toBeInTheDocument();
    expect(screen.getByLabelText("B band")).toBeInTheDocument();
  });
});

function seedSubject(subject: string) {
  openTestProject(selected({ subject, count: 1 }));
}

describe("AnnotateToolbar image stepping", () => {
  it("leaves the focused item behind on the image it left", () => {
    openTestProject(selected({ count: 2 }));
    useStore
      .getState()
      .setFocus({ kind: "proposal", index: 3, bucket: ANNOTATE_ANSWERS.buckets.review });
    expect(useStore.getState().canvas.focus).not.toBeNull();
    renderToolbar();

    fireEvent.click(screen.getByRole("button", { name: "Next image" }));

    expect(useStore.getState().gui.dataset?.current_image_index).toBe(1);
    expect(useStore.getState().canvas.focus).toBeNull();
  });
});

describe("AnnotateToolbar image filter", () => {
  it("names each filter with its count and steps through the kept images only", () => {
    // The produced states: the first negative, the second partial, the fifth complete.
    const { states } = ANNOTATE_ANSWERS.marked_states;
    const held = Object.values(states);
    const counted = (kept: (state: SubjectState) => boolean) => held.filter(kept).length;
    openTestProject(selected({ subject: SELECTED_SUBJECT }));
    act(() => useStore.getState().setImageStates(states));
    renderToolbar();
    const filter = screen.getByRole("combobox", { name: "Images" });
    expect(Array.from(filter.querySelectorAll("option"), (o) => o.textContent)).toEqual([
      `all (${held.length})`,
      `unannotated (${counted((s) => s === "unannotated")})`,
      `in progress (${counted((s) => s === "partial")})`,
      `complete (${counted((s) => s === "complete" || s === "negative")})`,
      "rank a review queue",
    ]);

    const kept = held.flatMap((s, i) => (s === "complete" || s === "negative" ? [i] : []));
    fireEvent.change(filter, { target: { value: "complete" } });
    expect(screen.getByRole("textbox", { name: "Image position" })).toHaveValue("1");
    fireEvent.click(screen.getByRole("button", { name: "Next image" }));
    expect(useStore.getState().gui.dataset?.current_image_index).toBe(kept[1]);
    expect(screen.getByRole("button", { name: "Next image" })).toBeDisabled();
  });
});

describe("AnnotateToolbar review queue", () => {
  const { completed: COMPLETED, failed: FAILED, launched: LAUNCHED } = QUEUE_ANSWERS;
  const [MODEL] = REGISTERED_MODELS.models;
  const [RANKED] = [COMPLETED.state].flatMap((s) => (s.status === "completed" ? [s.ranked] : []));
  const [FAILED_ERROR] = [FAILED.state].flatMap((s) => (s.status === "failed" ? [s.error] : []));
  const QUEUE_SELECTION = QUEUE_ANSWERS.selection.selection;
  const imagesSelect = () => screen.getByRole("combobox", { name: "Images" });
  const at = () => useStore.getState().gui.dataset?.current_image_index;
  /** The value names a served scorer's values schema lists under its properties, in order. */
  const valueNames = (scorer: ScorerEntry) =>
    Object.keys(scorer.values_schema.properties as object);

  /** Open the launch from the Images select and wait for its scorers, the catalog the completed
   *  queue's stated scorer was registered in, to load. */
  async function openLaunch() {
    vi.spyOn(resultsApi, "registeredModels").mockResolvedValue(REGISTERED_MODELS);
    vi.spyOn(api.annotate, "scorers").mockResolvedValue(QUEUE_ANSWERS.stated_scorers);
    fireEvent.change(imagesSelect(), { target: { value: "rank_queue" } });
    await screen.findByRole("option", { name: "combined" });
    await screen.findByRole("option", { name: MODEL.entry.name });
  }

  it("lists a failed scorers read in the notifications area, standing on no key", async () => {
    openTestProject(QUEUE_SELECTION);
    vi.spyOn(resultsApi, "registeredModels").mockResolvedValue(REGISTERED_MODELS);
    vi.spyOn(api.annotate, "scorers").mockRejectedValue(new Error("network down"));
    renderToolbar();
    fireEvent.change(imagesSelect(), { target: { value: "rank_queue" } });

    await waitFor(() =>
      expect(useStore.getState().notifications).toEqual([
        expect.objectContaining({
          kind: "failure",
          level: "error",
          sentence: "Could not read the scorers: network down",
          key: undefined,
        }),
      ]),
    );
  });

  it("launches with the values the person states, none prefilled, and walks the completed queue in rank order", async () => {
    openTestProject(QUEUE_SELECTION);
    const launch = vi.spyOn(api.annotate, "launchQueue").mockResolvedValue(LAUNCHED);
    vi.spyOn(api.annotate, "queueJob")
      .mockResolvedValueOnce(QUEUE_ANSWERS.running)
      .mockResolvedValue(COMPLETED);
    renderToolbar();
    await openLaunch();

    const rank = screen.getByRole("button", { name: "Rank" });
    expect(screen.getByLabelText("Budget")).toHaveValue(null);
    expect(screen.getByLabelText("Reason")).toHaveValue("");
    expect(rank).toBeDisabled();

    fireEvent.change(screen.getByRole("combobox", { name: "Scorer" }), {
      target: { value: "combined" },
    });
    for (const name of valueNames(
      QUEUE_ANSWERS.stated_scorers.scorers.find((s) => s.name === "combined")!,
    )) {
      expect(screen.getByLabelText(name)).toHaveValue("");
    }
    fireEvent.change(screen.getByRole("combobox", { name: "Model" }), {
      target: { value: MODEL.entry.checkpoint_path },
    });
    fireEvent.change(screen.getByRole("combobox", { name: "Scorer" }), {
      target: { value: RANKED.scorer.name },
    });
    fireEvent.change(screen.getByLabelText("Budget"), { target: { value: String(RANKED.budget) } });
    expect(rank).toBeDisabled();
    fireEvent.change(screen.getByLabelText("Reason"), { target: { value: RANKED.rationale } });
    fireEvent.click(rank);

    await waitFor(() => expect(launch).toHaveBeenCalledOnce());
    expect(launch.mock.calls[0][0]).toEqual({
      checkpoint_path: MODEL.entry.checkpoint_path,
      scorer: RANKED.scorer,
      budget: RANKED.budget,
      rationale: RANKED.rationale,
    });

    await waitFor(
      () => expect(useStore.getState().annotateUi.reviewQueue?.state).toEqual(COMPLETED.state),
      { timeout: 5000 },
    );
    const names = QUEUE_SELECTION.images.map((image) => image.name);
    const walked: string[] = [];
    const position = screen.getByRole("textbox", { name: "Image position" });
    fireEvent.change(position, { target: { value: "1" } });
    fireEvent.keyDown(position, { key: "Enter" });
    walked.push(names[at()!]);
    while (!screen.getByRole("button", { name: "Next image" }).hasAttribute("disabled")) {
      fireEvent.click(screen.getByRole("button", { name: "Next image" }));
      walked.push(names[at()!]);
    }
    expect(walked).toEqual(RANKED.queue.map((entry) => entry.image));
  });

  /** Open the launch over the typed catalog, choose its model and the typed scorer, and state
   *  `typed` for each of its parameters with the budget and reason; return the Rank button. */
  async function stateTyped(typed: Record<string, string>) {
    renderToolbar();
    vi.spyOn(resultsApi, "registeredModels").mockResolvedValue(REGISTERED_MODELS);
    vi.spyOn(api.annotate, "scorers").mockResolvedValue(QUEUE_ANSWERS.typed_scorers);
    fireEvent.change(imagesSelect(), { target: { value: "rank_queue" } });
    await screen.findByRole("option", { name: TYPED.name });
    await screen.findByRole("option", { name: MODEL.entry.name });
    fireEvent.change(screen.getByRole("combobox", { name: "Model" }), {
      target: { value: MODEL.entry.checkpoint_path },
    });
    fireEvent.change(screen.getByRole("combobox", { name: "Scorer" }), {
      target: { value: TYPED.name },
    });
    for (const [name, text] of Object.entries(typed)) {
      fireEvent.change(screen.getByLabelText(new RegExp(`^${name}`)), { target: { value: text } });
    }
    fireEvent.change(screen.getByLabelText("Budget"), { target: { value: String(RANKED.budget) } });
    fireEvent.change(screen.getByLabelText("Reason"), { target: { value: RANKED.rationale } });
    return screen.getByRole("button", { name: "Rank" });
  }

  // The typed sample factory's parameters, by the JSON type each schema admits: a boolean, an
  // array of numbers and a number or null.
  const TYPED = QUEUE_ANSWERS.typed_scorers.scorers.find((s) => s.name === "typed")!;
  const [FLAG, WEIGHTS, CAP] = valueNames(TYPED);

  it("states each value as the JSON type its parameter's schema admits", async () => {
    openTestProject(QUEUE_SELECTION);
    const launch = vi.spyOn(api.annotate, "launchQueue").mockResolvedValue(LAUNCHED);
    vi.spyOn(api.annotate, "queueJob").mockResolvedValue(COMPLETED);

    const rank = await stateTyped({ [FLAG]: "false", [WEIGHTS]: "[1, 2.5]", [CAP]: "0.5" });
    fireEvent.click(rank);

    await waitFor(() => expect(launch).toHaveBeenCalledOnce());
    expect(launch.mock.calls[0][0].scorer).toEqual({
      name: TYPED.name,
      [FLAG]: false,
      [WEIGHTS]: [1, 2.5],
      [CAP]: 0.5,
    });
  });

  it("shows a refused launch's refusal as the launch route wrote it, holding no job", async () => {
    openTestProject(QUEUE_SELECTION);
    const refused = await thrown(QUEUE_ANSWERS.refused_launch);
    vi.spyOn(api.annotate, "launchQueue").mockRejectedValue(refused);

    const rank = await stateTyped({ [CAP]: "half" });
    fireEvent.click(rank);

    expect((await screen.findByRole("alert")).textContent).toBe(refused.message);
    expect(useStore.getState().annotateUi.reviewQueue).toBeNull();
  });

  it("walks every image of a capture the queue did not rank, though it completes there", async () => {
    openTestProject(QUEUE_SELECTION);
    useStore.getState().setReviewQueue(LAUNCHED);
    useStore.getState().setImageFilter("queue");
    let complete = () => {};
    vi.spyOn(api.annotate, "queueJob").mockImplementation(
      () =>
        new Promise((resolve) => {
          complete = () => resolve(COMPLETED);
        }),
    );
    renderToolbar();

    const later = QUEUE_ANSWERS.later_selection.selection;
    act(() => openTestProject(later));
    await waitFor(() => expect(api.annotate.queueJob).toHaveBeenCalled(), { timeout: 5000 });
    act(() => complete());
    await waitFor(() =>
      expect(useStore.getState().annotateUi.reviewQueue?.state).toEqual(COMPLETED.state),
    );

    expect(imagesSelect()).toHaveValue("all");
    expect(screen.getByRole("textbox", { name: "Image position" })).toHaveValue("1");
  });

  it("lists a failed job's error as the backend wrote it in one entry, holding no ordering, and the same end read again adds none", async () => {
    openTestProject(QUEUE_SELECTION);
    useStore.getState().setReviewQueue(LAUNCHED);
    const read = vi.spyOn(api.annotate, "queueJob").mockResolvedValue(FAILED);
    renderToolbar();

    await waitFor(
      () =>
        expect(useStore.getState().notifications.map((e) => [e.kind, e.sentence])).toEqual([
          ["job", FAILED_ERROR],
        ]),
      { timeout: 5000 },
    );
    expect(useStore.getState().annotateUi.imageFilter).toBe("all");
    expect(screen.queryByRole("option", { name: /^review queue/ })).toBeNull();

    act(() => useStore.getState().setReviewQueue(LAUNCHED));
    await waitFor(() => expect(read).toHaveBeenCalledTimes(2), { timeout: 5000 });
    await waitFor(() =>
      expect(useStore.getState().annotateUi.reviewQueue?.state).toEqual(FAILED.state),
    );
    expect(useStore.getState().notifications).toHaveLength(1);
  });

  it("lists a failed read of the job as its one entry and drops the held job", async () => {
    openTestProject(QUEUE_SELECTION);
    useStore.getState().setReviewQueue(LAUNCHED);
    vi.spyOn(api.annotate, "queueJob").mockRejectedValue(new TypeError("Failed to fetch"));
    renderToolbar();

    await waitFor(
      () =>
        expect(useStore.getState().notifications).toEqual([
          expect.objectContaining({
            kind: "job",
            level: "error",
            sentence: "Failed to fetch",
            key: `review-queue:${LAUNCHED.job_id}`,
          }),
        ]),
      { timeout: 5000 },
    );
    expect(useStore.getState().annotateUi.reviewQueue).toBeNull();
  });

  it("offers a held queue only on the capture it ranked", () => {
    useStore.getState().setReviewQueue(COMPLETED);
    useStore.getState().setImageFilter("queue");
    openTestProject(QUEUE_ANSWERS.later_selection.selection);
    renderToolbar();

    expect(screen.queryByRole("option", { name: /^review queue/ })).toBeNull();
    expect(imagesSelect()).toHaveValue("all");

    cleanup();
    openTestProject(QUEUE_SELECTION);
    useStore.getState().setImageFilter("queue");
    renderToolbar();
    expect(
      screen.getByRole("option", { name: `review queue (${RANKED.queue.length})` }),
    ).toBeInTheDocument();
  });
});

describe("AnnotateToolbar Complete toggle", () => {
  it("reads checked from the served state, with or without annotations", () => {
    seedSubject(SELECTED_SUBJECT);
    renderToolbar(NO_BAND_CHOICE, { subjectState: "negative" });
    expect(screen.getByRole("checkbox", { name: /Complete/ })).toBeChecked();
    cleanup();
    renderToolbar(NO_BAND_CHOICE, { subjectState: "partial" });
    expect(screen.getByRole("checkbox", { name: /Complete/ })).not.toBeChecked();
  });

  it("asks the tab to mark or withdraw, and is disabled until the document loads", () => {
    seedSubject(SELECTED_SUBJECT);
    const onComplete = vi.fn();
    renderToolbar(NO_BAND_CHOICE, { subjectState: "partial", onComplete });
    fireEvent.click(screen.getByRole("checkbox", { name: /Complete/ }));
    expect(onComplete).toHaveBeenCalledWith(true);
    cleanup();
    renderToolbar(NO_BAND_CHOICE, { subjectState: null, onComplete });
    expect(screen.getByRole("checkbox", { name: /Complete/ })).toBeDisabled();
  });
});
