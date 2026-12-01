import {
  act,
  cleanup,
  fireEvent,
  render,
  renderHook,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
// Auto-cleanup needs vitest globals (not enabled here), so clean up explicitly.

import { api } from "@/api/client";
import { resultsApi } from "@/api/inference";
import type { ImageBands, ScorerEntry } from "@/api/types.generated";
import { AnnotateToolbar } from "@/components/AnnotateToolbar";
import { HelpOverlay } from "@/components/HelpOverlay";
import { useBandSelection } from "@/hooks/useBandSelection";
import { NO_BAND_CHOICE, type BandChoice } from "@/lib/bandSelection";
import { useStore } from "@/store";
import type { AnnotateView, SubjectState } from "@/store/types";
import { ANNOTATE_ANSWERS, loadOf } from "@/test/annotate";
import { BAND_ANSWERS } from "@/test/bands";
import { REGISTERED_MODELS } from "@/test/deliveryRecords";
import { LABEL_ANSWERS, SERVED_ATTRIBUTES, storedOf, UNSTORED } from "@/test/labels";
import { QUEUE_ANSWERS } from "@/test/queue";
import { thrown } from "@/test/refusals";
import { openTestProject, RAW_SELECTION, SELECTED_SUBJECT, selected } from "@/test/store";

const initialStoreState = useStore.getState();

const LOADED = storedOf(LABEL_ANSWERS.registry_loaded);

/** The subjects the load route served, and the one subject they declare, by name. */
const SERVED = LOADED.subjects;
const [SERVED_NAME] = Object.keys(SERVED);

/** That `control` is shown disabled and stays focusable, its `reason` its accessible
 *  description and its hover title. */
function expectBlocked(control: HTMLElement, reason: string) {
  expect(control).toHaveAttribute("aria-disabled", "true");
  expect(control).not.toBeDisabled();
  expect(control).toHaveAccessibleDescription(reason);
  expect(control).toHaveAttribute("title", reason);
}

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
  },
) {
  render(
    <AnnotateToolbar
      view={extra?.view ?? { proposals: true, predictions: true }}
      onView={extra?.onView ?? (() => {})}
      predictionsAvailable={extra?.predictionsAvailable ?? false}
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
    expectBlocked(
      screen.getByRole("button", { name: "Propose" }),
      "Click objects or draw boxes around them to hold prompts first",
    );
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
    expectBlocked(screen.getByRole("button", { name: "Find" }), "A prompt is being sent");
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

  it("Snap and Stream stay polygon-only in point mode (they have no meaning for a point)", () => {
    renderToolbar();
    fireEvent.click(modeButton("Point"));
    openEdit();
    expectBlocked(
      screen.getByRole("menuitemcheckbox", { name: "Snap" }),
      "Snap: in polygon mode only",
    );
    expectBlocked(
      screen.getByRole("menuitemcheckbox", { name: "Stream" }),
      "Stream: in polygon mode only",
    );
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
    expectBlocked(
      screen.getByRole("menuitemcheckbox", { name: "Predictions" }),
      "Choose predictions on the project card",
    );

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
    expectBlocked(cutItem, "Cut: in polygon mode only");
  });

  it("states the how-to once enabled, in polygon mode", () => {
    renderToolbar();
    fireEvent.click(modeButton("Polygon"));
    openEdit();
    const cutItem = screen.getByRole("menuitemcheckbox", { name: "Cut" });
    expect(cutItem).not.toHaveAttribute("aria-disabled");
    expect(cutItem).toHaveAttribute(
      "title",
      "Click two points on either side of the selected polygon to split it (x)",
    );
  });
});

describe("AnnotateToolbar subject and values", () => {
  it("holds no subject control and no attribute value, which the Subjects pane holds", () => {
    openOnLoadedPhotograph();
    act(() => {
      useStore.getState().setRegistry(SERVED, UNSTORED);
      useStore.getState().setActiveSubject(SERVED_NAME);
    });
    renderToolbar();
    const [declared] = Object.keys(SERVED_ATTRIBUTES);
    expect(screen.queryByRole("button", { name: new RegExp(SERVED_NAME) })).toBeNull();
    expect(screen.queryByRole("group", { name: declared })).toBeNull();
    expect(screen.queryByRole("button", { name: /unset/ })).toBeNull();
  });
});

describe("AnnotateToolbar Help", () => {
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

describe("AnnotateToolbar on one line", () => {
  // jsdom lays nothing out and loads no stylesheet, so each control's width is stubbed below,
  // in its full and its compact form, read from what the control renders; padding and the gap
  // between controls read as zero. The full widths are the ones measured on a scratch project.
  const FULL: Record<string, number> = {
    tools: 232,
    prompt: 89,
    edit: 46,
    view: 51,
    save: 63,
    bands: 120,
    name: 295,
    images: 153,
    complete: 75,
    help: 53,
    more: 56,
  };
  const COMPACT: Record<string, number> = { tools: 96, name: 230, help: 30 };
  /** Prompt armed, its phrase box, Find and Propose beside the toggle. */
  const ARMED_PROMPT = 400;
  let rowWidth = 0;
  let resized: ResizeObserverCallback[] = [];

  /** Whether the control `el` renders its compact form. */
  function compact(el: HTMLElement): boolean {
    const key = el.dataset.fit;
    if (key === "tools") return !el.textContent?.includes("Point");
    if (key === "help") return el.textContent === "?";
    if (key === "name") return !!el.querySelector<HTMLElement>("span[title]")?.style.maxWidth;
    return false;
  }

  beforeEach(() => {
    resized = [];
    vi.stubGlobal(
      "ResizeObserver",
      class {
        constructor(callback: ResizeObserverCallback) {
          resized.push(callback);
        }
        observe() {}
        unobserve() {}
        disconnect() {}
      },
    );
    vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockImplementation(function (
      this: HTMLElement,
    ) {
      return this.firstElementChild?.getAttribute("data-fit") === "tools" ? rowWidth : 0;
    });
    vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (
      this: HTMLElement,
    ) {
      const key = this.dataset.fit;
      const width = !key
        ? 0
        : key.startsWith("divider")
          ? 1
          : key === "prompt" && this.querySelector('[aria-label="Phrase"]')
            ? ARMED_PROMPT
            : (compact(this) ? COMPACT : FULL)[key];
      return {
        width,
        height: 30,
        x: 0,
        y: 0,
        top: 0,
        left: 0,
        right: width,
        bottom: 30,
      } as DOMRect;
    });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  /** Make the row `width` wide and let it measure itself again. */
  function narrowTo(width: number) {
    rowWidth = width;
    act(() => resized.forEach((callback) => callback([], {} as ResizeObserver)));
  }

  /** Whether the control `key` names stands on the row, which an open More menu does not hold. */
  const onRow = (key: string) => document.querySelector(`[data-fit="${key}"]`) !== null;

  /** The steps the row shows taken, sorted by name. */
  function taken(): string[] {
    const name = currentName();
    const steps: [string, boolean][] = [
      ["help", screen.getByRole("button", { name: "Help" }).textContent === "?"],
      ["tools", screen.getByRole("button", { name: "Point" }).textContent === ""],
      ["name", !!screen.getByTitle(name).style.maxWidth],
      ...["prompt", "bands", "images", "edit", "view"].map((key): [string, boolean] => [
        key,
        !onRow(key),
      ]),
    ];
    return steps
      .filter(([, on]) => on)
      .map(([step]) => step)
      .sort();
  }

  const currentName = () => useStore.getState().gui.dataset!.images[0].name;

  it("shrinks Help, the tools and the image name, then folds Prompt, the images filter, Edit and View into More, in that order, and takes each back as the row widens", () => {
    openTestProject(selected({ count: 1 }));
    rowWidth = 2000;
    renderToolbar(NO_BAND_CHOICE);
    // Without a band picker its step is never taken, so it reads as taken throughout.
    const order = ["help", "tools", "name", "prompt", "images", "edit", "view"];
    const full =
      1 +
      1 +
      Object.entries(FULL).reduce(
        (sum, [key, w]) => (key === "bands" || key === "more" ? sum : sum + w),
        0,
      );
    const after = [
      full,
      full - FULL.help + COMPACT.help,
      full - FULL.help + COMPACT.help - FULL.tools + COMPACT.tools,
    ];
    after.push(after[2] - FULL.name + COMPACT.name);
    after.push(after[3] - FULL.prompt + FULL.more);
    after.push(after[4] - FULL.images);
    after.push(after[5] - FULL.edit);
    after.push(after[6] - FULL.view);

    expect(taken()).toEqual(["bands"]);
    after.forEach((width, i) => {
      narrowTo(width - 1);
      expect(taken()).toEqual([...order.slice(0, i + 1), "bands"].sort());
      expect(screen.queryByRole("button", { name: "More" }) !== null).toBe(i >= 3);
    });
    narrowTo(400);
    expect(taken()).toEqual([...order, "bands"].sort());
    narrowTo(2000);
    expect(taken()).toEqual(["bands"]);
  });

  it("folds Prompt once armed past the row's room, and brings it back once disarmed in More", () => {
    openTestProject(selected({ count: 1 }));
    rowWidth = 3000;
    renderToolbar(NO_BAND_CHOICE);
    const full =
      2 +
      Object.entries(FULL).reduce(
        (sum, [key, w]) => (key === "bands" || key === "more" ? sum : sum + w),
        0,
      );
    narrowTo(full + 10);
    expect(taken()).toEqual(["bands"]);

    fireEvent.click(screen.getByRole("button", { name: "Prompt" }));
    narrowTo(full + 10);
    expect(taken()).toEqual(["bands", "help", "name", "prompt", "tools"]);

    fireEvent.click(screen.getByRole("button", { name: "More" }));
    fireEvent.click(
      within(screen.getByRole("group", { name: "Prompt" })).getByRole("button", {
        name: "Prompt",
      }),
    );
    narrowTo(full + 10);
    expect(useStore.getState().annotateUi.prompt).toBe(false);
    expect(taken()).toEqual(["bands"]);
  });

  it("wraps onto further lines, every never-folded control and More inside it, only while they are wider than the row after every step", () => {
    openTestProject(selected({ count: 1 }));
    rowWidth = 3000;
    renderToolbar(NO_BAND_CHOICE);
    const row = screen.getByRole("group", { name: "Tool" }).parentElement!;
    const kept =
      COMPACT.tools + 1 + FULL.save + 1 + COMPACT.name + FULL.complete + COMPACT.help + FULL.more;
    expect(row).not.toHaveClass("flex-wrap");

    narrowTo(kept - 1);
    expect(taken()).toEqual(["bands", "edit", "help", "images", "name", "prompt", "tools", "view"]);
    expect(row).toHaveClass("flex-wrap");
    for (const key of ["tools", "save", "name", "complete", "help", "more"]) {
      expect(row.querySelector(`:scope > [data-fit="${key}"]`)).toBeVisible();
    }

    narrowTo(kept);
    expect(row).not.toHaveClass("flex-wrap");
    expect(taken()).toEqual(["bands", "edit", "help", "images", "name", "prompt", "tools", "view"]);
  });

  it("folds the band picker after Prompt and before the images filter", () => {
    openTestProject(selected({ count: 1 }));
    rowWidth = 3000;
    renderToolbar(bandChoiceOf(FOUR_BANDS));
    expect(taken()).toEqual([]);
    const shrunk =
      2 +
      Object.entries(FULL).reduce((sum, [key, w]) => (key === "more" ? sum : sum + w), 0) -
      (FULL.help - COMPACT.help) -
      (FULL.tools - COMPACT.tools) -
      (FULL.name - COMPACT.name);
    narrowTo(shrunk - FULL.prompt + FULL.more - 1);
    expect(taken()).toEqual(["bands", "help", "name", "prompt", "tools"]);
  });

  it("reaches each folded control from More by its name, and works it there as on the row", () => {
    openTestProject(selected({ count: 1 }));
    rowWidth = 3000;
    renderToolbar(bandChoiceOf(FOUR_BANDS));
    narrowTo(300);
    expect(screen.queryByRole("group", { name: "Prompt" })).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "More" }));
    const prompt = screen.getByRole("group", { name: "Prompt" });
    expect(screen.getByLabelText("R band")).toBeInTheDocument();
    expect(screen.getByRole("group", { name: "Edit" })).toBeInTheDocument();
    expect(screen.queryAllByRole("button", { name: "Edit" })).toHaveLength(0);

    fireEvent.click(within(prompt).getByRole("button", { name: "Prompt" }));
    expect(useStore.getState().annotateUi.prompt).toBe(true);
    fireEvent.click(
      within(screen.getByRole("group", { name: "View" })).getByRole("menuitemcheckbox", {
        name: "Labels",
      }),
    );
    expect(useStore.getState().annotateUi.visible).toBe(false);
    fireEvent.change(screen.getByRole("combobox", { name: "Images" }), {
      target: { value: "complete" },
    });
    expect(useStore.getState().annotateUi.imageFilter).toBe("complete");
    expect(screen.getByRole("button", { name: "More" })).toHaveAttribute("aria-expanded", "true");
  });
});
