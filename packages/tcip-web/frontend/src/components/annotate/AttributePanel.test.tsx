import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { subjectsApi } from "@/api/subjects";
import { ATTR_TYPES } from "@/api/types.generated";
import { SubjectsPane } from "@/components/annotate/SubjectsPane";
import { NotificationsPane } from "@/components/Notifications";
import { adoptLoad, refusedRegistryKey, SUBJECT_CONTROL_ID } from "@/lib/registrySave";
import { NO_MATCHES, reviewItems, type ReviewItem } from "@/lib/reviewItems";
import { useStore } from "@/store";
import { loadOf } from "@/test/annotate";
import { RESULTS_ANSWERS } from "@/test/deliveryRecords";
import {
  BARE_REGISTRY,
  LABEL_ANSWERS,
  SERVED_ATTRIBUTES,
  storedOf,
  tokenOf,
  UNSTORED,
} from "@/test/labels";
import { areaEntrySaying, metaLine } from "@/test/notifications";
import { thrown } from "@/test/refusals";
import { openTestProject, RAW_SELECTION, selected } from "@/test/store";
import { TERMINAL_ANSWERS } from "@/test/terminal";

const initialStoreState = useStore.getState();

/** The subject the registry the load route served declares. */
const LOADED = storedOf(LABEL_ANSWERS.registry_loaded);
const [SUBJECT] = Object.keys(LOADED.subjects);

beforeEach(() => {
  useStore.setState(initialStoreState, true);
  // The canvas holds the produced document of the photograph in view, which the panel edits.
  openTestProject(selected({ count: 1 }));
  useStore.getState().loadLabelsIntoCanvas(loadOf(RAW_SELECTION.images[0].path));
  act(() => useStore.getState().setActiveSubject(SUBJECT));
});

afterEach(cleanup);

/** Type `text` into the input labeled `label` and press Enter. */
function enter(label: string, text: string) {
  const input = screen.getByLabelText(label);
  fireEvent.change(input, { target: { value: text } });
  fireEvent.keyDown(input, { key: "Enter" });
}

// Runs outside any act() wrapper so each fireEvent's own act() flushes before the next query;
// only the final submit (fillAttributeDraft's caller wraps that one) kicks off the async save.
function fillAttributeDraft(name: string, values: string[]) {
  fireEvent.click(screen.getByText("Add attribute"));
  fireEvent.change(screen.getByLabelText("attribute name"), { target: { value: name } });
  for (const value of values) enter("attribute value", value);
}

/** Put a box of the active subject, holding no value, on the canvas. */
function addBox() {
  act(() =>
    useStore
      .getState()
      .add("boxes", { x1: 10, y1: 10, x2: 50, y2: 50, subject: SUBJECT, attributes: {} }),
  );
}

const landed = LABEL_ANSWERS.registry_saved;

/** The served subject as declared before any attribute was, and as served with its attribute. */
const BARE = BARE_REGISTRY[SUBJECT];
const DECLARING = LOADED.subjects[SUBJECT];

/** The served subject's one declared attribute, its name and its values. */
const [[DECLARED, { values: DECLARED_VALUES }]] = Object.entries(SERVED_ATTRIBUTES);
const ADD_A_VALUE = new RegExp(`^Add an? ${DECLARED} value$`);

describe("AttributePanel attribute kinds", () => {
  it("offers exactly the kinds the backend's registry declares", () => {
    act(() => useStore.getState().setRegistry({ [SUBJECT]: BARE }, UNSTORED));
    render(<SubjectsPane focused={null} />);
    fireEvent.click(screen.getByText("Add attribute"));
    const options = screen.getByLabelText("attribute type").querySelectorAll("option");
    expect(Array.from(options, (o) => o.value)).toEqual([...ATTR_TYPES]);
    expect(screen.getByRole("combobox", { name: "attribute type" })).toBeInTheDocument();
  });
});

describe("AttributePanel presence", () => {
  it("offers no attribute command and no rating with no active subject", () => {
    act(() => useStore.getState().setRegistry({ [SUBJECT]: DECLARING }, UNSTORED));
    act(() => useStore.getState().setActiveSubject(null));
    render(<SubjectsPane focused={null} />);
    expect(screen.queryByRole("group", { name: DECLARED })).toBeNull();
    expect(screen.queryByRole("button", { name: "Add attribute" })).toBeNull();
    const addRating = screen.getByRole("button", { name: "Add rating" });
    expect(addRating).toHaveAttribute("aria-disabled", "true");
    expect(addRating).not.toBeDisabled();
    expect(addRating).toHaveAccessibleDescription("Choose a subject first");
    fireEvent.click(addRating);
    expect(useStore.getState().canvas.imageAnnotations).toEqual([]);
  });

  it("gives the empty attribute draft's Add and an empty value's Add their reasons as their descriptions", async () => {
    act(() => useStore.getState().setRegistry({ [SUBJECT]: DECLARING }, UNSTORED));
    const saveSpy = vi.spyOn(subjectsApi, "save");
    render(<SubjectsPane focused={null} />);

    fireEvent.click(screen.getByRole("button", { name: "Add attribute" }));
    const addAttribute = screen.getByRole("button", { name: "Add" });
    expect(addAttribute).toHaveAttribute("aria-disabled", "true");
    expect(addAttribute).toHaveAccessibleDescription(
      "Name the attribute and give it at least one value",
    );
    await act(() => Promise.resolve(fireEvent.click(addAttribute)));
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));

    fireEvent.click(screen.getByRole("button", { name: ADD_A_VALUE }));
    const addValue = screen.getByRole("button", { name: "Add" });
    expect(addValue).toHaveAttribute("aria-disabled", "true");
    expect(addValue).toHaveAccessibleDescription("Type a value to add");
    await act(() => Promise.resolve(fireEvent.click(addValue)));
    expect(saveSpy).not.toHaveBeenCalled();
  });

  it("shows the active subject's declared attributes and no per-shape value select", () => {
    act(() => useStore.getState().setRegistry({ [SUBJECT]: DECLARING }, UNSTORED));
    addBox();
    render(<SubjectsPane focused={null} />);
    expect(screen.getByRole("group", { name: DECLARED })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Add attribute" })).toBeInTheDocument();
    expect(screen.queryByRole("combobox", { name: DECLARED })).toBeNull();
    expect(screen.getAllByRole("button", { name: ADD_A_VALUE })).toHaveLength(1);
  });
});

describe("AttributePanel image ratings", () => {
  it("sets a rating's value by its button, keeps it pressed again, and clears it by unset", () => {
    act(() => useStore.getState().setRegistry({ [SUBJECT]: DECLARING }, UNSTORED));
    render(<SubjectsPane focused={null} />);
    fireEvent.click(screen.getByRole("button", { name: "Add rating" }));
    const value = new RegExp(`^${DECLARED_VALUES[1]}, ${DECLARED} of the ${SUBJECT} rating$`);

    fireEvent.click(screen.getByRole("button", { name: value }));
    expect(useStore.getState().canvas.imageAnnotations.at(-1)?.attributes).toEqual({
      [DECLARED]: DECLARED_VALUES[1],
    });
    expect(screen.getByRole("button", { name: value })).toHaveAttribute("aria-pressed", "true");

    fireEvent.click(screen.getByRole("button", { name: value }));
    expect(useStore.getState().canvas.imageAnnotations.at(-1)?.attributes).toEqual({
      [DECLARED]: DECLARED_VALUES[1],
    });

    fireEvent.click(
      screen.getByRole("button", { name: `unset, ${DECLARED} of the ${SUBJECT} rating` }),
    );
    expect(useStore.getState().canvas.imageAnnotations.at(-1)?.attributes).toEqual({});
  });
});

describe("AttributePanel authoring", () => {
  it("posts the grown registry with the loaded version, installs it and counts the unset shapes", async () => {
    act(() => useStore.getState().setRegistry({ [SUBJECT]: BARE }, UNSTORED));
    const saveSpy = vi.spyOn(subjectsApi, "save").mockResolvedValue(landed);
    addBox();
    render(<SubjectsPane focused={null} />);
    fillAttributeDraft("size", ["small", "large"]);
    await act(() => Promise.resolve(fireEvent.click(screen.getByText("Add"))));

    expect(saveSpy).toHaveBeenCalledTimes(1);
    expect(saveSpy.mock.calls[0][0].subjects).toEqual({
      [SUBJECT]: {
        ...BARE,
        attributes: { size: { type: "categorical", values: ["small", "large"] } },
      },
    });
    expect(saveSpy.mock.calls[0][0].version).toEqual(UNSTORED);
    expect(tokenOf(useStore.getState().registry.version)).toBe(landed.version);
    expect(
      screen.getByRole("button", { name: "0 unset, 1 on this image, size new boxes take" }),
    ).toBeInTheDocument();
  });

  it("declares every value entered, the one still in the box included, as one attribute", async () => {
    act(() => useStore.getState().setRegistry({ [SUBJECT]: BARE }, UNSTORED));
    const saveSpy = vi.spyOn(subjectsApi, "save").mockResolvedValue(landed);
    render(<SubjectsPane focused={null} />);
    fillAttributeDraft("opening", ["closed", "half"]);
    fireEvent.change(screen.getByLabelText("attribute value"), { target: { value: "open" } });

    expect(screen.getByText("closed")).toBeInTheDocument();
    expect(screen.getByText("half")).toBeInTheDocument();
    await act(() => Promise.resolve(fireEvent.click(screen.getByText("Add"))));

    expect(saveSpy.mock.calls[0][0].subjects).toEqual({
      [SUBJECT]: {
        ...BARE,
        attributes: { opening: { type: "categorical", values: ["closed", "half", "open"] } },
      },
    });
  });

  it("adds several values to a declared attribute with no shape focused", async () => {
    act(() => useStore.getState().setRegistry({ [SUBJECT]: DECLARING }, UNSTORED));
    const saveSpy = vi.spyOn(subjectsApi, "save").mockResolvedValue(landed);
    render(<SubjectsPane focused={null} />);
    fireEvent.click(screen.getByRole("button", { name: ADD_A_VALUE }));
    await act(() => Promise.resolve(enter(`new ${DECLARED} value`, "half")));
    await act(() => Promise.resolve(enter(`new ${DECLARED} value`, "wide")));

    expect(saveSpy).toHaveBeenCalledTimes(2);
    expect(saveSpy.mock.calls[1][0].subjects).toEqual({
      [SUBJECT]: {
        ...BARE,
        attributes: {
          [DECLARED]: {
            ...SERVED_ATTRIBUTES[DECLARED],
            values: [...DECLARED_VALUES, "half", "wide"],
          },
        },
      },
    });
  });

  it("refuses a name the subject already declares, inline, and posts nothing", async () => {
    act(() => adoptLoad(LABEL_ANSWERS.registry_loaded));
    const saveSpy = vi.spyOn(subjectsApi, "save");
    render(<SubjectsPane focused={null} />);
    fillAttributeDraft(DECLARED, ["large"]);
    await act(() => Promise.resolve(fireEvent.click(screen.getByText("Add"))));

    expect(screen.getByText(`${DECLARED} is already declared.`)).toBeInTheDocument();
    expect(saveSpy).not.toHaveBeenCalled();
  });
});

describe("AttributePanel registry-growing on a lost audit line", () => {
  beforeEach(() => act(() => useStore.getState().setRegistry({ [SUBJECT]: BARE }, UNSTORED)));

  it("adopts the committed registry and lists the gap message as a warning notice on the audit-gap 409", async () => {
    const gap = LABEL_ANSWERS.registry_audit_gap;
    vi.spyOn(subjectsApi, "save").mockRejectedValue(await thrown(gap));

    render(<SubjectsPane focused={null} />);
    fillAttributeDraft("opening", ["closed", "open"]);
    await act(() => Promise.resolve(fireEvent.click(screen.getByText("Add"))));

    // The committed registry is adopted as though the save had answered 200, and the gap
    // itself is listed rather than swallowed, standing on no key since the save landed.
    const { what, message } = gap.body.detail;
    expect(tokenOf(useStore.getState().registry.version)).toBe(what.version);
    expect(useStore.getState().notifications).toEqual([
      expect.objectContaining({
        kind: "notice",
        level: "warning",
        sentence: message,
        key: undefined,
      }),
    ]);
    expect(screen.queryByTestId("entry-in-place")).toBeNull();
  });

  it.each([
    ["says nothing committed", TERMINAL_ANSWERS.start_audit_gap],
    ["says a change committed and carries no registry", RESULTS_ANSWERS.mapping_audit_gap],
  ])("reloads the registry from the server on an audit-gap refusal that %s", async (_name, gap) => {
    vi.spyOn(subjectsApi, "save").mockRejectedValue(await thrown(gap));
    vi.spyOn(subjectsApi, "load").mockResolvedValue(LABEL_ANSWERS.registry_loaded);

    render(<SubjectsPane focused={null} />);
    fillAttributeDraft("opening", ["closed", "open"]);
    await act(() => Promise.resolve(fireEvent.click(screen.getByText("Add"))));

    expect(useStore.getState().registry.subjects).toEqual(LOADED.subjects);
    expect(tokenOf(useStore.getState().registry.version)).toBe(LOADED.version);
    expect(screen.getByTestId("entry-in-place")).toHaveTextContent(gap.body.detail.message);
  });

  it("reloads the registry from the server on an ordinary refusal, unlike the audit-gap case", async () => {
    vi.spyOn(subjectsApi, "save").mockRejectedValue(await thrown(LABEL_ANSWERS.registry_stale));
    const loaded = LABEL_ANSWERS.registry_loaded;
    vi.spyOn(subjectsApi, "load").mockResolvedValue(loaded);

    render(<SubjectsPane focused={null} />);
    fillAttributeDraft("opening", ["closed", "open"]);
    await act(() => Promise.resolve(fireEvent.click(screen.getByText("Add"))));

    expect(useStore.getState().registry.subjects).toEqual(LOADED.subjects);
    expect(tokenOf(useStore.getState().registry.version)).toBe(LOADED.version);
  });

  it("dismissed in place, takes the refused save from the list and puts focus on the panel", async () => {
    vi.spyOn(subjectsApi, "save").mockRejectedValue(await thrown(LABEL_ANSWERS.registry_stale));
    vi.spyOn(subjectsApi, "load").mockResolvedValue(LABEL_ANSWERS.registry_loaded);
    render(<SubjectsPane focused={null} />);
    fillAttributeDraft("opening", ["closed", "open"]);
    await act(() => Promise.resolve(fireEvent.click(screen.getByText("Add"))));

    const entry = screen.getByTestId("entry-in-place");
    fireEvent.click(
      within(entry).getByRole("button", { name: /^Dismiss: Could not update the attributes/ }),
    );
    expect(screen.queryByTestId("entry-in-place")).toBeNull();
    expect(useStore.getState().notifications).toEqual([]);
    expect(screen.getByTestId("subject-attributes")).toHaveFocus();
  });

  it("shows a refused save in the panel and in the area, and in the panel only until the next save lands", async () => {
    const stale = LABEL_ANSWERS.registry_stale;
    const saveSpy = vi.spyOn(subjectsApi, "save").mockRejectedValueOnce(await thrown(stale));
    vi.spyOn(subjectsApi, "load").mockResolvedValue(LABEL_ANSWERS.registry_loaded);

    render(<SubjectsPane focused={null} />);
    fillAttributeDraft("opening", ["closed", "open"]);
    await act(() => Promise.resolve(fireEvent.click(screen.getByText("Add"))));

    const sentence = `Could not update the attributes: ${stale.body.detail}`;
    expect(screen.getByTestId("entry-in-place")).toHaveTextContent(sentence);
    expect(useStore.getState().notifications).toEqual([
      expect.objectContaining({ kind: "failure", level: "error", sentence }),
    ]);

    saveSpy.mockResolvedValue(landed);
    fireEvent.click(screen.getByRole("button", { name: ADD_A_VALUE }));
    await act(() => Promise.resolve(enter(`new ${DECLARED} value`, "half")));

    expect(screen.queryByTestId("entry-in-place")).toBeNull();
    expect(useStore.getState().notifications).toEqual([
      expect.objectContaining({ sentence, key: undefined }),
    ]);
  });

  it("lists a refused save as resolved in the area once the next save lands", async () => {
    const stale = LABEL_ANSWERS.registry_stale;
    const saveSpy = vi.spyOn(subjectsApi, "save").mockRejectedValueOnce(await thrown(stale));
    vi.spyOn(subjectsApi, "load").mockResolvedValue(LABEL_ANSWERS.registry_loaded);
    render(
      <>
        <SubjectsPane focused={null} />
        <NotificationsPane />
      </>,
    );
    fillAttributeDraft("opening", ["closed", "open"]);
    await act(() => Promise.resolve(fireEvent.click(screen.getByText("Add"))));
    const sentence = `Could not update the attributes: ${stale.body.detail}`;
    expect(metaLine(areaEntrySaying(sentence))).not.toMatch(/resolved/);

    saveSpy.mockResolvedValue(landed);
    fireEvent.click(screen.getByRole("button", { name: ADD_A_VALUE }));
    await act(() => Promise.resolve(enter(`new ${DECLARED} value`, "half")));

    expect(metaLine(areaEntrySaying(sentence))).toMatch(/^Error, failure, .+, resolved$/);
  });

  it("takes a refused save from the panel once the next save commits without its audit line, listing it as resolved", async () => {
    const stale = LABEL_ANSWERS.registry_stale;
    const saveSpy = vi.spyOn(subjectsApi, "save").mockRejectedValueOnce(await thrown(stale));
    vi.spyOn(subjectsApi, "load").mockResolvedValue(LABEL_ANSWERS.registry_loaded);

    render(
      <>
        <SubjectsPane focused={null} />
        <NotificationsPane />
      </>,
    );
    fillAttributeDraft("opening", ["closed", "open"]);
    await act(() => Promise.resolve(fireEvent.click(screen.getByText("Add"))));
    const sentence = `Could not update the attributes: ${stale.body.detail}`;
    expect(screen.getByTestId("entry-in-place")).toHaveTextContent(sentence);
    expect(metaLine(areaEntrySaying(sentence))).not.toMatch(/resolved/);

    const gap = LABEL_ANSWERS.registry_audit_gap;
    saveSpy.mockRejectedValue(await thrown(gap));
    fireEvent.click(screen.getByRole("button", { name: ADD_A_VALUE }));
    await act(() => Promise.resolve(enter(`new ${DECLARED} value`, "half")));

    expect(screen.queryByTestId("entry-in-place")).toBeNull();
    expect(useStore.getState().notifications).toEqual([
      expect.objectContaining({ sentence, key: undefined }),
      expect.objectContaining({ sentence: gap.body.detail.message, key: undefined }),
    ]);
    expect(metaLine(areaEntrySaying(sentence))).toMatch(/^Error, failure, .+, resolved$/);
  });
});

describe("SubjectsPane new subject", () => {
  const SERVED = LOADED.subjects;
  const REGISTRY_SAVED = LABEL_ANSWERS.registry_saved;

  beforeEach(() => {
    useStore.setState(initialStoreState, true);
    openTestProject(selected({ count: 0 }));
  });

  /** Answer the name prompt, then the description prompt, each with the next of `answers`. */
  function answerPrompt(...answers: (string | null)[]) {
    const spy = vi.spyOn(window, "prompt");
    for (const answer of answers) spy.mockReturnValueOnce(answer);
    return spy;
  }

  const newSubject = () =>
    act(() =>
      Promise.resolve(fireEvent.click(screen.getByRole("button", { name: "New subject" }))),
    );

  it("registers a typed name with its surrounding whitespace stripped and its description", async () => {
    // An untrimmed registry key would open a second subject that reads as the first.
    act(() => useStore.getState().setRegistry(SERVED, UNSTORED));
    const saveSpy = vi.spyOn(subjectsApi, "save").mockResolvedValue(REGISTRY_SAVED);
    answerPrompt("  husk  ", "one husk");
    render(<SubjectsPane focused={null} />);

    await newSubject();

    expect(Object.keys(useStore.getState().registry.subjects)).toEqual([SUBJECT, "husk"]);
    expect(useStore.getState().gui.active_subject).toBe("husk");
    expect(saveSpy).toHaveBeenCalledTimes(1);
    expect(saveSpy.mock.calls[0][0].subjects).toEqual({
      ...SERVED,
      husk: { description: "one husk" },
    });
  });

  it("adds nothing when the description prompt is dismissed", async () => {
    act(() => useStore.getState().setRegistry(SERVED, UNSTORED));
    const saveSpy = vi.spyOn(subjectsApi, "save").mockResolvedValue(REGISTRY_SAVED);
    answerPrompt("husk", null);
    render(<SubjectsPane focused={null} />);

    await newSubject();

    expect(Object.keys(useStore.getState().registry.subjects)).toEqual([SUBJECT]);
    expect(saveSpy).not.toHaveBeenCalled();
  });

  it("selects an existing subject rather than resetting its attribute definitions", async () => {
    act(() => useStore.getState().setRegistry(SERVED, UNSTORED));
    const saveSpy = vi.spyOn(subjectsApi, "save").mockResolvedValue(REGISTRY_SAVED);
    answerPrompt(SUBJECT);
    render(<SubjectsPane focused={null} />);

    await newSubject();

    expect(useStore.getState().registry.subjects).toEqual(SERVED);
    expect(useStore.getState().gui.active_subject).toBe(SUBJECT);
    expect(saveSpy).not.toHaveBeenCalled();
  });

  it("adds nothing when the prompt is dismissed or answered with only whitespace", async () => {
    act(() => useStore.getState().setRegistry(SERVED, UNSTORED));
    const saveSpy = vi.spyOn(subjectsApi, "save").mockResolvedValue(REGISTRY_SAVED);
    const promptSpy = answerPrompt(null);
    render(<SubjectsPane focused={null} />);

    await newSubject();
    expect(Object.keys(useStore.getState().registry.subjects)).toEqual([SUBJECT]);

    promptSpy.mockReturnValue("   ");
    await newSubject();

    expect(Object.keys(useStore.getState().registry.subjects)).toEqual([SUBJECT]);
    expect(useStore.getState().gui.active_subject).toBeNull();
    expect(saveSpy).not.toHaveBeenCalled();
  });

  it("posts the loaded registry version and stores the version the save returns", async () => {
    act(() => adoptLoad(LABEL_ANSWERS.registry_loaded));
    const saveSpy = vi.spyOn(subjectsApi, "save").mockResolvedValue(REGISTRY_SAVED);
    answerPrompt("husk", "one husk");
    render(<SubjectsPane focused={null} />);

    await newSubject();

    expect(tokenOf(saveSpy.mock.calls[0][0].version)).toBe(LOADED.version);
    expect(tokenOf(useStore.getState().registry.version)).toBe(REGISTRY_SAVED.version);
  });

  it("reloads the registry from the server when the save is refused", async () => {
    act(() => adoptLoad(LABEL_ANSWERS.registry_loaded));
    vi.spyOn(subjectsApi, "save").mockRejectedValue(await thrown(LABEL_ANSWERS.registry_stale));
    vi.spyOn(subjectsApi, "load").mockResolvedValue(LABEL_ANSWERS.registry_loaded);
    answerPrompt("husk", "one husk");
    render(<SubjectsPane focused={null} />);

    await newSubject();

    // The refused optimistic add is discarded in favor of what the server actually holds.
    expect(useStore.getState().registry.subjects).toEqual(LOADED.subjects);
    expect(tokenOf(useStore.getState().registry.version)).toBe(LOADED.version);
  });

  it("stands a refused new subject on the dataset's new-subject key, shown by the canvas and not the pane, until the next add lands", async () => {
    act(() => adoptLoad(LABEL_ANSWERS.registry_loaded));
    const stale = LABEL_ANSWERS.registry_stale;
    const saveSpy = vi.spyOn(subjectsApi, "save").mockRejectedValueOnce(await thrown(stale));
    vi.spyOn(subjectsApi, "load").mockResolvedValue(LABEL_ANSWERS.registry_loaded);
    answerPrompt("husk", "one husk", "husk", "one husk");
    render(<SubjectsPane focused={null} />);

    await newSubject();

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
    await newSubject();
    expect(useStore.getState().notifications).toEqual([
      expect.objectContaining({ key: undefined }),
    ]);
  });

  it("gives the active subject's row the id focus returns to once a refused new subject is dismissed, and New subject the id while none is active", () => {
    act(() => useStore.getState().setRegistry(SERVED, UNSTORED));
    render(<SubjectsPane focused={null} />);
    expect(screen.getByRole("button", { name: "New subject" })).toHaveAttribute(
      "id",
      SUBJECT_CONTROL_ID,
    );

    fireEvent.click(screen.getByRole("button", { name: new RegExp(`^${SUBJECT},`) }));
    expect(screen.getByRole("button", { name: new RegExp(`^${SUBJECT},`) })).toHaveAttribute(
      "id",
      SUBJECT_CONTROL_ID,
    );
    expect(document.querySelectorAll(`#${SUBJECT_CONTROL_ID}`)).toHaveLength(1);
  });

  it("reverts the optimistically set active subject when the save is refused", async () => {
    act(() => {
      adoptLoad(LABEL_ANSWERS.registry_loaded);
      useStore.getState().setActiveSubject(SUBJECT);
    });
    vi.spyOn(subjectsApi, "save").mockRejectedValue(await thrown(LABEL_ANSWERS.registry_stale));
    vi.spyOn(subjectsApi, "load").mockResolvedValue(LABEL_ANSWERS.registry_loaded);
    answerPrompt("husk", "one husk");
    render(<SubjectsPane focused={null} />);

    await newSubject();

    // "husk" was set optimistically as active; the refusal must not leave it active.
    expect(useStore.getState().gui.active_subject).toBe(SUBJECT);
  });

  it("adopts the committed registry and keeps the active subject when the save's audit line is lost", async () => {
    act(() => {
      adoptLoad(LABEL_ANSWERS.registry_loaded);
      useStore.getState().setActiveSubject(SUBJECT);
    });
    const gap = LABEL_ANSWERS.registry_audit_gap;
    vi.spyOn(subjectsApi, "save").mockRejectedValue(await thrown(gap));
    answerPrompt("husk", "one husk");
    render(<SubjectsPane focused={null} />);

    await newSubject();

    // The committed body is adopted as though the save had answered 200, and the optimistic
    // active subject is kept rather than reverted (unlike an ordinary refusal above).
    expect(tokenOf(useStore.getState().registry.version)).toBe(gap.body.detail.what.version);
    expect(useStore.getState().gui.active_subject).toBe("husk");
  });
});

describe("SubjectsPane values", () => {
  /** The pane's button for the `i`th declared value, by the digit it is chosen with. */
  const valueButton = (i: number) =>
    screen.getByRole("button", { name: new RegExp(`^${i + 1} ${DECLARED_VALUES[i]},`) });
  const unsetButton = () => screen.getByRole("button", { name: /^0 unset,/ });

  /** Put a box of the active subject holding no value on the canvas, and answer it as the
   *  focused item. */
  function focusedNewBox(): ReviewItem {
    addBox();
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

  beforeEach(() => act(() => useStore.getState().setRegistry({ [SUBJECT]: DECLARING }, UNSTORED)));

  it("lists no value on a subject that declares no attribute", () => {
    act(() => useStore.getState().setRegistry(BARE_REGISTRY, UNSTORED));
    render(<SubjectsPane focused={null} />);
    expect(screen.queryByRole("group", { name: DECLARED })).toBeNull();
    expect(screen.queryByRole("button", { name: /^0 unset,/ })).toBeNull();
  });

  it("with nothing focused, chooses the active value, keeps it pressed again, and clears it by 0 unset", () => {
    render(<SubjectsPane focused={null} />);
    expect(unsetButton()).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(valueButton(1));
    expect(useStore.getState().activeValues[SUBJECT]).toEqual({ [DECLARED]: DECLARED_VALUES[1] });
    expect(valueButton(1)).toHaveAttribute("aria-pressed", "true");

    fireEvent.click(valueButton(1));
    expect(useStore.getState().activeValues[SUBJECT]).toEqual({ [DECLARED]: DECLARED_VALUES[1] });

    fireEvent.click(unsetButton());
    expect(useStore.getState().activeValues[SUBJECT]).toEqual({});
    expect(unsetButton()).toHaveAttribute("aria-pressed", "true");
  });

  it("keeps the focused box's value when it is pressed again, and clears it by 0 unset", () => {
    const focused = focusedNewBox();
    render(<SubjectsPane focused={focused} />);
    fireEvent.click(valueButton(0));
    fireEvent.click(valueButton(0));
    expect(useStore.getState().canvas.boxes.at(-1)?.attributes).toEqual({
      [DECLARED]: DECLARED_VALUES[0],
    });
    expect(valueButton(0)).toHaveAttribute("aria-pressed", "true");

    fireEvent.click(unsetButton());
    expect(useStore.getState().canvas.boxes.at(-1)?.attributes).toEqual({});
    expect(useStore.getState().activeValues[SUBJECT]).toEqual({});
  });

  it("counts a subject's points with its boxes, polygons and ratings", () => {
    act(() => {
      const s = useStore.getState();
      s.setRegistry({ [SUBJECT]: DECLARING, other: { description: "one other" } }, UNSTORED);
      s.add("points", { x: 1, y: 2, subject: SUBJECT, attributes: {} });
      s.add("points", { x: 3, y: 4, subject: SUBJECT, attributes: {} });
      s.add("points", { x: 5, y: 6, subject: "other", attributes: {} });
      s.add("imageAnnotations", { subject: SUBJECT, attributes: {} });
    });
    render(<SubjectsPane focused={null} />);
    expect(screen.getByRole("button", { name: `${SUBJECT}, 3 on this image` })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "other, 1 on this image" })).toBeInTheDocument();
  });
});
