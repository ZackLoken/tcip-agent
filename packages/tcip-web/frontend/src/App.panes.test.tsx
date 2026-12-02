import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { Panel, PanelEnvelope } from "@/api/types.generated";
// Imported at collection, as App.test.tsx imports the app, so the first transform of every module
// it reaches is held by no hook's or test's timeout; each test then imports a fresh copy.
import "@/App";
import { SUBJECT_CONTROL_ID } from "@/lib/registrySave";
import { LABEL_ANSWERS, storedOf } from "@/test/labels";
import { openedAs, PICKER, PROJECT_FIXTURES } from "@/test/projectRecords";
import { SUBJECT_SELECT_ANSWER } from "@/test/store";
import { TERMINAL_ANSWERS } from "@/test/terminal";

// What jsdom cannot run and every connection are stood in for, each stand-in one object across a
// re-import of the app, as a reload makes.
const stands = vi.hoisted(() => {
  class MockWebSocket {
    static instances: MockWebSocket[] = [];
    readyState = 0;
    onopen: (() => void) | null = null;
    onmessage: ((ev: { data: unknown }) => void) | null = null;
    onclose: ((ev: { code: number }) => void) | null = null;
    send = vi.fn();
    close = vi.fn();
    constructor(public url: string) {
      MockWebSocket.instances.push(this);
    }
  }
  const emulator = () => ({
    rows: 30,
    cols: 100,
    unicode: { activeVersion: "6" },
    modes: { mouseTrackingMode: "none" },
    open: vi.fn(),
    loadAddon: vi.fn(),
    write: vi.fn(),
    reset: vi.fn(),
    dispose: vi.fn(),
    focus: vi.fn(),
    attachCustomKeyEventHandler: vi.fn(),
    onData: vi.fn(() => ({ dispose: vi.fn() })),
    onResize: vi.fn(() => ({ dispose: vi.fn() })),
  });
  return {
    MockWebSocket,
    emulator,
    stateSocket: {
      connect: vi.fn(),
      close: vi.fn(),
      subscribePanel: vi.fn<(panel: Panel, handler: (e: PanelEnvelope) => void) => () => void>(
        () => () => {},
      ),
    },
    terminalApi: {
      status: vi.fn(),
      createSession: vi.fn(),
      end: vi.fn(),
      handOff: vi.fn(),
      submit: vi.fn(),
    },
  };
});
vi.mock("@/api/ws", () => ({ stateSocket: stands.stateSocket }));
vi.mock("@/hooks/useActiveTabSync", () => ({ useActiveTabSync: vi.fn() }));
vi.mock("konva", () => ({ default: {} }));
vi.mock("react-konva", () => ({
  Group: (props: { children?: React.ReactNode }) => <>{props.children}</>,
  Rect: () => null,
  Line: () => null,
  Circle: () => null,
  Text: () => null,
}));
vi.mock("@/components/Canvas/CanvasStage", () => ({
  CanvasStage: (props: { children?: React.ReactNode }) => (
    <div data-testid="canvas-stage">{props.children}</div>
  ),
}));
vi.mock("@xterm/xterm", () => ({
  Terminal: function () {
    return stands.emulator();
  },
}));
vi.mock("@xterm/addon-fit", () => ({
  FitAddon: function () {
    return { fit: vi.fn() };
  },
}));
vi.mock("@xterm/addon-unicode11", () => ({
  Unicode11Addon: function () {
    return {};
  },
}));
vi.mock("@xterm/addon-web-links", () => ({
  WebLinksAddon: function () {
    return {};
  },
}));
vi.mock("@xterm/xterm/css/xterm.css", () => ({}));
vi.mock("@/api/terminal", () => ({
  terminalApi: stands.terminalApi,
  terminalWsUrl: (id: string) => `ws://test/api/terminal/ws/${id}`,
}));
vi.mock("@/api/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/api/client")>();
  return {
    ...actual,
    api: { ...actual.api, projects: { ...actual.api.projects, list: vi.fn(), open: vi.fn() } },
  };
});

const { MockWebSocket, stateSocket, terminalApi } = stands;
const CAPTURE = SUBJECT_SELECT_ANSWER.selection;
const SESSION_ID = TERMINAL_ANSWERS.launch.session_id;

const WINDOW_RECT = {
  x: 0,
  y: 0,
  top: 0,
  left: 0,
  width: 1280,
  height: 800,
  right: 1280,
  bottom: 800,
};

beforeEach(() => {
  // jsdom lays nothing out, and the docking layout renders a pane only once its container measures.
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue(WINDOW_RECT as DOMRect);
  vi.stubGlobal("WebSocket", MockWebSocket);
  MockWebSocket.instances.length = 0;
  localStorage.clear();
  stateSocket.connect.mockClear();
  stateSocket.close.mockClear();
  terminalApi.status.mockReset().mockResolvedValue(TERMINAL_ANSWERS.status);
  terminalApi.createSession.mockReset().mockResolvedValue(TERMINAL_ANSWERS.launch);
  terminalApi.end.mockReset().mockResolvedValue(TERMINAL_ANSWERS.ended);
  terminalApi.submit.mockReset().mockResolvedValue(null);
});

afterEach(cleanup);

/** The page as a browser load makes it, every module imported anew and the browser's storage kept,
 *  rendered with the person named and Valley farm open on the produced capture, as the picker
 *  leaves it; answers its store. */
async function loadedPage() {
  vi.resetModules();
  const [{ default: App }, { useStore }, { api }, { answerAnnotateMount }, { subjectsApi }] =
    await Promise.all([
      import("@/App"),
      import("@/store"),
      import("@/api/client"),
      import("@/test/annotate"),
      import("@/api/subjects"),
    ]);
  vi.mocked(api.projects.list).mockResolvedValue(PROJECT_FIXTURES.picker);
  answerAnnotateMount();
  vi.spyOn(subjectsApi, "load").mockResolvedValue(LABEL_ANSWERS.registry_loaded);
  useStore.getState().setUser("grower");
  useStore.setState((s) => ({
    openProject: openedAs(PICKER.valley).project,
    gui: { ...s.gui, active_tab: "annotate", dataset: CAPTURE },
  }));
  render(<App />);
  return useStore;
}

/** The subject the produced registry declares, by its name, and its first attribute's values. */
const [[SUBJECT, DECLARED]] = Object.entries(storedOf(LABEL_ANSWERS.registry_loaded).subjects);
const [{ values: VALUES }] = Object.values(DECLARED.attributes ?? {});

/** The top bar's button of the pane named `name`. */
const paneButton = (name: string | RegExp) =>
  within(screen.getByRole("group", { name: "Panes" })).getByRole("button", { name });

const toggleTerminal = () => fireEvent.click(paneButton("Agent terminal"));

/** Open the terminal's socket the backend's way, once it exists. */
async function openedSocket(index: number) {
  await waitFor(() => expect(MockWebSocket.instances.length).toBeGreaterThan(index));
  const ws = MockWebSocket.instances[index];
  ws.readyState = 1;
  act(() => ws.onopen?.());
  return ws;
}

/** Whether `later` follows `earlier` in the document. */
const follows = (earlier: Node, later: Node) =>
  (earlier.compareDocumentPosition(later) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0;

describe("App panes beside the work area", () => {
  it("draws the Annotate toolbar above the dock, the review strip under it, and the status line at the foot", async () => {
    await loadedPage();
    const commands = await screen.findByRole("toolbar", { name: "Annotate" });
    const review = screen.getByRole("toolbar", { name: "Review" });
    const dock = document.querySelector<HTMLElement>(".flexlayout__layout")!;
    await within(review).findByRole("button", { name: "Flag" });
    expect(within(commands).getByRole("button", { name: /Box/ })).toBeInTheDocument();
    expect(within(commands).queryByRole("button", { name: "Flag" })).not.toBeInTheDocument();
    const status = screen.getByText(/^Zoom:/);
    for (const row of [commands, review, status]) expect(dock).not.toContainElement(row);
    expect(follows(commands, dock)).toBe(true);
    expect(follows(dock, review)).toBe(true);
    expect(follows(review, status)).toBe(true);

    // Each menu the command row holds drops from it beside the pane.
    const openers = within(commands)
      .getAllByRole("button")
      .filter((button) => button.getAttribute("aria-haspopup") === "menu");
    for (const opener of openers) {
      fireEvent.click(opener);
      expect(within(commands).getByRole("menu")).toBeVisible();
      fireEvent.click(opener);
    }
  });

  it("gives focus to the tab's body when the toolbar holding it leaves the command row", async () => {
    const useStore = await loadedPage();
    const row = await screen.findByRole("toolbar", { name: "Annotate" });
    const box = await within(row).findByRole("button", { name: /Box/ });
    box.focus();
    act(() => useStore.setState((s) => ({ gui: { ...s.gui, dataset: null } })));
    expect(row).toBeEmptyDOMElement();
    await waitFor(() => expect(screen.getByRole("tabpanel", { name: "Annotate" })).toHaveFocus());
  });

  it("keeps the terminal's session when its pane is closed from its own header and opened again", async () => {
    await loadedPage();
    toggleTerminal();
    const first = await openedSocket(0);
    expect(first.url).toContain(SESSION_ID);

    fireEvent.click(screen.getByRole("button", { name: "Close agent terminal" }));
    expect(screen.queryByTestId("terminal-host")).not.toBeInTheDocument();
    expect(paneButton("Agent terminal")).toHaveAttribute("aria-pressed", "false");

    toggleTerminal();
    const again = await openedSocket(1);
    expect(again.url).toContain(SESSION_ID);
    expect(terminalApi.createSession).toHaveBeenCalledTimes(1);
    expect(terminalApi.end).not.toHaveBeenCalled();
  });

  it("keeps the work area mounted, the canvas's state and the session as each pane opens and closes", async () => {
    const useStore = await loadedPage();
    const body = await screen.findByRole("tabpanel", { name: "Annotate" });
    await screen.findByRole("button", { name: "Flag" });
    act(() => {
      useStore.getState().setFocus({ kind: "box", index: 0 });
      useStore.getState().setView({ scale: 2, offset_x: 5, offset_y: 7 });
    });
    toggleTerminal();
    await openedSocket(0);
    const { canvas, gui } = useStore.getState();

    fireEvent.click(paneButton(/^Notifications/));
    fireEvent.click(paneButton("Help"));
    fireEvent.click(paneButton("Layers"));
    fireEvent.click(screen.getByRole("button", { name: "Close notifications" }));
    toggleTerminal();
    fireEvent.click(paneButton("Help"));

    expect(screen.queryByRole("region", { name: "Agent terminal" })).not.toBeInTheDocument();
    expect(screen.getByRole("tabpanel", { name: "Annotate" })).toBe(body);
    expect(useStore.getState().canvas).toBe(canvas);
    expect(useStore.getState().gui.view).toBe(gui.view);
    expect(stateSocket.connect).toHaveBeenCalledTimes(1);
    expect(stateSocket.close).not.toHaveBeenCalled();
    expect(terminalApi.end).not.toHaveBeenCalled();
    expect(useStore.getState().terminalSession).toBe(SESSION_ID);
  });

  it("restores the arrangement at the next start with the terminal closed, creating no session", async () => {
    await loadedPage();
    fireEvent.click(paneButton(/^Notifications/));
    toggleTerminal();
    await openedSocket(0);
    cleanup();

    await loadedPage();
    await screen.findByRole("tabpanel", { name: "Annotate" });

    expect(await screen.findByRole("region", { name: "Notifications" })).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Agent terminal" })).not.toBeInTheDocument();
    expect(paneButton("Agent terminal")).toHaveAttribute("aria-pressed", "false");
    expect(paneButton(/^Notifications/)).toHaveAttribute("aria-expanded", "true");
    await act(async () => {});
    expect(terminalApi.createSession).toHaveBeenCalledTimes(1);
    expect(MockWebSocket.instances).toHaveLength(1);
  });
});

describe("the Annotate window's layout", () => {
  it("has no menu of panes in the top bar", async () => {
    await loadedPage();
    await screen.findByRole("toolbar", { name: "Annotate" });
    expect(screen.queryByRole("button", { name: /^(Panes|Layout)$/ })).not.toBeInTheDocument();
  });

  it("has an icon button per pane in the top bar: Layers, the terminal, notifications and help", async () => {
    await loadedPage();
    await screen.findByRole("region", { name: "Layers" });
    const buttons = within(screen.getByRole("group", { name: "Panes" })).getAllByRole("button");
    // The notifications button's name also counts the entries new since the area was last open.
    expect(buttons.map((b) => b.getAttribute("aria-label")?.split(",")[0])).toEqual([
      "Layers",
      "Agent terminal",
      "Notifications",
      "Help",
    ]);
    for (const button of buttons) {
      expect(button).toHaveAttribute("title", button.getAttribute("aria-label"));
      expect(button.textContent).not.toMatch(/[A-Za-z]/);
      expect(button.querySelector("svg")).toHaveAttribute("aria-hidden", "true");
    }
  });

  it("holds Layers, the terminal, notifications and help open at once as rows of the right column, help no pop-up", async () => {
    await loadedPage();
    await screen.findByRole("region", { name: "Layers" });
    toggleTerminal();
    fireEvent.click(paneButton(/^Notifications/));
    fireEvent.keyDown(document.body, { key: "?" });

    const names = ["Layers", "Agent terminal", "Notifications", "Help"];
    const regions = await Promise.all(names.map((name) => screen.findByRole("region", { name })));
    const dock = document.querySelector<HTMLElement>(".flexlayout__layout")!;
    for (const region of regions) expect(dock).toContainElement(region);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("heading", { name: "Help" })).toHaveFocus());
    expect(screen.getAllByRole("separator").map((s) => s.getAttribute("aria-orientation"))).toEqual(
      ["vertical", "horizontal", "horizontal", "horizontal"],
    );
  });

  it("lists each subject as one Layers row with its visibility box, swatch, name and count, the active one's values under it, and the flags as a row", async () => {
    await loadedPage();
    const pane = await screen.findByRole("region", { name: "Layers" });
    const list = within(pane).getByRole("list", { name: "Layers" });
    const rows = Array.from(list.querySelectorAll<HTMLElement>(":scope > li"));
    expect(rows).toHaveLength(2);
    const [subject, flags] = rows;
    expect(within(subject).getByRole("checkbox", { name: `Show ${SUBJECT}` })).toBeChecked();
    expect(
      within(subject).getByRole("button", { name: `Change ${SUBJECT} color` }),
    ).toBeInTheDocument();
    const name = within(subject).getByRole("button", {
      name: new RegExp(`^${SUBJECT}, \\d+ on this image$`),
    });
    expect(name).toHaveAttribute("aria-pressed", "true");
    for (const [i, value] of VALUES.entries()) {
      const digit = String(i + 1);
      const button = within(subject).getByRole("button", {
        name: new RegExp(`^${digit} ${value},`),
      });
      expect(button).toHaveTextContent(digit);
    }
    expect(within(flags).getByRole("checkbox", { name: "Show Flags" })).toBeChecked();
    expect(screen.queryByRole("heading", { name: "Subjects" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "View" })).not.toBeInTheDocument();
  });

  it("hides a subject's layer for this page alone, keeping its row", async () => {
    const useStore = await loadedPage();
    const pane = await screen.findByRole("region", { name: "Layers" });
    const show = within(pane).getByRole("checkbox", { name: `Show ${SUBJECT}` });
    const stored = { ...localStorage };
    fireEvent.click(show);
    expect(show).not.toBeChecked();
    expect(useStore.getState().annotateUi.layers.hiddenSubjects).toEqual([SUBJECT]);
    expect({ ...localStorage }).toEqual(stored);
  });

  it("decides from the review strip in the order Flag, Accept, Reject with no source chosen, the source control at its left", async () => {
    await loadedPage();
    const review = screen.getByRole("toolbar", { name: "Review" });
    const decide = await within(review).findByRole("group", { name: "Decide" });
    expect(
      within(decide)
        .getAllByRole("button")
        .map((b) => b.textContent),
    ).toEqual(["Flag", "Accept", "Reject"]);
    const source = within(review).getByRole("combobox", { name: "Review source" });
    expect(source).toHaveValue("");
    expect(within(source).getByRole("option", { name: "None" })).toBeInTheDocument();
    expect(follows(source, decide)).toBe(true);
    expect(within(review).queryByRole("spinbutton", { name: "Confidence floor" })).toBeNull();
  });

  it("shows no image rating on the Annotate screen", async () => {
    await loadedPage();
    await waitFor(() => expect(document.getElementById(SUBJECT_CONTROL_ID)).not.toBeNull());
    expect(screen.queryByRole("button", { name: "Add rating" })).not.toBeInTheDocument();
    expect(screen.queryByText("Image ratings")).not.toBeInTheDocument();
  });

  it("draws a legend of names beside swatches that minimizes, and closes on a press in the canvas", async () => {
    await loadedPage();
    const canvas = await screen.findByTestId("canvas-stage");
    fireEvent.click(screen.getByRole("button", { name: "Legend" }));
    const legend = screen.getByRole("region", { name: "Legend" });
    const minimize = within(legend).getByRole("button", { name: "Minimize legend" });
    await waitFor(() => expect(minimize).toHaveFocus());
    expect(
      within(legend)
        .getAllByRole("listitem")
        .map((row) => row.textContent),
    ).toEqual(VALUES);

    fireEvent.pointerDown(canvas);
    expect(screen.queryByRole("region", { name: "Legend" })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Legend" }));
    fireEvent.click(screen.getByRole("button", { name: "Minimize legend" }));
    expect(screen.queryByRole("region", { name: "Legend" })).not.toBeInTheDocument();
  });
});
