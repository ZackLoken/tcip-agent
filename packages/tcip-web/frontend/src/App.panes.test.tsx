import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { Panel, PanelEnvelope } from "@/api/types.generated";
// Imported at collection, as App.test.tsx imports the app, so the first transform of every module
// it reaches is held by no hook's or test's timeout; each test then imports a fresh copy.
import "@/App";
import { LABEL_ANSWERS } from "@/test/labels";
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

/** Run the Panes menu's command `name`, reached from the top bar's Panes button. */
function fromPanesMenu(name: string) {
  fireEvent.click(screen.getByRole("button", { name: "Panes" }));
  fireEvent.click(
    within(screen.getByRole("menu", { name: "Panes" })).getByRole("menuitem", { name }),
  );
}

const toggleTerminal = () =>
  fireEvent.click(screen.getByRole("button", { name: "Toggle agent terminal" }));

/** Open the terminal's socket the backend's way, once it exists. */
async function openedSocket(index: number) {
  await waitFor(() => expect(MockWebSocket.instances.length).toBeGreaterThan(index));
  const ws = MockWebSocket.instances[index];
  ws.readyState = 1;
  act(() => ws.onopen?.());
  return ws;
}

describe("App panes beside the work area", () => {
  it("draws the Annotate toolbar and review strip in the command row above the dock, and the status line below it", async () => {
    await loadedPage();
    toggleTerminal();
    const row = await screen.findByRole("toolbar", { name: "Annotate" });
    const dock = document.querySelector<HTMLElement>(".flexlayout__layout")!;
    await within(row).findByRole("button", { name: "Flag" });
    expect(within(row).getByRole("button", { name: "Accept" })).toBeInTheDocument();
    expect(within(row).getByRole("button", { name: /Box/ })).toBeInTheDocument();
    expect(dock).not.toContainElement(row);
    expect(row.compareDocumentPosition(dock) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    const status = screen.getByText(/^Zoom:/);
    expect(dock).not.toContainElement(status);
    expect(dock.compareDocumentPosition(status) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();

    // Each menu the row holds drops from it beside the pane; a window-wide stub may fold Edit and View into More.
    const openers = within(row)
      .getAllByRole("button")
      .filter((button) => button.getAttribute("aria-haspopup") === "menu");
    const names = openers.map((button) => button.textContent);
    expect(names.includes("More") || (names.includes("Edit") && names.includes("View"))).toBe(true);
    for (const opener of openers) {
      fireEvent.click(opener);
      expect(within(row).getByRole("menu")).toBeVisible();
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

  it("keeps the terminal's session when its pane is closed from the Panes menu and opened again", async () => {
    await loadedPage();
    toggleTerminal();
    const first = await openedSocket(0);
    expect(first.url).toContain(SESSION_ID);

    fromPanesMenu("Close agent terminal");
    expect(screen.queryByTestId("terminal-host")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Toggle agent terminal" })).toHaveAttribute(
      "aria-pressed",
      "false",
    );

    toggleTerminal();
    const again = await openedSocket(1);
    expect(again.url).toContain(SESSION_ID);
    expect(terminalApi.createSession).toHaveBeenCalledTimes(1);
    expect(terminalApi.end).not.toHaveBeenCalled();
  });

  it("keeps the work area mounted, the canvas's state and the session through Reset layout and each pane's moves", async () => {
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
    expect([canvas.focus, gui.view]).toEqual([
      { kind: "box", index: 0 },
      { scale: 2, offset_x: 5, offset_y: 7 },
    ]);

    fireEvent.click(screen.getByRole("button", { name: /^Notifications/ }));
    fromPanesMenu("Minimize notifications");
    toggleTerminal();
    fromPanesMenu("Reset layout");

    expect(screen.queryByRole("tab", { name: "Agent terminal" })).not.toBeInTheDocument();
    expect(screen.queryByRole("tab", { name: "Notifications" })).not.toBeInTheDocument();
    expect(screen.getByRole("tabpanel", { name: "Annotate" })).toBe(body);
    expect(useStore.getState().canvas).toBe(canvas);
    expect(useStore.getState().gui.view).toBe(gui.view);
    expect(stateSocket.connect).toHaveBeenCalledTimes(1);
    expect(stateSocket.close).not.toHaveBeenCalled();
    expect(terminalApi.end).not.toHaveBeenCalled();
    expect(useStore.getState().terminalSession).toBe(SESSION_ID);
  });

  it("reads the agent toggle, the Panes menu, then the notifications button at the top bar's right", async () => {
    await loadedPage();
    const toggle = screen.getByRole("button", { name: "Toggle agent terminal" });
    const panes = screen.getByRole("button", { name: "Panes" });
    const notifications = screen.getByRole("button", { name: /^Notifications/ });
    expect(toggle.compareDocumentPosition(panes) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(
      panes.compareDocumentPosition(notifications) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
  });

  it("reaches each pane command by its name from the keyboard, one that cannot run keeping its reason", async () => {
    await loadedPage();
    const panes = screen.getByRole("button", { name: "Panes" });
    panes.focus();
    fireEvent.click(panes);
    const menu = screen.getByRole("menu", { name: "Panes" });
    const names = [
      "Open agent terminal",
      "Minimize agent terminal",
      "Close agent terminal",
      "Open notifications",
      "Minimize notifications",
      "Close notifications",
      "Reset layout",
    ];
    for (const [step, name] of names.entries()) {
      if (step > 0) fireEvent.keyDown(document.activeElement!, { key: "ArrowDown" });
      expect(within(menu).getByRole("menuitem", { name })).toHaveFocus();
    }
    const minimize = within(menu).getByRole("menuitem", { name: "Minimize notifications" });
    expect(minimize).toHaveAttribute("aria-disabled", "true");
    expect(minimize).toHaveAccessibleDescription("The notifications pane is closed.");
    fireEvent.keyDown(document.activeElement!, { key: "Escape" });
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
    expect(panes).toHaveFocus();
  });

  it("restores the arrangement at the next start with the terminal minimized, creating no session", async () => {
    await loadedPage();
    fireEvent.click(screen.getByRole("button", { name: /^Notifications/ }));
    toggleTerminal();
    await openedSocket(0);
    cleanup();

    await loadedPage();
    await screen.findByRole("tabpanel", { name: "Annotate" });

    expect(screen.getByRole("tab", { name: "Agent terminal" })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Notifications" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Toggle agent terminal" })).toHaveAttribute(
      "aria-pressed",
      "false",
    );
    expect(screen.getByRole("button", { name: /^Notifications/ })).toHaveAttribute(
      "aria-expanded",
      "false",
    );
    await act(async () => {});
    expect(terminalApi.createSession).toHaveBeenCalledTimes(1);
    expect(MockWebSocket.instances).toHaveLength(1);
  });
});
