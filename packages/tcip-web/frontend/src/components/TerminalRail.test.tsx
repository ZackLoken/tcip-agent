import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, onTestFinished, vi } from "vitest";

// jsdom lacks xterm's canvas and measurement APIs, so the emulator and its addons are mocked unless
// a test sets `emulator.real`; vi.hoisted makes these exist when the hoisted vi.mock factories run.
const { termInstances, MockTerminal, emulator } = vi.hoisted(() => {
  class MockTerminal {
    static instances: MockTerminal[] = [];
    rows = 30;
    cols = 100;
    unicode = { activeVersion: "6" };
    open = vi.fn();
    loadAddon = vi.fn();
    write = vi.fn();
    reset = vi.fn();
    dispose = vi.fn();
    focus = vi.fn();
    paste = vi.fn();
    getSelection = vi.fn(() => "");
    hasSelection = vi.fn(() => false);
    clearSelection = vi.fn();
    attachCustomKeyEventHandler = vi.fn();
    onData = vi.fn((_cb: (data: string) => void) => ({ dispose: vi.fn() }));
    onResize = vi.fn(() => ({ dispose: vi.fn() }));
    constructor() {
      MockTerminal.instances.push(this);
    }
  }
  // Whether the rail builds a real xterm and its real addons, and the real terminal it built.
  const emulator: { real: boolean; term: import("@xterm/xterm").Terminal | null } = {
    real: false,
    term: null,
  };
  return { termInstances: MockTerminal.instances, MockTerminal, emulator };
});
vi.mock("@xterm/xterm", async (importOriginal) => {
  const xterm = await importOriginal<typeof import("@xterm/xterm")>();
  return {
    Terminal: function (options: import("@xterm/xterm").ITerminalOptions) {
      if (!emulator.real) return new MockTerminal();
      emulator.term = new xterm.Terminal(options);
      return emulator.term;
    },
  };
});
vi.mock("@xterm/addon-fit", async (importOriginal) => {
  const { FitAddon } = await importOriginal<typeof import("@xterm/addon-fit")>();
  return {
    FitAddon: function () {
      return emulator.real ? new FitAddon() : { fit: vi.fn() };
    },
  };
});
vi.mock("@xterm/addon-unicode11", async (importOriginal) => {
  const { Unicode11Addon } = await importOriginal<typeof import("@xterm/addon-unicode11")>();
  return {
    Unicode11Addon: function () {
      return emulator.real ? new Unicode11Addon() : {};
    },
  };
});
vi.mock("@xterm/addon-web-links", async (importOriginal) => {
  const { WebLinksAddon } = await importOriginal<typeof import("@xterm/addon-web-links")>();
  return {
    WebLinksAddon: function () {
      return emulator.real ? new WebLinksAddon() : {};
    },
  };
});
vi.mock("@xterm/xterm/css/xterm.css", () => ({}));

vi.mock("@/api/terminal", () => ({
  terminalApi: {
    status: vi.fn(),
    createSession: vi.fn(),
    end: vi.fn(),
    handOff: vi.fn(),
    submit: vi.fn(),
  },
  terminalWsUrl: (id: string) => `ws://test/api/terminal/ws/${id}`,
}));

import { terminalApi } from "@/api/terminal";
import {
  LAUNCHABLE,
  NOT_RESUMED,
  RESUMED,
  TERMINAL_ENDED_CLOSE_CODE,
  type TerminalEnd,
  type TerminalServedFrame,
  UNLAUNCHABLE,
} from "@/api/types.generated";
import { Dock } from "@/components/Dock";
import { AGENT_NAME } from "@/lib/agentName";
import { closePane, minimizePane, openPane, paneState, TERMINAL } from "@/lib/dock";
import { MAX_BACKOFF_MS } from "@/lib/reconnectingSocket";
import { useStore } from "@/store";
import { RESUME_FAULT_KEY, RESUME_FAULT_SAID } from "@/store/slices/panes";
import { RESULTS_ANSWERS } from "@/test/deliveryRecords";
import { measureWindow } from "@/test/dock";
import { entriesSaying } from "@/test/notifications";
import { thrown } from "@/test/refusals";
import { TERMINAL_ANSWERS } from "@/test/terminal";

/** The browser's WebSocket as the rail's tests stand it in, so no test opens a connection. */
class MockWebSocket {
  static instances: MockWebSocket[] = [];
  static OPEN = 1;
  static CLOSED = 3;
  readyState = 0;
  onopen: (() => void) | null = null;
  onmessage: ((ev: { data: unknown }) => void) | null = null;
  onclose: ((ev: { code: number }) => void) | null = null;
  send = vi.fn();
  close = vi.fn();
  constructor(public url: string) {
    MockWebSocket.instances.push(this);
  }

  /** Drop the socket (server-side or network) with close `code`. */
  drop(code = 1006) {
    this.readyState = MockWebSocket.CLOSED;
    this.onclose?.({ code });
  }
}

const { status: STATUS, launch: LAUNCH, relaunch: RELAUNCH, ended: ENDED } = TERMINAL_ANSWERS;
const [PROVIDER, SECOND] = STATUS.providers;
const FIRST_ID = LAUNCH.session_id;
const SECOND_ID = RELAUNCH.session_id;

type Globals = { IS_REACT_ACT_ENVIRONMENT?: boolean };

// Read before any test overrides them.
const JSDOM_PLATFORM = navigator.platform;
const ACT_ENVIRONMENT = (globalThis as Globals).IS_REACT_ACT_ENVIRONMENT;

/** The terminal's pane, shown by the dock's own open command. */
function openTerminal() {
  openPane(useStore.getState().dockModel, TERMINAL);
}

/** The terminal's pane removed from the arrangement by the dock's own close command. */
function closeTerminal() {
  closePane(useStore.getState().dockModel, TERMINAL);
}

/** The docking layout the window draws, over the store's arrangement, with an empty work area. */
function renderPane() {
  return render(<Dock model={useStore.getState().dockModel} work={null} />);
}

afterEach(cleanup);
beforeEach(() => {
  measureWindow();
  localStorage.clear();
  termInstances.length = 0;
  emulator.real = false;
  emulator.term = null;
  MockWebSocket.instances.length = 0;
  vi.stubGlobal("WebSocket", MockWebSocket);
  // The matchMedia a real xterm's open reads, which jsdom lacks.
  vi.stubGlobal("matchMedia", (media: string) => ({
    matches: false,
    media,
    addListener: vi.fn(),
    removeListener: vi.fn(),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  }));
  useStore.setState({
    user: "grower",
    pendingTerminalMessages: [],
    terminalSession: null,
    terminalPhase: "live",
    terminalProvider: null,
    terminalError: null,
    notifications: [],
  });
  useStore.getState().resetDockLayout();
  openTerminal();
  vi.mocked(terminalApi.status).mockResolvedValue(STATUS);
  vi.mocked(terminalApi.createSession).mockResolvedValue(LAUNCH);
  vi.mocked(terminalApi.end).mockResolvedValue(ENDED);
  vi.mocked(terminalApi.handOff).mockReset().mockResolvedValue(TERMINAL_ANSWERS.handed_off);
  vi.mocked(terminalApi.submit).mockReset().mockResolvedValue(null);
});

/** Ask to end the agent from the header and confirm it. */
function exitAgent() {
  fireEvent.click(screen.getByLabelText("End the agent"));
  fireEvent.click(screen.getByRole("button", { name: "End" }));
}

function submitted(): [string, string][] {
  return vi.mocked(terminalApi.submit).mock.calls.map(([id, { text }]) => [id, text]);
}

/** Give the browser `clipboard` for the running test, removed when the test finishes. */
function withClipboard(clipboard: Partial<Clipboard>) {
  Object.defineProperty(navigator, "clipboard", { value: clipboard, configurable: true });
  onTestFinished(() => void Reflect.deleteProperty(navigator, "clipboard"));
}

/** Have the backend send `frame` over `ws`, as its socket sends each frame. */
function served(ws: MockWebSocket, frame: TerminalServedFrame) {
  act(() => ws.onmessage?.({ data: JSON.stringify(frame) }));
}

/** Wait for the rail's `index`th socket and open it the way a live connection opens. */
async function openSocket(index = 0): Promise<MockWebSocket> {
  await waitFor(() => expect(MockWebSocket.instances.length).toBeGreaterThan(index));
  const ws = MockWebSocket.instances[index];
  ws.readyState = MockWebSocket.OPEN;
  act(() => ws.onopen?.());
  return ws;
}

describe("TerminalRail", () => {
  it("holds no terminal and creates no session while its pane is closed", async () => {
    closeTerminal();
    renderPane();
    await act(async () => {});
    expect(screen.queryByTestId("terminal-host")).not.toBeInTheDocument();
    expect(terminalApi.status).not.toHaveBeenCalled();
    expect(terminalApi.createSession).not.toHaveBeenCalled();
  });

  it("creates no session in a pane opened before the person is named, and says when it starts", async () => {
    useStore.setState({ user: "" });
    renderPane();
    expect(
      await screen.findByText("The agent terminal starts once you enter your name."),
    ).toBeInTheDocument();
    await act(async () => {});
    expect(terminalApi.createSession).not.toHaveBeenCalled();
    expect(MockWebSocket.instances).toHaveLength(0);
  });

  it("shows the row's own reason when its harness is unavailable", async () => {
    const { status_absent: absent } = TERMINAL_ANSWERS;
    vi.mocked(terminalApi.status).mockResolvedValue(absent);
    renderPane();
    const [first] = absent.providers;
    expect(
      await screen.findByText(first.kind === UNLAUNCHABLE ? first.why : ""),
    ).toBeInTheDocument();
    expect(terminalApi.createSession).not.toHaveBeenCalled();
  });

  it("a transient status failure is retryable, not latched", async () => {
    vi.mocked(terminalApi.status).mockRejectedValueOnce(new Error("backend down"));
    renderPane();
    expect(await screen.findByText(/Couldn't reach the TCIP backend/)).toBeInTheDocument();
    // Backend comes back; Retry re-probes and the terminal mounts.
    vi.mocked(terminalApi.status).mockResolvedValue(STATUS);
    fireEvent.click(screen.getByText("Retry"));
    expect(await screen.findByTestId("terminal-host")).toBeInTheDocument();
  });

  it("creates a session by the named person and attaches the terminal when available", async () => {
    useStore.setState({ user: "jordan" });
    renderPane();
    expect(await screen.findByTestId("terminal-host")).toBeInTheDocument();
    await waitFor(() =>
      expect(terminalApi.createSession).toHaveBeenCalledWith({
        provider: PROVIDER.id,
        rows: 30,
        cols: 100,
        user: "jordan",
      }),
    );
    await waitFor(() => expect(MockWebSocket.instances).toHaveLength(1));
    expect(MockWebSocket.instances[0].url).toContain(`/api/terminal/ws/${FIRST_ID}`);
    // The emulator was mounted into the host.
    expect(termInstances[0].open).toHaveBeenCalled();
  });

  it("Minimize keeps the pane as a tab of the strip, its socket on the same session", async () => {
    renderPane();
    const ws = await openSocket();
    fireEvent.click(screen.getByLabelText("Minimize agent terminal"));
    expect(paneState(useStore.getState().dockModel, TERMINAL)).toBe("minimized");
    expect(useStore.getState().terminalSession).toBe(FIRST_ID);
    expect(ws.close).not.toHaveBeenCalled();
    expect(terminalApi.end).not.toHaveBeenCalled();
  });

  describe("the session outlives its pane", () => {
    it("attaches a pane closed and reopened, and one minimized and reopened, to the one session, replaying it", async () => {
      renderPane();
      await openSocket();
      act(() => closeTerminal());
      expect(screen.queryByTestId("terminal-host")).not.toBeInTheDocument();
      act(() => openTerminal());
      const reopened = await openSocket(1);
      expect(reopened.url).toContain(`/api/terminal/ws/${FIRST_ID}`);
      served(reopened, { type: "output", data: "held screen", replay: true });
      expect(termInstances.at(-1)!.write).toHaveBeenCalledWith("held screen", expect.any(Function));

      act(() => minimizePane(useStore.getState().dockModel, TERMINAL));
      act(() => openTerminal());
      await act(async () => {});
      expect(MockWebSocket.instances).toHaveLength(2);
      expect(terminalApi.createSession).toHaveBeenCalledTimes(1);
      expect(terminalApi.end).not.toHaveBeenCalled();
    });

    it("keeps the id of a create that answers after its pane closed, which the reopened pane attaches to", async () => {
      const answer = Promise.withResolvers<typeof LAUNCH>();
      vi.mocked(terminalApi.createSession).mockReturnValueOnce(answer.promise);
      renderPane();
      await waitFor(() => expect(terminalApi.createSession).toHaveBeenCalledTimes(1));
      act(() => closeTerminal());
      await act(() => Promise.resolve(answer.resolve(LAUNCH)));
      expect(useStore.getState().terminalSession).toBe(FIRST_ID);
      expect(MockWebSocket.instances).toHaveLength(0);

      act(() => openTerminal());
      const ws = await openSocket();
      expect(ws.url).toContain(`/api/terminal/ws/${FIRST_ID}`);
      expect(terminalApi.createSession).toHaveBeenCalledTimes(1);
    });

    it("observes an End answered while the pane is closed, releasing the launch's fault", async () => {
      vi.mocked(terminalApi.createSession).mockResolvedValue(TERMINAL_ANSWERS.fault_launch);
      const answer = Promise.withResolvers<TerminalEnd>();
      vi.mocked(terminalApi.end).mockReturnValueOnce(answer.promise);
      renderPane();
      await openSocket();
      await screen.findByText(RESUME_FAULT_SAID);
      exitAgent();
      act(() => closeTerminal());
      await act(() => Promise.resolve(answer.resolve(ENDED)));

      const s = useStore.getState();
      expect(s.terminalPhase).toBe("ended");
      expect(s.terminalSession).toBeNull();
      expect(s.notifications.find((entry) => entry.key === RESUME_FAULT_KEY)).toBeUndefined();
    });

    it("lands a submit in flight across a close and reopen once, to the same session", async () => {
      const taken = Promise.withResolvers<null>();
      vi.mocked(terminalApi.submit).mockReturnValueOnce(taken.promise);
      renderPane();
      await openSocket();
      act(() => useStore.getState().sendToAgentTerminal("survey the plot"));
      await waitFor(() => expect(submitted()).toEqual([[FIRST_ID, "survey the plot"]]));
      act(() => closeTerminal());
      act(() => openTerminal());
      await act(() => Promise.resolve(taken.resolve(null)));
      await openSocket(1);
      expect(submitted()).toEqual([[FIRST_ID, "survey the plot"]]);
      expect(useStore.getState().pendingTerminalMessages).toEqual([]);
    });
  });

  describe("pasting into a real xterm", () => {
    const KEYBOARD_PASTES: KeyboardEventInit[] = [
      { key: "v", keyCode: 86, ctrlKey: true },
      { key: "V", keyCode: 86, ctrlKey: true, shiftKey: true },
      { key: "Insert", keyCode: 45, shiftKey: true },
    ];

    /** Have the browser report `platform` as the platform the rail runs on. */
    function onPlatform(platform: string) {
      vi.spyOn(navigator, "platform", "get").mockReturnValue(platform);
    }

    beforeEach(() => {
      emulator.real = true;
      onPlatform("Win32");
    });

    /** The input frames the rail has sent over `ws`, as the program would receive them. */
    function inputSent(ws: MockWebSocket) {
      return ws.send.mock.calls
        .map(([frame]) => JSON.parse(frame as string) as { type: string; data?: string })
        .filter((frame) => frame.type === "input")
        .map((frame) => frame.data);
    }

    /** Render the rail live, with xterm's input textarea and the input frames sent the program. */
    async function mounted() {
      renderPane();
      const host = await screen.findByTestId("terminal-host");
      const ws = await openSocket();
      return { host, ws, textarea: host.querySelector("textarea")!, input: () => inputSent(ws) };
    }

    /** Have the backend send `sequence` as output, live or as the scrollback's replay, and wait
     *  until xterm has applied it. */
    async function programSets(
      ws: MockWebSocket,
      sequence: string,
      applied: () => boolean,
      replay = false,
    ) {
      served(ws, { type: "output", data: sequence, replay });
      await waitFor(() => expect(applied()).toBe(true));
    }

    /** Press the key `init` describes in xterm's textarea; the keydown event is returned. */
    function press(textarea: HTMLTextAreaElement, init: KeyboardEventInit): KeyboardEvent {
      const key = new KeyboardEvent("keydown", { ...init, bubbles: true, cancelable: true });
      textarea.dispatchEvent(key);
      return key;
    }

    it("hands the keyboard pastes to the browser, whose paste event xterm sends once", async () => {
      const { ws, textarea, input } = await mounted();
      for (const init of KEYBOARD_PASTES)
        expect(press(textarea, init).defaultPrevented).toBe(false);
      expect(input()).toEqual([]);
      await programSets(ws, "\x1b[?2004h", () => emulator.term!.modes.bracketedPasteMode);
      const paste = new Event("paste", { bubbles: true, cancelable: true }) as ClipboardEvent;
      Object.defineProperty(paste, "clipboardData", { value: { getData: () => "docs/run.md" } });
      textarea.dispatchEvent(paste);
      expect(paste.defaultPrevented).toBe(false);
      expect(input()).toEqual(["\x1b[200~docs/run.md\x1b[201~"]);
    });

    it("on a Mac hands Cmd+V to the browser and sends Ctrl+V to the program", async () => {
      onPlatform("MacIntel");
      const { textarea, input } = await mounted();
      expect(press(textarea, { key: "v", keyCode: 86, metaKey: true }).defaultPrevented).toBe(
        false,
      );
      expect(input()).toEqual([]);
      press(textarea, { key: "v", keyCode: 86, ctrlKey: true });
      expect(input()).toEqual(["\x16"]);
    });

    it("reads no clipboard for a keyboard paste", async () => {
      const readText = vi.fn().mockResolvedValue("clipboard text");
      withClipboard({ readText });
      const { textarea } = await mounted();
      for (const init of KEYBOARD_PASTES) press(textarea, init);
      expect(readText).not.toHaveBeenCalled();
    });

    it("a right click pastes the clipboard only while the program has not taken the mouse", async () => {
      const readText = vi.fn().mockResolvedValue("clipboard text");
      withClipboard({ readText });
      const { host, ws, input } = await mounted();
      fireEvent.contextMenu(host);
      await waitFor(() => expect(input()).toEqual(["clipboard text"]));
      await programSets(ws, "\x1b[?1000h", () => emulator.term!.modes.mouseTrackingMode !== "none");
      fireEvent.contextMenu(host);
      expect(readText).toHaveBeenCalledTimes(1);
      expect(input()).toEqual(["clipboard text"]);
    });

    const DEVICE_ATTRIBUTES_QUERY = "\x1b[c";
    const BRACKETED_PASTE_ON = "\x1b[?2004h";
    // The replay ends in a mode change, so xterm has parsed the query before the mode reads on.
    const REPLAY = DEVICE_ATTRIBUTES_QUERY + BRACKETED_PASTE_ON;
    const bracketedPasteOn = () => emulator.term!.modes.bracketedPasteMode;

    it("sends no answer to a query its replay holds", async () => {
      const { ws, input } = await mounted();
      await programSets(ws, REPLAY, bracketedPasteOn, true);
      expect(input()).toEqual([]);
    });

    it("a reopened rail sends nothing for its replay, and what is typed next as typed", async () => {
      await mounted();
      act(() => closeTerminal());
      act(() => openTerminal());
      await screen.findByTestId("terminal-host");
      const reopened = await openSocket(1);
      await programSets(reopened, REPLAY, bracketedPasteOn, true);
      expect(inputSent(reopened)).toEqual([]);
      emulator.term!.input("exit");
      expect(inputSent(reopened)).toEqual(["exit"]);
    });

    it("sends what is typed after a reconnect that reset the emulator before its replay was drawn", async () => {
      const { ws, input } = await mounted();
      served(ws, { type: "output", data: REPLAY, replay: true });
      act(() => ws.onopen?.());
      await waitFor(() => expect(bracketedPasteOn()).toBe(true));
      expect(input()).toEqual([]);
      emulator.term!.input("exit");
      expect(input()).toEqual(["exit"]);
    });

    it("answers a query the program sends live, after a replay", async () => {
      const { ws, input } = await mounted();
      await programSets(ws, REPLAY, bracketedPasteOn, true);
      served(ws, { type: "output", data: DEVICE_ATTRIBUTES_QUERY, replay: false });
      await waitFor(() => expect(input()).toEqual(["\x1b[?1;2c"]));
    });
  });

  it("copies the terminal selection to the clipboard when a drag-select ends", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    withClipboard({ writeText });
    renderPane();
    const host = await screen.findByTestId("terminal-host");
    await waitFor(() => expect(termInstances[0].focus).toHaveBeenCalled());
    const term = termInstances[0];
    term.hasSelection.mockReturnValue(true);
    term.getSelection.mockReturnValue("selected transcript text");
    host.dispatchEvent(new Event("mouseup", { bubbles: true }));
    expect(writeText).toHaveBeenCalledWith("selected transcript text");
  });

  // Runs after the tests above in file order and observes what they overrode: a stubbed global
  // (unstubGlobals), a spied platform (restoreMocks) and the test-scoped clipboard.
  it("finds every global the tests before it overrode back at its value from before them", () => {
    expect((globalThis as Globals).IS_REACT_ACT_ENVIRONMENT).toBe(ACT_ENVIRONMENT);
    expect(navigator.platform).toBe(JSDOM_PLATFORM);
    expect("clipboard" in navigator).toBe(false);
  });

  describe("the harness picker", () => {
    const { status_mixed: MIXED } = TERMINAL_ANSWERS;

    it("lists every row, an unavailable one disabled with its reason", async () => {
      vi.mocked(terminalApi.status).mockResolvedValue(MIXED);
      renderPane();
      const picker = (await screen.findByLabelText("Agent harness")) as HTMLSelectElement;
      const options = Array.from(picker.options);
      expect(options.map((o) => [o.value, o.disabled])).toEqual(
        MIXED.providers.map((row) => [row.id, row.kind === UNLAUNCHABLE]),
      );
      const unavailable = MIXED.providers.findIndex((row) => row.kind === UNLAUNCHABLE);
      const row = MIXED.providers[unavailable];
      expect(options[unavailable].title).toBe(row.kind === UNLAUNCHABLE ? row.why : "");
      expect(picker.value).toBe(PROVIDER.id);
    });

    /** Render the rail on every row with its agent live, and choose the second while it runs. */
    async function switchedWhileRunning(): Promise<{
      picker: HTMLSelectElement;
      first: MockWebSocket;
    }> {
      renderPane();
      const first = await openSocket();
      const picker = (await screen.findByLabelText("Agent harness")) as HTMLSelectElement;
      expect(picker.title).toMatch(/asks the agent for its hand-off/);
      fireEvent.change(picker, { target: { value: SECOND.id } });
      await waitFor(() => expect(terminalApi.handOff).toHaveBeenCalledTimes(1));
      return { picker, first };
    }

    it("choosing another row while an agent runs shows its hand-off, then starts the chosen row", async () => {
      useStore.setState({ user: "jordan" });
      const { picker, first } = await switchedWhileRunning();
      expect(terminalApi.handOff).toHaveBeenCalledWith(FIRST_ID, { user: "jordan" });
      expect(picker.disabled).toBe(true);
      expect(picker.title).toMatch(/writing its hand-off/);
      expect(screen.getByLabelText("End the agent")).toBeInTheDocument();
      expect(terminalApi.end).not.toHaveBeenCalled();
      expect(terminalApi.createSession).toHaveBeenCalledTimes(1);

      act(() => first.drop(TERMINAL_ENDED_CLOSE_CODE));
      await waitFor(() => expect(terminalApi.createSession).toHaveBeenCalledTimes(2));
      expect(vi.mocked(terminalApi.createSession).mock.calls[1][0]).toMatchObject({
        provider: SECOND.id,
      });
      expect(terminalApi.end).not.toHaveBeenCalled();
      expect(screen.queryByText("Start")).not.toBeInTheDocument();
      expect(localStorage.getItem("tcip.terminal_provider")).toBe(SECOND.id);
    });

    it("End during a hand-off ends the agent at once and starts the chosen row", async () => {
      useStore.setState({ user: "jordan" });
      await switchedWhileRunning();
      exitAgent();
      await waitFor(() => expect(terminalApi.createSession).toHaveBeenCalledTimes(2));
      expect(terminalApi.end).toHaveBeenCalledWith(FIRST_ID, { user: "jordan" });
      expect(vi.mocked(terminalApi.createSession).mock.calls[1][0]).toMatchObject({
        provider: SECOND.id,
      });
      expect(screen.queryByText("Start")).not.toBeInTheDocument();
    });

    it("a closed pane's switch keeps its chosen row and starts it once the pane is open again", async () => {
      await switchedWhileRunning();
      act(() => closeTerminal());
      expect(useStore.getState().terminalPhase).toBe("handing-off");
      expect(useStore.getState().terminalProvider).toBe(SECOND.id);
      act(() => openTerminal());
      const reopened = await openSocket(1);
      expect(reopened.url).toContain(`/api/terminal/ws/${FIRST_ID}`);
      act(() => reopened.drop(TERMINAL_ENDED_CLOSE_CODE));
      await waitFor(() => expect(terminalApi.createSession).toHaveBeenCalledTimes(2));
      expect(vi.mocked(terminalApi.createSession).mock.calls[1][0]).toMatchObject({
        provider: SECOND.id,
      });
    });

    it("a switch from a session the backend ended at once starts the chosen row with its requests", async () => {
      const atOnce = TERMINAL_ANSWERS.handed_off_at_once;
      vi.mocked(terminalApi.handOff).mockResolvedValue(atOnce);
      vi.mocked(terminalApi.createSession)
        .mockResolvedValueOnce(LAUNCH)
        .mockResolvedValueOnce(RELAUNCH);
      await switchedWhileRunning();
      await waitFor(() =>
        expect(submitted()).toEqual(atOnce.end.undelivered.map((text) => [SECOND_ID, text])),
      );
      expect(vi.mocked(terminalApi.createSession).mock.calls[1][0]).toMatchObject({
        provider: SECOND.id,
      });
    });

    it("a switch whose hand-off the backend refused stays on the row still running", async () => {
      const unknown = TERMINAL_ANSWERS.hand_off_unknown;
      vi.mocked(terminalApi.handOff).mockRejectedValue(await thrown(unknown));
      const { picker } = await switchedWhileRunning();
      expect(
        await screen.findByText((content) => content.includes(unknown.body.detail)),
      ).toBeInTheDocument();
      expect(picker.value).toBe(PROVIDER.id);
      expect(picker.disabled).toBe(false);
      expect(useStore.getState().terminalProvider).toBe(PROVIDER.id);
      expect(terminalApi.createSession).toHaveBeenCalledTimes(1);
      expect(terminalApi.end).not.toHaveBeenCalled();
    });

    it("while an end is pending the picker is disabled and says the agent is ending", async () => {
      const answer = Promise.withResolvers<TerminalEnd>();
      vi.mocked(terminalApi.end).mockReturnValueOnce(answer.promise);
      vi.mocked(terminalApi.status).mockResolvedValue(STATUS);
      renderPane();
      await openSocket();
      const picker = (await screen.findByLabelText("Agent harness")) as HTMLSelectElement;
      exitAgent();
      await act(async () => {});
      expect(picker.disabled).toBe(true);
      expect(picker.title).toMatch(/agent is ending/);

      fireEvent.change(picker, { target: { value: SECOND.id } });
      await act(async () => {});
      expect(useStore.getState().terminalProvider).toBeNull();
      expect(localStorage.getItem("tcip.terminal_provider")).toBeNull();
      expect(terminalApi.end).toHaveBeenCalledTimes(1);
      expect(terminalApi.createSession).toHaveBeenCalledTimes(1);

      await act(() => Promise.resolve(answer.resolve(ENDED)));
      expect(picker.disabled).toBe(false);
      expect(picker.value).toBe(PROVIDER.id);
      expect(terminalApi.createSession).toHaveBeenCalledTimes(1);
    });

    it("choosing a row after an end only chooses what Start launches", async () => {
      vi.mocked(terminalApi.status).mockResolvedValue(STATUS);
      renderPane();
      await openSocket();
      exitAgent();
      await screen.findByText("Start");
      fireEvent.change(screen.getByLabelText("Agent harness"), { target: { value: SECOND.id } });
      await act(async () => {});
      expect(terminalApi.end).toHaveBeenCalledTimes(1);
      expect(terminalApi.createSession).toHaveBeenCalledTimes(1);

      fireEvent.click(screen.getByText("Start"));
      await waitFor(() => expect(terminalApi.createSession).toHaveBeenCalledTimes(2));
      expect(vi.mocked(terminalApi.createSession).mock.calls[1][0]).toMatchObject({
        provider: SECOND.id,
      });
    });

    it("launches the remembered row when the table still lists it", async () => {
      useStore.setState({ terminalProvider: SECOND.id });
      vi.mocked(terminalApi.status).mockResolvedValue(STATUS);
      renderPane();
      await waitFor(() =>
        expect(terminalApi.createSession).toHaveBeenCalledWith(
          expect.objectContaining({ provider: SECOND.id }),
        ),
      );
    });

    it("launches the first row that can when the remembered one cannot", async () => {
      const absent = MIXED.providers.find((row) => row.kind === UNLAUNCHABLE)!;
      const [able] = MIXED.providers.filter((row) => row.kind === LAUNCHABLE);
      useStore.setState({ terminalProvider: absent.id });
      vi.mocked(terminalApi.status).mockResolvedValue(MIXED);
      renderPane();
      await waitFor(() =>
        expect(terminalApi.createSession).toHaveBeenCalledWith(
          expect.objectContaining({ provider: able.id }),
        ),
      );
      expect(screen.queryByText(/is not available/)).not.toBeInTheDocument();
    });
  });

  describe("ending the agent", () => {
    it("the header holds the picker, the light, Minimize and Exit in that order", async () => {
      renderPane();
      await openSocket();
      const labelled = Array.from(
        screen.getByRole("region", { name: "Agent terminal" }).querySelectorAll("[aria-label]"),
      ).map((element) => element.getAttribute("aria-label"));
      expect(labelled).toEqual([
        "Agent harness",
        "Agent connected",
        "Minimize agent terminal",
        "End the agent",
      ]);
      expect(screen.queryByText(/restart/i)).not.toBeInTheDocument();
    });

    it("asks first, and Cancel leaves the agent running", async () => {
      renderPane();
      const ws = await openSocket();
      fireEvent.click(screen.getByLabelText("End the agent"));
      expect(screen.getByText("End the agent?")).toBeInTheDocument();
      expect(terminalApi.end).not.toHaveBeenCalled();

      fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
      expect(screen.getByLabelText("End the agent")).toBeInTheDocument();
      expect(terminalApi.end).not.toHaveBeenCalled();
      expect(ws.close).not.toHaveBeenCalled();
    });

    it("End ends the session by the person, stops the socket and offers Start", async () => {
      useStore.setState({ user: "jordan" });
      renderPane();
      const ws = await openSocket();
      exitAgent();
      expect(await screen.findByText("Start")).toBeInTheDocument();
      expect(terminalApi.end).toHaveBeenCalledWith(FIRST_ID, { user: "jordan" });
      expect(ws.close).toHaveBeenCalled();
      expect(screen.queryByLabelText("End the agent")).not.toBeInTheDocument();
    });

    it("reopening the rail after an end creates no session", async () => {
      renderPane();
      await openSocket();
      exitAgent();
      await screen.findByText("Start");

      act(() => closeTerminal());
      act(() => openTerminal());
      expect(await screen.findByText("Start")).toBeInTheDocument();
      await act(async () => {});
      expect(terminalApi.createSession).toHaveBeenCalledTimes(1);
      expect(MockWebSocket.instances).toHaveLength(1);
    });

    it("Start launches one fresh session through the socket's create", async () => {
      vi.mocked(terminalApi.createSession)
        .mockResolvedValueOnce(LAUNCH)
        .mockResolvedValueOnce(RELAUNCH);
      renderPane();
      await openSocket();
      exitAgent();
      fireEvent.click(await screen.findByText("Start"));

      await waitFor(() => expect(MockWebSocket.instances).toHaveLength(2));
      expect(terminalApi.createSession).toHaveBeenCalledTimes(2);
      expect(MockWebSocket.instances[1].url).toContain(`/api/terminal/ws/${SECOND_ID}`);
      expect(screen.queryByText("Start")).not.toBeInTheDocument();
    });

    it("an end whose line failed still stages what it answered and shows the gap", async () => {
      const gap = TERMINAL_ANSWERS.end_audit_gap;
      vi.mocked(terminalApi.end).mockRejectedValue(await thrown(gap));
      const { message, what } = gap.body.detail;
      renderPane();
      await openSocket();
      exitAgent();
      expect(await screen.findByText((content) => content.includes(message))).toBeInTheDocument();
      expect(screen.getByText("Start")).toBeInTheDocument();
      expect(useStore.getState().pendingTerminalMessages).toEqual(what.undelivered);
    });

    it.each([
      ["says nothing committed", TERMINAL_ANSWERS.start_audit_gap],
      ["says a change committed and carries no end", RESULTS_ANSWERS.mapping_audit_gap],
    ])(
      "an audit-gap refusal that %s stages nothing and reattaches to the session",
      async (_name, gap) => {
        vi.mocked(terminalApi.end).mockRejectedValue(await thrown(gap));
        renderPane();
        await openSocket();
        exitAgent();
        expect(
          await screen.findByText((content) => content.includes(gap.body.detail.message)),
        ).toBeInTheDocument();
        await waitFor(() => expect(MockWebSocket.instances).toHaveLength(2));
        expect(MockWebSocket.instances[1].url).toContain(`/api/terminal/ws/${FIRST_ID}`);
        expect(screen.queryByText("Start")).not.toBeInTheDocument();
        expect(useStore.getState().pendingTerminalMessages).toEqual([]);
      },
    );

    it("an end the backend could not carry out reattaches to the session it left running", async () => {
      const survived = TERMINAL_ANSWERS.end_survived;
      vi.mocked(terminalApi.end).mockRejectedValue(await thrown(survived));
      renderPane();
      await openSocket();
      exitAgent();
      expect(
        await screen.findByText((content) => content.includes(survived.body.detail)),
      ).toBeInTheDocument();
      await waitFor(() => expect(MockWebSocket.instances).toHaveLength(2));
      expect(MockWebSocket.instances[1].url).toContain(`/api/terminal/ws/${FIRST_ID}`);
      expect(screen.queryByText("Start")).not.toBeInTheDocument();
      expect(terminalApi.createSession).toHaveBeenCalledTimes(1);
    });

    it("shows the agent ended and offers Start only once the end answers", async () => {
      const answer = Promise.withResolvers<TerminalEnd>();
      vi.mocked(terminalApi.end).mockReturnValueOnce(answer.promise);
      renderPane();
      await openSocket();
      exitAgent();
      await act(async () => {});
      expect(screen.queryByText("Start")).not.toBeInTheDocument();

      await act(() => Promise.resolve(answer.resolve(ENDED)));
      expect(screen.getByText("Start")).toBeInTheDocument();
      expect(terminalApi.createSession).toHaveBeenCalledTimes(1);
    });

    it("ends only once the submit in flight settles, keeping equal requests in their order", async () => {
      const taken = Promise.withResolvers<null>();
      vi.mocked(terminalApi.submit)
        .mockResolvedValueOnce(null)
        .mockResolvedValueOnce(null)
        .mockReturnValueOnce(taken.promise);
      const { ended_undelivered: answered } = TERMINAL_ANSWERS;
      vi.mocked(terminalApi.end).mockResolvedValue(answered);
      renderPane();
      await openSocket();
      for (const [count, text] of answered.undelivered.entries()) {
        act(() => useStore.getState().sendToAgentTerminal(text));
        await waitFor(() => expect(submitted()).toHaveLength(count + 1));
      }

      exitAgent();
      await act(async () => {});
      expect(terminalApi.end).not.toHaveBeenCalled();
      await act(() => Promise.resolve(taken.resolve(null)));
      await screen.findByText("Start");
      expect(useStore.getState().pendingTerminalMessages).toEqual(answered.undelivered);
    });

    it("an end the backend could not carry out resumes the staged requests too", async () => {
      const taken = Promise.withResolvers<null>();
      vi.mocked(terminalApi.submit).mockReturnValueOnce(taken.promise);
      vi.mocked(terminalApi.end).mockRejectedValue(await thrown(TERMINAL_ANSWERS.end_survived));
      renderPane();
      await openSocket();
      act(() => useStore.getState().sendToAgentTerminal("first"));
      await waitFor(() => expect(submitted()).toEqual([[FIRST_ID, "first"]]));
      act(() => useStore.getState().sendToAgentTerminal("second"));

      exitAgent();
      await act(() => Promise.resolve(taken.resolve(null)));
      await waitFor(() =>
        expect(submitted()).toEqual([
          [FIRST_ID, "first"],
          [FIRST_ID, "second"],
        ]),
      );
      expect(useStore.getState().pendingTerminalMessages).toEqual([]);
    });

    it("reopening the rail while an End is unanswered creates no session", async () => {
      const answer = Promise.withResolvers<TerminalEnd>();
      vi.mocked(terminalApi.end).mockReturnValueOnce(answer.promise);
      renderPane();
      await openSocket();
      exitAgent();
      await act(async () => {});

      act(() => closeTerminal());
      act(() => openTerminal());
      await screen.findByTestId("terminal-host");
      await act(async () => {});
      expect(terminalApi.createSession).toHaveBeenCalledTimes(1);
      expect(MockWebSocket.instances).toHaveLength(1);

      await act(() => Promise.resolve(answer.resolve(ENDED)));
      expect(screen.getByText("Start")).toBeInTheDocument();
      expect(terminalApi.createSession).toHaveBeenCalledTimes(1);
    });

    it("an end answered 404 shows the agent ended without reattaching", async () => {
      const unknown = TERMINAL_ANSWERS.end_unknown;
      vi.mocked(terminalApi.end).mockRejectedValue(await thrown(unknown));
      renderPane();
      await openSocket();
      exitAgent();
      expect(await screen.findByText("Start")).toBeInTheDocument();
      await act(async () => {});
      expect(
        screen.queryByText((content) => content.includes(unknown.body.detail)),
      ).not.toBeInTheDocument();
      expect(MockWebSocket.instances).toHaveLength(1);
    });

    it("a socket closed as ended shows Start, and no reconnect creates a session", async () => {
      vi.useFakeTimers({ shouldAdvanceTime: true });
      try {
        renderPane();
        const ws = await openSocket();
        act(() => ws.drop(TERMINAL_ENDED_CLOSE_CODE));
        expect(await screen.findByText("Start")).toBeInTheDocument();
        await act(async () => {
          await vi.advanceTimersByTimeAsync(MAX_BACKOFF_MS);
        });
        expect(MockWebSocket.instances).toHaveLength(1);
        expect(terminalApi.createSession).toHaveBeenCalledTimes(1);
      } finally {
        vi.useRealTimers();
      }
    });
  });

  describe("what the launch and the backend state under the header", () => {
    const { fault_launch: FAULT } = TERMINAL_ANSWERS;
    const FAULT_SAID = "The last conversation could not be continued, so this is a new one.";

    const said = () => screen.queryByText(FAULT_SAID);
    // The entry component's dismiss name: the sentence's first words, then the entry's time.
    const dismiss = () =>
      screen.queryByRole("button", { name: /^Dismiss: The last conversation could not be…/ });
    const faultEntries = () => entriesSaying(FAULT_SAID);

    it("states nothing for a row's first launch, nor why it resumed nothing", async () => {
      const { row_launch: first } = TERMINAL_ANSWERS;
      const { resumed } = first.launched;
      if (resumed.kind !== NOT_RESUMED) throw new Error("the row launch resumed");
      vi.mocked(terminalApi.createSession).mockResolvedValue(first);
      renderPane();
      await openSocket();
      expect(said()).not.toBeInTheDocument();
      expect(screen.queryByText(resumed.why)).not.toBeInTheDocument();
      expect(dismiss()).not.toBeInTheDocument();
    });

    it("states nothing for a launch that resumed its conversation", async () => {
      const { resumed_launch: continued } = TERMINAL_ANSWERS;
      const { resumed } = continued.launched;
      if (resumed.kind !== RESUMED) throw new Error("the second row launch resumed nothing");
      vi.mocked(terminalApi.createSession).mockResolvedValue(continued);
      renderPane();
      await openSocket();
      expect(said()).not.toBeInTheDocument();
      expect(
        screen.queryByText((content) => content.includes(resumed.conversation)),
      ).not.toBeInTheDocument();
      expect(dismiss()).not.toBeInTheDocument();
    });

    it("tells the person of a resume fault in words for them, not the backend's reason", async () => {
      const { resumed } = FAULT.launched;
      if (!FAULT.resume_fault || resumed.kind !== NOT_RESUMED) throw new Error("no fault");
      vi.mocked(terminalApi.createSession).mockResolvedValue(FAULT);
      renderPane();
      await openSocket();
      expect(said()).toBeInTheDocument();
      expect(dismiss()).toBeInTheDocument();
      expect(screen.queryByText(resumed.why)).not.toBeInTheDocument();
      expect(faultEntries()).toEqual([
        expect.objectContaining({
          kind: "notice",
          level: "warning",
          context: { project: undefined, target: AGENT_NAME },
          count: 1,
        }),
      ]);
    });

    it("states a resume fault until Dismiss removes it, across a reconnect and a reopen, and states the next launch's again", async () => {
      vi.useFakeTimers({ shouldAdvanceTime: true });
      try {
        vi.mocked(terminalApi.createSession).mockResolvedValue(FAULT);
        renderPane();
        const ws = await openSocket();
        expect(said()).toBeInTheDocument();
        const { focus } = termInstances[0];
        const focused = focus.mock.calls.length;
        fireEvent.click(dismiss()!);
        expect(said()).not.toBeInTheDocument();
        expect(focus).toHaveBeenCalledTimes(focused + 1);
        expect(faultEntries()).toEqual([]);

        act(() => ws.drop(1006));
        await act(async () => {
          await vi.advanceTimersByTimeAsync(500);
        });
        await openSocket(1);
        act(() => closeTerminal());
        act(() => openTerminal());
        await openSocket(2);
        expect(terminalApi.createSession).toHaveBeenCalledTimes(1);
        expect(said()).not.toBeInTheDocument();
        expect(faultEntries()).toEqual([]);

        exitAgent();
        fireEvent.click(await screen.findByText("Start"));
        expect(await screen.findByText(FAULT_SAID)).toBeInTheDocument();
        expect(terminalApi.createSession).toHaveBeenCalledTimes(2);
        expect(faultEntries()).toEqual([expect.objectContaining({ count: 1 })]);
      } finally {
        vi.useRealTimers();
      }
    });

    it("an ended launch's fault is gone while the next create is pending, which states its own", async () => {
      const next = Promise.withResolvers<typeof FAULT>();
      vi.mocked(terminalApi.createSession)
        .mockResolvedValueOnce(FAULT)
        .mockReturnValueOnce(next.promise);
      renderPane();
      await openSocket();
      expect(said()).toBeInTheDocument();
      exitAgent();
      fireEvent.click(await screen.findByText("Start"));
      await waitFor(() => expect(terminalApi.createSession).toHaveBeenCalledTimes(2));
      expect(said()).not.toBeInTheDocument();
      expect(dismiss()).not.toBeInTheDocument();
      expect(faultEntries()).toEqual([expect.objectContaining({ key: undefined })]);

      await act(() => Promise.resolve(next.resolve(FAULT)));
      expect(await screen.findByText(FAULT_SAID)).toBeInTheDocument();
      expect(faultEntries()).toEqual([expect.objectContaining({ count: 2 })]);
    });

    it("states its launch's fault again in a pane reopened on the same session, creating none", async () => {
      vi.mocked(terminalApi.createSession).mockResolvedValue(FAULT);
      renderPane();
      await openSocket();
      expect(said()).toBeInTheDocument();
      act(() => closeTerminal());
      expect(faultEntries()).toEqual([expect.objectContaining({ key: RESUME_FAULT_KEY })]);

      act(() => openTerminal());
      await openSocket(1);
      expect(said()).toBeInTheDocument();
      expect(terminalApi.createSession).toHaveBeenCalledTimes(1);
      expect(faultEntries()).toEqual([expect.objectContaining({ count: 1 })]);
    });

    it("states the requests the backend holds while its count is above zero", async () => {
      const [, holding, taken] = TERMINAL_ANSWERS.held;
      expect([holding.count, taken.count]).toEqual([1, 0]);
      renderPane();
      const ws = await openSocket();
      served(ws, holding);
      expect(
        screen.getByText("The backend holds 1 request until the agent accepts input."),
      ).toBeInTheDocument();
      served(ws, taken);
      expect(screen.queryByText(/The backend holds/)).not.toBeInTheDocument();
    });
  });

  describe("control frames sent to the PTY", () => {
    it("reports the emulator's rows and columns on attach, in that order", async () => {
      renderPane();
      const ws = await openSocket();
      // Rows and columns differ, so a frame that transposes them cannot still read correct.
      expect(ws.send).toHaveBeenCalledWith(JSON.stringify({ type: "resize", rows: 30, cols: 100 }));
    });

    it("forwards a keystroke as an input frame carrying the typed characters", async () => {
      renderPane();
      const ws = await openSocket();
      termInstances[0].onData.mock.calls[0][0]("ls\r");
      expect(ws.send).toHaveBeenCalledWith(JSON.stringify({ type: "input", data: "ls\r" }));
    });
  });

  describe("staged requests", () => {
    it("submits a staged request to the session, then clears it", async () => {
      renderPane();
      await waitFor(() => expect(terminalApi.createSession).toHaveBeenCalled());

      act(() => useStore.getState().sendToAgentTerminal("run a sweep over lr and batch size"));
      await waitFor(() =>
        expect(submitted()).toEqual([[FIRST_ID, "run a sweep over lr and batch size"]]),
      );
      expect(useStore.getState().pendingTerminalMessages).toEqual([]);
    });

    it("opens a closed pane and submits the request once its session exists", async () => {
      closeTerminal();
      renderPane();
      expect(screen.queryByTestId("terminal-host")).not.toBeInTheDocument();

      act(() => useStore.getState().sendToAgentTerminal("run a sweep"));
      expect(paneState(useStore.getState().dockModel, TERMINAL)).toBe("open");
      await waitFor(() => expect(submitted()).toEqual([[FIRST_ID, "run a sweep"]]));
      expect(useStore.getState().pendingTerminalMessages).toEqual([]);
      expect(terminalApi.createSession).toHaveBeenCalledTimes(1);
    });

    it("leaves an open pane open for a request sent to it, never toggling it", async () => {
      renderPane();
      await openSocket();
      act(() => useStore.getState().sendToAgentTerminal("first"));
      act(() => useStore.getState().sendToAgentTerminal("second"));
      expect(paneState(useStore.getState().dockModel, TERMINAL)).toBe("open");
      await waitFor(() =>
        expect(submitted()).toEqual([
          [FIRST_ID, "first"],
          [FIRST_ID, "second"],
        ]),
      );
    });

    it("keeps a request staged until the backend takes it", async () => {
      const answer = Promise.withResolvers<null>();
      vi.mocked(terminalApi.submit).mockReturnValueOnce(answer.promise);
      renderPane();
      act(() => useStore.getState().sendToAgentTerminal("after reopen"));
      await waitFor(() => expect(submitted()).toHaveLength(1));
      expect(useStore.getState().pendingTerminalMessages).toEqual(["after reopen"]);

      await act(() => Promise.resolve(answer.resolve(null)));
      expect(useStore.getState().pendingTerminalMessages).toEqual([]);
    });

    it("submits the requests an end answered, then those staged after it, once Start launches", async () => {
      const { undelivered } = TERMINAL_ANSWERS.ended_undelivered;
      vi.mocked(terminalApi.end).mockResolvedValue(TERMINAL_ANSWERS.ended_undelivered);
      vi.mocked(terminalApi.createSession)
        .mockResolvedValueOnce(LAUNCH)
        .mockResolvedValueOnce(RELAUNCH);
      renderPane();
      await openSocket();
      exitAgent();
      await screen.findByText("Start");
      act(() => useStore.getState().sendToAgentTerminal("staged after the end"));
      await act(async () => {});
      expect(submitted()).toEqual([]);
      const pending = [...undelivered, "staged after the end"];
      expect(useStore.getState().pendingTerminalMessages).toEqual(pending);

      fireEvent.click(screen.getByText("Start"));
      await waitFor(() => expect(submitted()).toEqual(pending.map((text) => [SECOND_ID, text])));
    });

    it("makes one create for a pane closed and reopened while it is pending, submitting once to its session", async () => {
      const first = Promise.withResolvers<typeof LAUNCH>();
      vi.mocked(terminalApi.createSession).mockReturnValueOnce(first.promise);
      renderPane();
      await waitFor(() => expect(terminalApi.createSession).toHaveBeenCalledTimes(1));
      act(() => closeTerminal());
      act(() => useStore.getState().sendToAgentTerminal("tab request"));
      await screen.findByTestId("terminal-host");
      await act(async () => {});

      await act(() => Promise.resolve(first.resolve(LAUNCH)));
      await waitFor(() => expect(submitted()).toEqual([[FIRST_ID, "tab request"]]));
      expect(terminalApi.createSession).toHaveBeenCalledTimes(1);
    });
  });

  describe("reconnect after a drop", () => {
    it("reconnects with backoff, keeping the same session for an ordinary drop", async () => {
      vi.useFakeTimers({ shouldAdvanceTime: true });
      try {
        renderPane();
        const first = await openSocket();
        first.drop(1006);
        await act(async () => {
          await vi.advanceTimersByTimeAsync(500);
        });
        expect(MockWebSocket.instances).toHaveLength(2);
        expect(terminalApi.createSession).toHaveBeenCalledTimes(1);
      } finally {
        vi.useRealTimers();
      }
    });

    it("retries the same session after a close before open, creating none", async () => {
      vi.useFakeTimers({ shouldAdvanceTime: true });
      try {
        renderPane();
        await waitFor(() => expect(MockWebSocket.instances).toHaveLength(1));
        MockWebSocket.instances[0].drop(1006); // never opened: the backend was unreachable

        await act(async () => {
          await vi.advanceTimersByTimeAsync(500);
        });
        expect(MockWebSocket.instances).toHaveLength(2);
        expect(MockWebSocket.instances[1].url).toContain(`/api/terminal/ws/${FIRST_ID}`);
        expect(terminalApi.createSession).toHaveBeenCalledTimes(1);
      } finally {
        vi.useRealTimers();
      }
    });
  });
});
