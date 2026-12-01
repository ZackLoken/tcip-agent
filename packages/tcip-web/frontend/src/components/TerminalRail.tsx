/**
 * The agent terminal's pane: a real agent harness from the backend's provider table, embedded. An
 * xterm.js terminal attached over WebSocket to a server-side PTY running the harness in the
 * workspace, so the breeder talks to the agent the platform is designed around with no
 * translation layer. The terminal is recolored to the field-station palette via the ANSI
 * theme; the harness's own layout is untouched. The session, its staged requests, its End and a
 * switch of harness belong to the store's session controller and outlive the pane, which only
 * attaches its socket and emulator to the held session while it is mounted. Under the header the
 * pane shows in place the notice a launch that met a resume fault raised, while that launch's
 * agent runs, and, while any are held, how many requests the backend holds for the agent.
 */

import { FitAddon } from "@xterm/addon-fit";
import { Unicode11Addon } from "@xterm/addon-unicode11";
import { WebLinksAddon } from "@xterm/addon-web-links";
import { Terminal } from "@xterm/xterm";
import { useEffect, useRef, useState } from "react";
import "@xterm/xterm/css/xterm.css";

import { terminalApi, terminalWsUrl } from "@/api/terminal";
import {
  TERMINAL_ENDED_CLOSE_CODE,
  type ProviderStatus,
  type TerminalFrame,
  type TerminalServedFrame,
  type TerminalStatus,
} from "@/api/types.generated";
import { NotificationItem } from "@/components/Notifications";
import { AGENT_NAME } from "@/lib/agentName";
import { minimizePane, paneState, TERMINAL } from "@/lib/dock";
import { createReconnectingSocket, jsonFrameHandlers } from "@/lib/reconnectingSocket";
import { useStore } from "@/store";
import { selectStanding } from "@/store/slices/notifications";
import { RESUME_FAULT_KEY, running, type TerminalPhase } from "@/store/slices/panes";
import { selectAnnotatorNamed } from "@/store/slices/user";

/** What the pane was answered about the providers: nothing yet, the sentence saying the backend
 * could not be asked, or the backend's status. */
type Asked =
  | { kind: "unasked" }
  | { kind: "unreachable"; why: string }
  | { kind: "answered"; status: TerminalStatus };

/** The row the terminal launches: the remembered one if the table lists it and it can launch,
 * else the first row that can launch, else the first row. */
function chooseRow(rows: ProviderStatus[], remembered: string | null): ProviderStatus | null {
  const launchable = rows.filter((row) => row.kind === "launchable");
  return launchable.find((row) => row.id === remembered) ?? launchable[0] ?? rows[0] ?? null;
}

/** What the harness picker says it does in each phase of the terminal's agent. */
const PICKER_TITLE: Record<TerminalPhase, string> = {
  live: "The agent harness this terminal runs; choosing another asks the agent for its hand-off, then starts the chosen one",
  "handing-off":
    "The agent is writing its hand-off; the chosen harness starts once it is recorded, or at once on End",
  ending: "The agent is ending; the harness can be chosen once it has ended",
  ended: "The agent harness Start launches",
};

/** The backend's count of the requests it holds, in words for the person. */
function heldSaid(count: number): string {
  const requests = count === 1 ? "1 request" : `${count} requests`;
  return `The backend holds ${requests} until the agent accepts input.`;
}

/**
 * Field-station terminal theme. A terminal UI draws with the 16 ANSI slots, so mapping
 * them to the app palette re-skins the real TUI: green → SI-green (the app accent), yellow
 * → late-summer gold, red → FP red, dim gray → sage. Background stays tcip-bg so the rail
 * sits flush with the app chrome; the cursor is #E6976B, the accent the SeasonRail ends on.
 * The greens are lifted from the #507754 accent toward legibility so the TUI keeps contrast.
 */
const FIELD_STATION_THEME = {
  background: "#20211B", // tcip-panel: the warm bark surface used across the app chrome
  foreground: "#E7E5DC", // tcip-fg
  cursor: "#E6976B",
  cursorAccent: "#20211B",
  selectionBackground: "#50775455",
  black: "#33352C",
  red: "#EF5350",
  green: "#6E9A72", // SI-green, lightened for terminal contrast
  yellow: "#C9A24B",
  blue: "#7E9CB9",
  magenta: "#B48EAD",
  cyan: "#7FB0A9",
  white: "#E7E5DC",
  brightBlack: "#8C9082",
  brightRed: "#F28B82",
  brightGreen: "#8FC095", // brighter SI-green for the bold/success slot
  brightYellow: "#D9B96C",
  brightBlue: "#9DB8D2",
  brightMagenta: "#C9A9C0",
  brightCyan: "#9FC7C0",
  brightWhite: "#FFFFFF",
};

/** The terminal's pane: the terminal once the person's name is committed, and until then the
 *  sentence saying it starts then, launching nothing. */
export function TerminalPane() {
  const named = useStore(selectAnnotatorNamed);
  if (named) return <TerminalRail />;
  return (
    <p className="p-4 text-[13px] text-tcip-muted">
      The agent terminal starts once you enter your name.
    </p>
  );
}

export function TerminalRail() {
  // What the backend answered, and the row chosen from its providers, whose own reason says why
  // it cannot launch.
  const [asked, setAsked] = useState<Asked>({ kind: "unasked" });
  const selected = useStore((s) => s.terminalProvider);
  const row = asked.kind === "answered" ? chooseRow(asked.status.providers, selected) : null;
  const error = useStore((s) => s.terminalError);
  // Live PTY link state, surfaced as a header dot (green = attached, amber = (re)connecting).
  const [conn, setConn] = useState<"connecting" | "open" | "reconnecting">("connecting");
  const phase = useStore((s) => s.terminalPhase);
  const session = useStore((s) => s.terminalSession);
  const shown = useStore((s) => paneState(s.dockModel, TERMINAL) === "open");
  const [confirmingExit, setConfirmingExit] = useState(false);
  // Whether the held launch's resume fault stands, and how many requests the backend holds for its
  // agent, as the session's socket last said.
  const resumeFault = useStore((s) => selectStanding(RESUME_FAULT_KEY)(s) !== null);
  const [held, setHeld] = useState(0);
  const hostRef = useRef<HTMLDivElement | null>(null);
  const termRef = useRef<Terminal | null>(null);
  const pendingMessages = useStore((s) => s.pendingTerminalMessages);

  // A session let go of holds nothing for its agent.
  useEffect(() => setHeld(0), [session]);

  useEffect(() => {
    if (asked.kind !== "unasked") return;
    terminalApi
      .status()
      .then((status) => setAsked({ kind: "answered", status }))
      .catch(() =>
        // Backend unreachable is not a missing harness; say so, and keep Retry viable.
        setAsked({
          kind: "unreachable",
          why: "Couldn't reach the TCIP backend. Is it running? Retry once it's up.",
        }),
      );
  }, [asked]);

  // Build xterm and attach its socket to the held session while a chosen row can launch; the pane
  // going drops the socket, and the session survives for the next attach's replay.
  useEffect(() => {
    if (asked.kind !== "answered" || !hostRef.current) return;
    const rows = asked.status.providers;
    if (chooseRow(rows, useStore.getState().terminalProvider)?.kind !== "launchable") return;
    setConn("connecting");

    const term = new Terminal({
      theme: FIELD_STATION_THEME,
      fontFamily: "Consolas, Menlo, monospace",
      fontSize: 13,
      lineHeight: 1.15,
      cursorBlink: true,
      allowProposedApi: true,
      scrollback: 5000,
    });
    const fit = new FitAddon();
    term.loadAddon(fit);
    term.loadAddon(new Unicode11Addon());
    term.loadAddon(new WebLinksAddon());
    term.unicode.activeVersion = "11";
    const host = hostRef.current;
    term.open(host);
    fit.fit();
    term.focus();
    termRef.current = term;

    // Copy-on-select; Ctrl/Cmd+Shift+C and Ctrl+Insert copy; Ctrl+C copies a selection, else
    // SIGINT; a right click copies a selection, else pastes unless the program took the mouse.
    const copySelection = () => {
      const sel = term.getSelection();
      if (sel) void navigator.clipboard?.writeText(sel).catch(() => {});
    };
    const pasteClipboard = () => {
      void navigator.clipboard
        ?.readText()
        .then((t) => {
          if (t) term.paste(t);
        })
        .catch(() => {});
    };
    // Window-level: xterm finalizes drags via window listeners, so a release outside
    // the pane still completes the selection; a host listener would miss the copy.
    const onWindowMouseUp = () => {
      if (term.hasSelection()) copySelection();
    };
    const onContextMenu = (e: MouseEvent) => {
      e.preventDefault();
      if (term.hasSelection()) {
        copySelection();
        term.clearSelection();
      } else if (term.modes.mouseTrackingMode === "none") {
        pasteClipboard();
      }
    };
    // The platform's text-paste modifier; Ctrl+V on a Mac stays the program's own key.
    const pasteModifier = /^mac/i.test(navigator.platform) ? "metaKey" : "ctrlKey";
    term.attachCustomKeyEventHandler((e) => {
      if (e.type !== "keydown") return true;
      const mod = e.ctrlKey || e.metaKey;
      if (
        (mod && e.shiftKey && (e.key === "C" || e.key === "c")) ||
        (e.ctrlKey && e.key === "Insert")
      ) {
        e.preventDefault(); // otherwise Chrome also opens DevTools on Ctrl+Shift+C
        copySelection();
        return false;
      }
      if (
        e.ctrlKey &&
        !e.shiftKey &&
        !e.altKey &&
        !e.metaKey &&
        (e.key === "C" || e.key === "c") &&
        term.hasSelection()
      ) {
        copySelection(); // Windows-Terminal style: Ctrl+C copies a selection, else falls to SIGINT
        term.clearSelection();
        return false;
      }
      // xterm sends Ctrl+V as ^V and cancels it; false leaves a paste key to the browser's paste
      // event, which xterm's own listener pastes.
      const pasteV =
        (e[pasteModifier] || (e.ctrlKey && e.shiftKey)) && (e.key === "V" || e.key === "v");
      return !(pasteV || (e.shiftKey && e.key === "Insert"));
    });

    host.addEventListener("contextmenu", onContextMenu);
    window.addEventListener("mouseup", onWindowMouseUp);

    // The URL provider re-checks closedByClient after the await, so a torn-down effect
    // (pane closed, StrictMode remount) cannot attach a fresh socket to a disposed terminal.
    let closedByClient = false;
    // Replays handed to the emulator and not yet drawn: it answers the program's queries in
    // them, which no program is waiting on, so nothing it emits meanwhile is sent.
    let replaysDrawing = 0;
    const socket = createReconnectingSocket({
      url: async () => {
        const id = await useStore.getState().terminalSessionFor({
          // The choice as it stands at the create, read like the phase in callbacks.
          provider: chooseRow(rows, useStore.getState().terminalProvider)!.id,
          rows: term.rows,
          cols: term.cols,
        });
        if (closedByClient) throw new Error("terminal pane unmounted mid-connect");
        return terminalWsUrl(id);
      },
      onOpen: () => {
        useStore.getState().setTerminalError(null);
        setConn("open");
        term.reset(); // the scrollback repaints the screen from scratch
        sendSize();
      },
      ...jsonFrameHandlers<TerminalServedFrame>((frame) => {
        if (frame.type !== "output") setHeld(frame.count);
        else if (!frame.replay) term.write(frame.data);
        else {
          replaysDrawing += 1;
          term.write(frame.data, () => {
            replaysDrawing -= 1;
          });
        }
      }),
      // The ended code closes a session whose agent ended, starting a switch's chosen row; any
      // other close retries.
      onClose: (ev) => {
        if (ev.code !== TERMINAL_ENDED_CLOSE_CODE) setConn("reconnecting");
        else useStore.getState().terminalClosedAsEnded();
      },
    });

    const send = (payload: TerminalFrame) => socket.send(JSON.stringify(payload));
    const sendSize = () => send({ type: "resize", rows: term.rows, cols: term.cols });
    useStore.getState().attachTerminalSocket(socket);

    const dataSub = term.onData((data) => {
      if (replaysDrawing === 0) send({ type: "input", data });
    });
    const resizeSub = term.onResize(sendSize);
    const observer = new ResizeObserver(() => {
      try {
        fit.fit();
      } catch {
        /* host momentarily zero-sized during layout */
      }
    });
    observer.observe(host);

    return () => {
      closedByClient = true;
      useStore.getState().detachTerminalSocket(socket);
      socket.stop();
      observer.disconnect();
      host.removeEventListener("contextmenu", onContextMenu);
      window.removeEventListener("mouseup", onWindowMouseUp);
      dataSub.dispose();
      resizeSub.dispose();
      term.dispose();
      termRef.current = null;
    };
  }, [asked]);

  // The pane shown again from its strip takes the keyboard to the terminal.
  useEffect(() => {
    if (shown) termRef.current?.focus();
  }, [shown]);

  useEffect(() => {
    if (pendingMessages.length) useStore.getState().submitStagedTerminalMessages();
  }, [pendingMessages]);

  /** Launch the chosen row through the socket's own create, the ended agent's screen cleared
   *  while the launch is made. */
  function start() {
    termRef.current?.reset();
    useStore.getState().startTerminal();
  }

  /** Why the pane runs no agent, in words for the person, and Retry, which asks the backend again. */
  const refused = (why: string) => (
    <div className="p-4 flex flex-col gap-3">
      <p className="text-[13px] text-tcip-muted">{why}</p>
      <button className="tcip-btn self-start" onClick={() => setAsked({ kind: "unasked" })}>
        Retry
      </button>
    </div>
  );

  return (
    <section className="flex h-full flex-col bg-tcip-panel" aria-label="Agent terminal">
      <div className="h-9 shrink-0 flex items-center justify-between px-3 border-b border-tcip-border bg-tcip-panel">
        <div className="flex items-center gap-2">
          <span className="text-[12px] font-medium text-tcip-muted">{AGENT_NAME}</span>
          {asked.kind === "answered" && (
            <select
              aria-label="Agent harness"
              title={PICKER_TITLE[phase]}
              disabled={phase === "ending" || phase === "handing-off"}
              value={row?.id ?? ""}
              onChange={(e) =>
                void useStore.getState().chooseTerminalProvider(e.target.value, row?.id)
              }
              className="h-6 max-w-[11rem] rounded border border-tcip-border bg-tcip-panel px-1 text-[13px] text-tcip-fg focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-tcip-accent/70 disabled:opacity-40"
            >
              {asked.status.providers.map((r) => (
                <option
                  key={r.id}
                  value={r.id}
                  disabled={r.kind === "unlaunchable"}
                  title={r.kind === "unlaunchable" ? r.why : undefined}
                >
                  {r.name}
                </option>
              ))}
            </select>
          )}
          {row?.kind === "launchable" && running(phase) && (
            <span
              className={`inline-block h-1.5 w-1.5 rounded-full ${
                conn === "open" ? "bg-tcip-accent" : "bg-tcip-warn animate-pulse"
              }`}
              title={
                conn === "open"
                  ? "Agent connected"
                  : conn === "reconnecting"
                    ? "Reconnecting…"
                    : "Connecting…"
              }
              aria-label={conn === "open" ? "Agent connected" : "Agent connecting"}
            />
          )}
        </div>
        <div className="flex items-center gap-1">
          <button
            onClick={() => minimizePane(useStore.getState().dockModel, TERMINAL)}
            aria-label="Minimize agent terminal"
            title="Minimize (the agent keeps running); reopen from its tab on the right edge or the agent button in the top bar"
            className="grid h-6 w-6 place-items-center rounded text-tcip-muted transition-colors hover:bg-tcip-hover hover:text-tcip-fg focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-tcip-accent/70"
          >
            <svg viewBox="0 0 16 16" width="14" height="14" fill="none" aria-hidden="true">
              <path d="M4 11h8" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
            </svg>
          </button>
          {confirmingExit ? (
            <>
              <span className="text-[12px] text-tcip-muted">End the agent?</span>
              <button
                onClick={() => {
                  setConfirmingExit(false);
                  void useStore.getState().endTerminal();
                }}
                className="tcip-btn-danger h-6 px-2 text-[12px]"
              >
                End
              </button>
              <button
                onClick={() => setConfirmingExit(false)}
                className="tcip-btn h-6 px-2 text-[12px]"
              >
                Cancel
              </button>
            </>
          ) : (
            running(phase) && (
              <button
                onClick={() => setConfirmingExit(true)}
                aria-label="End the agent"
                title={
                  phase === "handing-off"
                    ? "End the agent now, without waiting for its hand-off; the chosen harness then starts"
                    : "End the agent"
                }
                className="grid h-6 w-6 place-items-center rounded text-tcip-muted transition-colors hover:bg-tcip-hover hover:text-tcip-fg focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-tcip-accent/70"
              >
                <svg viewBox="0 0 16 16" width="14" height="14" fill="none" aria-hidden="true">
                  <path
                    d="M4.5 4.5l7 7M11.5 4.5l-7 7"
                    stroke="currentColor"
                    strokeWidth="1.5"
                    strokeLinecap="round"
                  />
                </svg>
              </button>
            )
          )}
        </div>
      </div>
      {running(phase) && resumeFault && (
        <div className="shrink-0 border-b border-tcip-border px-3 py-1">
          <NotificationItem
            placement="in place"
            entryKey={RESUME_FAULT_KEY}
            afterDismiss={() => termRef.current?.focus()}
          />
        </div>
      )}
      {running(phase) && held > 0 && (
        <p className="shrink-0 border-b border-tcip-border px-3 py-1 text-[12px] text-tcip-warn">
          {heldSaid(held)}
        </p>
      )}

      {asked.kind === "unreachable" ? (
        refused(asked.why)
      ) : row?.kind === "unlaunchable" ? (
        refused(row.why)
      ) : (
        <div className="flex-1 min-h-0 relative">
          <div ref={hostRef} data-testid="terminal-host" className="absolute inset-0 p-2" />
          {phase === "ended" && (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-tcip-panel/90 p-4">
              <p className="text-[13px] text-tcip-muted">
                The agent ended. Start launches an agent on the chosen harness.
              </p>
              <button className="tcip-btn-primary" onClick={start}>
                Start
              </button>
            </div>
          )}
          {error && (
            <div className="absolute bottom-2 left-2 right-2 text-[13px] tcip-problem bg-tcip-panel/90 border border-tcip-border rounded p-2">
              {error}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
