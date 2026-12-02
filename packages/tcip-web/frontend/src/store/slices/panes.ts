import type { Model } from "flexlayout-react";
import type { StateCreator } from "zustand";

import { committedOf, messageOf, StructuredRefusalError } from "@/api/http";
import { terminalApi } from "@/api/terminal";
import { ENDED, type HandOffAnswer, type TerminalEnd } from "@/api/types.generated";
import { AGENT_NAME } from "@/lib/agentName";
import {
  closePane,
  keepArrangement,
  LAYERS,
  openPane,
  type PaneId,
  paneState,
  startingDockModel,
} from "@/lib/dock";
import type { ReconnectingSocket } from "@/lib/reconnectingSocket";
import { tell } from "@/lib/tell";
import type { AppState } from "@/store/appState";

const PROVIDER_KEY = "tcip.terminal_provider";

/** Where the terminal's agent is in its life: live (a socket attached to it runs, and launches an
 *  agent when no session is held), handing-off (a switch of harness waits for the agent's
 *  hand-off, the socket still running), ending (an End is under way) or ended (only Start launches
 *  another). */
export type TerminalPhase = "live" | "handing-off" | "ending" | "ended";

/** Whether the terminal's agent is running in `phase`: live, or handing off before a switch. */
export function running(phase: TerminalPhase): boolean {
  return phase === "live" || phase === "handing-off";
}

/** What the terminal tells the person when a launch met a resume fault. */
export const RESUME_FAULT_SAID =
  "The last conversation could not be continued, so this is a new one.";

/** The key the notice of the held launch's resume fault stands on until that launch ends. */
export const RESUME_FAULT_KEY = "terminal-resume-fault";

/** What a launch is made with: the provider row and the emulator's size. */
export interface TerminalLaunchShape {
  provider: string;
  rows: number;
  cols: number;
}

export interface PanesSlice {
  /** The docking layout's arrangement, which every pane command acts on. */
  dockModel: Model;
  /** Bumped by every change to the arrangement, so a reader of the model renders again. */
  dockRevision: number;
  /** The element the active tab's toolbars are drawn into, above the dock; null while none is. */
  commandRow: HTMLElement | null;
  setCommandRow: (row: HTMLElement | null) => void;
  /** The element the Annotate review strip is drawn into, under the dock at the window's full
   *  width; null while none is. */
  reviewRow: HTMLElement | null;
  setReviewRow: (row: HTMLElement | null) => void;
  /** The element inside the Layers pane the Annotate tab draws the photo's layers into; null
   *  while the pane is closed. */
  layersHost: HTMLElement | null;
  setLayersHost: (host: HTMLElement | null) => void;
  /** Whether the person wants the Layers pane while Annotate is shown: the page's own choice,
   *  kept until a reload. */
  layersWanted: boolean;
  /** Open pane `id` as the person asks, the Layers pane becoming wanted. */
  showPane: (id: PaneId) => void;
  /** Close pane `id` as the person asks, the Layers pane becoming unwanted. */
  hidePane: (id: PaneId) => void;
  /** Close pane `id` when it is open and open it otherwise, as the person asks. */
  togglePaneShown: (id: PaneId) => void;

  /** The terminal's session the backend holds for this page, whether or not its pane is shown. */
  terminalSession: string | null;
  /** Where the terminal's agent is in its life. */
  terminalPhase: TerminalPhase;
  /** The provider row the person chose for the terminal, remembered across page loads. */
  terminalProvider: string | null;
  setTerminalProvider: (provider: string) => void;
  /** The last sentence a create, a submit, an End or a hand-off was refused with. */
  terminalError: string | null;
  setTerminalError: (error: string | null) => void;
  /** The held session's id, created by the person once when none is held, a create already under
   *  way answering this call too; the session keeps the id whatever is attached by then. */
  terminalSessionFor: (launch: TerminalLaunchShape) => Promise<string>;
  /** Give the controller the socket the terminal pane attached, which it stops and starts as the
   *  session's life asks. */
  attachTerminalSocket: (socket: ReconnectingSocket) => void;
  /** Take back the socket a pane attached, once that pane goes. */
  detachTerminalSocket: (socket: ReconnectingSocket) => void;
  /** Submit staged requests, oldest first, to the held session while its agent is live. */
  submitStagedTerminalMessages: () => void;
  /** Launch the chosen row again after an end. */
  startTerminal: () => void;
  /** The session's socket closed as ended: a switch's chosen row starts, else the agent ended. */
  terminalClosedAsEnded: () => void;
  /** End the running session's agent at once, the submit in flight settling first. */
  endTerminal: () => Promise<void>;
  /** Choose the provider row; while an agent runs on row `ran`, ask it for its hand-off first. */
  chooseTerminalProvider: (provider: string, ran: string | undefined) => Promise<void>;
}

function rememberedProvider(): string | null {
  try {
    return localStorage.getItem(PROVIDER_KEY);
  } catch {
    return null;
  }
}

export const createPanesSlice: StateCreator<AppState, [], [], PanesSlice> = (set, get) => {
  /** Keep every change to `model` in the browser and tell the store's readers of it. */
  function listened(model: Model): Model {
    model.addChangeListener(() => {
      keepArrangement(model);
      set((s) => ({ dockRevision: s.dockRevision + 1 }));
    });
    return model;
  }

  // The session's life outside any pane: the create under way, the submit loop under way, and the
  // socket the shown pane attached.
  let creating: Promise<string> | null = null;
  let submission: Promise<void> | null = null;
  let socket: ReconnectingSocket | null = null;

  /** Stop the socket and forget the session, its resume fault's notice staying listed in the
   *  area, so the socket's next start launches an agent. */
  function forget() {
    socket?.stop();
    set({ terminalSession: null });
    get().releaseNotification(RESUME_FAULT_KEY);
  }

  /** Run again in `phase`: the socket runs on the session held, or launches one when none is, and
   *  the staged requests are submitted to it. */
  function resume(phase: TerminalPhase) {
    set({ terminalPhase: phase });
    socket?.start();
    get().submitStagedTerminalMessages();
  }

  /** Show that the agent ended: forgotten, and only Start launches another. */
  function showEnded() {
    forget();
    set({ terminalPhase: "ended" });
  }

  /** Start the row a switch chose, the agent it switched from having ended. */
  function switchToChosen() {
    forget();
    resume("live");
  }

  /** Stage the requests an ended session's agent was never given, when its end answered them,
   *  ahead of the others, then start the chosen row when the end closes a switch. */
  function settleEnd(ended: TerminalEnd | null, closesSwitch: boolean) {
    if (ended !== null) get().restageTerminalMessages(ended.undelivered);
    if (closesSwitch) switchToChosen();
  }

  return {
    dockModel: listened(startingDockModel()),
    dockRevision: 0,
    commandRow: null,
    setCommandRow: (commandRow) => set({ commandRow }),
    reviewRow: null,
    setReviewRow: (reviewRow) => set({ reviewRow }),
    layersHost: null,
    setLayersHost: (layersHost) => set({ layersHost }),
    layersWanted: true,
    showPane: (id) => {
      openPane(get().dockModel, id);
      if (id === LAYERS) set({ layersWanted: true });
    },
    hidePane: (id) => {
      closePane(get().dockModel, id);
      if (id === LAYERS) set({ layersWanted: false });
    },
    togglePaneShown: (id) => {
      if (paneState(get().dockModel, id) === "open") get().hidePane(id);
      else get().showPane(id);
    },

    terminalSession: null,
    terminalPhase: "live",
    terminalProvider: rememberedProvider(),
    setTerminalProvider: (terminalProvider) => {
      try {
        localStorage.setItem(PROVIDER_KEY, terminalProvider);
      } catch {
        /* the choice just won't persist */
      }
      set({ terminalProvider });
    },
    terminalError: null,
    setTerminalError: (terminalError) => set({ terminalError }),

    terminalSessionFor: ({ provider, rows, cols }) => {
      const held = get().terminalSession;
      if (held !== null) return Promise.resolve(held);
      creating ??= (async () => {
        try {
          const created = await terminalApi.createSession({
            provider,
            rows,
            cols,
            user: get().user,
          });
          set({ terminalSession: created.session_id });
          if (created.resume_fault) {
            tell("notice", "warning", RESUME_FAULT_SAID, AGENT_NAME, RESUME_FAULT_KEY);
          }
          get().submitStagedTerminalMessages();
          return created.session_id;
        } catch (e) {
          set({ terminalError: messageOf(e) });
          throw e;
        } finally {
          creating = null;
        }
      })();
      return creating;
    },

    attachTerminalSocket: (attached) => {
      socket = attached;
      if (running(get().terminalPhase)) attached.start();
    },
    detachTerminalSocket: (attached) => {
      if (socket === attached) socket = null;
    },

    submitStagedTerminalMessages: () => {
      const id = get().terminalSession;
      if (!id || submission) return;
      submission = (async () => {
        try {
          for (;;) {
            const [next] = get().pendingTerminalMessages;
            if (
              next === undefined ||
              get().terminalSession !== id ||
              get().terminalPhase !== "live"
            ) {
              break;
            }
            await terminalApi.submit(id, { text: next });
            get().dropAdmittedTerminalMessages(1);
          }
        } catch (e) {
          set({ terminalError: messageOf(e) });
        }
      })().finally(() => {
        submission = null;
      });
    },

    startTerminal: () => resume("live"),

    terminalClosedAsEnded: () => {
      if (get().terminalPhase === "handing-off") switchToChosen();
      else showEnded();
    },

    endTerminal: async () => {
      const id = get().terminalSession;
      const was = get().terminalPhase;
      if (!id || !running(was)) return;
      set({ terminalPhase: "ending" });
      socket?.stop();
      await submission;
      let answer: TerminalEnd | null = null;
      try {
        answer = await terminalApi.end(id, { user: get().user });
      } catch (e) {
        // A 404 says the backend no longer holds the session: it already ended, answering nothing.
        if (!(e instanceof StructuredRefusalError && e.status === 404)) {
          set({ terminalError: messageOf(e) });
          answer = committedOf<TerminalEnd>(e);
          if (answer === null) {
            resume(was);
            return;
          }
        }
      }
      const closesSwitch = was === "handing-off";
      settleEnd(answer, closesSwitch);
      if (!closesSwitch) showEnded();
    },

    chooseTerminalProvider: async (provider, ran) => {
      const id = get().terminalSession;
      const { setTerminalProvider, terminalPhase, user } = get();
      if (!id) setTerminalProvider(provider);
      if (!id || !ran || terminalPhase !== "live") return;
      setTerminalProvider(provider);
      set({ terminalPhase: "handing-off" });
      let answer: HandOffAnswer;
      try {
        answer = await terminalApi.handOff(id, { user });
      } catch (e) {
        set({ terminalError: messageOf(e), terminalPhase: "live" });
        setTerminalProvider(ran);
        return;
      }
      // An End or the socket's ended close may have closed the switch while the answer was awaited.
      if (answer.kind === ENDED) settleEnd(answer.end, get().terminalPhase === "handing-off");
    },
  };
};
