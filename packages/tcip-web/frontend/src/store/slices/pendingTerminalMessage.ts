import type { StateCreator } from "zustand";

import { openPane, TERMINAL } from "@/lib/dock";
import type { AppState } from "@/store/appState";

export interface PendingTerminalMessageSlice {
  /** Requests staged for the agent terminal, oldest first, until the backend admits them. */
  pendingTerminalMessages: string[];
  /** Open the agent terminal's pane, leaving it open when it is, and stage `text` behind the
   *  requests already staged. */
  sendToAgentTerminal: (text: string) => void;
  /** Drop the `count` oldest staged requests, which the backend admitted. */
  dropAdmittedTerminalMessages: (count: number) => void;
  /** Stage `texts`, requests an ended agent was never given, ahead of every staged request. */
  restageTerminalMessages: (texts: string[]) => void;
}

export const createPendingTerminalMessageSlice: StateCreator<
  AppState,
  [],
  [],
  PendingTerminalMessageSlice
> = (set, get) => ({
  pendingTerminalMessages: [],
  sendToAgentTerminal: (text) => {
    openPane(get().dockModel, TERMINAL);
    set({ pendingTerminalMessages: [...get().pendingTerminalMessages, text] });
  },
  dropAdmittedTerminalMessages: (count) =>
    set({ pendingTerminalMessages: get().pendingTerminalMessages.slice(count) }),
  restageTerminalMessages: (texts) =>
    set({ pendingTerminalMessages: [...texts, ...get().pendingTerminalMessages] }),
});
