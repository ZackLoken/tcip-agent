import { PanelRight, Terminal } from "lucide-react";
import { type ReactNode, useEffect, useId, useRef, useState } from "react";

import { TAB_NAMES } from "@/api/types.generated";
import { NOTIFICATIONS_HEADING_ID } from "@/components/Notifications";
import { AGENT_NAME } from "@/lib/agentName";
import {
  closePane,
  minimizePane,
  NOTIFICATIONS,
  openPane,
  PANE_NAMES,
  PANES,
  type PaneId,
  type PaneState,
  paneState,
  TERMINAL,
  togglePane,
} from "@/lib/dock";
import { TAB_LABELS } from "@/lib/tabLabels";
import { useStore } from "@/store";
import { selectAnnotatorNamed } from "@/store/slices/user";
import type { TabName } from "@/store/types";

/** The id both this strip's own tab buttons and App's tab panel wrapper derive from a tab
 * name, so `aria-controls`/`id` and `aria-labelledby` name the same element by construction. */
export function tabButtonId(tab: TabName): string {
  return `tab-${tab}`;
}

export function tabPanelId(tab: TabName): string {
  return `tabpanel-${tab}`;
}

/** One command of the Panes menu: its name, what it does, and the reason it cannot run now, which
 *  shows under its name and describes it, or null when it can. */
interface PaneCommand {
  label: string;
  run: () => void;
  reason: string | null;
}

/** The commands of pane `id` in state `state`: open, minimize and close, each refused with its
 *  reason where it cannot run; the terminal opens only once the person is named. */
function paneCommands(id: PaneId, state: PaneState, named: boolean): PaneCommand[] {
  const lower = PANE_NAMES[id].toLowerCase();
  const model = () => useStore.getState().dockModel;
  const where = `The ${lower} pane is ${state}.`;
  const opens =
    id === TERMINAL && !named
      ? "The agent terminal starts once you enter your name."
      : state === "open"
        ? where
        : null;
  return [
    {
      label: `Open ${lower}`,
      reason: opens,
      run: () => {
        openPane(model(), id);
        if (id === NOTIFICATIONS) {
          requestAnimationFrame(() => document.getElementById(NOTIFICATIONS_HEADING_ID)?.focus());
        }
      },
    },
    {
      label: `Minimize ${lower}`,
      reason: state === "open" ? null : where,
      run: () => minimizePane(model(), id),
    },
    {
      label: `Close ${lower}`,
      reason: state === "closed" ? where : null,
      run: () => closePane(model(), id),
    },
  ];
}

/** The top bar's Panes menu, the one home of every pane command: for each pane Open, Minimize and
 *  Close, then Reset layout, each reached from the keyboard by its name, a command that cannot run
 *  now staying focusable with its reason under it. */
function PanesMenu() {
  const named = useStore(selectAnnotatorNamed);
  const terminal = useStore((s) => paneState(s.dockModel, TERMINAL));
  const notifications = useStore((s) => paneState(s.dockModel, NOTIFICATIONS));
  const resetDockLayout = useStore((s) => s.resetDockLayout);
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const menu = useRef<HTMLDivElement>(null);
  const menuId = useId();
  const states: Record<PaneId, PaneState> = {
    [TERMINAL]: terminal,
    [NOTIFICATIONS]: notifications,
  };
  const groups = PANES.map((id) => paneCommands(id, states[id], named));
  const reset: PaneCommand = { label: "Reset layout", reason: null, run: resetDockLayout };

  const items = () =>
    Array.from(menu.current?.querySelectorAll<HTMLElement>("[role=menuitem]") ?? []);

  useEffect(() => {
    if (open) items()[0]?.focus();
  }, [open]);

  /** Close the menu, the keyboard going back to its button unless the command took it elsewhere. */
  function close() {
    setOpen(false);
    requestAnimationFrame(() => {
      if (document.activeElement === document.body) button.current?.focus();
    });
  }

  function onMenuKeyDown(e: React.KeyboardEvent) {
    const all = items();
    const at = all.indexOf(document.activeElement as HTMLElement);
    let next: number | null = null;
    if (e.key === "ArrowDown") next = (at + 1) % all.length;
    else if (e.key === "ArrowUp") next = (at - 1 + all.length) % all.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = all.length - 1;
    else if (e.key === "Escape") {
      e.preventDefault();
      setOpen(false);
      button.current?.focus();
      return;
    } else if (e.key === "Tab") {
      setOpen(false);
      return;
    }
    if (next === null) return;
    e.preventDefault();
    all[next]?.focus();
  }

  const item = ({ label, run, reason }: PaneCommand) => {
    const reasonId = `${menuId}-${label.replaceAll(" ", "-")}`;
    return (
      <button
        key={label}
        type="button"
        role="menuitem"
        aria-label={label}
        aria-disabled={reason !== null || undefined}
        aria-describedby={reason !== null ? reasonId : undefined}
        tabIndex={-1}
        onClick={() => {
          if (reason !== null) return;
          run();
          close();
        }}
        className={`flex w-full flex-col items-start px-3 py-1.5 text-left focus-visible:outline-hidden focus-visible:bg-tcip-hover ${
          reason === null ? "text-tcip-fg hover:bg-tcip-hover" : "text-tcip-muted cursor-default"
        }`}
      >
        <span>{label}</span>
        {reason !== null && (
          <span id={reasonId} className="text-[11px] leading-snug text-tcip-muted">
            {reason}
          </span>
        )}
      </button>
    );
  };

  return (
    <div className="relative">
      <button
        ref={button}
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls={open ? menuId : undefined}
        aria-label="Panes"
        title="Panes: open, minimize or close the agent terminal and the notifications area, or reset the layout"
        className={`flex items-center px-2.5 h-7 rounded text-[13px] font-medium transition-colors ${
          open
            ? "bg-tcip-hover text-tcip-fg"
            : "bg-transparent text-tcip-muted hover:text-tcip-fg hover:bg-tcip-hover"
        }`}
      >
        <PanelRight aria-hidden="true" className="tcip-icon" />
      </button>
      {open && (
        <>
          <div role="presentation" className="fixed inset-0 z-30" onClick={() => setOpen(false)} />
          <div
            ref={menu}
            id={menuId}
            role="menu"
            tabIndex={-1}
            aria-label="Panes"
            onKeyDown={onMenuKeyDown}
            className="absolute right-0 top-full z-40 mt-1 w-64 rounded-md border border-tcip-border bg-tcip-panel py-1 shadow-lg"
          >
            {groups.map((commands, index) => (
              <div key={PANES[index]} role="group" aria-label={PANE_NAMES[PANES[index]]}>
                {commands.map(item)}
                <div className="my-1 h-px bg-tcip-border" aria-hidden />
              </div>
            ))}
            {item(reset)}
          </div>
        </>
      )}
    </div>
  );
}

/**
 * Global app bar, on every screen: the logo, the Panes menu and, rightmost, the `notifications`
 * button; once the person is named, also the centered tab navigation and, left of the Panes menu,
 * the agent terminal's toggle. The
 * project breadcrumb lives in the StatusBar's lower-right corner; tab-specific tools live in each
 * tab's own toolbar (e.g. AnnotateToolbar), in the command row under this bar.
 */
export function TopBar({ notifications }: { notifications: ReactNode }) {
  const annotatorNamed = useStore(selectAnnotatorNamed);
  const activeTab = useStore((s) => s.gui.active_tab);
  const setActiveTab = useStore((s) => s.setActiveTab);
  const terminalOpen = useStore((s) => paneState(s.dockModel, TERMINAL) === "open");
  // A switch of harness while the terminal is not shown waits for the agent's hand-off, which its
  // socket hears while the pane is open or minimized and once a closed pane is opened again.
  const handingOff = useStore((s) => s.terminalPhase === "handing-off") && !terminalOpen;

  const tabRefs = useRef<Partial<Record<TabName, HTMLButtonElement>>>({});

  // Roving tabindex: arrow keys move focus and selection together between tabs, wrapping at
  // either end; only the active tab stays a Tab stop, matching the tablist pattern.
  function onTabKeyDown(e: React.KeyboardEvent<HTMLButtonElement>, index: number) {
    let nextIndex: number | null = null;
    if (e.key === "ArrowRight") nextIndex = (index + 1) % TAB_NAMES.length;
    else if (e.key === "ArrowLeft") nextIndex = (index - 1 + TAB_NAMES.length) % TAB_NAMES.length;
    else if (e.key === "Home") nextIndex = 0;
    else if (e.key === "End") nextIndex = TAB_NAMES.length - 1;
    if (nextIndex === null) return;
    e.preventDefault();
    const nextTab = TAB_NAMES[nextIndex];
    setActiveTab(nextTab);
    tabRefs.current[nextTab]?.focus();
  }

  return (
    <div className="h-topbar grid grid-cols-[minmax(max-content,1fr)_minmax(0,auto)_minmax(max-content,1fr)] gap-2 items-center px-3 border-b border-tcip-border bg-tcip-panel shrink-0">
      <img
        src="/assets/WHITE_SI_logo_SIDESTACKED.png"
        alt="Savanna Institute"
        className="h-9 w-auto select-none justify-self-start"
        draggable={false}
      />

      {/* Tabs: the grid's equal outer tracks keep them centered; on a narrow window the outer
          tracks keep their content and the tabs scroll, so the logo and the buttons stay reachable */}
      {annotatorNamed ? (
        <div
          role="tablist"
          aria-label="Tabs"
          className="flex items-center gap-1 justify-self-center min-w-0 max-w-full overflow-x-auto"
        >
          {TAB_NAMES.map((id, index) => (
            <button
              key={id}
              id={tabButtonId(id)}
              ref={(el) => {
                if (el) tabRefs.current[id] = el;
              }}
              role="tab"
              aria-selected={activeTab === id}
              aria-controls={tabPanelId(id)}
              tabIndex={activeTab === id ? 0 : -1}
              onClick={() => setActiveTab(id)}
              onKeyDown={(e) => onTabKeyDown(e, index)}
              className={`px-3 h-7 rounded text-[13px] font-medium transition-colors ${
                activeTab === id
                  ? "bg-tcip-accent text-white"
                  : "bg-transparent text-tcip-muted hover:text-tcip-fg hover:bg-tcip-hover"
              }`}
            >
              {TAB_LABELS[id]}
            </button>
          ))}
        </div>
      ) : (
        <div />
      )}

      <div className="flex items-center gap-1 justify-self-end">
        {/* The agent terminal's toggle: opens its pane, and minimizes it when it is open */}
        {annotatorNamed && (
          <button
            onClick={() => togglePane(useStore.getState().dockModel, TERMINAL)}
            aria-pressed={terminalOpen}
            aria-label="Toggle agent terminal"
            title={
              handingOff
                ? "The agent is writing its hand-off; the chosen harness starts once it is recorded while the terminal is open or minimized"
                : AGENT_NAME
            }
            className={`flex items-center gap-1.5 px-2.5 h-7 rounded text-[13px] font-medium transition-colors ${
              terminalOpen
                ? "bg-tcip-accent text-white"
                : "bg-transparent text-tcip-muted hover:text-tcip-fg hover:bg-tcip-hover"
            }`}
          >
            <Terminal aria-hidden="true" className="tcip-icon" />
            {handingOff && (
              <span
                aria-hidden="true"
                data-testid="handoff-mark"
                className="h-1.5 w-1.5 rounded-full bg-tcip-warn animate-pulse"
              />
            )}
          </button>
        )}
        <PanesMenu />
        {notifications}
      </div>
    </div>
  );
}
