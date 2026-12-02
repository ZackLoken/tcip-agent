import { X } from "lucide-react";
import type { ReactNode } from "react";

import { PANE_NAMES, paneButtonId, type PaneId, paneHeadingId } from "@/lib/dock";
import { useStore } from "@/store";

/** The header row of pane `id`: its name as its heading, `children` (the pane's own controls),
 *  and the control closing it, which the store's `hidePane` performs, the keyboard going to the
 *  top bar's button for the pane. */
export function PaneHeader({ id, children }: { id: PaneId; children?: ReactNode }) {
  const hidePane = useStore((s) => s.hidePane);
  const name = PANE_NAMES[id];
  return (
    <div className="flex h-9 shrink-0 items-center gap-2 border-b border-tcip-border bg-tcip-panel pr-1.5 pl-3">
      <h2
        id={paneHeadingId(id)}
        tabIndex={-1}
        className="shrink-0 text-[13px] font-semibold text-tcip-fg outline-none focus-visible:ring-2 focus-visible:ring-tcip-focus"
      >
        {name}
      </h2>
      <div className="flex min-w-0 flex-1 items-center gap-1">{children}</div>
      <button
        type="button"
        onClick={() => {
          hidePane(id);
          requestAnimationFrame(() => document.getElementById(paneButtonId(id))?.focus());
        }}
        aria-label={`Close ${name.toLowerCase()}`}
        title={`Close ${name.toLowerCase()}`}
        className="grid h-6 w-6 shrink-0 place-items-center rounded text-tcip-muted transition-colors hover:bg-tcip-hover hover:text-tcip-fg focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-tcip-accent/70"
      >
        <X aria-hidden="true" className="tcip-icon" />
      </button>
    </div>
  );
}
