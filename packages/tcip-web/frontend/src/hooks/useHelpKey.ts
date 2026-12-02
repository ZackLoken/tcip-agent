import { useEffect } from "react";

import { leavesKeydownAlone } from "@/hooks/useKeyboardShortcuts";
import { focusPane, HELP } from "@/lib/dock";
import { useStore } from "@/store";

/** Open the Help pane, its heading taking the keyboard, on `?` typed anywhere but a form control. */
export function useHelpKey(): void {
  const showPane = useStore((s) => s.showPane);
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (leavesKeydownAlone(e)) return;
      if (e.key === "?" || (e.key === "/" && e.shiftKey)) {
        e.preventDefault();
        showPane(HELP);
        focusPane(HELP);
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [showPane]);
}
