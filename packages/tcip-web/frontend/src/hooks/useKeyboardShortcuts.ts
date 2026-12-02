import { useEffect } from "react";

import { keydownInModal, keydownInPane } from "@/lib/modalKeydown";

export interface Shortcut {
  keys: string; // space-separated e.g. "Ctrl+z", "a", "ArrowLeft"
  action: (e: KeyboardEvent) => void;
  when?: () => boolean;
}

const FOCUSABLE_ROLES = new Set(["tab", "checkbox", "switch", "menuitem", "separator"]);

/** The keys a plain button acts on itself, or that the panel holding it does (Escape closes it). */
const BUTTON_KEYS = new Set(["Enter", " ", "Escape"]);

/** Whether a keydown of `key` is aimed at a widget that owns it (a native form control, a
 *  contenteditable, anything carrying an interactive ARIA role, a pane's splitter among them, or a
 *  button or a native checkbox, which own Enter, Space and Escape alone): the app's shortcuts never intercept such a
 *  keydown, so Enter/Space still activate a focused button, Escape still closes the panel around
 *  it, and arrow keys still move within a focused tab list or checkbox group or resize a pane,
 *  while any other shortcut still answers after a click leaves a button holding focus. */
function ownsKey(tgt: EventTarget | null, key: string): boolean {
  if (!tgt || !(tgt instanceof Element)) return false;
  const checkbox = tgt instanceof HTMLInputElement && tgt.type === "checkbox";
  if (checkbox) return BUTTON_KEYS.has(key);
  if (
    tgt.tagName === "INPUT" ||
    tgt.tagName === "TEXTAREA" ||
    tgt.tagName === "SELECT" ||
    (tgt instanceof HTMLElement && tgt.isContentEditable)
  ) {
    return true;
  }
  const role = tgt.getAttribute("role");
  if (role && FOCUSABLE_ROLES.has(role)) return true;
  return (tgt.tagName === "BUTTON" || role === "button") && BUTTON_KEYS.has(key);
}

/** Whether a keydown was already acted on by the control it reached, is aimed at a control that
 *  owns it, or fell in a modal dialog or in a docked pane. */
export function leavesKeydownAlone(e: KeyboardEvent): boolean {
  return e.defaultPrevented || ownsKey(e.target, e.key) || keydownInModal(e) || keydownInPane(e);
}

function matches(e: KeyboardEvent, keys: string): boolean {
  const parts = keys.split("+").map((p) => p.trim().toLowerCase());
  const key = parts[parts.length - 1];
  const wants = {
    ctrl: parts.includes("ctrl"),
    shift: parts.includes("shift"),
    alt: parts.includes("alt"),
    meta: parts.includes("meta"),
  };
  const eKey = e.key.toLowerCase();
  return (
    eKey === key &&
    e.ctrlKey === wants.ctrl &&
    e.shiftKey === wants.shift &&
    e.altKey === wants.alt &&
    e.metaKey === wants.meta
  );
}

export function useKeyboardShortcuts(shortcuts: Shortcut[]): void {
  useEffect(() => {
    function handler(e: KeyboardEvent) {
      if (leavesKeydownAlone(e)) return;
      for (const s of shortcuts) {
        if (!matches(e, s.keys)) continue;
        if (s.when && !s.when()) {
          // A gated-off modifier combo still hits browser chrome (Ctrl+S on a locked image
          // opens the Save-Page dialog); a gated-off bare key is left alone.
          if (e.ctrlKey || e.metaKey) e.preventDefault();
          continue;
        }
        e.preventDefault();
        s.action(e);
        return;
      }
    }
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [shortcuts]);
}
