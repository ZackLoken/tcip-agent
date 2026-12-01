/**
 * Keeps a row of controls on one line: as the row narrows it takes steps in a fixed order, each
 * shrinking one control to its compact form or folding one into the row's overflow menu, until
 * what is left fits; as it widens it takes them back. When what is left after every step is still
 * wider than the row, the row wraps onto further lines, so every control stays reachable. Each control is a direct child of the row
 * carrying its key in `data-fit`, the overflow menu's button under `FIT_MORE`. Widths are measured
 * once rendered, in each form a control has been seen in, and again whenever the row or a control
 * resizes or a step's form changes.
 */

import { useLayoutEffect, useRef, useState, type RefObject } from "react";

/** One step the row takes as it narrows: shrink the control `key` names, or with `fold` move it
 *  into the overflow menu. `form` names the state the control's width depends on besides the step
 *  (Prompt armed or not, say): widths are kept per form, so a control whose form changed while
 *  folded is measured again on the row rather than held at its width in the old form. */
export interface FitStep {
  key: string;
  fold: boolean;
  form?: string;
}

/** The `data-fit` key of the overflow menu's button, shown while a step folds a control. */
export const FIT_MORE = "more";

/** The fewest of `steps`, taken in order, after which the controls `keys` names fit in
 *  `available` pixels with `gap` between each two, the overflow menu's button among them once a
 *  step folds; a form whose `width` is not yet known answers that level, so it is rendered and
 *  measured. When none fits it answers every step, and `wraps` true. */
export function fitLevel({
  available,
  gap,
  steps,
  keys,
  width,
}: {
  available: number;
  gap: number;
  steps: readonly FitStep[];
  keys: ReadonlySet<string>;
  width: (key: string, shrunk: boolean) => number | undefined;
}): { level: number; wraps: boolean } {
  for (let level = 0; level <= steps.length; level++) {
    const applied = steps.slice(0, level);
    const folded = new Set(applied.filter((s) => s.fold).map((s) => s.key));
    const shrunk = new Set(applied.filter((s) => !s.fold).map((s) => s.key));
    const shown = [...keys].filter((key) => !folded.has(key));
    if (folded.size > 0) shown.push(FIT_MORE);
    let total = gap * (shown.length - 1);
    for (const key of shown) {
      const w = width(key, shrunk.has(key));
      if (w === undefined) return { level, wraps: false };
      total += w;
    }
    if (total <= available) return { level, wraps: false };
  }
  return { level: steps.length, wraps: true };
}

/** The row's fit: the ref its element takes, whether the control `key` names is shrunk or
 *  folded at the level that fits, and whether the row wraps because even every step leaves it too
 *  narrow. `steps` lists only the controls the row holds now. */
export function useRowFit(steps: readonly FitStep[]): {
  rowRef: RefObject<HTMLDivElement>;
  shrunk: (key: string) => boolean;
  folded: (key: string) => boolean;
  wraps: boolean;
} {
  const rowRef = useRef<HTMLDivElement>(null);
  const [{ level, wraps }, setFit] = useState({ level: 0, wraps: false });
  const widths = useRef(new Map<string, number>());
  const stepsRef = useRef(steps);
  stepsRef.current = steps;
  const levelRef = useRef(level);
  levelRef.current = level;
  const wrapsRef = useRef(wraps);
  wrapsRef.current = wraps;
  const signature = steps.map((s) => `${s.key}:${s.form ?? ""}`).join(" ");

  useLayoutEffect(() => {
    const row = rowRef.current;
    if (!row) return;
    const measure = () => {
      const current = stepsRef.current;
      const applied = current.slice(0, levelRef.current);
      const style = getComputedStyle(row);
      const available =
        row.clientWidth -
        (parseFloat(style.paddingLeft) || 0) -
        (parseFloat(style.paddingRight) || 0);
      const gap = parseFloat(style.columnGap) || 0;
      const keys = new Set(current.filter((s) => s.fold).map((s) => s.key));
      const formOf = (key: string, shrunk: boolean) =>
        [key, shrunk ? "shrunk" : "", current.find((s) => s.key === key)?.form ?? ""].join(" ");
      for (const child of Array.from(row.children)) {
        const key = child instanceof HTMLElement ? child.dataset.fit : undefined;
        if (!key) continue;
        if (key !== FIT_MORE) keys.add(key);
        const shrunk = applied.some((s) => s.key === key && !s.fold);
        widths.current.set(formOf(key, shrunk), child.getBoundingClientRect().width);
      }
      const next = fitLevel({
        available,
        gap,
        steps: current,
        keys,
        width: (key, shrunk) => widths.current.get(formOf(key, shrunk)),
      });
      if (next.level !== levelRef.current || next.wraps !== wrapsRef.current) setFit(next);
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(row);
    for (const child of Array.from(row.children)) observer.observe(child);
    return () => observer.disconnect();
  }, [level, signature]);

  const applied = steps.slice(0, level);
  return {
    rowRef,
    shrunk: (key) => applied.some((s) => s.key === key && !s.fold),
    folded: (key) => applied.some((s) => s.key === key && s.fold),
    wraps,
  };
}
