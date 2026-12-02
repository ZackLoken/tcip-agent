/** The command button whose reason for not running is reachable from the keyboard, and the menu
 *  button and rows the Annotate toolbar, the status line and the Subjects pane are built from. */

import { useId, useState, type ButtonHTMLAttributes, type ReactNode } from "react";

/** A button for a command that, while `disabledReason` says why it cannot run, is shown disabled,
 *  stays focusable, does nothing when activated, and has the reason as its accessible description
 *  and its hover title; otherwise a plain button, `title` its hover text. */
export function CommandButton({
  disabledReason = null,
  onClick,
  title,
  className = "",
  children,
  ...button
}: Omit<ButtonHTMLAttributes<HTMLButtonElement>, "disabled" | "type"> & {
  disabledReason?: string | null;
}) {
  const reasonId = useId();
  const blocked = disabledReason !== null;
  return (
    <>
      <button
        type="button"
        {...button}
        aria-disabled={blocked || undefined}
        aria-describedby={blocked ? reasonId : undefined}
        title={blocked ? disabledReason : title}
        onClick={(e) => {
          if (!blocked) onClick?.(e);
        }}
        className={`${className} aria-disabled:cursor-not-allowed aria-disabled:opacity-40`}
      >
        {children}
      </button>
      {blocked && (
        <span id={reasonId} className="sr-only">
          {disabledReason}
        </span>
      )}
    </>
  );
}

/** A button that opens a menu beside itself, beneath it or with `above` over it, its start edge
 *  or with `alignEnd` its end edge lined up with the button's; the menu closes on any click
 *  outside it. `compact` draws the button as a borderless readout for the status line. */
export function MenuButton({
  label,
  pressed,
  above,
  alignEnd,
  compact,
  title,
  children,
}: {
  label: ReactNode;
  pressed?: boolean;
  above?: boolean;
  alignEnd?: boolean;
  compact?: boolean;
  title?: string;
  children: (close: () => void) => ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const shown = open || pressed;
  const look = compact
    ? `h-5 rounded px-1.5 ${shown ? "bg-tcip-hover text-tcip-fg" : "text-tcip-muted hover:bg-tcip-hover hover:text-tcip-fg"}`
    : `h-[30px] rounded border px-2.5 font-semibold transition-colors ${
        shown
          ? "border-tcip-border bg-tcip-hover text-tcip-fg"
          : "border-tcip-border bg-tcip-bg text-tcip-muted hover:border-tcip-border-hover hover:text-tcip-fg"
      }`;
  return (
    <div className="relative">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        aria-haspopup="menu"
        title={title}
        className={`flex items-center gap-2 whitespace-nowrap ${look}`}
      >
        {label}
      </button>
      {open && (
        <>
          <div role="presentation" className="fixed inset-0 z-10" onClick={() => setOpen(false)} />
          <div
            role="menu"
            className={`absolute z-20 min-w-44 rounded-md border border-tcip-border bg-tcip-panel py-1 shadow-lg ${
              above ? "bottom-full mb-1" : "top-full mt-1"
            } ${alignEnd ? "right-0" : "left-0"}`}
          >
            {children(() => setOpen(false))}
          </div>
        </>
      )}
    </div>
  );
}

/** One menu row: a tool that stays pressed, or an action that closes the menu; while
 *  `disabledReason` says why it cannot run, a disabled row carrying that reason. */
export function MenuItem({
  label,
  onClick,
  pressed,
  disabledReason = null,
  title,
}: {
  label: string;
  onClick: () => void;
  pressed?: boolean;
  disabledReason?: string | null;
  title?: string;
}) {
  return (
    <CommandButton
      role={pressed === undefined ? "menuitem" : "menuitemcheckbox"}
      aria-checked={pressed}
      onClick={onClick}
      disabledReason={disabledReason}
      title={title}
      className="flex w-full items-center gap-2 px-3 py-1.5 text-left text-tcip-fg hover:bg-tcip-hover aria-disabled:hover:bg-transparent"
    >
      {pressed !== undefined && (
        <span
          className={`h-2 w-2 rounded-full ${pressed ? "bg-tcip-accent" : "bg-tcip-border"}`}
          aria-hidden
        />
      )}
      {label}
    </CommandButton>
  );
}
