import "flexlayout-react/style/dark.css";

import { Layout, type Model, type TabNode } from "flexlayout-react";
import { type ReactNode, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

import { NotificationsPane } from "@/components/Notifications";
import { TerminalPane } from "@/components/TerminalRail";
import { tabPanelId } from "@/components/TopBar";
import { boundPaneWidth, NOTIFICATIONS, TERMINAL } from "@/lib/dock";
import { useStore } from "@/store";

/** The docking layout between the command row and the status line: `work` fills the work area,
 *  and the agent's terminal and the notifications area are its panes, whose width the dock bounds
 *  from its own measured width. */
export function Dock({ model, work }: { model: Model; work: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState<number | null>(null);
  const factory = useCallback(
    (node: TabNode) => {
      const component = node.getComponent();
      if (component === TERMINAL) return <TerminalPane />;
      if (component === NOTIFICATIONS) return <NotificationsPane />;
      return work;
    },
    [work],
  );

  useLayoutEffect(() => {
    const element = ref.current;
    if (!element) return;
    const measure = () => setWidth(element.getBoundingClientRect().width);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (width) boundPaneWidth(model, width);
  }, [model, width]);

  return (
    <div ref={ref} className="relative isolate min-h-0 flex-1">
      <Layout model={model} factory={factory} />
    </div>
  );
}

/** Draw `children` in the command row above the dock, where a tab's toolbars sit at the window's
 *  full width; when they leave and nothing holds focus, as when it was among them, focus goes to
 *  the active tab's body. */
export function InCommandRow({ children }: { children: ReactNode }) {
  const row = useStore((s) => s.commandRow);
  useEffect(() => {
    if (!row) return;
    return () => {
      requestAnimationFrame(() => {
        if (document.activeElement !== document.body) return;
        document.getElementById(tabPanelId(useStore.getState().gui.active_tab))?.focus();
      });
    };
  }, [row]);
  return row ? createPortal(children, row) : null;
}
