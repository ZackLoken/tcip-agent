import { PaneHeader } from "@/components/PaneHeader";
import { ANNOTATE_KEYS } from "@/lib/annotateKeys";
import { HELP } from "@/lib/dock";
import { useStore } from "@/store";

interface Shortcut {
  key: string;
  desc: string;
}

const GLOBAL: Shortcut[] = [
  { key: "?", desc: "Open this help" },
  { key: "Esc", desc: "Close dialogs / cancel in-progress drawing" },
];

const ANNOTATE: Shortcut[] = Object.values(ANNOTATE_KEYS).map((k) => ({
  key: k.label,
  desc: k.desc,
}));

const MOUSE: Shortcut[] = [
  { key: "Scroll / two-finger", desc: "Pan (any direction)" },
  { key: "Ctrl + Scroll / pinch", desc: "Zoom at cursor" },
  { key: "Shift + Scroll", desc: "Pan horizontally" },
  { key: "Space + drag", desc: "Pan (hold space, drag with the left button)" },
  { key: "Middle-click + drag", desc: "Pan" },
  {
    key: "Drag",
    desc: "Draw a box (box mode), anywhere, over another box too; it takes the Layers pane's active value and stays selected",
  },
  { key: "Click a box", desc: "Select it (box mode); click empty canvas to clear the selection" },
  {
    key: "Drag an outline",
    desc: "Move the selected box by the band just inside its outline; drag a corner from inside the box to resize it",
  },
  { key: "Click", desc: "Place a point (point mode); press and drag a placed point to move it" },
  { key: "Double-click", desc: "Close current polygon (polygon mode)" },
  {
    key: "Right-click",
    desc: "Cancel in-progress polygon, or delete vertex / shape under cursor (current mode only)",
  },
];

function Section({ title, items }: { title: string; items: Shortcut[] }) {
  return (
    <div>
      <h3 className="tcip-heading mb-1">{title}</h3>
      <table className="w-full text-[13px]">
        <tbody>
          {items.map((s) => (
            <tr key={`${s.key} ${s.desc}`}>
              <td className="w-32 py-0.5 pr-3 align-top font-mono text-tcip-warn">{s.key}</td>
              <td className="py-0.5 text-tcip-fg">{s.desc}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** The Help pane: the keys and canvas gestures of the tab shown, then the keys every tab has. */
export function HelpPane() {
  const annotate = useStore((s) => s.gui.active_tab === "annotate");
  return (
    <section aria-label="Help" className="flex h-full flex-col bg-tcip-panel text-tcip-fg">
      <PaneHeader id={HELP} />
      <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto p-3">
        {annotate && <Section title="Annotate" items={ANNOTATE} />}
        {annotate && <Section title="Mouse" items={MOUSE} />}
        <Section title="Global" items={GLOBAL} />
      </div>
    </section>
  );
}
