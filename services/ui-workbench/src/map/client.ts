// Main-thread side of the layout worker. One worker for the page; requests are matched by id.
import type { MapLayout } from "./layout";
import type { MapGraph } from "./model";

type Pending = { resolve: (l: MapLayout) => void; reject: (e: Error) => void };
let worker: Worker | null = null;
let seq = 0;
const pending = new Map<number, Pending>();

export function layoutInWorker(graph: MapGraph): Promise<MapLayout> {
  if (!worker) {
    worker = new Worker(new URL("./layout.worker.ts", import.meta.url), { type: "module" });
    worker.onmessage = (ev: MessageEvent<{ id: number; layout?: MapLayout; error?: string }>) => {
      const p = pending.get(ev.data.id);
      if (!p) return;
      pending.delete(ev.data.id);
      if (ev.data.layout) p.resolve(ev.data.layout);
      else p.reject(new Error(ev.data.error ?? "layout failed"));
    };
  }
  const id = ++seq;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    worker!.postMessage({ id, graph });
  });
}
