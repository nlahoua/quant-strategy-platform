// Layout runs off the main thread: ELK takes 10–80 ms per topology, the map keeps its 60 fps while it works.
import ELK from "elkjs/lib/elk.bundled.js";
import { computeLayout } from "./layout";
import type { MapGraph } from "./model";

const elk = new ELK();

self.onmessage = async (ev: MessageEvent<{ id: number; graph: MapGraph }>) => {
  const { id, graph } = ev.data;
  try {
    postMessage({ id, layout: await computeLayout(elk, graph) });
  } catch (err) {
    postMessage({ id, error: String((err as Error)?.message ?? err) });
  }
};
