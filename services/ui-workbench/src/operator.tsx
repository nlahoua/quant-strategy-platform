// RAM-only Operator Unlock header control and Operator Bar (ADR 0018).
// The admin token never leaves volatile module RAM in api.ts.

import { useEffect, useRef, useState } from "preact/hooks";
import { api, ApiError, type DataModeName, type PipelineStatus, type PlatformState, setAdminToken } from "./api";

const DATA_MODES: DataModeName[] = ["simulated", "online", "hybrid", "replay"];

export function OperatorHeaderControl(props: {
  unlocked: boolean;
  onUnlockChange: (unlocked: boolean) => void;
}) {
  const [open, setOpen] = useState(false);
  const [input, setInput] = useState("");
  const [checking, setChecking] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!open) return;
    inputRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setOpen(false);
        setErr(null);
      }
    };
    const onDown = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
        setErr(null);
      }
    };
    window.addEventListener("keydown", onKey);
    window.addEventListener("mousedown", onDown);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("mousedown", onDown);
    };
  }, [open]);

  const handleUnlock = async (e: Event) => {
    e.preventDefault();
    const candidate = input.trim();
    if (!candidate) {
      setErr("Paste an admin token first.");
      return;
    }
    setChecking(true);
    setErr(null);
    try {
      const who = await api.whoami(candidate);
      if (who.kind !== "admin") {
        setErr(`Token accepted as "${who.kind}" (${who.principal}), not admin.`);
        return;
      }
      setAdminToken(candidate);
      setInput("");
      setOpen(false);
      props.onUnlockChange(true);
    } catch (ex) {
      if (ex instanceof ApiError && (ex.status === 401 || ex.status === 403)) {
        setErr("Invalid admin token (rejected with HTTP " + ex.status + ").");
      } else {
        setErr(`Verification failed: ${(ex as Error).message}`);
      }
    } finally {
      setChecking(false);
    }
  };

  const handleLock = () => {
    setAdminToken(null);
    setInput("");
    setErr(null);
    setOpen(false);
    props.onUnlockChange(false);
  };

  if (props.unlocked) {
    return (
      <div class="op-control">
        <span class="op-badge op-unlocked" title="Admin token held in volatile RAM only">
          Operator (RAM)
        </span>
        <button class="ghost op-btn" type="button" onClick={handleLock}>
          Lock
        </button>
      </div>
    );
  }

  return (
    <div class="op-control" ref={wrapRef}>
      <span class="op-badge op-viewer" title="Read-only gateway viewer session">
        Viewer (read-only)
      </span>
      <button
        class="ghost op-btn"
        type="button"
        aria-expanded={open}
        onClick={() => {
          setOpen((v) => !v);
          setErr(null);
        }}
      >
        Operator unlock
      </button>
      {open && (
        <form class="op-popover" onSubmit={handleUnlock} role="dialog" aria-label="Operator unlock">
          <div class="op-pop-title">Unlock operator controls</div>
          <div class="sub">
            Token stays in browser RAM only and clears immediately on Lock or tab reload.
          </div>
          <input
            ref={inputRef}
            type="password"
            value={input}
            onInput={(e) => setInput((e.target as HTMLInputElement).value)}
            placeholder="Paste .qsp/admin.token (RAM only)"
            autoComplete="off"
            spellcheck={false}
          />
          {err && <div class="op-err" role="alert">{err}</div>}
          <div class="op-pop-actions">
            <button type="button" class="ghost" onClick={() => { setOpen(false); setErr(null); }}>
              Cancel
            </button>
            <button type="submit" class="op-primary" disabled={checking}>
              {checking ? "Verifying…" : "Unlock"}
            </button>
          </div>
        </form>
      )}
    </div>
  );
}

export function OperatorBar(props: {
  state: PlatformState | null;
  onChanged: () => void;
}) {
  const [busy, setBusy] = useState<string | null>(null);
  const [msg, setMsg] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const [pipeline, setPipeline] = useState<PipelineStatus | null>(null);
  const timerRef = useRef<number | null>(null);

  const stopPoll = () => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
  };
  useEffect(() => stopPoll, []);

  const pollPipeline = (id: string) => {
    stopPoll();
    const tick = async () => {
      try {
        const st = await api.pipelineStatus(id);
        setPipeline(st);
        if (st.status !== "running") {
          stopPoll();
          setBusy(null);
          if (st.status === "error" || st.error) {
            setMsg({ kind: "err", text: `Pipeline ${id.slice(0, 8)} failed: ${st.error ?? st.status}` });
          } else {
            setMsg({ kind: "ok", text: `Pipeline ${id.slice(0, 8)} finished (${st.status}).` });
          }
          props.onChanged();
        }
      } catch (ex) {
        stopPoll();
        setBusy(null);
        setMsg({ kind: "err", text: `Pipeline status error: ${(ex as Error).message}` });
      }
    };
    tick();
    timerRef.current = window.setInterval(tick, 1000);
  };

  const switchMode = async (mode: DataModeName) => {
    if (busy || props.state?.mode === mode) return;
    setBusy("mode");
    setMsg(null);
    try {
      await api.setMode({ mode });
      setMsg({ kind: "ok", text: `Switched data mode to [${mode}].` });
      props.onChanged();
    } catch (ex) {
      setMsg({ kind: "err", text: `Mode switch failed: ${(ex as Error).message}` });
    } finally {
      setBusy(null);
    }
  };

  const triggerPipeline = async (refresh: boolean) => {
    if (busy) return;
    setBusy("pipeline");
    setMsg(null);
    try {
      const { pipeline_id } = await api.runPipeline({ refresh });
      setPipeline({
        pipeline_id,
        modules: null,
        refresh,
        status: "running",
        started_at: new Date().toISOString(),
        finished_at: null,
        data_mode: props.state?.mode ?? null,
        snapshot_hash: null,
        as_of: null,
        steps: [{ step: refresh ? "starting refresh" : "starting re-run", ts: new Date().toISOString() }],
        runs: {},
        error: null,
      });
      pollPipeline(pipeline_id);
    } catch (ex) {
      setBusy(null);
      setMsg({ kind: "err", text: `Pipeline launch failed: ${(ex as Error).message}` });
    }
  };

  const freeze = async () => {
    if (busy) return;
    setBusy("freeze");
    setMsg(null);
    try {
      const snap = await api.freezeSnapshot();
      setMsg({ kind: "ok", text: `Snapshot ${snap.snapshot_hash.slice(0, 12)} frozen for replay.` });
      props.onChanged();
    } catch (ex) {
      setMsg({ kind: "err", text: `Freeze failed: ${(ex as Error).message}` });
    } finally {
      setBusy(null);
    }
  };

  const lastStep = pipeline?.steps?.length ? pipeline.steps[pipeline.steps.length - 1] : null;

  return (
    <div class="op-bar" role="region" aria-label="Operator controls">
      <div class="op-bar-group">
        <span class="op-bar-label">Data mode</span>
        <div class="seg" role="group" aria-label="Switch data mode">
          {DATA_MODES.map((m) => (
            <button
              key={m}
              type="button"
              class={props.state?.mode === m ? "on" : ""}
              disabled={busy !== null}
              onClick={() => switchMode(m)}
            >
              {m}
            </button>
          ))}
        </div>
      </div>

      <div class="op-bar-group">
        <button
          type="button"
          class="op-primary"
          disabled={busy !== null}
          onClick={() => triggerPipeline(true)}
        >
          Refresh &amp; Run
        </button>
        <button
          type="button"
          disabled={busy !== null}
          onClick={() => triggerPipeline(false)}
        >
          Re-run Strategies
        </button>
        <button
          type="button"
          disabled={busy !== null}
          onClick={freeze}
        >
          Freeze Replay
        </button>
      </div>

      {pipeline && (
        <div class={`op-pipe op-pipe-${pipeline.status === "running" ? "run" : pipeline.error ? "err" : "ok"}`}>
          <span class="op-pipe-dot" aria-hidden="true" />
          <span>
            pipeline <code>{pipeline.pipeline_id.slice(0, 8)}</code>:{" "}
            <b>{pipeline.status}</b>
            {lastStep ? ` · ${lastStep.step}` : ""}
          </span>
        </div>
      )}

      {msg && (
        <div class={`op-msg ${msg.kind === "err" ? "bad-text" : "ok-text"}`} role="status">
          {msg.text}
        </div>
      )}
    </div>
  );
}
