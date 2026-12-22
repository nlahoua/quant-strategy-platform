import { afterEach, describe, expect, it, vi } from "vitest";
import { api, getAdminToken, isOperatorUnlocked, setAdminToken } from "./api";

describe("RAM-only Operator token management", () => {
  afterEach(() => {
    setAdminToken(null);
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("stores, trims, reports, and clears the admin token strictly in RAM", () => {
    const trapStorage = new Proxy(
      {},
      {
        get() {
          throw new Error("Persistent browser storage must never be accessed");
        },
      },
    );
    const cookieGetter = vi.fn(() => {
      throw new Error("document.cookie must never be read");
    });
    const cookieSetter = vi.fn(() => {
      throw new Error("document.cookie must never be written");
    });
    vi.stubGlobal("localStorage", trapStorage);
    vi.stubGlobal("sessionStorage", trapStorage);
    vi.stubGlobal("document", {});
    Object.defineProperty(globalThis.document, "cookie", {
      get: cookieGetter,
      set: cookieSetter,
      configurable: true,
    });

    expect(getAdminToken()).toBeNull();
    expect(isOperatorUnlocked()).toBe(false);

    setAdminToken("  secret-admin-tok  ");
    expect(getAdminToken()).toBe("secret-admin-tok");
    expect(isOperatorUnlocked()).toBe(true);

    setAdminToken("   ");
    expect(getAdminToken()).toBeNull();
    expect(isOperatorUnlocked()).toBe(false);

    setAdminToken("another-tok");
    expect(isOperatorUnlocked()).toBe(true);
    setAdminToken(null);
    expect(getAdminToken()).toBeNull();
    expect(isOperatorUnlocked()).toBe(false);

    expect(cookieGetter).not.toHaveBeenCalled();
    expect(cookieSetter).not.toHaveBeenCalled();
  });

  it("attaches Authorization header only when unlocked or overridden", async () => {
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ principal: "viewer", kind: "viewer" }), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);

    await api.whoami();
    const lockedHeaders = (fetchMock.mock.calls[0] as unknown as [string, RequestInit])[1].headers as Record<string, string>;
    expect(lockedHeaders.Authorization).toBeUndefined();

    await api.whoami("cand-tok");
    const overrideHeaders = (fetchMock.mock.calls[1] as unknown as [string, RequestInit])[1].headers as Record<string, string>;
    expect(overrideHeaders.Authorization).toBe("Bearer cand-tok");

    setAdminToken("ram-tok");
    await api.whoami();
    const unlockedHeaders = (fetchMock.mock.calls[2] as unknown as [string, RequestInit])[1].headers as Record<string, string>;
    expect(unlockedHeaders.Authorization).toBe("Bearer ram-tok");
  });
});
