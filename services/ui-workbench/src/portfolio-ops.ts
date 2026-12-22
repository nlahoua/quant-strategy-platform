// Pure client-side helpers for the Portfolio & Order Sheet tab (zero network calls, code-split inside portfolio chunk).

export type ParsedCsvPosition = {
  symbol: string;
  isin: string;
  isinValid: boolean;
  name: string;
  assetClass: "etf" | "equity" | "crypto" | "bond";
  status: "tradable" | "non_tradable";
  valueEur: number;
  unrealizedReturnPct: number;
  currency: string;
  sector: string;
  region: string;
};

export type ParsedCsvResult = {
  broker: "trade_republic" | "scalable" | "ing";
  delimiter: ";" | ",";
  portfolioId: string;
  totalEur: number;
  validIsinCount: number;
  duplicateKeys: string[];
  zeroLockedCount: number;
  positions: ParsedCsvPosition[];
  warnings: string[];
  toml: string;
};

export type OrderSheetRow = {
  symbol: string;
  isin?: string;
  name?: string;
  action: string;
  status: string;
  current_eur: number;
  target_eur: number;
  delta_eur: number;
  realized_gain_eur: number;
  last_price_eur?: number | null;
  est_shares?: number | null;
  teilfreistellung_rate?: number;
  estimated_tax_eur?: number;
};

export type OrderSheetProposal = {
  method: string;
  trade_count: number;
  total_fees_eur: number;
  estimated_tax_eur?: number;
  net_friction_eur?: number;
  positions: OrderSheetRow[];
};

const ISIN_RE = /^[A-Z]{2}[A-Z0-9]{9}[0-9]$/;

export function validateIsinLuhn(isin: string): boolean {
  const s = (isin || "").trim().toUpperCase();
  if (!ISIN_RE.test(s)) return false;
  let digits = "";
  for (let i = 0; i < s.length; i++) {
    const code = s.charCodeAt(i);
    if (code >= 65 && code <= 90) {
      digits += String(code - 55);
    } else {
      digits += s[i];
    }
  }
  let sum = 0;
  for (let idx = 0; idx < digits.length; idx++) {
    let d = digits.charCodeAt(digits.length - 1 - idx) - 48;
    if (idx % 2 === 1) {
      d *= 2;
      if (d > 9) d -= 9;
    }
    sum += d;
  }
  return sum % 10 === 0;
}

function parseLocaleNumber(raw: string | undefined): number {
  if (!raw) return 0;
  let s = raw.replace(/\u00a0/g, "").replace(/[ €$,%]/g, (m) => (m === "," ? "," : "")).trim();
  if (!s || s === "-" || s === "–") return 0;
  if (s.includes(",") && s.includes(".")) {
    s = s.lastIndexOf(",") > s.lastIndexOf(".") ? s.replace(/\./g, "").replace(",", ".") : s.replace(/,/g, "");
  } else if (s.includes(",")) {
    s = s.replace(",", ".");
  }
  const n = Number(s);
  return Number.isFinite(n) ? n : 0;
}

function splitCsvLine(line: string, delim: ";" | ","): string[] {
  const out: string[] = [];
  let cur = "";
  let inQ = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQ && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else {
        inQ = !inQ;
      }
    } else if (ch === delim && !inQ) {
      out.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  out.push(cur.trim());
  return out;
}

const ID_HEADERS = ["name", "instrument", "wertpapier", "bezeichnung", "security", "titel", "isin", "symbol", "ticker", "wkn"];
const VAL_HEADERS = [
  "value_eur", "value", "wert", "kurswert", "depotwert", "position value", "marktwert", "market value",
  "shares", "quantity", "qty", "anzahl", "stück", "stuck",
];
const MONEY_MARKET_ISINS = new Set(["LU0290358497", "FR0010510800"]);

function inferAssetClass(name: string, rawType: string, isin = ""): "etf" | "equity" | "crypto" | "bond" {
  const iso = (isin || "").trim().toUpperCase();
  const blob = `${name} ${rawType}`.toLowerCase();
  if (MONEY_MARKET_ISINS.has(iso)) return "etf";
  if (/(etf|ucits|msci|ftse|spdr|ishares|vanguard|amundi|xtrackers|overnight|geldmarkt|estr|swap|xeon|csh2|dbxt)/.test(blob)) {
    return "etf";
  }
  if (/(bitcoin|btc|ethereum|eth|crypto|krypto)/.test(blob)) return "crypto";
  if (/(bond|anleihe|treasury)/.test(blob)) return "bond";
  return "equity";
}

function tomlEsc(s: string): string {
  return `"${s.replace(/\\/g, "\\\\").replace(/"/g, '\\"').replace(/\n/g, " ")}"`;
}

export function parseBrokerCsvLocal(csvText: string, portfolioId = "local_imported"): ParsedCsvResult {
  const cleaned = csvText.replace(/^\ufeff/, "").trim();
  if (!cleaned) {
    throw new Error("CSV input is empty.");
  }
  const lines = cleaned.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length < 2) {
    throw new Error("CSV requires a header row and at least one holding row.");
  }
  const headLine = lines[0];
  const delimiter: ";" | "," = (headLine.match(/;/g)?.length ?? 0) >= (headLine.match(/,/g)?.length ?? 0) ? ";" : ",";
  const headers = splitCsvLine(headLine, delimiter).map((h) => h.toLowerCase());
  const hasIdCol = headers.some((h) => ID_HEADERS.includes(h));
  const hasValCol = headers.some((h) => VAL_HEADERS.includes(h));
  if (!hasIdCol || !hasValCol) {
    throw new Error(
      "Unrecognized CSV header format — expected Trade Republic, Scalable Capital, or ING export columns (; or , delimited with identifier + value/shares columns).",
    );
  }
  const hBlob = headers.join(" | ");
  const broker: ParsedCsvResult["broker"] =
    hBlob.includes("kurswert") && (hBlob.includes("stück") || hBlob.includes("stuck"))
      ? "ing"
      : hBlob.includes("position value") || hBlob.includes("depotwert") || hBlob.includes("asset type")
        ? "scalable"
        : "trade_republic";

  const pick = (row: string[], keys: string[]): string => {
    for (const k of keys) {
      const idx = headers.indexOf(k);
      if (idx >= 0 && row[idx]) return row[idx];
    }
    return "";
  };

  const positions: ParsedCsvPosition[] = [];
  const warnings: string[] = [];
  const seen = new Set<string>();
  const duplicateKeys: string[] = [];
  let validIsinCount = 0;
  let zeroLockedCount = 0;

  for (let i = 1; i < lines.length; i++) {
    const cols = splitCsvLine(lines[i], delimiter);
    const name = pick(cols, ["name", "instrument", "wertpapier", "bezeichnung", "security", "titel"]);
    const isin = pick(cols, ["isin"]).toUpperCase();
    const sym = pick(cols, ["symbol", "ticker", "wkn"]).toUpperCase() || isin || `POS_${i}`;
    if (!name && !isin && !sym) continue;
    const rawQty = pick(cols, ["shares", "quantity", "qty", "anzahl", "stück", "stuck"]);
    const rawPx = pick(cols, ["price", "price_eur", "kurs", "marktkurs"]);
    const parsedQty = rawQty ? parseLocaleNumber(rawQty) : 0;
    const parsedPx = rawPx ? parseLocaleNumber(rawPx) : 0;
    const signedValRaw = parseLocaleNumber(
      pick(cols, ["value_eur", "value", "wert", "kurswert", "depotwert", "position value", "marktwert", "market value"]),
    );
    const signedVal = signedValRaw === 0 && parsedQty > 0 && parsedPx > 0 ? parsedQty * parsedPx : signedValRaw;
    if (signedVal < 0) warnings.push(`Row ${i} (${sym}): negative value ${signedVal.toFixed(2)} clamped to 0.00.`);
    const valueEur = Math.max(0, signedVal);
    const zeroPrice = rawPx !== "" && parsedPx <= 0;
    const retPct = parseLocaleNumber(
      pick(cols, ["unrealized_return_pct", "return_pct", "rendite", "performance", "gewinn/verlust %", "p&l %", "gv_pct"]),
    );
    if (rawQty && rawPx && valueEur > 0) {
      const calc = parsedQty * parsedPx;
      if (calc > 0 && Math.abs(calc - valueEur) / valueEur > 0.02) {
        warnings.push(`Row ${i} (${sym}): shares×price (${calc.toFixed(2)} €) differs from value (${valueEur.toFixed(2)} €) by >2%.`);
      }
    }
    const isinValid = Boolean(isin) && validateIsinLuhn(isin);
    let invalidIsin = false;
    if (!isin) {
      warnings.push(`Row ${i} (${sym}): missing ISIN — online resolution required.`);
    } else if (!ISIN_RE.test(isin)) {
      invalidIsin = true;
      warnings.push(`Row ${i} (${sym}): non-standard ISIN format '${isin}' — locked as non_tradable.`);
    } else if (!isinValid) {
      invalidIsin = true;
      warnings.push(`Row ${i} (${sym}): invalid ISO-6166 check digit for '${isin}' — locked as non_tradable.`);
    } else {
      validIsinCount++;
    }
    if (valueEur === 0 || zeroPrice) {
      warnings.push(`Row ${i} (${sym}): zero price/valuation — locked as non_tradable.`);
    }
    const dedupKey = isin || sym;
    if (seen.has(dedupKey)) {
      duplicateKeys.push(dedupKey);
      warnings.push(`Row ${i} (${sym}): duplicate holding key '${dedupKey}'.`);
    } else {
      seen.add(dedupKey);
    }
    const locked = valueEur === 0 || zeroPrice || invalidIsin;
    if (valueEur === 0 || zeroPrice) zeroLockedCount++;
    positions.push({
      symbol: sym,
      isin,
      isinValid,
      name: name || sym,
      assetClass: inferAssetClass(name, pick(cols, ["asset_class", "asset type", "typ", "kategorie", "gattung"]), isin),
      status: locked ? "non_tradable" : "tradable",
      valueEur: Math.round(valueEur * 100) / 100,
      unrealizedReturnPct: Math.round(retPct * 100) / 100,
      currency: (pick(cols, ["currency", "währung", "ccy"]) || "EUR").toUpperCase(),
      sector: pick(cols, ["sector", "sektor", "branche"]) || "Other",
      region: pick(cols, ["region"]) || "Global",
    });
  }

  if (!positions.length) {
    throw new Error("No valid holding rows found in CSV.");
  }
  const totalEur = Math.round(positions.reduce((acc, p) => acc + p.valueEur, 0) * 100) / 100;
  const today = new Date().toISOString().slice(0, 10);
  const tomlLines = [
    "# Generated locally in browser RAM (0 bytes sent over network). Keep local & gitignored.",
    "",
    "[portfolio]",
    `id               = ${tomlEsc(portfolioId)}`,
    `base_currency    = "EUR"`,
    `valuation_date   = ${tomlEsc(today)}`,
    `stated_total_eur = ${totalEur.toFixed(2)}`,
    "",
    "[costs]",
    "fixed_fee_eur           = 1.00",
    "min_rebalance_delta_eur = 50.00",
    "",
  ];
  for (const p of positions) {
    tomlLines.push(
      "[[positions]]",
      `symbol                = ${tomlEsc(p.symbol)}`,
      `isin                  = ${tomlEsc(p.isin)}`,
      `name                  = ${tomlEsc(p.name)}`,
      `asset_class           = ${tomlEsc(p.assetClass)}`,
      `status                = ${tomlEsc(p.status)}`,
      `value_eur             = ${p.valueEur.toFixed(2)}`,
      `unrealized_return_pct = ${p.unrealizedReturnPct.toFixed(2)}`,
      "savings_plan          = false",
      `currency              = ${tomlEsc(p.currency)}`,
      `sector                = ${tomlEsc(p.sector)}`,
      `region                = ${tomlEsc(p.region)}`,
      "",
    );
  }
  return {
    broker,
    delimiter,
    portfolioId,
    totalEur,
    validIsinCount,
    duplicateKeys,
    zeroLockedCount,
    positions,
    warnings,
    toml: tomlLines.join("\n"),
  };
}

export const SYNTHETIC_DEMO_CSV = [
  "Name;ISIN;Symbol;Stück;Kurs;Kurswert;Rendite;Asset Type",
  "iShares Core MSCI World UCITS ETF;IE00B4L5Y983;IWDA.AS;30;100,00;3.000,00;18,5;ETF",
  "Apple Inc.;US0378331005;AAPL;10;200,00;2.000,00;25,0;Equity",
  "Bad Check Example;US0378331006;TEST;1;100,00;100,00;0,0;Equity",
].join("\n");

const US_EXPOSED_EU_ETFS = new Set([
  "VWCE.DE",
  "SXR8.DE",
  "EQQQ.DE",
  "IS3Q.DE",
  "XDEB.DE",
  "IWDA.AS",
  "CSPX.L",
  "VUSA.DE",
  "XDWD.DE",
]);

export function executionVenueHint(symbol: string): { label: string; title: string } {
  const s = (symbol || "").trim().toUpperCase();
  if (!s) {
    return { label: "–", title: "Unknown venue" };
  }
  if (s.endsWith("USDT") || s === "BTC" || s === "ETH" || s === "SOL" || s.startsWith("SIMBTC") || s.startsWith("SIMETH")) {
    return {
      label: "24/7 Spot Limit (~2–5 bps)",
      title: "Use limit orders on liquid spot orderbooks; avoid thin weekend market orders.",
    };
  }
  if (s.endsWith(".L")) {
    return {
      label: "LSE 09:00–17:30 CET (GBp/GBP)",
      title: "London Stock Exchange core session. Verify quote unit (pence GBp vs pounds GBP) before placing limit order.",
    };
  }
  if (US_EXPOSED_EU_ETFS.has(s) || !s.includes(".")) {
    return {
      label: "Xetra 15:30–17:30 CET (~5–10 bps)",
      title: "Optimal EU/US cash-market overlap for tightest spreads. Avoid off-hours retail venues (~20–35 bps wider).",
    };
  }
  if (s.endsWith(".DE") || s.endsWith(".PA") || s.endsWith(".AS") || s.endsWith(".SW") || s.endsWith(".CO")) {
    return {
      label: "Xetra/EU 09:00–17:30 CET (~4–8 bps)",
      title: "Primary European cash-market session. Prefer limit orders during continuous Xetra/Euronext trading.",
    };
  }
  return {
    label: "Core Session Limit (~8–15 bps)",
    title: "Trade during the home exchange's primary session using a limit order.",
  };
}

export function formatOrderChecklistMarkdown(
  proposal: OrderSheetProposal,
  portfolioId: string,
  asOf: string,
  buyOnly: boolean,
  taxAware: boolean,
): string {
  const actionable = proposal.positions.filter((r) => Math.abs(r.delta_eur) >= 0.01);
  const lines = [
    `# Manual Broker Order Checklist (${portfolioId})`,
    `- Method: \`${proposal.method}\` · As of: \`${asOf.slice(0, 10)}\` · Buy-Only: \`${buyOnly}\` · Tax-Aware: \`${taxAware}\``,
    `- Trades: **${proposal.trade_count}** · Broker Fees: **${proposal.total_fees_eur.toFixed(2)} €** · Est. DE Tax: **${(proposal.estimated_tax_eur ?? 0).toFixed(2)} €** · Net Friction: **${(proposal.net_friction_eur ?? proposal.total_fees_eur).toFixed(2)} €**`,
    "- *Model calculation, not investment or tax advice. Verify live quotes & fees at your broker before executing.*",
    "",
    "| Action | Symbol | ISIN | Ref. Price (€) | Est. Shares | Delta (€) | TF | Est. DE Tax (€) |",
    "|---|---|---|---:|---:|---:|---:|---:|",
  ];
  for (const r of actionable) {
    lines.push(
      `| ${r.action.toUpperCase()} | ${r.symbol} | ${r.isin || "–"} | ${r.last_price_eur != null ? r.last_price_eur.toFixed(2) : "–"} | ${r.est_shares != null ? r.est_shares.toFixed(4) : "–"} | ${r.delta_eur > 0 ? "+" : ""}${r.delta_eur.toFixed(2)} | ${Math.round((r.teilfreistellung_rate ?? 0) * 100)}% | ${(r.estimated_tax_eur ?? 0).toFixed(2)} |`,
    );
  }
  return lines.join("\n");
}

function csvSafe(s: string): string {
  return /^[=+\-@\t\r]/.test(s) ? `'${s}` : s;
}

export function formatOrderChecklistCsv(proposal: OrderSheetProposal): string {
  const header = "action,symbol,isin,status,ref_price_eur,est_shares,current_eur,target_eur,delta_eur,teilfreistellung_pct,est_de_tax_eur";
  const rows = proposal.positions
    .filter((r) => Math.abs(r.delta_eur) >= 0.01)
    .map((r) =>
      [
        csvSafe(r.action.toUpperCase()),
        csvSafe(r.symbol),
        csvSafe(r.isin || ""),
        csvSafe(r.status),
        r.last_price_eur != null ? r.last_price_eur.toFixed(2) : "",
        r.est_shares != null ? r.est_shares.toFixed(4) : "",
        r.current_eur.toFixed(2),
        r.target_eur.toFixed(2),
        r.delta_eur.toFixed(2),
        String(Math.round((r.teilfreistellung_rate ?? 0) * 100)),
        (r.estimated_tax_eur ?? 0).toFixed(2),
      ].join(","),
    );
  return [header, ...rows].join("\n");
}
