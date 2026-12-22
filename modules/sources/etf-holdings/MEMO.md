# etf-holdings — ETF Constituent Holdings Source

Attached to `qsp_ingest` and `qsp_egress` (`egress.allow`: `www.ishares.com`, `www.vanguard.co.uk`).
Parses public issuer holdings CSVs into `etf.holdings` and falls back cleanly to a deterministic synthetic benchmark catalog when issuer endpoints are unavailable or gated (Zero-Key compliant).
