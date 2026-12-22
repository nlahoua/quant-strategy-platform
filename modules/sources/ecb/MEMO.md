# ecb — ECB FX Reference Rates & €STR Source

Keyless online source attached to `qsp_ingest` and `qsp_egress` (`egress.allow`: `www.ecb.europa.eu`, `data-api.ecb.europa.eu`).
Provides `fx.eur.reference` (units of foreign currency per `1 EUR`, stamped `15:00 UTC`) and `macro.eu.rates` (`ESTR`, annualized decimal, `knowledge_time = event_time + 1 day`).
