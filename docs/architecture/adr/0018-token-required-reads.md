# ADR 0018: Every read of the data-hub needs a token

- **Status:** accepted (M1)
- **Date:** 2026-12-19

## Context

In M0 the read API trusted the network: anything on `qsp_compute` could read every dataset. Two things
need more than that. Reads must be attributable to a module (who looked at what, up to which `as_of`), and
the planned R&D module must be unable to see the hold-out period, even if its generated code tries.

## Decision

- **Three principals.** The *admin* token (CLI, control-plane), a read-only *viewer* token (browser), and the
  module's *lease token* from registration. No token → `401`, an unknown token → `403`. The data-hub resolves
  lease tokens at the control-plane (`/v1/leases/resolve`, cached 10 s).
- **The browser never sees a token.** The gateway injects the viewer token only for requests that do
  **not** come from the compute subnet (nginx `geo` + `map`, rendered from an envsubst template). A module
  calling through the gateway without its own token gets no token and therefore `401`.
- **Read ceiling per lease.** A lease can carry a maximum `as_of`. For kind `rnd` it is the configured
  training cut-off (`QSP_RND_TRAIN_CUTOFF_AS_OF`); registration fails closed (`422`) when it is missing.
  A read beyond the ceiling returns `403 holdout_protected`.
- **Audit.** Every read is counted per principal kind and result, and the highest `as_of` seen per
  principal is exported as a metric and served at `/v1/audit/reads` (admin).

## Consequences

- Gate H checks: module without token `401` directly and via the gateway, browser via the gateway `200`,
  reads attributed per module in the audit.
- Tokens live in `.qsp/` (git-ignored) and in the compose environment; they are never written to images,
  manifests or logs (`tests/unit/test_secrets_policy.py`, gitleaks in CI).
- The ceiling is enforced on the server. A module cannot widen it, only the platform configuration can.
