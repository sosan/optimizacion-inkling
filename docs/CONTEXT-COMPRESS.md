# Context compression for long sessions

## State: slice 3 (this branch)

- `serve/context_compress.py`:
  - `Session`: `history` (the full conversation as the client last sent it - the client's own storage is never
    rewritten) and `folds` (`[{start, end, summary}]` indexing into it). `rebuild` produces the wire prompt: each
    folded range replaced by one `[compressed messages s..e-1]` summary message, stable prefix byte-identical
    (prefix cache holds).  **Persisted to disk** (one JSON per session, atomic replace) so a restart keeps the
    folds.
  - `compress` runs for real: `_summarize` does a nested generation through the same engine (between tool rounds,
    when the engine is idle) with a high-fidelity summary system prompt; the fold lands in `Session.folds`.
    Guards: bounds, no overlap with an existing fold, never the last two messages.
  - `decompress` removes a fold; `search_context` searches history **and** summaries; `acp_status` reports folds
    and the post-rebuild size.
  - `apply_request(req, sess, api)` records the request, rebuilds the wire messages, and injects the four tools
    in the API's format - OpenAI (`function` tools), Responses (same, post-normalize), Anthropic
    (`input_schema` tools; summary and nudge messages are user turns, since Anthropic's messages have no system
    role).
  - `run_with_context` (the `run_with_mcp` pattern): the model calls a context tool, the server executes it,
    appends call+result, rebuilds, re-prepares, and continues; after a fold it marks the new prompt size.
  - **Growth nudges**: when the prompt grew ~50K tokens since the last mark (boot/nudge/fold), a tail message
    asks the model to `compress` an old range.  Tail-only, so the prefix cache holds.
  - **Preflight backstop**: while the wire prompt alone exceeds `max_context - 8192`, the oldest still-live
    range is folded server-side (folds always index the original message list; only the rebuilt wire is counted).
- `serve/server.py`: all three APIs wired - `_openai`, `_responses`/`_response_work` (flag passes through
  `normalize_request`), `_anthropic` (`anthropic_events` takes a `run=` like `openai_chunks`).
- `serve/responses.py`: `strata_context_compress` is an allowed, passed-through Responses parameter.

## Slice 4 hardening (this branch)

- **Neutral-history summaries**: the summary prompt records user requests as neutral fact, never "impatient /
  repeating / waiting for a reply" - the summary may be read with no live user message in context.
- **Protected messages**: env `INKLING_CC_PROTECTED` (comma-separated literal substrings on user text). A
  protected message never folds, and protection is element-granular: a range containing one is refused whole
  (an element folds whole or not at all). Preflight skips protected heads too.
- **Env-tunable triggers**: `INKLING_CC_NUDGE_TOKENS` (nudge growth floor, default 50000) and
  `INKLING_CC_RESERVE` (preflight reserve, default 8192).
- **One-shot re-inject**: a failed or partial fold arms the nudge once - the next request gets it immediately,
  without waiting for the growth floor.
- **Proportional summary budget**: `max_new` for the summary is `min(4096, span_chars / 6)`, floor 512; a span
  under ~2000 chars has no room to net a shrink and is refused **without** calling the engine. The preflight
  backstop (`force=True`) skips that gate - an over-window prompt must fold even a small span.
- **Circuit breaker**: 3 consecutive failed summaries arm it for 10 min; while armed, `compress` is refused
  without a model call. One successful fold (or the decay) disarms it.
- **Fold anchors**: each fold stores a hash of its original range; `note_request` drops folds whose range the
  client rewound/rewrote.
- **`acp_status`** now also reports `compress_calls` and `summary_breaker_armed`.
- **Tool-surface tripwire**: `apply_request` observes the final outbound tool array; a change between
  consecutive requests logs a prefix-cache warning (tool definitions precede system+messages). In-memory only,
  never persisted.
- **`function_call` tolerance** (`serve/frontend.py`): `tool_calls[].function_call` is read wherever
  `tool_calls[].function` is, and re-emitted under the same key it arrived with (wire fidelity).
- **400 `context_too_large`** (`serve/server.py`, all three APIs): if the rebuilt prompt still exceeds
  `max_context - reserve` after preflight folded everything foldable, the request is rejected with OpenAI's
  error shape and code `context_too_large` - never truncated.

## Slice 5 (this branch)

- **Subagent lanes**: a request declaring `x-claude-code-request-class` (or the `x-claude-1p-request-class`
  twin) as `subagent`/`blocking-subagent` gets its session key namespaced per agent id
  (`<base>:sub:<agentId ?? parentId>`) - each subagent is its own conversation with its own folds. `main`
  keeps the base key; unknown/absent classes are untouched. The lane is namespaced by the sender's own
  session id, so a spoofed class can only fragment the sender's own traffic.
- **Recent compress exchanges are working memory**: the newest 3 `compress` call/result pairs never fold
  (a range containing one is refused); older compress exchanges fold like ordinary messages, so a parallel
  compress + work tool turn is never stranded.
- **Breaker refusals are not new failures**: while the circuit breaker is armed, a refused `compress` does
  not increment the streak or refresh the decay timer (the 10-minute decay can actually elapse), and the
  receipt names the last failure's cause.
- **Arrival timestamps persist**: each request's arrival time is stored in the session file (`last_seen`,
  reported by `acp_status`) and survives restarts.
- **Preflight wall budget**: `INKLING_CC_PREFLIGHT_WALL_MS` (default 50000) - preflight stops admitting
  summary rounds when elapsed + 2x the last round's measured time would exceed the budget. Every landed
  fold is already persisted, so the client's retry resumes from the smaller view and converges.

## Slice 6 (this branch)

- **Preflight coalesces short messages**: one summary call costs the same wall clock whether it folds 3K or
  64K tokens, so on a history of many short messages preflight folds the biggest contiguous span that fits
  `INKLING_CC_PREFLIGHT_SPAN_CHARS` (default 240000 chars) instead of a fixed quarter per round.
- **Pair atomicity**: a fold never splits a tool call from its result - a range that would leave an orphaned
  `tool_calls` or `tool` message is refused (strict upstreams answer that with a permanent 400). Preflight
  shrinks its span to respect this too.
- **Faithfulness clause** in the summary prompt: the segment is the actual transcript; never invent, reorder,
  or "complete" a tool call, command, or output absent from the segment.
- **First user message pinned** as the prefix-cache head anchor (`INKLING_CC_PRESERVE_FIRST_USER`, default on;
  set `0` to allow folding it once covered).
- **Out-of-bounds compress errors** name the failing endpoint (start/end) and say not to probe for valid
  numbers - run `acp_status` and target only the ranges it reports.
- **No-room-to-shrink receipt** says the size is a property of the content (no re-issuing of the same range can
  pass): extend the range to ~2000 chars or continue without compressing.
- **Server-minted tool-call ids**: when the engine forwards a tool call with no id, the server mints
  `strata-<hex>` so the call/result pair stays matched on the wire (hosts that forward no id would otherwise
  pair both under a null id and resend the summary twice).

## Slice 7 (this branch)

- **Receipts are stop signals**: the `compress` tool description and both nudge texts state that after a no-op,
  already-folded, or no-compressible-ranges receipt the model must not issue further compress calls until a
  receipt or nudge names ranges to fold or the user explicitly asks.
- **Cancelled summaries don't feed the breaker**: a client teardown (`cancel` set) no longer increments the
  failure streak - only a dispatched-but-empty summary does. The one-shot nudge re-inject still arms on cancel.
- **MCP-dialect tool names**: `mcp__<server>__<tool>` carriers are normalized to the bare tool name when
  matching context tools (`_execute`, the run loop, and the recent-compress-exchange guard).
- Verified already-satisfied: failed internal tool receipts never stream into the assistant text (internal
  tool events are consumed server-side and only content events are yielded).

## Slice 8 (this branch)

- **Rebase accounting**: a client rewind/rewrite that drops folds (hash mismatch) is a rebase - the
  circuit-breaker streak resets, failures inside a 30-minute grace window (`REBASE_GRACE_S`) do not re-arm
  it, and the invalidated ranges persist as `stale_folds`.
- **acp_status separates stale from live**: `stale_folds` lists ranges the client rewrote (they no longer
  apply); `compressible` counts only live foldable messages.
- **search_context reports totals**: takes `limit` (default 20, max 200) and when hits are capped returns
  `total` plus `truncated: "showing X of Y - pass limit:Y to see the rest"`.
- **Protected tools**: `INKLING_CC_PROTECTED_TOOLS` (comma-separated, bare or `mcp__<server>__<tool>` names) -
  tool results of those names never fold (hard exclusion, also applied in preflight).
- **Rejected-payload preview**: the no-room-to-shrink receipt includes a ~120-char preview of the range's
  content.

## Slice 9 (this branch)

- **Nudge damper on gate-refusal loops**: consecutive recoverable refusals (bounds/protected/pair/recent/
  no-room - not fed to the breaker) arm a damper at 3 within 10 min; while armed the growth nudge is
  suppressed until a fold lands or the decay elapses, so the model does not loop re-issuing the same refused
  call. The compress tool itself stays callable.
- **System-role messages pinned** like the first user message (they carry the prompt in force; folding one
  leaves the model on a stale prompt). `INKLING_CC_PRESERVE_FIRST_USER=0` still disables the user pin but
  keeps system messages pinned.
- **Session GC**: files idle longer than `INKLING_CC_SESSION_TTL_S` (default 7 days, 0 disables) are deleted
  lazily every 64 session lookups; never-seen sessions are kept.
- **Debug endpoint**: `GET /__context/sessions` (authorized) lists live sessions (memory + disk) and runs a
  GC pass (`gc_removed`).

## Slice 10 (this branch)

- **Wire tolerance**: chat `tool_calls` carrying the variant payload key `function_call` (instead of
  `function`) are read in `model_api`, `loop_guard`, the DeepSeek encoder, and streamed-chunk merging; the
  standard key wins when both are present. Responses `input_image` parts with only `file_id` (an upload
  reference that cannot be rendered here) are kept as a text handle `[image file_id=...]` instead of being
  rejected or dropped; the stored input keeps the raw part verbatim.

## Slice 11 (this branch)

- **Developer-role messages pinned** like system ones: the raw request keeps the `developer` role until the
  template conversion, and a mid-history developer item is instructions in force, not conversation - it never
  folds (`INKLING_CC_PRESERVE_FIRST_USER=0` keeps system+developer pinned).
- **String tool-call arguments decoded**: line-form carriers (MCP dialects) send context-tool arguments as
  JSON text, sometimes twice-encoded; `_execute` decodes them (up to two rounds) before dispatch, and an
  undecodable string degrades to empty args instead of crashing.
- **Summary capped at the span's wire mass**: a landed summary longer than the serialized mass of the range it
  replaces would grow the prompt, so it is truncated at a paragraph boundary first (a part - e.g. a tool
  call's multi-line JSON - is one `\n\n`-delimited section and stays whole), then a line boundary, then the
  raw cap, with a `[truncated]` marker.

## Slice 12 (this branch)

- **acp_status lists the live compressible ranges** (`compressible_ranges`): the maximal contiguous runs a
  compress call may target right now - excluding folded ranges, pinned/protected messages, the newest
  `COMPRESS_KEEP_RECENT` compress exchanges (working memory), and the last two messages - each trimmed so it
  does not split a tool call from its result. Refusal receipts already told the model to "target only the
  ranges acp_status reports"; now the status actually reports them. Stale (rewound) ranges stay listed
  separately under `stale_folds` and are never offered as live.

## Slice 13 (this branch): T1/T2/T3 hierarchy

- Folds carry `tier` (1 = summary of raw messages, 2 = summary of tier-1 summaries, 3 = summary of tier-2
  summaries, `MAX_TIER=3`) and, above tier 1, `children` (the folds they cover). Old session files without
  `tier` load as tier 1.
- `compress` takes an optional `tier`; omitted, a range that exactly covers a contiguous run of same-tier
  **live** folds auto-detects as tier+1, anything else is tier 1. A T2/T3 range must exactly cover its child
  folds (live messages or other-tier folds inside are refused), needs at least `HIER_MIN_FOLDS=2` children,
  and the max tier is refused. The summary call for tier>1 receives the child summaries (not raw messages)
  with a re-summary clause in the system prompt.
- `rebuild` hides a live parent's children, so only the top of each ladder goes on the wire
  (`[compressed messages s..e-1 (T2)]` label). `status` counts only top-of-ladder folds as folded and reports
  `hierarchical_ranges` (the runs a higher-tier compress may target).
- `decompress` peels the ladder: removing a T2 restores its T1 summaries; removing a child orphans (and
  drops) its parent. A client rewind that drops a child drops the parent too (children are hash-anchored in
  `note_request`).
- `search_context` labels summary hits with their tier (`fold[s,e) T2`).
- Tests: `serve/test_context_compress.py` (14 cases: T1/T2/T3 folds, auto-detect, exact-cover and overlap
  gates, max tier, decompress peeling + orphan pruning, search, status, persistence round-trip + legacy
  files, rewind cascade, no-room gate).

## Enable

- Env `INKLING_CONTEXT_COMPRESS=1` (or `true`/`yes`/`on`), or per request `"strata_context_compress": true`.
- Session key: `X-Strata-Session` header, else the request's `user`, else `"default"`.
- Session dir: env `INKLING_CONTEXT_COMPRESS_DIR`, else `$XDG_STATE_HOME/inkling-custom-engine/context-sessions`.
- Not combined with `strata_mcp` (one server-side tool loop per request).

## Known limits

- The nudge/backstop use the previous request's prompt size (free - no extra template render); the backstop
  re-counts with `count_tokens` only when it actually folds.
- On the Anthropic wire, `count_tokens` reads the request chat-style, so the system prompt is not counted
  (underestimate; the backstop just folds a bit later).
- Sessions are in-memory + write-through to disk; no eviction yet.

## Next

1. Validate end-to-end on the owner's GPU (nested `svc.prepare`/`svc.run` reentrancy between tool rounds),
   including a real T2/T3 ladder driven by the model through the injected `compress` tool.
