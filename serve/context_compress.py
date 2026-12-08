"""Context compression for long sessions (a port of the billion-context idea, slice 3).

The engine only sees tokens; folding conversation ranges into summaries is wire-level work, so it lives here in
the serve layer, not in the CUDA engine.  The model is offered four context-management tools and calls them itself
as the conversation grows; the server executes them and rebuilds the outgoing prompt from live blocks plus
summaries, keeping the stable prefix intact (prefix-cache friendly).

Slices so far: `compress` summarizes a range with a nested generation through the same engine (`_summarize`) and
records the fold; `rebuild` replaces folded ranges with summary messages at request entry (`apply_request`) and
between tool rounds (`run_with_context`); `decompress`/`search_context`/`acp_status` work.  Slice 3 adds: all
three APIs (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`), growth nudges (~50K tokens since the last
fold/nudge, appended as a tail message so the prefix cache holds), a preflight backstop (while the wire prompt
alone exceeds the window minus a reserve, the oldest compressible range is folded server-side), and session
persistence to disk (XDG state dir, one JSON per session, atomic writes).

The client's own stored history is never rewritten: it keeps sending the full conversation, and the folds only
shape what goes on the wire.

Slice 4 ports: the summary prompt writes user requests as neutral history (never "the user is waiting/pushing");
`tool_calls[].function_call` is tolerated at parse (serve/frontend.py); protected messages (env
INKLING_CC_PROTECTED, literal substrings on user text) never fold and a range containing one is refused whole;
nudge growth and preflight reserve come from env (INKLING_CC_NUDGE_TOKENS / INKLING_CC_RESERVE); a failed or
partial fold re-arms the nudge once (one-shot re-inject); the summary budget is proportional to the folded span's
mass (and a span too small to shrink is refused without calling the engine); a prompt that still does not fit
after preflight is a 400 with code "context_too_large" (serve/server.py); N consecutive failed summaries arm a
circuit breaker that refuses compress without calling the engine until it decays or one fold succeeds; folds
carry a hash of their original range and are dropped when the client rewinds/rewrites that range; acp_status
counts compress calls; a change in the outbound tool set between requests logs a prefix-cache warning.

Slice 5: subagent lanes (a declared subagent request class namespaces the session key per agent id, so each
subagent gets its own compression state); the newest 3 compress exchanges are working memory and never fold
(older ones fold like ordinary messages, so a parallel compress + work turn is not stranded); armed breaker
refusals name the last failure's cause and do not refresh the decay timer; request arrival timestamps persist
with the session; preflight folds stop at a wall-clock budget (INKLING_CC_PREFLIGHT_WALL_MS, default 50s) -
landed folds are already persisted, so a client retry converges.

Slice 6: preflight coalesces many short messages into one summary call (span capped by
INKLING_CC_PREFLIGHT_SPAN_CHARS, default 240K chars) instead of a fixed quarter per round; a fold never
splits a tool call from its result (pair atomicity - strict upstreams 400 on orphaned tool_calls); the
summary prompt carries a faithfulness clause (never invent/reorder/complete tool calls absent from the
segment); the opening user message is pinned as the prefix-cache head (INKLING_CC_PRESERVE_FIRST_USER,
default on); out-of-bounds compress errors name the failing endpoint and say not to probe; the
no-room-to-shrink receipt says the size is a property of the content and to extend the range or continue;
tool calls forwarded without an id get a server-minted id so the call/result pair stays matched.

Slice 7: compress receipts are declared authoritative stop signals (tool description + both nudge texts) -
after a no-op/already-folded/no-ranges receipt the model must not re-issue compress until a receipt or nudge
names ranges or the user asks; a cancelled summary (client teardown) no longer feeds the circuit-breaker
streak (only a dispatched-but-empty summary does); MCP-dialect tool names (mcp__<server>__<tool>) are
normalized to the bare name when matching context tools and recent compress exchanges.

Slice 8: a client rewind/rewrite that drops folds is a rebase - the breaker streak resets, failures inside
REBASE_GRACE_S (30 min) do not re-arm it, and the invalidated ranges are reported as stale_folds in
acp_status (distinct from the live compressible ranges); search_context takes a limit and reports the total
when hits are capped ("showing X of Y - pass limit:Y"); INKLING_CC_PROTECTED_TOOLS is a hard exclusion -
tool results of those names never fold; the no-room-to-shrink receipt carries a short preview of the
rejected payload.

Slice 9: consecutive gate refusals (bounds/protected/pair/recent/no-room - recoverable, so not fed to the
breaker) arm a nudge damper (GATE_REFUSAL_THRESHOLD=3 within GATE_REFUSAL_DECAY_S=10min): while armed the
growth nudge is suppressed until a fold lands or the decay elapses, so the model does not loop re-issuing
the same refused call; system-role messages are pinned like the first user message (they carry the prompt
in force); session files idle longer than INKLING_CC_SESSION_TTL_S (default 7d) are GC'd lazily every 64
session lookups, and GET /__context/sessions (authorized) lists live sessions and runs a GC pass.

Enable: env INKLING_CONTEXT_COMPRESS=1 (or "true"/"yes"), or per request `"strata_context_compress": true`.
Session key: the X-Strata-Session header, else the request's `user`, else "default".
Session dir: env INKLING_CONTEXT_COMPRESS_DIR, else $XDG_STATE_HOME/inkling-custom-engine/context-sessions.
Not combined with `strata_mcp` (one server-side tool loop per request).
"""
import hashlib
import json
import os
import threading
import time
import uuid

TOOL_NAMES = ("compress", "decompress", "search_context", "acp_status")


def _base_tool_name(name) -> str:
    """MCP-dialect carriers name tools `mcp__<server>__<tool>` (e.g. mcp__bili__compress); the bare name is
    the last `__` segment."""
    if isinstance(name, str) and name.startswith("mcp__") and "__" in name[5:]:
        return name.rsplit("__", 1)[-1]
    return name if isinstance(name, str) else ""

TOOLS = [
    {"type": "function", "function": {
        "name": "compress",
        "description": "Fold a range of earlier messages (indexes into the conversation, start inclusive, end "
                       "exclusive) into a detailed summary kept in the context. The folded messages stop being "
                       "sent to the model; the summary stays. Call this as the conversation grows so the prompt "
                       "stays small. Never fold the last two messages. Compress receipts are authoritative stop "
                       "signals: after a no-op, an already-folded, or a no-compressible-ranges receipt, issue no "
                       "further compress calls until a receipt or nudge names ranges to fold or the user "
                       "explicitly asks to compress.",
        "parameters": {"type": "object",
                       "properties": {"start": {"type": "integer"}, "end": {"type": "integer"}},
                       "required": ["start", "end"]}}},
    {"type": "function", "function": {
        "name": "decompress",
        "description": "Restore a previously compressed range (same start/end you passed to compress) so its exact "
                       "messages are sent to the model again.",
        "parameters": {"type": "object",
                       "properties": {"start": {"type": "integer"}, "end": {"type": "integer"}},
                       "required": ["start", "end"]}}},
    {"type": "function", "function": {
        "name": "search_context",
        "description": "Keyword search over the compressed summaries and the visible messages; returns the matching "
                       "snippets with their message indexes.",
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string"}},
                       "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "acp_status",
        "description": "Context-usage overview: how many messages are visible, how many ranges are compressed, and "
                       "which ranges are still compressible.",
        "parameters": {"type": "object", "properties": {}}}},
]

SUMMARY_SYSTEM = (
    "You compress a range of a long conversation into one detailed, high-fidelity summary that replaces it in "
    "the context. Preserve everything the conversation may still need: facts, decisions and their reasons, file "
    "paths, code snippets, commands, errors and their fixes, tool calls and their results, names, numbers, open "
    "questions and next steps. Do not editorialize, do not drop detail to be brief - a lost detail is a lost "
    "session. Write the summary in the same language as the conversation. "
    "Faithfulness: the segment is the actual transcript, not a plan - lines labeled [assistant] with tool calls "
    "are commands that were executed. Reference only what the segment contains; never invent, reorder, or "
    "\"complete\" a tool call, command, or output that is absent. "
    "User characterization stays historical: record a user request or open work as neutral fact - what was asked, "
    "how far it got, what comes next - never as \"impatient\", \"repeating\", \"currently asking\" or \"waiting for "
    "a reply\"; the summary may be read with no live user message in context, and user-present phrasing teaches "
    "the reader to imagine the user is here again, pushing. Output only the summary.")

SUMMARY_MAX_NEW = 4096          # the flat summary cap; the real budget is proportional to the span (below)
SUMMARY_SPAN_DIVISOR = 6        # summary tokens <= span chars / 6 (a summary must net a shrink)
SUMMARY_MIN_NEW = 512           # ...but never below this
SUMMARY_MIN_SPAN_CHARS = 2000   # a span smaller than this has no room to shrink: refused without a model call

DEFAULT_NUDGE_TOKENS = 50000    # INKLING_CC_NUDGE_TOKENS: growth that re-arms the nudge
DEFAULT_RESERVE = 8192          # INKLING_CC_RESERVE: preflight keeps this many tokens free

BREAKER_FAILS = 3               # consecutive failed summaries that arm the circuit breaker
BREAKER_DECAY_S = 600.0         # ...and how long it stays armed without a failing call

COMPRESS_KEEP_RECENT = 3        # the newest N compress exchanges stay unfolded (working memory)
DEFAULT_PREFLIGHT_WALL_MS = 50000   # INKLING_CC_PREFLIGHT_WALL_MS: client-patience budget for preflight folds
DEFAULT_PREFLIGHT_SPAN_CHARS = 240000   # INKLING_CC_PREFLIGHT_SPAN_CHARS: max raw chars per preflight fold call
REBASE_GRACE_S = 30 * 60          # after a client rewind drops folds, failures inside this window do not re-arm the breaker
GATE_REFUSAL_THRESHOLD = 3        # consecutive gate refusals that arm the nudge damper
GATE_REFUSAL_DECAY_S = 10 * 60    # damper decay: quiet time that disarms it
DEFAULT_SESSION_TTL_S = 7 * 24 * 3600   # INKLING_CC_SESSION_TTL_S: session files idle longer than this are GC'd


def _pinned_indexes(messages: list) -> set[int]:
    """INKLING_CC_PRESERVE_FIRST_USER (default on): the opening user message is pinned as the provider
    prefix-cache head anchor and never folds.  System-role messages are pinned too - they carry the prompt
    in force, and folding one leaves the model on a stale prompt.  Developer-role messages pin as well:
    the raw request keeps the role until the template conversion, and a mid-history developer item is
    instructions in force, not conversation."""
    pinned_roles = ("system", "developer")
    if os.environ.get("INKLING_CC_PRESERVE_FIRST_USER", "1").lower() in ("0", "false", "no", "off"):
        return {i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") in pinned_roles}
    pinned = {i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") in pinned_roles}
    for i, m in enumerate(messages):
        if isinstance(m, dict) and m.get("role") == "user":
            pinned.add(i)
            break
    return pinned


def _split_pair(messages: list, start: int, end: int) -> str | None:
    """A fold must never split a tool call from its result: strict upstreams reject an assistant tool_calls
    whose tool messages are absent (permanent 400).  Returns a description of the split pair, or None."""
    call_ids_in = set()
    for i in range(start, end):
        m = messages[i]
        if isinstance(m, dict):
            for tc in m.get("tool_calls") or []:
                if isinstance(tc, dict) and isinstance(tc.get("id"), str):
                    call_ids_in.add(tc["id"])
    for i in range(start, end):
        m = messages[i]
        if isinstance(m, dict) and m.get("role") == "tool" and m.get("tool_call_id") not in call_ids_in:
            return f"tool result at {i} (tool_call_id={m.get('tool_call_id')}) has its call outside [{start},{end})"
    result_ids_in = {m.get("tool_call_id") for m in messages[start:end]
                     if isinstance(m, dict) and m.get("role") == "tool"}
    for i in range(start, end):
        m = messages[i]
        if isinstance(m, dict):
            for tc in m.get("tool_calls") or []:
                if isinstance(tc, dict) and isinstance(tc.get("id"), str) and tc["id"] not in result_ids_in:
                    return f"tool call at {i} (id={tc['id']}) has its result outside [{start},{end})"
    return None


def _recent_compress_call_ids(messages: list, keep: int = COMPRESS_KEEP_RECENT) -> set[str]:
    """The call ids of the newest `keep` compress tool calls in the conversation.  Their exchanges (call +
    result) are working memory: a fold range containing one is refused, so a parallel compress + work turn is
    never stranded - older compress exchanges fold like ordinary messages."""
    ids = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        for tc in m.get("tool_calls") or []:
            if isinstance(tc, dict) and _base_tool_name((tc.get("function") or tc.get("function_call") or {}).get("name")) == "compress":
                cid = tc.get("id")
                if isinstance(cid, str):
                    ids.append(cid)
    return set(ids[-keep:]) if keep > 0 else set()


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _protected_patterns() -> list[str]:
    """INKLING_CC_PROTECTED: comma-separated literal substrings; a user message containing one never folds."""
    return [p for p in (s.strip() for s in os.environ.get("INKLING_CC_PROTECTED", "").split(",")) if p]


def protected_indexes(messages: list) -> set[int]:
    pats = _protected_patterns()
    if not pats:
        return set()
    return {i for i, m in enumerate(messages)
            if isinstance(m, dict) and m.get("role") == "user" and any(p in _text(m.get("content")) for p in pats)}


def _protected_tool_names() -> set[str]:
    """INKLING_CC_PROTECTED_TOOLS: comma-separated tool names (bare or mcp__<server>__<tool>) whose tool
    results never fold - a hard exclusion, computed independently of the text patterns."""
    return {_base_tool_name(p.strip()) for p in os.environ.get("INKLING_CC_PROTECTED_TOOLS", "").split(",")
            if p.strip()}


def protected_tool_indexes(messages: list) -> set[int]:
    """Indexes of tool results whose call belongs to a protected tool name."""
    names = _protected_tool_names()
    if not names:
        return set()
    call_names = {}
    for m in messages:
        if isinstance(m, dict):
            for tc in m.get("tool_calls") or []:
                if isinstance(tc, dict) and isinstance(tc.get("id"), str):
                    call_names[tc["id"]] = _base_tool_name((tc.get("function") or tc.get("function_call") or {}).get("name"))
    return {i for i, m in enumerate(messages)
            if isinstance(m, dict) and m.get("role") == "tool"
            and call_names.get(m.get("tool_call_id")) in names}


def _range_hash(messages: list, start: int, end: int) -> str:
    """A fold's anchor: hash of the exact messages it covers, so a client rewind/rewrite of that range is
    detectable (the fold is dropped in note_request)."""
    blob = json.dumps(messages[start:end], ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def enabled(req: dict) -> bool:
    if req.get("strata_context_compress") is True:
        return True
    return os.environ.get("INKLING_CONTEXT_COMPRESS", "").lower() in ("1", "true", "yes", "on")


def session_key(req: dict, headers) -> str:
    h = headers.get("X-Strata-Session") if headers is not None else None
    if h:
        base = h
    else:
        u = req.get("user")
        base = u if isinstance(u, str) and u else "default"
    # subagent lanes: a client that declares its task class (x-claude-code-request-class, or the 1p twin)
    # gets its own compression state per agent id - a subagent is its own conversation.  "main" keeps the
    # base key.  Unknown/absent classes fall through untouched.  The lane is namespaced by the sender's own
    # session id, so a spoofed class can only fragment the sender's own traffic.
    if headers is not None:
        def hv(name: str) -> str:
            v = headers.get(name)
            return v.strip() if isinstance(v, str) else ""
        cls = hv("x-claude-code-request-class") or hv("x-claude-1p-request-class")
        if cls in ("subagent", "blocking-subagent"):
            agent = hv("x-claude-code-agent-id") or hv("x-claude-code-parent-agent-id")
            if agent:
                return f"{base}:sub:{agent}"
        elif cls == "main":
            return base
    return base


def _text(content) -> str:
    """A message's content as plain text (str, or a list of parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return "" if content is None else str(content)


def _state_dir() -> str:
    d = os.environ.get("INKLING_CONTEXT_COMPRESS_DIR")
    if d:
        return d
    base = os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state")
    return os.path.join(base, "inkling-custom-engine", "context-sessions")


def _fname(key: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in key)[:80] or "default"
    return safe + ".json"


class Session:
    """One conversation's compression state.  `history` is the full conversation as the client last sent it (the
    client's own storage is never rewritten); `folds` are [{start, end, summary}] indexing into it.  `rebuild`
    produces the wire prompt: live blocks plus one summary message per fold.  State persists to `dir` (one JSON
    per session, atomic replace) so a server restart keeps the folds."""

    def __init__(self, sid: str, dir: str | None = None):
        self.sid = sid
        self.dir = dir
        self.lock = threading.RLock()   # status() calls rebuild() under the lock
        self.requests = 0
        self.history: list = []
        self.folds: list[dict] = []
        self.prompt_tokens = 0          # the last request's prompt size (drives nudges and the backstop)
        self.last_mark = 0              # prompt size at boot / the last nudge / the last fold
        self.nudges = 0
        self.compress_calls = 0         # every compress call the model made (acp_status)
        self.fail_streak = 0            # consecutive failed summaries (circuit breaker)
        self.fail_last = 0.0
        self.fail_cause = ""            # the last failure's reason (surfaced in armed refusals)
        self.reinject = False           # one-shot: a failed/partial fold re-arms the nudge on the next request
        self.last_tools: list | None = None   # the last outbound tool surface (in-memory tripwire only)
        self.last_seen = time.time()    # arrival time of the last request (epoch s; survives restarts)
        self.rebase_at = 0.0            # last time a client rewind dropped folds (epoch s; failure accounting resets)
        self.stale: list[dict] = []     # folds dropped by a client rewind/rewrite (reported by acp_status)
        self.gate_streak = 0            # consecutive gate refusals (nudge damper, not the breaker)
        self.gate_last = 0.0

    def save(self) -> None:
        if not self.dir:
            return
        try:
            os.makedirs(self.dir, exist_ok=True)
            data = {"sid": self.sid, "requests": self.requests, "history": self.history, "folds": self.folds,
                    "prompt_tokens": self.prompt_tokens, "last_mark": self.last_mark, "nudges": self.nudges,
                    "compress_calls": self.compress_calls, "fail_streak": self.fail_streak,
                    "fail_last": self.fail_last, "fail_cause": self.fail_cause, "last_seen": self.last_seen,
                    "rebase_at": self.rebase_at, "stale": self.stale[-20:],
                    "gate_streak": self.gate_streak, "gate_last": self.gate_last}
            path = os.path.join(self.dir, _fname(self.sid))
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            os.replace(tmp, path)
        except OSError:
            pass

    @classmethod
    def load(cls, key: str, dir: str | None):
        if not dir:
            return None
        try:
            with open(os.path.join(dir, _fname(key)), encoding="utf-8") as f:
                d = json.load(f)
            s = cls(d.get("sid") or key, dir)
            s.requests = int(d.get("requests", 0))
            s.history = d.get("history") or []
            s.folds = d.get("folds") or []
            s.prompt_tokens = int(d.get("prompt_tokens", 0))
            s.last_mark = int(d.get("last_mark", 0))
            s.nudges = int(d.get("nudges", 0))
            s.compress_calls = int(d.get("compress_calls", 0))
            s.fail_streak = int(d.get("fail_streak", 0))
            s.fail_last = float(d.get("fail_last", 0.0))
            s.fail_cause = str(d.get("fail_cause", ""))
            s.last_seen = float(d.get("last_seen", 0.0))
            s.rebase_at = float(d.get("rebase_at", 0.0))
            s.stale = list(d.get("stale") or [])
            s.gate_streak = int(d.get("gate_streak", 0))
            s.gate_last = float(d.get("gate_last", 0.0))
            return s
        except (OSError, ValueError, TypeError):
            return None

    def note_request(self, messages: list) -> None:
        with self.lock:
            self.requests += 1
            self.last_seen = time.time()      # arrival timestamp, persisted with the session
            self.history = list(messages)
            # folds are anchored by hash: a client rewind/rewrite of a folded range drops its fold.  A rebase
            # restarts the conversation the folds were computed against, so the failure accounting is void too:
            # the breaker streak resets and stale-ref failures inside the grace window do not re-arm it
            keep, dropped = [], []
            for f in self.folds:
                s, e, h = int(f["start"]), int(f["end"]), f.get("hash")
                if h and 0 <= s < e <= len(self.history) and _range_hash(self.history, s, e) != h:
                    dropped.append(f)
                    continue
                keep.append(f)
            if dropped:
                self.folds = keep
                self.rebase_at = time.time()
                self.fail_streak = 0
                self.fail_cause = ""
                self.stale.extend({"start": int(f["start"]), "end": int(f["end"])} for f in dropped)
                self.stale = self.stale[-20:]
            self.folds = keep
            self.save()

    def note_prompt_tokens(self, n: int) -> None:
        with self.lock:
            self.prompt_tokens = n
            if not self.last_mark:
                self.last_mark = n          # the boot mark: growth is measured from here
            self.save()

    def mark_folded(self, n: int) -> None:
        with self.lock:
            self.last_mark = n
            self.save()

    def breaker_armed(self) -> bool:
        """The summary circuit breaker: BREAKER_FAILS consecutive failed summaries, still inside the decay
        window.  While armed, compress is refused without calling the engine."""
        return self.fail_streak >= BREAKER_FAILS and (time.time() - self.fail_last) < BREAKER_DECAY_S

    def note_gate_refusal(self) -> None:
        """One gate refusal (bounds/protected/pair/recent/no-room - recoverable, so NOT fed to the breaker).
        Consecutive refusals arm the nudge damper: the nudge stops re-inviting compress until a fold lands
        or the decay elapses, so the model does not loop re-issuing the same refused call."""
        with self.lock:
            now = time.time()
            if now - self.gate_last > GATE_REFUSAL_DECAY_S:
                self.gate_streak = 0
            self.gate_streak += 1
            self.gate_last = now
            self.save()

    def gate_damper_armed(self) -> bool:
        return self.gate_streak >= GATE_REFUSAL_THRESHOLD and (time.time() - self.gate_last) < GATE_REFUSAL_DECAY_S

    def clear_gate_refusal(self) -> None:
        with self.lock:
            if self.gate_streak:
                self.gate_streak = 0
                self.save()

    def nudge(self, growth: int | None = None) -> str | None:
        """A growth nudge: the prompt grew by `growth` tokens (env INKLING_CC_NUDGE_TOKENS, default 50000) since
        the last mark (boot, nudge or fold).  The caller appends the returned text as a tail message, so the
        stable prefix is untouched.  A failed or partial fold arms a one-shot re-inject: the next request gets
        the nudge immediately, without waiting for the full growth floor."""
        if growth is None:
            growth = _env_int("INKLING_CC_NUDGE_TOKENS", DEFAULT_NUDGE_TOKENS)
        with self.lock:
            if self.gate_damper_armed():
                return None               # gate-refusal loop: the nudge stops re-inviting compress
            n = self.prompt_tokens
            if self.reinject:
                self.reinject = False
                self.nudges += 1
                self.save()
                return (f"[context] the last compression attempt failed or folded only part of the offered range "
                        f"(the prompt is ~{n} tokens). Call compress again on the remaining older ranges now; "
                        f"the summary stays in context and the exact messages can be restored with decompress. "
                        f"Receipts are stop signals: do not re-issue compress on a range a receipt already answered "
                        f"until a receipt or this nudge names new ranges to fold.")
            if not n or n - self.last_mark < growth:
                return None
            grew = n - self.last_mark
            self.last_mark = n
            self.nudges += 1
            self.save()
            return (f"[context] the conversation has grown by about {grew} tokens since the last compression "
                    f"(the prompt is now ~{n} tokens). If older messages are no longer needed verbatim, call "
                    f"compress on that range now; the summary stays in context and the exact messages can be "
                    f"restored with decompress. Receipts are stop signals: after a no-op or already-folded "
                    f"receipt, issue no further compress calls until a receipt or nudge names ranges to fold or "
                    f"the user asks to compress.")

    def rebuild(self, messages: list, summary_role: str = "system") -> list:
        """The outgoing prompt: the folded ranges replaced by their summary messages, everything else untouched
        (the stable prefix stays byte-identical, so the prefix cache holds)."""
        with self.lock:
            folds = sorted(self.folds, key=lambda f: f["start"])
        if not folds:
            return list(messages)
        out, pos = [], 0
        for f in folds:
            s, e = max(0, int(f["start"])), min(len(messages), int(f["end"]))
            if s < pos or s >= e:                       # overlaps an earlier fold, or out of range now: skip
                continue
            out.extend(messages[pos:s])
            out.append({"role": summary_role,
                        "content": f"[compressed messages {s}..{e - 1}]\n{f['summary']}"})
            pos = e
        out.extend(messages[pos:])
        return out

    def compressible_ranges(self) -> list[dict]:
        """The maximal live ranges a compress call may target: contiguous runs of messages that are neither
        folded, nor pinned/protected, nor one of the newest compress exchanges (working memory), nor in the
        last two messages - each trimmed so it does not split a tool call from its result.  acp_status reports
        these so a refused range can be re-issued against a live one."""
        with self.lock:
            n = len(self.history)
            if n <= 2:
                return []
            blocked = set(range(max(0, n - 2), n))          # the last two messages never fold
            for f in self.folds:
                blocked.update(range(max(0, int(f["start"])), min(n, int(f["end"]))))
            blocked |= protected_indexes(self.history) | _pinned_indexes(self.history) \
                | protected_tool_indexes(self.history)
            recent = _recent_compress_call_ids(self.history)
            for i, m in enumerate(self.history):
                if not isinstance(m, dict):
                    continue
                if m.get("tool_call_id") in recent or any(isinstance(tc, dict) and tc.get("id") in recent
                                                          for tc in m.get("tool_calls") or []):
                    blocked.add(i)
            out, i = [], 0
            while i < n - 2:
                if i in blocked:
                    i += 1
                    continue
                j = i
                while j < n - 2 and j not in blocked:
                    j += 1
                while j > i and _split_pair(self.history, i, j):
                    j -= 1                                  # never split a tool call from its result
                if j > i:
                    out.append({"start": i, "end": j,
                                "chars": sum(len(_text(m.get("content"))) for m in self.history[i:j]
                                             if isinstance(m, dict))})
                    i = j
                else:
                    i += 1
            return out

    def status(self) -> dict:
        with self.lock:
            folded = sum(f["end"] - f["start"] for f in self.folds)
            prot = len(protected_indexes(self.history) & set(range(max(0, len(self.history) - 2))))
            return {"session": self.sid, "requests": self.requests,
                    "messages": len(self.history),
                    "visible_after_rebuild": len(self.rebuild(self.history)),
                    "folds": [{"start": f["start"], "end": f["end"], "summary_chars": len(f["summary"]),
                               "hash": f.get("hash")}
                              for f in sorted(self.folds, key=lambda f: int(f["start"]))],
                    "compress_calls": self.compress_calls,
                    "summary_breaker_armed": self.breaker_armed(),
                    "last_seen": self.last_seen,
                    "compressible": max(0, len(self.history) - 2 - folded - prot),
                    # the live ranges a compress call may target right now (dead/stale ranges are NOT listed)
                    "compressible_ranges": self.compressible_ranges(),
                    # folds the client's rewind/rewrite invalidated: those ranges no longer apply - target
                    # only the live compressible ranges above
                    "stale_folds": list(self.stale)}

    def call(self, name: str, arguments) -> str:
        """A context tool's result, as the model sees it in its tool message.  `compress` is executed by
        _execute (it needs the engine); this handles the rest."""
        args = arguments if isinstance(arguments, dict) else {}
        if name == "acp_status":
            return json.dumps(self.status(), ensure_ascii=False)
        if name == "decompress":
            try:
                start, end = int(args.get("start", -1)), int(args.get("end", -1))
            except (TypeError, ValueError):
                return "decompress needs integer start and end"
            with self.lock:
                keep, removed = [], None
                for f in self.folds:
                    if int(f["start"]) == start and int(f["end"]) == end:
                        removed = f
                    else:
                        keep.append(f)
                self.folds = keep
                self.save()
            if removed is None:
                return f"decompress: no fold exactly on [{start},{end})"
            return f"restored messages [{start},{end}); they are sent to the model again"
        if name == "search_context":
            q = str(args.get("query", "")).lower()
            try:
                limit = max(1, min(200, int(args.get("limit", 20))))
            except (TypeError, ValueError):
                limit = 20
            hits = []
            with self.lock:
                for i, m in enumerate(self.history):
                    blob = json.dumps(m, ensure_ascii=False, default=str).lower()
                    if q in blob:
                        hits.append({"index": i, "role": m.get("role"), "text": _text(m.get("content"))[:400]})
                for f in self.folds:
                    if q in str(f["summary"]).lower():
                        hits.append({"index": f"fold[{f['start']},{f['end']})", "role": "summary",
                                     "text": str(f["summary"])[:400]})
            # report the total when the hit list is capped, with the limit that shows the rest
            out = {"query": q, "total": len(hits), "limit": limit, "hits": hits[:limit]}
            if len(hits) > limit:
                out["truncated"] = f"showing {limit} of {len(hits)} matches - pass limit:{len(hits)} to see the rest"
            return json.dumps(out, ensure_ascii=False)
        return f"unknown context tool {name!r}"


class Manager:
    def __init__(self, dir: str | None = None):
        self.dir = dir if dir is not None else _state_dir()
        self.lock = threading.Lock()
        self.sessions: dict[str, Session] = {}
        self._since_gc = 0

    def session(self, key: str) -> Session:
        with self.lock:
            s = self.sessions.get(key)
            if s is None:
                s = Session.load(key, self.dir) or Session(key, self.dir)
                self.sessions[key] = s
            self._since_gc += 1
            if self._since_gc >= 64:      # lazy GC: every 64 session lookups
                self._since_gc = 0
                self.gc()
            return s

    def gc(self, ttl_s: int | None = None) -> int:
        """Delete session files idle longer than the TTL (INKLING_CC_SESSION_TTL_S, default 7 days; 0 disables)
        and drop their in-memory sessions.  Returns the number of files removed."""
        if ttl_s is None:
            ttl_s = _env_int("INKLING_CC_SESSION_TTL_S", DEFAULT_SESSION_TTL_S)
        if ttl_s <= 0 or not self.dir:
            return 0
        now = time.time()
        removed = 0
        try:
            names = os.listdir(self.dir)
        except OSError:
            return 0
        for name in names:
            if not name.endswith(".json"):
                continue
            path = os.path.join(self.dir, name)
            try:
                with open(path, encoding="utf-8") as f:
                    d = json.load(f)
                seen = float(d.get("last_seen", 0.0))
                if seen <= 0 or now - seen <= ttl_s:   # never-seen sessions are kept
                    continue
                os.remove(path)
                removed += 1
                with self.lock:
                    self.sessions.pop(d.get("sid") or name[:-5], None)
            except (OSError, ValueError, TypeError):
                continue
        return removed

    def list_sessions(self) -> list[dict]:
        """Debug listing: in-memory sessions first, then any session files only on disk."""
        out = []
        with self.lock:
            for key, s in self.sessions.items():
                with s.lock:
                    out.append({"session": s.sid, "requests": s.requests, "messages": len(s.history),
                                "folds": len(s.folds), "last_seen": s.last_seen, "source": "memory"})
        if self.dir:
            try:
                names = os.listdir(self.dir)
            except OSError:
                names = []
            for name in names:
                if not name.endswith(".json"):
                    continue
                try:
                    with open(os.path.join(self.dir, name), encoding="utf-8") as f:
                        d = json.load(f)
                except (OSError, ValueError):
                    continue
                sid = d.get("sid") or name[:-5]
                if any(o["session"] == sid for o in out):
                    continue
                out.append({"session": sid, "requests": d.get("requests", 0),
                            "folds": len(d.get("folds") or []), "last_seen": d.get("last_seen", 0.0),
                            "source": "disk"})
        return out


manager = Manager()


def apply_request(req: dict, sess: Session, api: str = "openai") -> dict:
    """Records the request's full conversation in the session, rebuilds the wire messages from live blocks plus
    summaries, and injects the four context tools in the API's wire format (the request's own tools win a name
    clash).  `api`: "openai" (chat completions), "responses" (post-normalize chat-style), "anthropic" (messages +
    input_schema tools; the summary message is a user turn, since Anthropic's messages have no system role)."""
    req = dict(req)
    role = "user" if api == "anthropic" else "system"
    msgs = req.get("messages")
    if isinstance(msgs, list):
        sess.note_request(msgs)
        req["messages"] = sess.rebuild(msgs, summary_role=role)
    if api == "anthropic":
        tools = list(req.get("tools") or [])
        own = {t.get("name") for t in tools if isinstance(t, dict)}
        add = [{"name": t["function"]["name"], "description": t["function"]["description"],
                "input_schema": t["function"]["parameters"]}
               for t in TOOLS if t["function"]["name"] not in own]
        if add:
            req["tools"] = tools + add
    else:
        tools = list(req.get("tools") or [])
        own = set()
        for t in tools:
            f = t.get("function") if isinstance(t, dict) else None
            own.add((f or t or {}).get("name"))
        add = [t for t in TOOLS if t["function"]["name"] not in own]
        if add:
            req["tools"] = tools + add
    # the outbound tool surface, observed on the final array: a change between consecutive requests invalidates
    # the whole prefix cache (tool definitions precede system+messages), so warn once per change.  Pure
    # observation - kept in memory only, never persisted.
    names = sorted({(t.get("function") or t or {}).get("name") if api != "anthropic" else t.get("name")
                    for t in req.get("tools") or [] if isinstance(t, dict)} - {None})
    with sess.lock:
        prev, sess.last_tools = sess.last_tools, names
    if prev is not None and prev != names:
        added = [n for n in names if n not in prev]
        removed = [n for n in prev if n not in names]
        print(f"[inkling-custom-engine] [{sess.sid}] [tool-set] outbound tool surface changed "
              f"(+{','.join(added) or '-'} / -{','.join(removed) or '-'}) between consecutive requests - "
              f"tool definitions precede system+messages, so this invalidates the whole prefix cache", flush=True)
    return req


def preflight(svc, sess: Session, req: dict, api: str = "openai", count=None, max_context: int = 0,
              reserve: int | None = None, cancel=None) -> dict:
    """The backstop: while the wire prompt alone is too big for the window (max_context - reserve, env
    INKLING_CC_RESERVE, default 8192), fold the oldest still-live range server-side - no model call needed to
    decide, and the model can decompress later.  Protected messages are never folded.  `count` maps a request
    to its prompt's token count.  Returns the (possibly re-folded) request.  If even folding everything
    foldable leaves the prompt over the limit, the one-shot nudge re-inject is armed (the next request nudges
    again immediately)."""
    if not max_context or count is None:
        return req
    if reserve is None:
        reserve = _env_int("INKLING_CC_RESERVE", DEFAULT_RESERVE)
    role = "user" if api == "anthropic" else "system"
    limit = max_context - reserve
    orig = req.get("messages")
    if not isinstance(orig, list):
        return req
    prot = protected_indexes(orig) | _pinned_indexes(orig) | protected_tool_indexes(orig)
    # client-patience wall budget: a summary round costs tens of seconds against the engine, and the common
    # client timeout only fits one or two - stop BEFORE a round that would blow the budget (estimate: next
    # round costs 2x the last one's measured wall time).  Every landed fold is already persisted, so the
    # client's retry resumes from the smaller view and converges across attempts.
    wall_budget = _env_int("INKLING_CC_PREFLIGHT_WALL_MS", DEFAULT_PREFLIGHT_WALL_MS)
    wall_start = time.monotonic()
    last_round_ms = 0.0
    # folds index into the ORIGINAL message list; only the rebuilt wire is counted and returned
    for rnd in range(16):
        probe = dict(req)
        probe["messages"] = sess.rebuild(orig, summary_role=role)
        if count(probe) <= limit or len(orig) <= 2:
            break
        if rnd > 0 and wall_budget > 0:
            elapsed_ms = (time.monotonic() - wall_start) * 1000.0
            if elapsed_ms + 2.0 * last_round_ms > wall_budget:
                print(f"[inkling-custom-engine] [{sess.sid}] [preflight] stopping after round {rnd}: "
                      f"{int(elapsed_ms)}ms elapsed + ~{int(2 * last_round_ms)}ms for the next round exceeds "
                      f"the wall budget ({wall_budget}ms) - the folds landed so far are persisted; the next "
                      f"request resumes from the smaller view", flush=True)
                break
        with sess.lock:
            pos = 0
            for f in sorted(sess.folds, key=lambda f: int(f["start"])):
                if int(f["start"]) <= pos:
                    pos = max(pos, int(f["end"]))
                else:
                    break
            start = pos
            while start < len(orig) - 2 and start in prot:      # protected messages never fold
                start += 1
            # coalesce: one summary call costs the same wall clock whether it folds 3K or 64K tokens, so on a
            # history of many short messages fold the biggest contiguous span that fits the char cap instead
            # of a fixed quarter per round
            span_cap = _env_int("INKLING_CC_PREFLIGHT_SPAN_CHARS", DEFAULT_PREFLIGHT_SPAN_CHARS)
            end = min(len(orig) - 2, max(start + 4, start + max(4, (len(orig) - 2) // 4)))
            chars = sum(len(_text(m.get("content"))) for m in orig[start:end] if isinstance(m, dict))
            while end < len(orig) - 2 and chars < span_cap and end not in prot:
                m = orig[end]
                chars += len(_text(m.get("content"))) if isinstance(m, dict) else 0
                end += 1
            while end > start and any(i in prot for i in range(start, end)):
                end -= 1
            while end > start and _split_pair(orig, start, end):
                end -= 1                          # never split a tool call from its result
            if end <= start:
                break                          # nothing left to fold
        round_start = time.monotonic()
        r = _compress(svc, sess, orig, {"start": start, "end": end}, cancel or threading.Event(), force=True)
        last_round_ms = (time.monotonic() - round_start) * 1000.0
        if "folded" not in r:
            break
    out = dict(req)
    out["messages"] = sess.rebuild(orig, summary_role=role)
    if len(orig) > 2 and count(out) > limit:
        with sess.lock:                        # partial backstop: re-offer on the next request
            sess.reinject = True
            sess.save()
    return out


def over_limit(sess: Session, req: dict, api: str = "openai", count=None, max_context: int = 0,
               reserve: int | None = None) -> int | None:
    """The rebuilt wire prompt's token count when it still exceeds max_context - reserve after preflight folded
    everything foldable (None when it fits).  The caller turns this into a 400 with code "context_too_large"."""
    if not max_context or count is None:
        return None
    if reserve is None:
        reserve = _env_int("INKLING_CC_RESERVE", DEFAULT_RESERVE)
    orig = req.get("messages")
    if not isinstance(orig, list):
        return None
    role = "user" if api == "anthropic" else "system"
    probe = dict(req)
    probe["messages"] = sess.rebuild(orig, summary_role=role)
    n = count(probe)
    return n if n > max_context - reserve else None


def _truncate_summary(text: str, max_chars: int) -> str:
    """Structure-aware cap on a landed summary: cut at a paragraph boundary first (a part - e.g. a tool
    call's multi-line JSON - is one \\n\\n-delimited section, so a paragraph cut keeps it intact instead of
    slicing it mid-brace), then a line boundary, then the raw cap.  Always returns at most max_chars."""
    if len(text) <= max_chars:
        return text
    marker = "\n[truncated]"
    if max_chars <= len(marker):
        return text[:max_chars]
    room = max_chars - len(marker)
    cut = text.rfind("\n\n", 0, room + 1)
    if cut < 0:
        cut = text.rfind("\n", 0, room + 1)
    if cut < 0:
        cut = room
    return text[:cut] + marker


def _summarize(svc, msgs: list, cancel, max_new: int = SUMMARY_MAX_NEW) -> str:
    """A nested generation through the same engine: the range in, one high-fidelity summary out.  Runs between
    tool rounds, when the engine is idle (the outer round's "done" already arrived).  `max_new` is the summary
    budget - proportional to the span's mass, never the flat cap alone."""
    body = "\n\n".join(f"[{m.get('role')}]\n{_text(m.get('content'))}" for m in msgs)
    prompt = [{"role": "system", "content": SUMMARY_SYSTEM},
              {"role": "user", "content": "Summarize this conversation range:\n\n" + body}]
    ids, thinking, _ = svc.prepare(prompt, None, {}, max_new, cancel=cancel)
    out = []
    for kind, x in svc.run(ids, thinking, None, max_new, {}, cancel):
        if kind == "event" and getattr(x, "kind", None) == "content":
            out.append(x.text)
        if cancel is not None and cancel.is_set():
            break
    return "".join(out).strip()


def _compress(svc, sess: Session, messages: list, args, cancel, force: bool = False) -> str:
    """`force` (the preflight backstop) skips the no-room-to-shrink gate: an over-window prompt must fold even a
    small span."""
    try:
        start, end = int(args.get("start", -1)), int(args.get("end", -1))
    except (TypeError, ValueError):
        return "compress needs integer start and end"
    def gate(msg: str) -> str:
        # a recoverable refusal (not a breaker/empty failure): it arms the nudge damper, not the breaker
        sess.note_gate_refusal()
        return msg
    n = len(messages)
    if not (0 <= start < end <= n):
        bad = "start" if not (0 <= start < n) else "end"
        return gate(f"compress: range [{start},{end}) out of bounds - the {bad} endpoint is unknown to this session "
                    f"(the conversation has {n} messages, valid indexes 0..{n - 1}); do not probe for valid numbers, "
                    f"run acp_status and target only the ranges it reports")
    if end > n - 2:
        return gate("compress: keep the last two messages unfolded")
    with sess.lock:
        sess.compress_calls += 1
        armed = sess.breaker_armed()
        sess.save()
    if armed:
        # the circuit breaker: N consecutive failed summaries - refuse without calling the engine, so a
        # broken summary path does not burn a generation per compress call.  An armed refusal is NOT a new
        # failure: the streak and its timestamp stay put, so the decay can actually elapse; the receipt names
        # the last failure's cause so the model can self-correct while armed.
        cause = f" Last failure: {sess.fail_cause}." if sess.fail_cause else ""
        return (f"compress: refused - the summary circuit breaker is armed ({sess.fail_streak} consecutive "
                f"failed summaries); no summary request was sent and nothing was folded.{cause} It disarms on "
                f"one successful fold or after {int(BREAKER_DECAY_S // 60)} minutes without a failing call")
    with sess.lock:
        for f in sess.folds:
            if start < int(f["end"]) and end > int(f["start"]):
                return gate(f"compress: range [{start},{end}) overlaps the existing fold [{f['start']},{f['end']})")
    prot = sorted((protected_indexes(messages) | _pinned_indexes(messages) | protected_tool_indexes(messages))
                  & set(range(start, end)))
    if prot:
        # protection is element-granular: a protected message keeps its whole range out of the fold
        return gate(f"compress: messages {prot} are protected and never fold; choose a range without them "
                    f"(an element folds whole or not at all)")
    pair = _split_pair(messages, start, end)
    if pair:
        # pair atomicity: a fold that splits a tool call from its result leaves an orphaned assistant
        # tool_calls on the wire, which strict upstreams reject with a permanent 400
        return gate(f"compress: range [{start},{end}) splits a tool call/result pair - {pair}; "
                    f"choose boundaries that keep each pair together")
    recent = _recent_compress_call_ids(messages)
    hit = [i for i in range(start, end)
           if isinstance(messages[i], dict)
           and (messages[i].get("tool_call_id") in recent
                or any(isinstance(tc, dict) and tc.get("id") in recent
                       for tc in messages[i].get("tool_calls") or []))]
    if hit:
        # the newest COMPRESS_KEEP_RECENT compress exchanges are working memory: folding one strands the
        # turn's sibling tool outputs; older compress exchanges fold like ordinary messages
        return gate(f"compress: range [{start},{end}) contains one of the newest {COMPRESS_KEEP_RECENT} compress "
                    f"exchanges (messages {hit}) - those stay unfolded as working memory; fold an older range")
    span = messages[start:end]
    span_chars = sum(len(_text(m.get("content"))) for m in span)
    # the span's full wire mass (roles, tool_calls JSON, everything the fold replaces): a landed summary
    # longer than this would GROW the prompt, so it is capped at it
    span_mass = sum(len(json.dumps(m, ensure_ascii=False, default=str)) for m in span)
    if not force and span_chars < SUMMARY_MIN_SPAN_CHARS:
        # no room to shrink: a summary that nets a shrink would fall below any useful floor - refuse before
        # spending a generation on it.  The receipt carries a short preview of the rejected payload so the
        # caller can see what the range holds without re-reading it
        preview = " ".join(_text(m.get("content")) for m in span if isinstance(m, dict)).strip()[:120]
        return gate(f"compress: no room to shrink - the range [{start},{end}) is only ~{span_chars} chars; nothing "
                f"folded. That size is a property of the content, not the call shape - no re-issuing of this "
                f"range in another form can pass, so do not retry it in this turn. Extend the range to include "
                f"adjacent messages until the total reaches ~{SUMMARY_MIN_SPAN_CHARS} chars (acp_status lists the "
                f"current compressible ranges), or continue the task without compressing. "
                f"Rejected payload starts: {preview!r}")
    max_new = max(SUMMARY_MIN_NEW, min(SUMMARY_MAX_NEW, span_chars // SUMMARY_SPAN_DIVISOR))
    summary = _summarize(svc, span, cancel, max_new)
    if cancel.is_set():
        # client teardown is not a provider failure: it must not feed the breaker streak (a cancelled summary
        # would otherwise arm the breaker on disconnects and block real retries); the one-shot re-inject still
        # re-offers the fold on the next request
        with sess.lock:
            sess.reinject = True
            sess.save()
        return "compress: cancelled; nothing folded"
    if not summary:
        with sess.lock:
            # a rebase (client rewind) voided the old failure accounting; inside the grace window a failure is
            # attributed to the rebase, not the model, and must not re-arm the breaker
            if not (sess.rebase_at and time.time() - sess.rebase_at < REBASE_GRACE_S):
                sess.fail_streak += 1
                sess.fail_last = time.time()
                sess.fail_cause = "the summary came back empty"
            sess.reinject = True          # one-shot: the next request nudges again without the growth wait
            sess.save()
        return "compress: the summary came back empty; nothing folded"
    if len(summary) > span_mass:
        # a fold must net a shrink: cap the summary at the span's wire mass, cutting at a paragraph boundary
        # so no part (a tool call's multi-line JSON) is sliced mid-brace
        summary = _truncate_summary(summary, span_mass)
    with sess.lock:
        sess.folds.append({"start": start, "end": end, "summary": summary,
                           "hash": _range_hash(messages, start, end)})
        sess.folds.sort(key=lambda f: int(f["start"]))
        sess.fail_streak = 0
        sess.fail_cause = ""
        sess.gate_streak = 0            # a landed fold disarms the nudge damper
        sess.reinject = False
        sess.save()
    return (f"folded messages [{start},{end}) into a {len(summary)}-char summary; "
            "they are no longer sent to the model (decompress restores them)")


def _execute(svc, sess: Session, messages: list, call, cancel) -> str:
    name = _base_tool_name(getattr(call, "name", ""))
    args = getattr(call, "arguments", None)
    if isinstance(args, str):
        # line-form carriers (MCP dialects) send the arguments as JSON text, sometimes twice-encoded;
        # decode like the reference encoder does before the tools see them
        for _ in range(2):
            if not isinstance(args, str):
                break
            try:
                args = json.loads(args)
            except ValueError:
                break
    if name == "compress":
        return _compress(svc, sess, messages, args if isinstance(args, dict) else {}, cancel)
    return sess.call(name, args)


def run_with_context(svc, sess: Session, messages, tools, kw, ids, thinking, max_new, max_req, sampling, cancel):
    """Service.run with the context tools executed here (the run_with_mcp pattern): the model writes a call to a
    context tool, the server runs it (compress summarizes through the engine itself), appends the call and its
    result, rebuilds the prompt from the session's live blocks plus summaries, and lets the model continue.
    Calls to any other tool end the turn as always (the client answers those).  Yields what Service.run yields,
    plus one ("done", ...) at the very end."""
    max_rounds = 8
    total, rounds, done = 0, 0, None
    messages = list(messages)
    while True:
        text, reasoning, calls, own_calls = [], [], [], 0
        for kind, x in svc.run(ids, thinking, tools, max_new, sampling, cancel):
            if kind == "done":
                done = x
                continue
            if kind == "event":
                ev = x
                if ev.call is not None and _base_tool_name(ev.call.name) in TOOL_NAMES:
                    if ev.kind == "tool_call":
                        calls.append(ev.call)
                    continue                             # internal machinery: not streamed to the client
                if ev.kind == "tool_call":
                    own_calls += 1
                elif ev.kind == "content":
                    text.append(ev.text)
                elif ev.kind == "reasoning":
                    reasoning.append(ev.text)
            yield kind, x
        total += done["completion_tokens"]
        run_them = calls and not own_calls and done["finish"] == "stop" and not cancel.is_set()
        if run_them and rounds >= max_rounds:
            run_them = False
        if not run_them:
            break
        rounds += 1
        results = [_execute(svc, sess, messages, c, cancel) for c in calls]
        folded = any(_base_tool_name(c.name) == "compress" and "folded" in r for c, r in zip(calls, results))
        # hosts that forward no tool-call id would pair the call and its result under a null id (and some
        # resend the summary twice) - mint a server-side id when the engine gave none
        call_ids = [c.id if isinstance(getattr(c, "id", None), str) and c.id else f"strata-{uuid.uuid4().hex[:12]}"
                    for c in calls]
        messages.append({"role": "assistant", "content": "".join(text).strip(),
                         "tool_calls": [{"id": cid, "function": {"name": c.name, "arguments": c.arguments}}
                                        for c, cid in zip(calls, call_ids)]})
        messages += [{"role": "tool", "tool_call_id": cid, "content": r} for cid, r in zip(call_ids, results)]
        messages = sess.rebuild(messages)                # the folds shape the next round's prompt
        kw = {k: v for k, v in kw.items() if k not in ("_force_tool", "_prefill", "_blocked")}
        sampling = {k: v for k, v in (sampling or {}).items() if k != "_prefill"}
        ids, thinking, max_new = svc.prepare(messages, tools, kw, max_req, guard=svc._loop_guard_on(sampling))
        if folded:
            sess.mark_folded(len(ids))                  # growth is measured from the folded prompt
        sampling["_blocked"] = kw.get("_blocked")
        sampling["_think_resume"] = kw.get("_think_resume")
        sampling["_think_max"] = kw.get("_think_max")
    yield "done", {**done, "completion_tokens": total, "prompt_tokens": len(ids)}
