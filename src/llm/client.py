"""Single entry point for every model call in the project.

Every call is routed through LLMClient so that latency, token usage, seed,
prompt version and model digest are captured uniformly.  Nothing else in the
codebase is allowed to talk to the model directly.

Two backends:
  * "ollama"  -> OpenAI-compatible endpoint served by `ollama serve`
  * "mock"    -> deterministic fake model, no GPU required (tests + dry runs)
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
import re
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class CallCost:
    """Cost/latency record for a single model call."""
    latency_s: float = 0.0
    in_tok: int = 0
    out_tok: int = 0
    n_calls: int = 1
    parse_fail: bool = False
    retried: bool = False

    def merge(self, other: "CallCost") -> "CallCost":
        return CallCost(
            latency_s=self.latency_s + other.latency_s,
            in_tok=self.in_tok + other.in_tok,
            out_tok=self.out_tok + other.out_tok,
            n_calls=self.n_calls + other.n_calls,
            parse_fail=self.parse_fail or other.parse_fail,
            retried=self.retried or other.retried,
        )

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _extract_json(text: str) -> Optional[dict]:
    """Best-effort JSON extraction.

    Models occasionally wrap JSON in prose or code fences even when asked not
    to.  We try strict parsing first, then the first balanced {...} block.
    """
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[start:i + 1])
                    return obj if isinstance(obj, dict) else None
                except json.JSONDecodeError:
                    return None
    return None


class LLMClient:
    """Wrapper around an OpenAI-compatible chat endpoint (Ollama by default)."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://127.0.0.1:11434/v1",
        api_key: str = "ollama",
        temperature: float = 0.2,
        max_tokens: int = 250,
        backend: str = "ollama",
        digest: str = "",
        timeout: float = 180.0,
        transport_retries: int = 5,
    ):
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.backend = backend
        self.digest = digest
        self.transport_retries = transport_retries
        self._client = None
        self._clients: List[Any] = []
        if backend in ("ollama", "vllm", "openai"):
            from openai import OpenAI  # imported lazily so mock mode needs no dep
            # TOPIC1_OLLAMA_URLS: one server per GPU (Kaggle T4 x2); calls rotate across them
            urls = server_urls(base_url) if backend == "ollama" else [base_url]
            self._clients = [OpenAI(base_url=u, api_key=api_key, timeout=timeout) for u in urls]
            self._client = self._clients[0]
        self._rr = itertools.count()

    def _next_client(self):
        return self._clients[next(self._rr) % len(self._clients)]

    # ---------------------------------------------------------------- core
    def _raw_call(self, system: str, user: str, seed: int,
                  temperature: Optional[float], max_tokens: Optional[int],
                  schema=None) -> Tuple[str, CallCost]:
        t0 = time.perf_counter()
        if self.backend == "mock":
            _mock_fault(user)                      # TOPIC1_MOCK_FAIL: test the error paths (T1)
            text, in_tok, out_tok = _mock_response(system, user, seed, schema)
            time.sleep(0.001)
            return text, CallCost(time.perf_counter() - t0, in_tok, out_tok)

        last_exc = None
        for attempt in range(self.transport_retries):
            try:
                resp = self._next_client().chat.completions.create(
                    model=self.model,
                    seed=seed,
                    temperature=self.temperature if temperature is None else temperature,
                    max_tokens=self.max_tokens if max_tokens is None else max_tokens,
                    response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": user}],
                )
                break
            except Exception as exc:     # server restart, timeout, OOM -- back off and retry
                last_exc = exc
                time.sleep(min(60.0, 2.0 ** attempt))
        else:
            raise RuntimeError(f"model server failed {self.transport_retries} times: {last_exc}")
        usage = resp.usage
        return resp.choices[0].message.content or "", CallCost(
            latency_s=time.perf_counter() - t0,
            in_tok=getattr(usage, "prompt_tokens", 0) or 0,
            out_tok=getattr(usage, "completion_tokens", 0) or 0,
        )

    def json_call(
        self,
        system: str,
        user: str,
        seed: int,
        schema=None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Tuple[Optional[dict], CallCost]:
        """Call the model and return parsed JSON.

        Policy (handbook Step 3.2): on parse/validation failure retry ONCE with
        seed+1 and an explicit reminder.  If that also fails, return None and
        flag parse_fail so the caller can apply the abstention contract.
        """
        text, cost = self._raw_call(system, user, seed, temperature, max_tokens, schema)
        obj = _extract_json(text)
        if obj is not None and schema is not None:
            obj = _validate(obj, schema)

        if obj is None:
            reminder = (system + "\n\nIMPORTANT: Return ONLY valid JSON matching "
                                 "the schema. No prose, no code fences.")
            text2, cost2 = self._raw_call(reminder, user, seed + 1,
                                          temperature, max_tokens, schema)
            cost = cost.merge(cost2)
            cost.retried = True
            obj = _extract_json(text2)
            if obj is not None and schema is not None:
                obj = _validate(obj, schema)
            if obj is None:
                cost.parse_fail = True
        return obj, cost


def _validate(obj: dict, schema) -> Optional[dict]:
    """Validate against a pydantic model; return the coerced dict or None."""
    try:
        return schema(**obj).model_dump()
    except Exception:
        return None


# --------------------------------------------------------------- mock model
_BUCKET = {"low": 0.2, "medium": 0.5, "high": 0.8}


def _upstream_score(user: str, key: str) -> Optional[float]:
    """Read the score an upstream agent passed on (number or lossy bucket word)."""
    m = re.search(rf"{key}: ([0-9.]+|low|medium|high)", user)
    if not m:
        return None
    v = m.group(1)
    return _BUCKET[v] if v in _BUCKET else float(v)


_MOCK_CALLS = itertools.count(1)


def _mock_fault(user: str) -> None:
    """Infrastructure fault injection for the MOCK backend only (robustness plan T1).

    TOPIC1_MOCK_FAIL (comma-separated):
      die_after:N    every call after the N-th raises ConnectionError (model server died)
      rate:P         a call fails with ConnectionError with probability P (deterministic per input)
      bug:KeyError   every call raises KeyError (a programming error, not a transport error)
    Unset (always, outside tests) = no effect.
    """
    spec = os.environ.get("TOPIC1_MOCK_FAIL", "")
    if not spec:
        return
    n = next(_MOCK_CALLS)
    for part in spec.split(","):
        kind, _, val = part.partition(":")
        if kind == "die_after" and n > int(val):
            raise ConnectionError("mock: model server unreachable")
        if kind == "rate" and int(hashlib.md5(user.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < float(val):
            raise ConnectionError("mock: transient failure")
        if kind == "bug":
            raise KeyError("mock: programming error")


def _mock_response(system: str, user: str, seed: int, schema=None) -> Tuple[str, int, int]:
    """Deterministic stand-in for a real SLM.

    It reads the hidden `MOCKLABEL:` marker that the mock case builder injects
    and returns a noisy but correlated prediction.  Downstream roles lean on the
    score passed to them, so injected faults genuinely propagate and degrade the
    mock -- otherwise the smoke test could not tell a working harness from a
    no-op.  It is NEVER used for reported results.
    """
    rng = random.Random(hashlib.md5(f"{seed}|{system[:60]}|{user[:400]}".encode()).hexdigest())
    m = re.search(r"MOCKLABEL:(\d)", user)
    label = int(m.group(1)) if m else rng.randint(0, 1)
    own = rng.uniform(0.55, 0.95) if label == 1 else rng.uniform(0.05, 0.45)
    if rng.random() < 0.10:
        own = rng.uniform(0.0, 1.0)                  # inherent model error
    if "Rules:" not in system:                       # under-specified role prompt
        own = 0.4 * own + 0.6 * rng.uniform(0.0, 1.0)

    if schema is None:                               # faithfulness judge prompts
        if "atomic factual claims" in system:
            body = {"claims": ["The transaction amount is stated.", "The card type is stated."]}
        elif '"supported"' in system:
            body = {"supported": rng.random() < 0.75}
        elif "Score 1-5" in system:
            body = {"score": rng.randint(2, 5), "reason": "Mock grade."}
        else:
            body = {}
        return json.dumps(body), len(user) // 4, 20

    sname = getattr(schema, "__name__", "")
    scale100 = sname.endswith("100")                 # prompt set v2 contracts
    role = {"DetectorOut": "detector", "RiskOut": "risk", "Verdict": "justifier",
            "Review": "review", "HubBrief": "hub_brief"}.get(sname.replace("100", ""), "justifier")
    hub = "ORCHESTRATOR HUB" in system               # hub-and-spoke (S, harness profile)
    if role == "justifier" and hub:
        role = "hub_verdict"
    elif role == "justifier" and "RISK OUTPUT" not in user and "HUB BRIEF" not in user:
        role = "single"

    def lean(key: str, w: float) -> float:
        if "[no input received]" in user:
            return 0.5 * own + 0.5 * rng.uniform(0.0, 1.0)
        up = _upstream_score(user, key)
        return own if up is None else w * up + (1 - w) * own

    if role == "detector":
        body = {"fraud_signal": round(own, 3),
                "key_features": ["Transaction amount (USD)", "Card type"],
                "reasoning": "Mock detector reasoning. The amount is notable for this card type."}
    elif role == "risk":
        sc = lean("fraud_signal", 0.6)
        body = {"risk_score": round(sc, 3),
                "action": "block" if sc > 0.66 else ("review" if sc > 0.33 else "approve"),
                "reasoning": "Mock risk reasoning. Detector signal combined with amount."}
    elif role == "review":
        broken = ("[no input received]" in user or "rationale: ;" in user
                  or "rationale: \n" in user or user.rstrip().endswith("rationale:"))
        inconsistent = rng.random() < (0.6 if broken else 0.08)
        body = {"consistent": not inconsistent,
                "reinvoke": rng.choice(["detector", "risk", "justifier"]) if inconsistent else "none",
                "reason": "Mock review."}
    elif role == "hub_brief":                         # relay the latest upstream score, as instructed
        key = next((k for k in ("prob", "risk_score", "fraud_signal") if _upstream_score(user, k) is not None), None)
        body = {"brief": (f"{key}: {_upstream_score(user, key)}; " if key else "")
                + "Mock brief: check the transaction amount and card type."}
    elif role == "hub_verdict":
        p = lean("prob", 0.8)
        body = {"label": "fraud" if p >= 0.5 else "legitimate", "prob": round(p, 3),
                "rationale": "Mock hub verdict citing the transaction amount and card type."}
    else:
        p = lean("risk_score", 0.7) if role == "justifier" else own
        body = {"label": "fraud" if p >= 0.5 else "legitimate",
                "prob": round(p, 3),
                "rationale": "Mock rationale citing the transaction amount and card type."}

    if scale100:
        for k in ("fraud_signal", "risk_score", "prob"):
            if k in body:
                body[k] = int(round(body[k] * 100))
    if rng.random() < 0.02:          # simulate occasional malformed output
        return "Sure! Here you go: " + json.dumps(body)[:-1], len(user) // 4, 40
    return json.dumps(body), len(user) // 4, 40


def server_urls(default: str) -> List[str]:
    """Model-server URLs: TOPIC1_OLLAMA_URLS (comma-separated) if set, else the config URL."""
    env = [u.strip() for u in os.environ.get("TOPIC1_OLLAMA_URLS", "").split(",") if u.strip()]
    return env or [default]


def build_client(cfg: Dict[str, Any], mock: bool = False) -> LLMClient:
    """Construct a client from the `model:` block of an experiment config."""
    return LLMClient(
        model=cfg.get("name", "mock-model"),
        base_url=cfg.get("base_url", "http://127.0.0.1:11434/v1"),
        temperature=float(cfg.get("temperature", 0.2)),
        max_tokens=int(cfg.get("max_tokens", 250)),
        backend="mock" if mock else cfg.get("backend", "ollama"),
        digest=cfg.get("digest", ""),
        timeout=float(cfg.get("timeout", 180.0)),
    )


def server_digest(cfg: Dict[str, Any]) -> str:
    """Ask a running Ollama server for the exact weights digest of the model.

    Recorded in every run's meta.json so "Qwen3-4B" is never the only identity
    statement.  Returns "" for non-Ollama backends or if the server is down.
    """
    if cfg.get("backend", "ollama") != "ollama":
        return cfg.get("digest", "")
    try:
        import urllib.request
        root = cfg.get("base_url", "http://127.0.0.1:11434/v1").rsplit("/v1", 1)[0]
        with urllib.request.urlopen(root + "/api/tags", timeout=5) as r:
            tags = json.loads(r.read().decode())
        for m in tags.get("models", []):
            if m.get("name") == cfg.get("name") or m.get("model") == cfg.get("name"):
                return m.get("digest", "")
    except Exception:
        pass
    return cfg.get("digest", "")
