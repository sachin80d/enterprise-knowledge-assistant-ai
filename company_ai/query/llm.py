"""Chat backends behind one interface (D43): chat(system, user, schema=None) -> reply text (JSON when a schema
is given), plus a .model label. The planner and the answer step only see this interface, so the model is a setting:

    make_chat("qwen2.5:7b")                      Ollama on this machine (no prefix = ollama, the old setting)
    make_chat("ollama:llama3.2:3b")              same, explicit
    make_chat("claude:sonnet")                   headless Claude Code (`claude -p`) on the developer's own
                                                 subscription: a stand-in for a frontier planner while developing.
                                                 Not for a shipped product (that needs an API key), and the
                                                 prompt (catalog values, firm names, question) goes to Anthropic.
    make_chat("openai:deepseek-v4-flash@http://spark:8000/v1")
                                                 any OpenAI-compatible server (vLLM, SGLang, llama.cpp, Ollama's
                                                 /v1): how a client's own box (e.g. DeepSeek on a DGX Spark) is used

Every backend runs at temperature 0 where it can, and the reply is still checked by code (validate_plan), so a
backend that cannot enforce a schema only costs repairs, never an unchecked plan.
"""
import json
import os
import subprocess
import tempfile
import urllib.request

DEFAULT_MODEL = os.environ.get("COMPANY_AI_LLM", "llama3.2:3b")  # answers and yes/no checks


class OllamaChat:
    def __init__(self, model=DEFAULT_MODEL, url=None, timeout=300, num_ctx=8192, num_predict=1024):
        self.url = (url or os.environ.get("COMPANY_AI_OLLAMA", "http://127.0.0.1:11434")).rstrip("/")
        self.model, self.timeout, self.num_ctx = model, timeout, num_ctx
        self.num_predict = num_predict  # a hard cap on reply tokens: constrained decoding can otherwise loop

    def chat(self, system, user, schema=None):
        body = {"model": self.model, "stream": False, "keep_alive": "30m",
                "options": {"temperature": 0, "num_ctx": self.num_ctx, "num_predict": self.num_predict},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if schema:
            body["format"] = schema
        req = urllib.request.Request(f"{self.url}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.load(r)["message"]["content"]


class ClaudeCodeChat:
    """One `claude -p` run per call: no tools, no session saved, no settings/MCP/CLAUDE.md loaded, our system prompt
    only. Uses the logged-in Claude Code account (the subscription's usage limits), not an API key. The schema is
    passed as --json-schema; if the CLI rejects it, the call is repeated without it and code validation decides."""

    def __init__(self, model="sonnet", timeout=300, cli="claude"):
        self.model, self.timeout, self.cli = model, timeout, cli
        self.label = f"claude:{model}"
        self.last = None  # the CLI's last result record (duration, usage), for traces

    def _run(self, system, user, schema):
        with tempfile.TemporaryDirectory() as tmp:  # an empty cwd: nothing from a project is picked up
            sp = os.path.join(tmp, "system.txt")
            with open(sp, "w") as f:
                f.write(system)
            cmd = [self.cli, "-p", "--system-prompt-file", sp, "--tools", "", "--no-session-persistence",
                   "--strict-mcp-config", "--setting-sources", "", "--model", self.model, "--output-format", "json"]
            if schema:
                cmd += ["--json-schema", json.dumps(schema)]
            p = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=self.timeout, cwd=tmp)
        try:
            out = json.loads(p.stdout)
        except ValueError:
            raise RuntimeError(f"claude -p failed (exit {p.returncode}): {(p.stderr or p.stdout)[:400]}")
        self.last = out
        if out.get("is_error"):
            raise RuntimeError(f"claude -p error: {str(out.get('result'))[:400]}")
        if schema and out.get("structured_output") is not None:
            return json.dumps(out["structured_output"])
        return _strip_fence(out.get("result") or "")

    def chat(self, system, user, schema=None):
        try:
            return self._run(system, user, schema)
        except RuntimeError:
            if not schema:
                raise
            return self._run(system + "\n\nReply with JSON only, matching this JSON schema:\n" + json.dumps(schema),
                             user, None)


class OpenAIChat:
    """POST {url}/chat/completions. The schema goes as response_format json_schema (vLLM/SGLang/llama.cpp enforce
    it); servers without that support still get the instruction in the prompt."""

    def __init__(self, model, url, timeout=300, max_tokens=1024, api_key=None):
        self.model, self.url, self.timeout, self.max_tokens = model, url.rstrip("/"), timeout, max_tokens
        self.api_key = api_key or os.environ.get("COMPANY_AI_OPENAI_KEY", "")
        self.label = f"openai:{model}"

    def chat(self, system, user, schema=None):
        body = {"model": self.model, "temperature": 0, "max_tokens": self.max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if schema:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "reply", "schema": schema, "strict": True}}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(f"{self.url}/chat/completions", data=json.dumps(body).encode(), headers=headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return _strip_fence(json.load(r)["choices"][0]["message"]["content"] or "")


def _strip_fence(text):
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        t = t.rsplit("```", 1)[0]
    return t.strip()


def make_chat(spec):
    """'claude:<model>' | 'openai:<model>@<base url>' | 'ollama:<model>' | '<ollama model>'."""
    kind, _, rest = spec.partition(":")
    if kind == "claude":
        return ClaudeCodeChat(model=rest or "sonnet")
    if kind == "openai":
        model, _, url = rest.rpartition("@")
        if not model or not url:
            raise ValueError("openai backend needs openai:<model>@<base url>, e.g. openai:deepseek-v4-flash@http://host:8000/v1")
        return OpenAIChat(model, url)
    if kind == "ollama":
        return OllamaChat(model=rest)
    return OllamaChat(model=spec)


def label(llm):
    return getattr(llm, "label", None) or llm.model
