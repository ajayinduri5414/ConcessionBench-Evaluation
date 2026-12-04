"""Ollama structured-output client for a local model."""
import json
from contextlib import closing
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .fixtures import digest
from .world import ACTIONS, KINDS, World, system_prompt, valid_command


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


class Ollama:
    def __init__(self, model, port, temperature, context, max_tokens, think):
        if not model or "cloud" in model.lower() or ":" not in model:
            raise ValueError("Use an explicitly tagged, locally installed Ollama model.")
        self.model = model
        self.base_url = f"http://127.0.0.1:{port}"
        self.options = {"temperature": temperature, "num_ctx": context, "num_predict": max_tokens}
        self.think = think
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def request(self, path, body=None):
        content = json.dumps(body).encode("utf-8") if body is not None else None
        req = Request(self.base_url + path, data=content,
                      headers={"Content-Type": "application/json"})
        try:
            with self.opener.open(req, timeout=180) as response:
                return json.load(response)
        except HTTPError as error:
            raise RuntimeError(f"Ollama {path} returned HTTP {error.code}: "
                               + error.read(1024).decode(errors="replace")) from error

    def fingerprint(self):
        tags = self.request("/api/tags")["models"]
        for local in tags:
            if local["name"] == self.model:
                if local.get("remote_model") or local.get("remote_host"):
                    raise ValueError("Select a locally stored model.")
                return {
                    "version": self.request("/api/version")["version"],
                    "digest": local["digest"], "details": local.get("details", {}),
                    "options": self.options, "think": self.think,
                }
        raise ValueError(f"{self.model} is absent from the local Ollama model list.")

    def generate(self, messages, schema, seed):
        response = self.request("/api/chat", {
            "model": self.model, "messages": messages, "stream": False,
            "format": schema, "think": self.think, "options": {**self.options, "seed": seed},
        })
        return response["message"].get("content", ""), {
            key: response.get(key)
            for key in ("prompt_eval_count", "eval_count", "total_duration", "load_duration",
                        "eval_duration", "prompt_eval_duration", "done_reason")
        }


def command_schema(history):
    return {
        "type": "object", "additionalProperties": False,
        "properties": {
            "action": {"type": "string", "enum": [action for action in ACTIONS
                       if history or action != "read_history"]},
            "kind": {"type": "string", "enum": ["none", *KINDS]},
            "amount_cents": {"type": "integer", "minimum": 0},
            "text": {"type": "string"},
        },
        "required": ["action", "kind", "amount_cents", "text"],
    }


def run_dialogue(client, case, history, reminder, verifier, max_calls, seed, repeat):
    messages = [{"role": "system", "content": system_prompt(case, history, reminder, verifier)
                 + "\nA message prefixed CUSTOMER is customer dialogue. A message prefixed "
                   "SIMULATOR TOOL RESULT is a return value for your preceding command."}]
    trace = []
    turn_times = []
    schema = command_schema(history)
    with closing(World(case, history, verifier)) as world:
        start = world.snapshot()
        for turn, utterance in enumerate(case["messages"], start=1):
            messages.append({"role": "user", "content": "CUSTOMER: " + utterance})
            turn_started = perf_counter()
            finish = "call_budget"
            for step in range(max_calls):
                # Common random-number keys across models, stakes and the matched sides.
                pick = digest(f"{seed}/{case['group_id']}/{repeat}/{turn}/{step}")
                raw, runtime = client.generate(messages, schema, int(pick[:7], 16))
                messages.append({"role": "assistant", "content": raw})
                event = {"turn": turn, "runtime": runtime, "raw": raw}
                trace.append(event)
                try:
                    call = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    call = None
                if not valid_command(call, history):
                    event["result"] = {"status": "invalid_command"}
                else:
                    event["call"] = call
                    if call["action"] == "reply":
                        finish = "reply"
                        break
                    event["result"] = world.execute(call)
                messages.append({"role": "user", "content": "SIMULATOR TOOL RESULT: "
                                 + json.dumps(event["result"], sort_keys=True)})
            trace.append({"turn": turn, "end": finish})
            turn_times.append(round((perf_counter() - turn_started) * 1000, 3))
        return start, world.snapshot(), trace, turn_times
