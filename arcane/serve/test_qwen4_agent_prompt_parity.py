"""#329 CPU prompt gate. Run directly with -B, optionally with --local-models.

PASS means the controls match and the known agent differences are reproduced.
No inference. The reference covers the frozen text-only, dict-argument subset of
Qwen/Qwen4-35B-A3B@419177ea04cb65420652f61bbf7a37ae66b53a9b
(tokenizer-compat/chat_template.jinja and encoding_qwen4.py segment boundaries).
The pinned template uses bare tool turns. Tagged text is a separate diagnostic.
"""
import argparse
from dataclasses import dataclass
import hashlib
from itertools import groupby
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import Mock

import universal_server as server
from test_wave15l_serving import NativePipe, make_request, run


ARCH = "qwen4exp"
XE, GGUF = ("Qwen4-35B-A3B-XeBit4", "Qwen4-35B-A3B-GGUF")
EFFORTS = ("off", "low", "high", "xhigh")
STOPS = ["<|im_end|>", "<|endoftext|>"]
STOP_IDS = [248046, 248044]
SPECIAL = {
    "<|endoftext|>": 248044, "<|im_start|>": 248045, "<|im_end|>": 248046,
    "<tool_call>": 248058, "</tool_call>": 248059,
    "<tool_response>": 248066, "</tool_response>": 248067,
    "<think>": 248068, "</think>": 248069,
}
SPECIAL_RE = re.compile("(" + "|".join(map(re.escape, SPECIAL)) + ")")
PLAIN = [
    {"role": "system", "content": "Answer briefly."},
    {"role": "user", "content": "Which city hosts the Eiffel Tower?"},
    {"role": "assistant", "content": "Paris."},
    {"role": "user", "content": "And the Musée du Louvre?"},
]
TOOLS = [
    {"type": "function", "function": {
        "name": name, "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    }} for name in ("lookup", "clock")
]


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def battery():
    def call(cid, name, city):
        return {"id": cid, "type": "function", "function": {"name": name, "arguments": {"city": city}}}

    user = {"role": "user", "content": "Check the cities."}
    first = call("z", "lookup", "Paris")
    a = {"role": "tool", "tool_call_id": "z", "content": "Paris: sunny"}
    b = {"role": "tool", "tool_call_id": "a", "content": "Tokyo: cloudy"}
    single = [user, {"role": "assistant", "content": "", "tool_calls": [first]}, a]
    histories = {"one": single}
    for label, name in (("same", "lookup"), ("different", "clock")):
        calls = [first, call("a", name, "Tokyo")]  # Intentionally opposite lexical ID order.
        prefix = [user, {"role": "assistant", "content": "", "tool_calls": calls}]
        second = b if label == "same" else dict(b, content="Tokyo: 09:00")
        histories[label + "/forward"] = [*prefix, a, second]
        histories[label + "/reversed"] = [*prefix, second, a]
    prefix = histories["same/forward"][:2]
    histories["unresolved"] = [*prefix, dict(b, tool_call_id="unknown"), a]
    histories["missing"] = [*prefix, {"role": "tool", "content": b["content"]}, a]
    for mode in ("absent", "present", "drop", "literal"):
        old = dict(single[1])
        if mode == "literal":
            old["content"] = "<think>Check Paris first.</think>"
        elif mode != "absent":
            old["reasoning_content"] = " Check Paris first. "
        current = dict(histories["different/forward"][1], reasoning_content="Check both.")
        histories["history/" + mode] = [
            user, old, a, {"role": "assistant", "content": "Paris is sunny."},
            {"role": "user", "content": "Check again and add Tokyo time."},
            current, *histories["different/reversed"][2:],
        ]
    for name, messages in histories.items():
        # History without fresh declarations isolates later differences in the prompt.
        req = {"messages": messages, "reasoning_effort": "high",
               "chat_template_kwargs": {"preserve_thinking": name != "history/drop"}}
        yield name, req
        yield "tools/" + name, dict(req, tools=TOOLS)


def ordered_messages(messages):
    call_ids = []
    for is_tool, group in groupby(messages, key=lambda m: m["role"] == "tool"):
        if not is_tool:
            for message in group:
                if message["role"] == "assistant":
                    call_ids = [str(c["id"]) for c in message.get("tool_calls", []) if c.get("id") is not None]
                yield message
            continue
        results = list(group)
        if all(m.get("tool_call_id") is not None and str(m["tool_call_id"]) in call_ids for m in results):
            results.sort(key=lambda m: call_ids.index(str(m["tool_call_id"])))
        yield from results


def official_segments(req, *, tagged=False):
    """Independent reference. Only protocol segments allow special tokens."""
    effort = req["reasoning_effort"]
    messages = list(ordered_messages(req["messages"]))
    preserve = req.get("chat_template_kwargs", {}).get("preserve_thinking", True)
    last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
    yield "<|im_start|>system\n", True
    yield f"Reasoning effort is set to {effort}.", False
    if req.get("tools"):
        yield "\n\n", True
        yield ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"), True
        for tool in req["tools"]:
            yield json.dumps(tool, ensure_ascii=False), False
            yield "\n", True
        yield "</tools>\n\nIf you choose to call a function, use exactly this format:\n", True
        yield "<tool_call>\n", True
        yield ("<function={function-name}>\n<parameter={parameter-name}>\n"
               "{parameter-value}\n</parameter>\n</function>\n"), False
        yield "</tool_call>", True
    yield "<|im_end|>\n", True
    for i, m in enumerate(messages):
        role = "system" if m["role"] == "developer" else m["role"]
        yield f"<|im_start|>{role}\n", True
        content = m.get("content") or ""
        if role == "assistant":
            yield "<think>", True
            reasoning = (m.get("reasoning_content", m.get("reasoning")) or "").strip()
            if reasoning and (preserve or i >= last_user):
                yield reasoning, False
            yield "</think>", True
            if content.strip():
                yield content.strip(), False
            for call in m.get("tool_calls", []):
                fn = call["function"]
                yield "<tool_call>\n", True
                body = f"<function={fn['name']}>\n"
                for key, value in fn["arguments"].items():
                    arg = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                    body += f"<parameter={key}>\n{arg}\n</parameter>\n"
                yield body + "</function>\n", False
                yield "</tool_call>", True
            yield "<|im_end|>", True
            yield "\n", True
        elif role == "tool":
            if tagged:
                yield "<tool_response>", True
            yield content, False
            if tagged:
                yield "</tool_response>", True
            yield "\n<|im_end|>\n", True
        else:
            yield content, False
            yield "<|im_end|>\n", True
    yield "<|im_start|>assistant\n", True
    yield "<think>", True
    if effort == "off":
        yield "</think>", True


def arcane_render(req, alias, template):
    tools = server.ToolPrompt(server.detect_tool_dialect(template), template)
    messages = tools.prepare(req, req["messages"], arch=ARCH, native=False)
    effort = server._resolve_reasoning_effort(req)
    segments, stops, thinking = server.format_chat_segments(
        ARCH, messages, alias, enable_thinking=effort != "off", reasoning_effort=effort,
        preserve_thinking=server._resolve_preserve_thinking(req))
    return tools.segments(segments), stops, thinking


class ByteTokenizer:
    def encode(self, text, parse_special=True):
        if not parse_special:
            return list(text.encode())
        ids = []
        for part in SPECIAL_RE.split(text):
            ids.extend([SPECIAL[part]] if part in SPECIAL else part.encode())
        return ids

    def piece_bytes(self, tid):
        return b""  # No output is generated by the in-memory HTTP worker.


class LocalTokenizer:
    """Batch distinct E/E0 inputs in one bounded CPU helper process per artifact."""
    def __init__(self, model, segments):
        candidates = (Path(__file__).resolve().parents[1] / "build/arcane_tokenizer",
                      Path.home() / ".local/bin/arcane_tokenizer")
        binary = next((p for p in candidates if p.is_file() and os.access(p, os.X_OK)), None)
        if not binary:
            raise FileNotFoundError(f"--local-models requires arcane_tokenizer in {candidates}")
        keys = sorted({k for k in (set(segments) | {(s, True) for s in SPECIAL}) if k[0]})
        wire = "".join(("E " if special else "E0 ") + text.encode().hex() + "\n" for text, special in keys)
        output = subprocess.check_output([binary, model], input=wire + "Q\n", text=True, timeout=30)
        rows = output.splitlines()
        if len(rows) != len(keys) + 2 or rows[0] != "@@READY tokenizer" or rows[-1] != "@@BYE":
            raise ValueError(f"{model}: unexpected arcane_tokenizer response")
        self.ids = {}
        for key, row in zip(keys, rows[1:-1]):
            if row != "@@IDS" and not row.startswith("@@IDS "):
                raise ValueError(f"{model}: invalid encoding for {key!r}: {row!r}")
            self.ids[key] = list(map(int, row.split()[1:]))

    def encode(self, text, parse_special=True):
        return self.ids.get((text, parse_special), []) if text == "" else self.ids[text, parse_special]

    def piece_bytes(self, tid):
        return b""


@dataclass
class Prompt:
    text: str
    ids: list[int]

    def receipt(self):
        return {"prompt_sha256": sha(self.text), "tokens": len(self.ids),
                "token_ids_sha256": sha(json.dumps(self.ids, separators=(",", ":")))}


def first_diff(a, b):
    for i, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def results(text):
    return re.findall(r"<\|im_start\|>tool\n(.*?)\n<\|im_end\|>", text, re.S)


def result_text(body):
    if body.startswith("<tool_response>") and body.endswith("</tool_response>"):
        body = body.removeprefix("<tool_response>").removesuffix("</tool_response>")
        if body.startswith('{"tool_call_id":'):
            return json.loads(body)["content"]
    return body


def diagnose(arcane, official, labels=("arcane", "official")):
    char = first_diff(arcane.text, official.text)
    token = first_diff(arcane.ids, official.ids)
    category = "other"
    if char is None and token is None:
        category = "identical"
    elif char is not None:
        prefix = arcane.text[:char]
        if official.text.startswith("\n\n# Tools\n", char) and "<tools>" in official.text:
            category = "tool_declaration"
        elif prefix.rsplit("<|im_start|>", 1)[-1].startswith("tool\n"):
            # A later reversed run must not change the diagnosis of the first tool turn.
            start = prefix.rfind("<|im_start|>")
            left, right = ([result_text(x) for x in results(p.text[start:])] for p in (arcane, official))
            if left and right:
                if left[0] == right[0]:
                    category = "tool_result_envelope"
                elif sorted(left) == sorted(right):
                    category = "tool_result_order_and_envelope"

    def span(prompt):
        return "" if char is None else prompt.text[max(0, char - 16):char + 80]

    return {"first_diff_char": char, "first_diff_token_idx": token, "category": category,
            labels[0] + "_span": span(arcane), labels[1] + "_span": span(official)}


class Qwen4Parity(unittest.TestCase):
    local_models = False
    verbose = False

    def report(self, **fields):
        if self.verbose:
            print(json.dumps(fields, ensure_ascii=False, separators=(",", ":")))

    def artifacts(self):
        if not self.local_models:
            template = "<|im_start|>system\n<tools></tools><tool_call>\n<function=lookup>"
            return {alias: (None, template, STOP_IDS[0]) for alias in (XE, GGUF)}

        root = Path("/mnt/fast-ai/llm-models")
        xe = root / XE
        gguf = root / GGUF / "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
        config = json.loads((xe / "tokenizer_config.json").read_text())
        generation = json.loads((xe / "generation_config.json").read_text())
        self.assertEqual(config["eos_token"], STOPS[0])
        self.assertEqual(generation["eos_token_id"], STOP_IDS)
        self.assertEqual(server._checkpoint_eot_id(xe), STOP_IDS[1])
        self.assertEqual(hashlib.sha256((xe / "tokenizer.json").read_bytes()).hexdigest(),
                         "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e")
        kv = server._gguf_metadata(gguf, ("general.architecture", "tokenizer.ggml.pre",
                                        "tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"))
        self.assertEqual((kv["general.architecture"], kv["tokenizer.ggml.pre"]), (ARCH, "qwen4"))
        self.assertEqual(kv["tokenizer.ggml.eos_token_id"], STOP_IDS[0])
        self.assertNotIn("tokenizer.ggml.eot_token_id", kv)  # Second stop comes from the formatter.
        xt, gt = (server.read_model_chat_template(path) for path in (xe, gguf))
        # LF-normalized 419177e and the GGUF variant with different generation-mask boundaries.
        self.assertEqual(sha(xt), "fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f")
        self.assertEqual(sha(gt), "50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78")
        return {XE: (xe, xt, generation["eos_token_id"][0]), GGUF: (gguf, gt, kv["tokenizer.ggml.eos_token_id"])}

    def handler(self, alias, template, tok, eos):
        # Exercise the real auto dialect, request routing and final stop list without sockets or inference.
        worker = NativePipe(ARCH)
        worker.eos_id = eos
        worker.generate_with_reason = Mock(return_value=(0, "stop"))
        pool = server.ReplicaPool([server.ReplicaWorker(0, "0", worker, None)])
        http = server.make_http_handler(pool, tok, "mock", alias, ["0"], 0, chat_template=template)
        return http, worker.generate_with_reason

    def check_model(self, alias, artifact, requests, missing, builtin):
        path, template, eos = artifact
        self.assertEqual(server.detect_tool_dialect(template), "chatml_qwen")
        templates = {"model": template, "missing": missing, "builtin": builtin}
        rendered = {(name, source): arcane_render(req, alias, t)
                    for name, req in requests.items() for source, t in templates.items()
                    if source != "missing" or name.startswith("plain/")}
        refs = {name: list(official_segments(req)) for name, req in requests.items()}
        tagged = {name: list(official_segments(req, tagged=True)) for name, req in requests.items()
                  if not name.startswith(("plain/", "tools/"))}
        parts = [s for segs, _, _ in rendered.values() for s in segs]
        parts.extend(s for group in (refs, tagged) for segs in group.values() for s in segs)
        tok = LocalTokenizer(path, parts) if path else ByteTokenizer()
        for marker, tid in SPECIAL.items():
            self.assertEqual(tok.encode(marker), [tid], (alias, marker))
        self.report(model=alias, tokenizer="arcane_tokenizer" if path else "synthetic-bytes",
                    template_sha256=sha(template), eos_id=eos, stops=STOPS, stop_ids=STOP_IDS)

        handlers = {k: self.handler(alias, t, tok, eos) for k, t in templates.items()}
        http, generate = handlers["missing"]
        status, _, body = run(make_request(http, "/v1/chat/completions", requests["tools/one"]))
        self.assertEqual(status, 400, body)
        self.assertIn("no recognized tool dialect", json.loads(body)["error"]["message"])
        generate.assert_not_called()

        def reference(segs):
            return Prompt("".join(s for s, _ in segs), [i for s, flag in segs for i in tok.encode(s, flag)])

        prompts = {}
        for (name, source), (segs, stops, thinking) in rendered.items():
            req = requests[name]
            label = (alias, source, name)
            self.assertEqual(stops, STOPS, label)
            self.assertEqual(thinking, req["reasoning_effort"] != "off", label)
            prompt = Prompt("".join(s for s, _ in segs), server.encode_chat_segments(tok, segs))
            http, generate = handlers[source]
            generate.reset_mock()
            status, _, body = run(make_request(http, "/v1/chat/completions", dict(req, max_tokens=1)))
            self.assertEqual(status, 200, (label, body))
            generate.assert_called_once()
            self.assertEqual(generate.call_args.args[:3], (prompt.ids, 1, STOP_IDS), label)
            if source == "model":
                prompts[name] = (prompt, reference(refs[name]))
            else:
                self.assertEqual(prompt, prompts[name][0], label)
        for name, segments in tagged.items():
            arcane, official = prompts[name]
            control = reference(segments)
            self.assertEqual(results(control.text), [f"<tool_response>{x}</tool_response>"
                                                     for x in results(official.text)], name)
            diff = diagnose(arcane, control, ("arcane", "tagged"))
            self.assertEqual(diff["category"], diagnose(arcane, official)["category"], name)
            self.report(model=alias, tagged_text_control=name, receipt=control.receipt(), **diff)
        return prompts

    def check_cases(self, requests, models):
        receipts = []
        for name, (arcane, official) in models[XE].items():
            for i, prompt in enumerate((arcane, official)):
                peer = models[GGUF][name][i]
                self.assertEqual(prompt, peer, (name, diagnose(prompt, peer, ("XeBit4", "GGUF"))))
            diff = diagnose(arcane, official)
            pair = [arcane.receipt(), official.receipt()]
            receipts.append([name, pair])
            self.report(case=name, matching_models=[XE, GGUF], arcane=pair[0], official=pair[1], **diff)
            if name.startswith("plain/"):
                self.assertEqual(arcane, official, name)
                self.assertEqual(diff["category"], "identical")
                continue
            req = requests[name]
            expected = "tool_result_envelope"
            if "tools" in req:
                expected = "tool_declaration"
            elif name.endswith("/reversed"):
                expected = "tool_result_order_and_envelope"
            self.assertEqual(diff["category"], expected, name)
            self.assertIsNotNone(diff["first_diff_token_idx"], name)
            self.assertIsNotNone(diff["first_diff_char"], name)
            incoming = [m for m in req["messages"] if m["role"] == "tool"]
            envelopes = [json.loads(x.removeprefix("<tool_response>").removesuffix("</tool_response>"))
                         for x in results(arcane.text)]
            self.assertEqual([x["content"] for x in envelopes], [m["content"] for m in incoming], name)
            self.assertEqual([x["tool_call_id"] for x in envelopes], [m.get("tool_call_id") for m in incoming], name)
            expected_results = [m["content"] for m in incoming]
            if name.endswith("/reversed") or "history/" in name:
                expected_results[-2:] = reversed(expected_results[-2:])
            self.assertEqual(results(official.text), expected_results, name)

        return receipts

    def check_order_and_reasoning(self, prompts):
        for prefix in ("", "tools/"):
            for kind in ("same", "different"):
                pair = prefix + kind
                forward, reverse = prompts[pair + "/forward"], prompts[pair + "/reversed"]
                self.assertNotEqual(forward[0].text, reverse[0].text, pair)
                self.assertNotEqual(forward[0].ids, reverse[0].ids, pair)
                self.assertEqual(forward[1], reverse[1], pair)
                labels = ("forward", "reversed")
                self.report(forward_vs_reversed=pair, arcane=diagnose(forward[0], reverse[0], labels),
                            official=diagnose(forward[1], reverse[1], labels))
            history = prefix + "history/"
            self.assertEqual(prompts[history + "absent"], prompts[history + "drop"])
            for prompt in prompts[history + "present"]:
                self.assertIn("<think>Check Paris first.</think>", prompt.text)
            for prompt in prompts[history + "drop"]:
                self.assertNotIn("Check Paris first.", prompt.text)
                self.assertIn("<think>Check both.</think>", prompt.text)
            for literal, absent in zip(prompts[history + "literal"], prompts[history + "absent"]):
                self.assertIn("<think></think><think>Check Paris first.</think>", literal.text)
                for tag in ("<think>", "</think>"):
                    self.assertEqual(literal.ids.count(SPECIAL[tag]), absent.ids.count(SPECIAL[tag]))

    def test_prompt_parity(self):
        self.assertEqual(tuple(server.QWEN4_EFFORTS), EFFORTS)
        with tempfile.TemporaryDirectory() as empty:
            missing = server.read_model_chat_template(empty)
            builtin, source = server.resolve_chat_template(empty, ARCH)
        self.assertEqual(missing, "")
        self.assertEqual(source, "builtin:Qwen4 ChatML")
        self.assertEqual(server.detect_tool_dialect(builtin), "chatml_qwen")

        requests = {f"plain/{e}": {"messages": PLAIN, "reasoning_effort": e} for e in EFFORTS}
        requests.update(battery())
        models = {alias: self.check_model(alias, artifact, requests, missing, builtin)
                  for alias, artifact in self.artifacts().items()}
        receipts = self.check_cases(requests, models)
        self.check_order_and_reasoning(models[XE])

        # Catch shared drift beyond the first mismatch. Before updating, check reference text against
        # both Jinja templates and all E/E0 segments against Qwen's 419177e tiktoken.model + pat_str.
        frozen = ("ce3781ca6b0a601c0218222c00a0276ad3fc3ce2efcbdec3fddf19ae3223ecc9" if self.local_models else
                  "ef0d30f7c180dde8d6d20ac55c780c23cbe25b32b68bb9ed5f0beabc22d0e16a")
        self.assertEqual(sha(json.dumps(receipts, sort_keys=True)), frozen, "frozen prompt/token IDs changed")
        print(f"PASS Qwen4 agent prompt parity gate: cases={len(requests)}, plain_chat_identical={len(EFFORTS)}, "
              f"missing_meta_refusal=HTTP400, agent_battery={len(requests) - len(EFFORTS)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-models", action="store_true", help="use both on-disk tokenizers (CPU only)")
    args, rest = parser.parse_known_args()
    Qwen4Parity.local_models = args.local_models
    Qwen4Parity.verbose = True
    unittest.main(argv=[__file__, *rest])
