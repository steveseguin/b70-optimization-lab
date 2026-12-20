#!/usr/bin/env python3
"""Exercise the lab suite timing and output checks without a worker or a GPU."""
from copy import deepcopy
from unittest import TestCase, main
from unittest.mock import patch
import verify_arcane_lossless_suite as suite
import verify_arcane_lossless_quality as quality


class FakeWorker:
    def __init__(self, count=512):
        self.count, self.arrival_ns, self.cursor = count, 0, 0
        self.fed = "@@FED 3 98 25.0 restored=0 eval=3 restore_ms=0"
        self.prefix = "@@TOK"

    def command(self, cmd, *args, **kwargs):
        if cmd == "R":
            return "@@OK"
        if cmd != "F 1 2 3":
            raise ValueError("unexpected prompt")
        return self.fed

    def send(self, cmd):
        if cmd != "G2 512":
            raise ValueError("wrong generation cap")

    def receive(self, deadline):
        self.cursor += 1
        # Three generated IDs arrive in each read. Token 100 arrives in read 34.
        self.arrival_ns = 100 + 30_000_000 * ((self.cursor + 2) // 3)
        if self.cursor <= self.count:
            return self.prefix + " 98"
        if self.count < 512 and self.cursor == self.count + 1:
            return "@@EOS 101"
        return f"@@DONE {self.count} {max(1, self.arrival_ns // 1_000_000 - 26)}"


def record(worker):
    with patch.object(suite.time, "monotonic_ns", return_value=100):
        row = suite.request(worker, [1, 2, 3])
    row["match"] = True
    return row


class SuiteTests(TestCase):
    def test_burst_arrivals_and_natural_stop(self):
        row = record(FakeWorker())
        self.assertEqual(row["finish_reason"], "length")
        self.assertEqual(row["ttft_ms"], 30)
        self.assertEqual(row["prefill_tok_s"], 120)
        self.assertEqual(row["token_arrival_ns"][:3], [30_000_000] * 3)
        self.assertEqual(row["decode_tok_s"], 100)
        suite.check_observations(row)
        stopped = record(FakeWorker(107))
        self.assertEqual(stopped["finish_reason"], "stop")
        self.assertEqual(stopped["stop_id"], 101)
        self.assertEqual(stopped["output_sha256"], suite.sha_ids([98] * 107 + [101]))
        suite.check_observations(stopped)

    def test_reject_cache_and_invalid_first_id(self):
        for change in ("restored=1", "eval=2", "bad-first"):
            w = FakeWorker(150)
            w.fed = (w.fed.replace("restored=0", change) if "restored" in change else
                     w.fed.replace("eval=3", change) if "eval" in change else w.fed.replace(" 98 ", " 99 "))
            with self.subTest(change=change), self.assertRaises(ValueError):
                record(w)

    def test_immediate_natural_stop_has_no_ttft(self):
        worker = FakeWorker(0)
        worker.fed = worker.fed.replace(" 98 ", " 101 ")
        row = record(worker)
        self.assertEqual(row["completion_tokens"], 0)
        self.assertEqual(row["output_ids"], [101])
        self.assertEqual(row["token_arrival_ns"], [])
        for name in ("ttft_ms", "last_token_ns", "decode_tok_s"):
            self.assertIsNone(row[name])
            with self.subTest(name=name), self.assertRaises(ValueError):
                suite.check_observations(dict(row, **{name: 1}))
        suite.check_observations(row)
        suite.check_observations(dict(row, worker_generation_ms=0.0))
        for fields in ({"stop_id": None}, {"output_ids": []}, {"token_arrival_ns": [1]}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                suite.check_observations(dict(row, **fields))
        policy, prompts = suite.workload()
        rows = [dict(prompt_id=p["id"], prompt_class=p["prompt_class"], **record(FakeWorker())) for p in prompts]
        rows[3].update(row)
        held = suite.summarize(policy, rows, prompts)
        self.assertIsNone(held["decode"])
        self.assertEqual(held["ids"], len(rows) * 512 - 511)
        self.assertEqual(held["ttft_ms"]["count"], len(rows) - 1)
        self.assertEqual(held["request_wall_ms"]["count"], len(rows))

    def test_short_completion_holds_suite(self):
        policy, prompts = suite.workload()
        rows = [dict(prompt_id=p["id"], prompt_class=p["prompt_class"], **record(FakeWorker(200))) for p in prompts]
        self.assertEqual(suite.summarize(policy, rows, prompts)["decode"]["median"], 100)
        rows[-1].update(record(FakeWorker(99)))
        held = suite.summarize(policy, rows, prompts)
        self.assertIsNone(held["decode"])
        self.assertTrue(held["workload_failures"])
        with self.assertRaises(ValueError):
            suite.summarize(policy, rows[:-1], prompts)

    def test_streamed_and_resident_layouts(self):
        config = dict(arch="deepseek41", effort="none", depth=5, ctx=8192,
                      model="target", draft="draft", ple="engram")
        for count in (1, 2, 4, 6):
            report = dict(config, cards=list(range(count)), offload=True)
            suite.check_config(report)
            self.assertIn("--moe-host-gb", suite.flags(report, True))
            self.assertNotIn("--draft", suite.flags(report, False))
            report["offload"] = False
            if count < 6:
                with self.assertRaises(ValueError):
                    suite.check_config(report)
            else:
                suite.check_config(report)
                self.assertNotIn("--moe-host-gb", suite.flags(report, True))
        with self.assertRaises(ValueError):
            suite.check_config(dict(config, cards=[0, 0], offload=True))

    def test_invalid_report(self):
        row = record(FakeWorker())
        for edit in (dict(match=False), dict(decode_tok_s=97), dict(token_arrival_ns=[1] * 100),
                     dict(ttft_ms=17), dict(cached_tokens=1), dict(completion_tokens=511), dict(stop_id=1),
                     dict(output_ids=[98] * 511 + [97]), dict(output_sha256="0" * 64), dict(done_ns=5),
                     dict(worker_generation_ms=5500), dict(worker_generation_ms=float("nan"))):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                suite.check_observations(row | edit)

    def example_report(self):
        policy, prompts = suite.workload()
        inputs = {p["id"]: [1, 2, i] for i, p in enumerate(prompts)}
        rows = [dict(prompt_id=p["id"], prompt_class=p["prompt_class"], **record(FakeWorker()))
                for p in prompts]
        for row in rows:
            row["input_sha256"] = suite.sha_ids(inputs[row["prompt_id"]])
        runs = []
        for arm in suite.ARMS:
            assisted = arm.startswith("assisted")
            ready = ("@@READY arch=muse-glimmer ctx=12288 kv=f16 vocab=202048 eos=101 tp=1 slots=1 tok=1 "
                     "mode=lossless " + ("spec=dflash2 mtp=3" if assisted else "spec=none mtp=0"))
            stats = dict(steps=241, accepted=270, drafted=723, through=[130, 80, 60, 0, 0, 0, 0])
            runs.append(dict(arm=arm, ready=ready, load_s=5., transport="single", rows=deepcopy(rows),
                             memory=dict(load_gib=16., devices=[dict(card=0, pci="0000:03:00.0", resident_kib=None)]),
                             draft_stats=[stats] * 12 if assisted else [], summary=suite.summarize(policy, rows, prompts)))
        report = dict(runs=runs, input_ids=inputs, arch="muse-glimmer", cards=[0], ctx=12288, depth=3,
                      offload=False, ple=None, model="target", draft="draft", new_gpu_faults=0, effort="low",
                      protocol=suite.PROTOCOL, environment=suite.ENV, stops=[101], engine_sha256="1" * 64,
                      suite=suite.SUITE, suite_sha256=suite.sha_file(suite.ROOT / suite.SUITE),
                      harness_sha256=suite.sha_file(suite.ROOT / suite.HARNESS))
        report.update(script_sha256=suite.scripts(), weights={k: dict(sha256="8" * 64, bytes=1024)
                                                             for k in ("target", "draft")}, source_head="f" * 40,
                      framing_sha256=suite.framing_digest(prompts, inputs, report["stops"]))
        for run in runs:
            run.update(log_sha256="0" * 64, args=suite.flags(report, run["arm"].startswith("assisted")))
        return report

    def test_saved_report(self):
        report = self.example_report()
        runs, inputs = report["runs"], report["input_ids"]
        self.assertTrue(suite.audit(report))
        run = runs[1]
        for edit in (dict(ready=run["ready"].replace(" tp=1", " tp=3")), dict(ready=run["ready"] + " tp=1"),
                     dict(arm="serial1"), dict(ready=run["ready"].replace("eos=101", "eos=102")), dict(args=[]),
                     dict(log_sha256="bad"), dict(draft_stats=[]), dict(transport="host"), dict(summary={})):
            changed = [runs[0], run | edit, *runs[2:]]
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                suite.audit(report | dict(runs=changed))
        for edit in (dict(stops=[98]), dict(effort="none"), dict(input_ids={k: [123] for k in inputs}),
                     dict(harness_sha256="1" * 64), dict(weights={}), dict(script_sha256={}),
                     dict(framing_sha256="0" * 64), dict(new_gpu_faults=1), dict(environment={}), dict(depth=2)):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                suite.audit(report | edit)

    def test_draft_counters(self):
        txt = ("[Muse] DFlash-2 steps=2 guessed=6 kept=6 prefix=2,2,2,0,0,0,0\n"
               "[Muse] DFlash-2 steps=1 guessed=0 kept=0 prefix=0,0,0,0,0,0,0\n")
        with self.assertRaises(ValueError):
            suite.steps(txt)
        stats = suite.steps(txt, require_mixed=False)
        self.assertEqual([r["accepted"] for r in stats], [6, 0])
        report = self.example_report()
        run = report["runs"][1]
        run.update(draft_stats=stats, rows=[dict(output_ids=[4]*9), dict(output_ids=[3, 4])])
        with self.assertRaises(ValueError):
            suite.check_dispatch(run, report, True)  # no rejected drafts in this arm
        run["draft_stats"][1]["drafted"] = 1
        suite.check_dispatch(run, report, True)
        run["rows"].insert(1, dict(output_ids=[101], completion_tokens=0, stop_id=101))
        suite.check_dispatch(run, report, True)
        run["draft_stats"][0]["through"] = [3, 2, 1, 0, 0, 0, 0]
        with self.assertRaises(ValueError):
            suite.check_dispatch(run, report, True)
        for bad in ("kept=8", "kept=5"):
            with self.assertRaises(ValueError):
                suite.steps(txt.replace("kept=6", bad), require_mixed=False)

    def test_adaptive_depth_limit(self):
        # The adaptive Glimmer depth starts at 4 and may check up to 6 proposals per step.
        report = self.example_report()
        self.assertEqual(suite.depth_max(report), 3)
        report.update(depth=4, depth_max=6)
        suite.check_config(report)
        for depth, limit in ((4, 5), (4, 7), (3, 6), (5, 7)):
            with self.subTest(depth=depth, limit=limit), self.assertRaises(ValueError):
                suite.check_config(report | dict(depth=depth, depth_max=limit))
        run = report["runs"][1]
        stats = dict(steps=4, accepted=15, drafted=20, through=[4, 4, 3, 2, 1, 1, 0])
        run.update(draft_stats=[stats], rows=[dict(output_ids=[4] * 20)])
        suite.check_dispatch(run, report, True)
        with self.assertRaises(ValueError):
            suite.check_dispatch(run, report | dict(depth=3, depth_max=3), True)
        run["draft_stats"] = [dict(steps=4, accepted=16, drafted=24, through=[4, 4, 3, 2, 1, 1, 1])]
        run["rows"] = [dict(output_ids=[4] * 21)]
        with self.assertRaises(ValueError):
            suite.check_dispatch(run, report, True)

    def test_dspark_short_prefill_control(self):
        # The second assisted P512 measurement has no other requests. It can
        # finish with no proposals, no rejections or no acceptances.
        report = dict(arch="deepseek41", cards=[0], offload=True, depth=5, checks=quality.CHECKS)
        run = dict(arm="assisted2", memory=dict(load_gib=28., devices=[dict(card=0, pci="x", resident_kib=1)]),
                   transport="epn", rows=[dict(test="p512", limit=32, output_ids=[9] * 32)],
                   reads=[dict(buffered=0, fallbacks=0, direct_reads=32, direct_bytes=1 << 20, direct_mib=1.,
                               staged_experts=1)], placement=[dict(streamed=1)], direct_mib=1.)
        for stats in (dict(steps=0, empty=30, accepted=0, drafted=0),
                      dict(steps=11, empty=0, accepted=20, drafted=20),
                      dict(steps=30, empty=0, accepted=0, drafted=30)):
            run["draft_stats"] = [stats]
            suite.check_dispatch(run, report, True)
            with self.assertRaises(ValueError):
                suite.check_dispatch(dict(run, arm="assisted1"), report, True)
        stats = dict(steps=11, empty=2, accepted=18, drafted=21)
        run["draft_stats"] = [stats]
        suite.check_dispatch(run, report, True)
        for bad in [dict(draft_stats=[dict(stats, empty=3)]), dict(draft_stats=[dict(stats, accepted=15)]),
                    dict(placement=[dict(streamed=0)]), dict(reads=[dict(run["reads"][0], direct_bytes=0)]),
                    dict(reads=[dict(run["reads"][0], direct_mib=2.)])]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                suite.check_dispatch(run | bad, report, True)

    def test_placement_and_schema_stops(self):
        base = dict(ZE_AFFINITY_MASK="5", SYCL_DEVICE_FILTER="cpu", ONEAPI_DEVICE_SELECTOR="level_zero:4",
                    B70_VERIFY_CHUNK="2", PATH="toolkit")
        self.assertEqual(suite.worker_env(base), dict(suite.ENV, PATH="toolkit"))
        self.assertEqual(quality.schema_stops("@@READY eot=9", "model", [4]), [4, 9])
        self.assertEqual(quality.schema_stops("@@READY eot=4", "model", [4]), [4])
        with patch.object(suite.server_module(), "_checkpoint_eot_id", return_value=5):
            self.assertEqual(quality.schema_stops("@@READY eos=4", "model", [4]), [4, 5])

    def test_local_memory_regions(self):
        text = ("drm-resident-local0: 1 GiB\ndrm-resident-vram1:\t3 MiB\n"
                "drm-resident-vram2: 1024 B\ndrm-resident-vram3: 17 KiB\n"
                "drm-resident-system: 77 MiB\ndrm-total-vram0: 8 GiB\n")
        self.assertEqual(suite.resident_kib(text), (1 << 20) + 3 * 1024 + 18)
        self.assertIsNone(suite.resident_kib("drm-resident-system: 2 GiB"))
        with self.assertRaises(ValueError):
            suite.resident_kib("drm-resident-vram0: 1 qB")

    def test_quality_report(self):
        report = self.example_report()
        report.update(protocol=quality.NOTE, source_revision=quality.SOURCE, sources=quality.SOURCES,
                      quality_sha256=suite.sha_file(quality.__file__), checks=quality.CHECKS, expected=quality.EXPECTED,
                      schema=None, passed=True)
        for run in report["runs"]:
            run.update(rows=[], draft_stats=[])
            for key, limit in quality.cases(run["arm"]):
                row = record(FakeWorker(8))
                n = {"p512": 512, "needle": 11776}.get(key, 3)
                row.update(test=key, limit=limit, constrained=False, prompt_tokens=n, prefill_tok_s=1000*n/25,
                           prompt_sha256=quality.digest(quality.CHECKS.get(key, key)))
                if key in quality.EXPECTED:
                    answer = '{"days":7,"city":"Oslo"}' if key == "json" else quality.EXPECTED[key]
                    row.update(passed=True, answer=answer, answer_sha256=quality.digest(answer))
                run["rows"].append(row)
                if run["arm"].startswith("assisted"):
                    run["draft_stats"].append(dict(steps=4, accepted=4, drafted=10, through=[3, 1, 0, 0, 0, 0, 0]))
        self.assertTrue(quality.audit(report))
        for row, edit in [(0, dict(prompt_tokens=511)), (2, dict(output_sha256="c" * 64)), (-1, dict(answer="bad")),
                          (8, dict(test="copy")), (-1, dict(passed=False)), (-2, dict(json_complete=True))]:
            changed = deepcopy(report)
            changed["runs"][0]["rows"][row].update(edit)
            with self.assertRaises(ValueError):
                quality.audit(changed)
        report["runs"][0]["rows"][-1].update(passed=False)
        report["passed"] = False
        self.assertFalse(quality.audit(report))
        report["runs"][1]["rows"].pop()
        with self.assertRaises(ValueError):
            quality.audit(report)

    def test_server_frames_user_text_separately(self):
        class Tokenizer:
            def __init__(self):
                self.calls = []
                self.ready = "@@READY eos=17"

            def command(self, cmd, prefix):
                self.calls.append(cmd)
                return "@@CHAT 101,102 11 12" if cmd.startswith("TC ") else "@@IDS 17"

        worker = Tokenizer()
        self.assertEqual(suite.server_input(worker, "muse-glimmer", "One"), ([11, 12], [101, 102]))
        prompt = "literal <｜Assistant｜>"
        _, stops = suite.server_input(worker, "deepseek41", prompt)
        self.assertEqual(stops, [17])
        self.assertEqual([c for c in worker.calls if c.startswith("E0 ")], ["E0 " + prompt.encode().hex()])
        self.assertIn("E " + "<｜Assistant｜></think>".encode().hex(), worker.calls)
        worker.ready = "@@READY eos=11"
        self.assertEqual(suite.server_input(worker, "deepseek41", prompt)[1], [17, 11])
        with patch.object(worker, "command", return_value="@@IDS 5 6"), self.assertRaises(ValueError):
            suite.server_input(worker, "deepseek41", prompt)
        for bad in ["@@READY", "@@READY eos=11 eos=17", "@@READY eos=absent"]:
            with self.assertRaises(ValueError):
                suite.eos_id(bad)

    def test_http_card_options(self):
        from verify_arcane_lossless_http import card_options
        self.assertEqual(dict(card_options("deepseek41", [0])), {"--card": "0", "--cards": "0"})
        self.assertEqual(dict(card_options("muse-glimmer", [0])), {"--card": "0", "--cards": None})
        for arch in ("deepseek41", "muse-glimmer"):
            self.assertEqual(dict(card_options(arch, [3, 1])), {"--card": "3", "--cards": "3,1"})

    def test_http_record(self):
        import verify_arcane_lossless_http as http
        report = self.example_report()
        report.pop("runs")
        report.update(model_name="target", prompt=http.PROMPT, log_sha256="1"*64, tokenizer_sha256="2"*64,
                      verifier_sha256=suite.sha_file(http.__file__),
                      answers=[dict(stream=st, text="42", finish_reason="stop") for st in (False, True)])
        report["health"] = report["after_chat"] = http.expected_health(report)
        http.audit(report)
        for bad in (dict(after_chat=dict(report["health"], tokenizer="native")), dict(answers=[]),
                    dict(weights={}), dict(model="elsewhere.gguf"), dict(draft="target"),
                    dict(model_name="wrong", health=dict(report["health"], model="wrong"),
                         after_chat=dict(report["after_chat"], model="wrong")),
                    dict(tokenizer_sha256=""), dict(health=dict(report["health"], mode="speed"))):
            with self.assertRaises(ValueError):
                http.audit(report | bad)

    def test_http_boundaries(self):
        from verify_arcane_lossless_http import chat_content
        event = b'data: {"choices":[{"delta":{"content":"42"},"finish_reason":null}]}'
        stop = b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}'
        done = b'data: [DONE]'
        self.assertEqual(chat_content([event, stop, done]), "42")
        for invalid in [[event, stop], [event, done], [event, stop, done, event], [event, stop, event, done],
                        [event, stop.replace(b"stop", b"length"), done]]:
            with self.assertRaises(ValueError):
                chat_content(invalid)

    def test_quality_cases(self):
        self.assertTrue(quality.correct("json", '{"days":7,"city":"Oslo"}'))
        for case in ('{"city":"Oslo","days":7.0}', '{"city":"Oslo","days":7,"days":7}',
                     '{"city":"Oslo","days":"7"}', '[["days",7],["city","Oslo"]]', 'bad'):
            self.assertFalse(quality.correct("json", case))
        self.assertFalse(quality.correct("needle", "I think Cedar-7159"))
        self.assertTrue(quality.correct("copy", "Violet-C7-051"))
        text = " to=self<|message|>draft<|end|><|start|>assistant to=user<|message|>391"
        self.assertEqual(quality.visible("muse-glimmer", text), "391")
        self.assertEqual(quality.visible("deepseek41", " 391\n"), "391")
        for n in (512, 7680, 11776):
            text, ids = quality.fit(["word"] * n, n, str.split, n != 512)
            self.assertEqual(len(ids), n)
            self.assertEqual(text.count("Cedar-7159"), int(n != 512))
        # One word worth many tokens can skip the target for every introduction.
        # The excerpt then starts later; it still keeps whole words.
        words = [f"w{i}" for i in range(480)] + ["URL"] + [f"v{i}" for i in range(600)]
        def encode(text):
            return [t for word in text.split() for t in ([word] * 24 if word == "URL" else [word])]
        text, ids = quality.fit(words, 512, encode)
        self.assertEqual(len(ids), 512)
        body = text.split("\n\n")[1].split()
        self.assertIn("URL", body)
        self.assertNotEqual(body[0], "w0")
        # Without a jump, the first introduction and the first word still win.
        plain, _ = quality.fit([f"w{i}" for i in range(600)], 512, str.split)
        self.assertEqual(plain.split("\n\n")[0], "Read the following notes.")
        self.assertEqual(plain.split("\n\n")[1].split()[0], "w0")

    def test_weight_members(self):
        self.assertEqual(suite.weights_for("IQ-00001-of-00004.gguf", "draft", "mx"),
                         ["IQ-00001-of-00004.gguf", "IQ-00002-of-00004.gguf", "IQ-00003-of-00004.gguf", "mx", "draft"])
        with self.assertRaises(ValueError):
            suite.weights_for("IQ-00001-of-00004.gguf", "draft", None)


if __name__ == "__main__":
    main()
