#!/usr/bin/env python3
"""Offline unit tests for arcane/benchmarks/bench_code_swarm.py."""

from __future__ import annotations

import json
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent
SERVE_DIR = REPO_ROOT / "arcane" / "serve"

for p in (str(BENCH_DIR), str(SERVE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import bench_code_swarm as bcs  # noqa: E402
import universal_server as us  # noqa: E402


class _MockSwarmHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    lock = threading.Lock()
    counter = 0
    fail_shared_prime = False

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:
        if self.path == "/health":
            with type(self).lock:
                cnt = type(self).counter
            body = json.dumps({
                "status": "ready",
                "model": "mock-model",
                "arch": "qwen4exp",
                "mode": "balanced",
                "kv": "q8_0",
                "max_context": 16384,
                "slots": 8,
                "replicas": 2,
                "ready_replicas": 2,
                "replica_status": [
                    {
                        "index": 0,
                        "requests_total": cnt // 2,
                        "tokens_generated": (cnt // 2) * 4,
                        "wide_steps": cnt,
                        "wide_chunk_steps": cnt,
                        "wide_mtp_tokens": cnt * 2,
                        "max_batch_seen": 4,
                    },
                    {
                        "index": 1,
                        "requests_total": cnt - (cnt // 2),
                        "tokens_generated": (cnt - (cnt // 2)) * 4,
                        "wide_steps": cnt,
                        "wide_chunk_steps": cnt,
                        "wide_mtp_tokens": cnt * 2,
                        "max_batch_seen": 4,
                    },
                ],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        user_msg = req["messages"][-1]["content"]
        is_shared = user_msg.startswith("Shared repository context bundle")
        if is_shared and req.get("max_tokens") == 16 and type(self).fail_shared_prime:
            self.send_error(503, "Prime unavailable")
            return
        with type(self).lock:
            idx = type(self).counter
            type(self).counter += 1
        rep = str(idx % 2)
        prompt_toks = 2000
        cached_toks = 1600 if is_shared else 0
        comp_toks = 4

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("X-Arcane-Replica", rep)
        self.send_header("Connection", "close")
        self.end_headers()

        time.sleep(0.015)
        for j in range(comp_toks):
            ev = {
                "id": f"chatcmpl-mock-{idx}",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": req.get("model", "mock-model"),
                "choices": [{"index": 0, "delta": {"content": f"t{j} "}, "finish_reason": None}],
            }
            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
            self.wfile.flush()
            if j < comp_toks - 1:
                time.sleep(0.008)

        end_ev = {
            "id": f"chatcmpl-mock-{idx}",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": req.get("model", "mock-model"),
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "total_tokens": prompt_toks + comp_toks,
                "prompt_tokens_details": {"cached_tokens": cached_toks},
            },
        }
        self.wfile.write(f"data: {json.dumps(end_ev)}\n\ndata: [DONE]\n\n".encode("utf-8"))
        self.wfile.flush()


class TestBenchCodeSwarm(unittest.TestCase):
    def test_prompt_builder_independent_and_shared(self) -> None:
        corpus = bcs._synthetic_source_chunks()
        indep = bcs.build_prompt_messages(workload="independent", count=4, prompt_tokens=2048, corpus=corpus, seed=7)
        shared = bcs.build_prompt_messages(workload="shared_prefix", count=4, prompt_tokens=2048, corpus=corpus, seed=7)
        self.assertEqual(len(indep), 4)
        self.assertEqual(len(shared), 4)

        # Independent prompts must have distinct opening lines.
        indep_heads = {m[1]["content"][:100] for m in indep}
        self.assertEqual(len(indep_heads), 4)

        # Shared-prefix prompts must share a large exact prefix and differ in suffix.
        common_len = 0
        s0 = shared[0][1]["content"]
        for i in range(len(s0)):
            if all(i < len(m[1]["content"]) and m[1]["content"][i] == s0[i] for m in shared[1:]):
                common_len += 1
            else:
                break
        self.assertGreater(common_len, int(len(s0) * 0.70))
        self.assertEqual(len({m[1]["content"] for m in shared}), 4)

        # Target length should track ~3.0 chars/token within a reasonable band.
        for msg in indep + shared:
            chars = len(msg[0]["content"]) + len(msg[1]["content"])
            self.assertGreater(chars, 4800)
            self.assertLess(chars, 7500)

    def test_preset_server_cmds_pass_universal_server_validators(self) -> None:
        parser = us.build_arg_parser()
        cases = [
            ("qwen4-xebit4", "6x1", 1, "lossless"),
            ("qwen4-xebit4", "6x1", 8, "balanced"),
            ("qwen4-xebit4", "6x1", 16, "speed"),
            ("qwen4-xebit4", "3x2", 8, "balanced"),
            ("qwen4-q4kxl", "6x1", 8, "lossless"),
            ("qwen4-q4kxl", "3x2", 8, "balanced"),
            ("inkling2", "6x1", 1, "lossless"),
            ("inkling2", "6x1", 8, "balanced"),
            ("inkling2", "6x1", 16, "lossless"),
            ("inkling2", "6x1", 32, "balanced"),
            ("deepseek41-iq2", "1x6", 1, "lossless"),
            ("deepseek41-iq2", "1x6", 1, "balanced"),
            ("deepseek41-iq2", "1x6", 8, "lossless"),
            ("deepseek41-iq2", "1x6", 8, "balanced"),
            ("deepseek41-iq2", "1x6", 16, "balanced"),
            ("deepseek41-q3kxl", "1x6", 1, "balanced"),
        ]
        for preset, topo, slots, mode in cases:
            with self.subTest(preset=preset, topo=topo, slots=slots, mode=mode):
                cmd, cards = bcs.build_server_cmd(
                    preset=preset,
                    topology=topo,
                    slots=slots,
                    mode=mode,
                    port=9999,
                )
                self.assertTrue(cards)
                # Strip python -B server_script prefix
                args = parser.parse_args(cmd[3:])
                groups = us.parse_replica_card_groups(
                    card=args.card, cards=args.cards, replicas=args.replicas, replica_cards=args.replica_cards
                )
                us.validate_dflash_args(args.dflash, args.dflash_spec, args.mtp, args.slots, args.mtp_weights)
                us.validate_inkling_args(args.draft, args.vision, args.dflash, args.dflash_spec, args.mtp, args.slots)
                us.validate_lookup_args(args.lookup, args.slots, args.dflash, args.draft, args.mtp)
                if bcs.MODEL_PRESETS[preset]["arch"] == "deepseek41":
                    us.validate_deepseek41_args(
                        groups, args.slots, args.dflash, args.mtp, args.lookup,
                        args.draft, args.dflash_spec, xeh=args.xeh, prefill_borrow=args.prefill_borrow,
                    )
                self.assertEqual(args.max_in_flight, 256)
        cmd_none, _ = bcs.build_server_cmd(
            preset="qwen4-xebit4", topology="6x1", slots=1, mode="lossless", drafter="none", port=9999,
        )
        self.assertIn("--mtp", cmd_none)
        self.assertEqual(cmd_none[cmd_none.index("--mtp") + 1], "0")
        cmd_ds_wide, _ = bcs.build_server_cmd(
            preset="deepseek41-iq2", topology="1x6", slots=8, mode="balanced", port=9999,
        )
        self.assertNotIn("--draft", cmd_ds_wide)
        self.assertNotIn("--spec", cmd_ds_wide)
        cmd_ds_s32, _ = bcs.build_server_cmd(
            preset="deepseek41-iq2", topology="1x6", slots=32, mode="balanced", port=9999,
        )
        self.assertEqual(cmd_ds_s32[cmd_ds_s32.index("--slots") + 1], "32")
        with self.assertRaises(ValueError):
            bcs.build_server_cmd(preset="deepseek41-iq2", topology="1x6", slots=33, mode="balanced")
        with self.assertRaises(ValueError):
            bcs.build_server_cmd(
                preset="deepseek41-iq2", topology="1x6", slots=8, mode="balanced", drafter="dspark",
            )
        with self.assertRaises(ValueError):
            bcs.build_server_cmd(preset="deepseek41-iq2", topology="1x6", slots=1, mode="balanced", kv="q8_0")
        self.assertEqual(
            bcs.parse_env_overrides(["B70_HOST_CACHE_MB=128", "B70_PLE_CACHE_ROWS=32768"]),
            {"B70_HOST_CACHE_MB": "128", "B70_PLE_CACHE_ROWS": "32768"},
        )
        with self.assertRaises(ValueError):
            bcs.parse_env_overrides(["MISSING_EQUALS"])
        with self.assertRaises(ValueError):
            bcs.parse_env_overrides(["=empty_key"])

    def test_replica_timing_distinguishes_equal_counts_from_completion_tail(self) -> None:
        def result(idx, replica, start, first, end, ok=True):
            return bcs.RequestResult(idx=idx, ok=ok, start_t=start, first_tok_t=first,
                                     end_t=end, ttft_ms=(first-start)*1000 if first is not None else None,
                                     itl_ms=[], e2e_ms=(end-start)*1000, prompt_tokens=100 if ok else 0,
                                     completion_tokens=4 if ok else 0, cached_tokens=50 if ok else 0,
                                     replica=replica, finish_reason="length" if ok else "",
                                     error="" if ok else "no header")
        rows = [result(3, "1", 11, 12, 15), result(0, "0", 10, 10.5, 12),
                result(2, "1", 10.5, 13, 17), result(1, "0", 10, 11, 13),
                result(4, "", 10, None, 18, ok=False)]
        cell = bcs.summarize_cell(rows, wall_s=8, concurrency=5, workload="shared_prefix",
                                  prompt_tokens_target=100, max_tokens=4)
        self.assertEqual(cell["replica_request_dist"], {"0": 2, "1": 2})
        stats = cell["replica_timing"]
        self.assertEqual(stats["0"]["last_success_end_offset_ms"], 3000)
        self.assertEqual(stats["1"]["last_success_end_offset_ms"], 7000)
        self.assertEqual(stats["1"]["first_start_offset_ms"], 500)
        self.assertGreater(stats["1"]["e2e_p95_ms"], stats["0"]["e2e_p95_ms"])
        self.assertEqual(stats["0"]["completion_tokens"], 8)
        self.assertEqual(sum(v["prompt_tokens"] for v in stats.values()), cell["prompt_tokens_sum"])
        self.assertEqual(sum(v["cached_tokens"] for v in stats.values()), cell["cached_tokens_sum"])
        self.assertEqual(stats["unknown"]["errors"], 1)
        self.assertEqual(stats["unknown"]["last_end_offset_ms"], 8000)
        self.assertIsNone(stats["unknown"]["last_success_end_offset_ms"])
        self.assertIsNone(stats["unknown"]["ttft_p95_ms"])
        self.assertIsNone(stats["unknown"]["e2e_p95_ms"])
        trace = cell["request_timing"]
        self.assertEqual([r["idx"] for r in trace], [0, 1, 2, 3, 4])
        self.assertEqual(trace[0], {
            "idx": 0, "replica": "0", "ok": True, "prompt_tokens": 100,
            "cached_tokens": 50, "completion_tokens": 4, "finish_reason": "length", "start_offset_ms": 0,
            "first_token_offset_ms": 500, "end_offset_ms": 2000,
        })
        self.assertEqual(trace[2]["replica"], "1")
        self.assertEqual(trace[2]["first_token_offset_ms"], 3000)
        self.assertEqual(trace[4], {
            "idx": 4, "replica": "unknown", "ok": False, "prompt_tokens": 0,
            "cached_tokens": 0, "completion_tokens": 0, "finish_reason": None, "start_offset_ms": 0,
            "first_token_offset_ms": None, "end_offset_ms": 8000,
        })
        for field in ("prompt_tokens", "cached_tokens", "completion_tokens"):
            self.assertEqual(sum(r[field] for r in trace), cell[field + "_sum"])
            for replica in ("0", "1"):
                self.assertEqual(sum(r[field] for r in trace if r["replica"] == replica), stats[replica][field])
        self.assertEqual(bcs.summarize_cell([], wall_s=1, concurrency=1, workload="independent",
                                            prompt_tokens_target=100, max_tokens=4)["request_timing"], [])
        self.assertEqual(bcs.summarize_cell([], wall_s=1, concurrency=1, workload="independent",
                                            prompt_tokens_target=100, max_tokens=4)["replica_timing"], {})

    def test_mock_sse_metrics_and_markdown(self) -> None:
        _MockSwarmHandler.counter = 0
        srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockSwarmHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{port}"
            corpus = bcs._synthetic_source_chunks()
            indep_cell = bcs.run_swarm_cell(
                base_url=url,
                model_name="mock-model",
                workload="independent",
                prompt_tokens=2048,
                max_tokens=4,
                concurrency=4,
                num_requests=4,
                temperature=0.0,
                reasoning_effort="off",
                timeout_s=10.0,
                corpus=corpus,
                card_ids=[],
                seed=0,
                prime_shared=False,
                probe_faults=False,
                probe_vram=False,
            )
            self.assertEqual(indep_cell["requests_ok"], 4)
            self.assertEqual(indep_cell["errors"], 0)
            self.assertEqual(indep_cell["completion_tokens_sum"], 16)
            self.assertEqual(indep_cell["prompt_tokens_sum"], 8000)
            self.assertEqual(indep_cell["prefix_cache_hit_pct"], 0.0)
            self.assertGreater(indep_cell["agg_output_tok_s"], 0.0)
            self.assertGreater(indep_cell["agg_prefill_tok_s"], 0.0)
            self.assertGreater(indep_cell["tasks_per_min"], 0.0)
            self.assertGreater(indep_cell["ttft_p50_ms"], 5.0)
            self.assertGreaterEqual(indep_cell["ttft_p95_ms"], indep_cell["ttft_p50_ms"])
            self.assertGreater(indep_cell["itl_p50_ms"], 2.0)
            self.assertEqual(indep_cell["replica_request_dist"], {"0": 2, "1": 2})
            self.assertEqual(sum(v["requests_ok"] for v in indep_cell["replica_timing"].values()), 4)
            self.assertEqual(sum(v["completion_tokens"] for v in indep_cell["replica_timing"].values()), 16)
            self.assertEqual(indep_cell["workload_seed"], 0)
            self.assertIsNone(indep_cell["prime_replica"])
            self.assertIsNone(indep_cell["prime_prompt_sha256"])
            prompts = bcs.build_prompt_messages(workload="independent", count=4, prompt_tokens=2048, corpus=corpus, seed=0)
            trace = indep_cell["request_timing"]
            self.assertEqual([r["idx"] for r in trace], list(range(4)))
            self.assertEqual([r["prompt_sha256"] for r in trace], [bcs._prompt_messages_sha256(m) for m in prompts])
            self.assertEqual(len({r["prompt_sha256"] for r in trace}), 4)
            self.assertEqual({r["replica"] for r in trace}, {"0", "1"})
            self.assertNotIn("messages", json.dumps(trace))

            shared_cell = bcs.run_swarm_cell(
                base_url=url,
                model_name="mock-model",
                workload="shared_prefix",
                prompt_tokens=2048,
                max_tokens=4,
                concurrency=4,
                num_requests=4,
                temperature=0.0,
                reasoning_effort="off",
                timeout_s=10.0,
                corpus=corpus,
                card_ids=[],
                seed=1,
                prime_shared=True,
                probe_faults=False,
                probe_vram=False,
            )
            self.assertEqual(shared_cell["requests_ok"], 4)
            self.assertAlmostEqual(shared_cell["prefix_cache_hit_pct"], 80.0, places=1)
            self.assertGreater(shared_cell["prefix_cache_hit_tok_s"], 0.0)
            self.assertIsNotNone(shared_cell["prime_ttft_ms"])
            self.assertIs(shared_cell["prime_ok"], True)
            self.assertEqual(shared_cell["workload_seed"], 1)
            self.assertIn(shared_cell["prime_replica"], ("0", "1"))
            shared_prompts = bcs.build_prompt_messages(workload="shared_prefix", count=5, prompt_tokens=2048, corpus=corpus, seed=1)
            self.assertEqual(shared_cell["prime_prompt_sha256"], bcs._prompt_messages_sha256(shared_prompts[-1]))
            self.assertEqual([r["prompt_sha256"] for r in shared_cell["request_timing"]],
                             [bcs._prompt_messages_sha256(m) for m in shared_prompts[:-1]])
            self.assertTrue(all(r["cached_tokens"] == 1600 for r in shared_cell["request_timing"]))
            self.assertEqual(sum(v["requests_ok"] for v in shared_cell["replica_timing"].values()), 4)
            self.assertIsNone(indep_cell["prime_ok"])
            self.assertGreater(shared_cell["health_delta"]["totals"]["wide_steps"], 0)

            md = bcs.render_markdown_report({
                "meta": {"label": "Mock Test", "model_name": "mock-model", "topology": "2x1", "slots": 8, "mode": "balanced", "kv": "q8_0"},
                "total_new_gpu_faults": 0,
                "cells": [indep_cell, shared_cell],
            })
            self.assertIn("independent", md)
            self.assertIn("shared_prefix", md)
            self.assertIn("80.0%", md)
            self.assertNotIn("prime failed", md)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)


    def test_stream_usage_requires_exact_consistent_counters(self) -> None:
        class UsageHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            usage = None

            def log_message(self, format: str, *args) -> None:
                pass

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                events = [
                    {"choices": [{"delta": {"role": "assistant"}}], "usage": None},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}],
                     "usage": type(self).usage},
                ]
                self.wfile.write(("".join(f"data: {json.dumps(e)}\n\n" for e in events)
                                  + "data: [DONE]\n\n").encode("utf-8"))

        valid = {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}
        cases = [
            ("valid cached", {**valid, "prompt_tokens_details": {"cached_tokens": 5}}, True, (12, 4, 5)),
            ("valid no cache details", valid, True, (12, 4, 0)),
            ("valid zero completion", {"prompt_tokens": 12, "completion_tokens": 0}, True, (12, 0, 0)),
            ("valid zero cache", {**valid, "prompt_tokens_details": {"cached_tokens": 0}}, True, (12, 4, 0)),
            ("missing usage", None, False, None),
            ("empty usage", {}, False, None),
            ("missing completion", {"prompt_tokens": 12}, False, None),
            ("missing prompt", {"completion_tokens": 4}, False, None),
            ("boolean prompt", {**valid, "prompt_tokens": True}, False, None),
            ("string completion", {**valid, "completion_tokens": "4"}, False, None),
            ("fraction completion", {**valid, "completion_tokens": 4.5}, False, None),
            ("negative completion", {"prompt_tokens": 12, "completion_tokens": -1}, False, None),
            ("bad total", {**valid, "total_tokens": 17}, False, None),
            ("bad details", {**valid, "prompt_tokens_details": []}, False, None),
            ("boolean cache", {**valid, "prompt_tokens_details": {"cached_tokens": False}}, False, None),
            ("negative cache", {**valid, "prompt_tokens_details": {"cached_tokens": -1}}, False, None),
            ("overcount cache", {**valid, "prompt_tokens_details": {"cached_tokens": 13}}, False, None),
        ]
        srv = ThreadingHTTPServer(("127.0.0.1", 0), UsageHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            for name, usage, ok, counts in cases:
                with self.subTest(name=name):
                    UsageHandler.usage = usage
                    row = bcs.run_streaming_request(
                        base_url=f"http://127.0.0.1:{srv.server_address[1]}",
                        model_name="mock-model", idx=0,
                        messages=[{"role": "user", "content": "test"}],
                        max_tokens=4, temperature=0.0, reasoning_effort="off", timeout_s=3.0)
                    self.assertEqual(row.ok, ok, row.error)
                    if counts is not None:
                        self.assertEqual((row.prompt_tokens, row.completion_tokens, row.cached_tokens), counts)
                    else:
                        self.assertIn("usage", row.error)
                        cell = bcs.summarize_cell([row], wall_s=1.0, concurrency=1,
                                                  workload="independent", prompt_tokens_target=12, max_tokens=4)
                        self.assertEqual((cell["requests_ok"], cell["errors"], cell["completion_tokens_sum"]),
                                         (0, 1, 0))
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)

    def test_sse_request_receipts_keep_bounded_finish_reason(self) -> None:
        class FinishHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            reason = "stop"
            completion = 1

            def log_message(self, format: str, *args) -> None:
                pass

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                completion = type(self).completion
                events = [
                    {"choices": [{"delta": {"content": "token "}, "finish_reason": None}]}
                    for _ in range(completion)
                ]
                events.append({"choices": [{"delta": {}, "finish_reason": type(self).reason}],
                               "usage": {"prompt_tokens": 12, "completion_tokens": completion,
                                         "total_tokens": 12 + completion}})
                self.wfile.write(("".join(f"data: {json.dumps(e)}\n\n" for e in events)
                                  + "data: [DONE]\n\n").encode("utf-8"))

        arbitrary = "unexpected server string: " + "x" * 4096
        cases = [
            ("stop", 1, True, "stop"),
            ("length", 4, True, "length"),
            ("tool_calls", 2, True, "tool_calls"),
            ("content_filter", 2, True, "content_filter"),
            ("function_call", 2, True, "function_call"),
            ("error", 3, False, "error"),
            (None, 1, False, None),
            ("", 1, False, None),
            (arbitrary, 2, True, "other"),
        ]
        srv = ThreadingHTTPServer(("127.0.0.1", 0), FinishHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            results = []
            for idx, (reason, completion, ok, expected) in enumerate(cases):
                with self.subTest(reason=expected):
                    FinishHandler.reason = reason
                    FinishHandler.completion = completion
                    row = bcs.run_streaming_request(
                        base_url=f"http://127.0.0.1:{srv.server_address[1]}",
                        model_name="mock-model", idx=idx,
                        messages=[{"role": "user", "content": "test"}],
                        max_tokens=4, temperature=0.0, reasoning_effort="off", timeout_s=3.0)
                    results.append(row)
                    self.assertEqual(row.ok, ok, row.error)
                    cell = bcs.summarize_cell([row], wall_s=2.0, concurrency=1,
                                              workload="independent", prompt_tokens_target=12, max_tokens=4)
                    trace = cell["request_timing"][0]
                    self.assertEqual(trace["finish_reason"], expected)
                    self.assertNotIn(arbitrary, json.dumps(trace))
                    self.assertEqual(trace["completion_tokens"], completion if ok else 0)
                    self.assertEqual((cell["requests_ok"], cell["errors"], cell["completion_tokens_sum"]),
                                     (int(ok), int(not ok), completion if ok else 0))
            cell = bcs.summarize_cell(results, wall_s=2.0, concurrency=1,
                                      workload="independent", prompt_tokens_target=12, max_tokens=4)
            self.assertEqual([r["finish_reason"] for r in cell["request_timing"]],
                             [case[3] for case in cases])
            self.assertEqual((cell["requests_ok"], cell["errors"], cell["completion_tokens_sum"],
                              cell["agg_output_tok_s"]), (6, 3, 13, 6.5))
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)

    def test_prompt_fingerprint_stable_and_content_sensitive(self) -> None:
        first = [{"role": "user", "content": "Grüße"}]
        reordered = [{"content": "Grüße", "role": "user"}]
        self.assertEqual(bcs._prompt_messages_sha256(first), bcs._prompt_messages_sha256(reordered))
        self.assertEqual(len(bcs._prompt_messages_sha256(first)), 64)
        self.assertNotEqual(bcs._prompt_messages_sha256(first), bcs._prompt_messages_sha256([{"role": "user", "content": "Grusse"}]))
        self.assertNotEqual(bcs._prompt_messages_sha256(first), bcs._prompt_messages_sha256([{"role": "system", "content": "Grüße"}]))

    def test_failed_prime_is_visible_without_counting_as_measured_request(self) -> None:
        class FailedPrimeHandler(_MockSwarmHandler):
            fail_shared_prime = True

        srv = ThreadingHTTPServer(("127.0.0.1", 0), FailedPrimeHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            kwargs = dict(base_url=f"http://127.0.0.1:{srv.server_address[1]}", model_name="mock-model",
                          workload="shared_prefix", prompt_tokens=2048, max_tokens=4,
                          concurrency=1, num_requests=1, temperature=0.0, reasoning_effort="off",
                          timeout_s=10.0, corpus=bcs._synthetic_source_chunks(), card_ids=[],
                          seed=0, probe_faults=False, probe_vram=False)
            failed = bcs.run_swarm_cell(**kwargs, prime_shared=True)
            self.assertIs(failed["prime_ok"], False)
            self.assertEqual(failed["prime_replica"], "unknown")
            self.assertEqual(len(failed["prime_prompt_sha256"]), 64)
            self.assertEqual([r["idx"] for r in failed["request_timing"]], [0])
            self.assertEqual((failed["requests_ok"], failed["requests_total"], failed["errors"]), (1, 1, 0))
            disabled = bcs.run_swarm_cell(**kwargs, prime_shared=False)
            self.assertIsNone(disabled["prime_ok"])
            old = {k: v for k, v in disabled.items() if k != "prime_ok"}
            md = bcs.render_markdown_report({"cells": [failed, disabled, old]})
            self.assertEqual(md.count("shared_prefix (prime failed)"), 1)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
