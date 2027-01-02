#!/usr/bin/env python3
"""Issue #209. Exercise the host preflight under GCC sanitizers and the real CLI branches without model TUs."""
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from arcane_include import ARCANE, include_flags
from test_b70_engine_cli_flags import host_source


PROBE = r"""
#define B70_GGUF_METADATA_ONLY
#include "engine.hpp"
int main(int argc, char** argv) {
    if (argc != 3) return 1;
    try {
        auto start = std::chrono::steady_clock::now();
        b70::preflight_qwen4_mtp_override(argv[1], argv[2]);
        auto elapsed = std::chrono::steady_clock::now() - start;
        std::printf("%.3f\n", std::chrono::duration<double, std::milli>(elapsed).count());
    } catch (const std::exception& err) {
        std::fprintf(stderr, "%s\n", err.what());
        return 2;
    }
}
"""


def cli_source():
    # The usual CLI mock substitutes TEST_DETECTED_ARCH and omits tokenization.
    # Restore the full production block, including the early returns, for this test.
    src = (ARCANE / "tools/b70_engine.cpp").read_text()
    cli = host_source()
    enc_pos = src.find("static std::vector<int32_t> encode_raw_prompt(")
    if enc_pos >= 0 and "encode_raw_prompt(" not in cli:
        enc_end = src.index("\n}\n", enc_pos) + 3
        main_pos = cli.index("int main(")
        cli = cli[:main_pos] + src[enc_pos:enc_end] + "\n" + cli[main_pos:]
    start = cli.index('if (const char* ta = std::getenv("TEST_DETECTED_ARCH")')
    dispatch = cli.index("const std::string cards_joined", start)
    end = src.index("std::string cards_joined;", src.index("if (tokenize_only) {"))
    check = src[src.index("std::string detected_arch;"):end]
    return cli[:start] + check + cli[dispatch:cli.index("if (cli_tokens.empty())")] + "\n"


# Shapes in GGUF order. Distinct dimensions catch swapped axes and incorrect defaults.
HF = dict(model_type="qwen4_moe_text", num_hidden_layers=40, mtp_num_hidden_layers=1,
          hidden_size=8, num_attention_heads=3, num_key_value_heads=2, head_dim=4, vocab_size=3,
          num_experts=3, moe_intermediate_size=5, shared_expert_intermediate_size=7,
          hc_count=2, hc_lowrank=3, indexer_n_heads=2, indexer_head_dim=3)
GG = {"block_count": 40, "embedding_length": 8, "attention.head_count": 3,
      "attention.head_count_kv": 2, "attention.key_length": 4, "expert_count": 3,
      "expert_feed_forward_length": 5, "expert_shared_feed_forward_length": 7,
      "hyper_connection.count": 2, "hyper_connection.low_rank": 3,
      "attention.indexer.head_count": 2, "attention.indexer.key_length": 3}

# Canonical name -> (official HF name, shape). The official head mixes split FCs
# and HC mixers with fused QK and routed gate/up projections.
HEAD = {
    "nextn.fc_embedding": ("fc_embedding.weight", (8, 8)),
    "nextn.fc_hidden": ("fc_hidden.weight", (8, 8)),
    "nextn.enorm": ("pre_fc_norm_embedding.weight", (8,)),
    "nextn.hnorm": ("pre_fc_norm_hidden.weight", (16,)),
    "nextn.hc_head_norm": ("hyper_connection_mixer.hc_norm.weight", (16,)),
    "nextn.hc_head_down": ("hyper_connection_mixer.input_mix_weight_down.weight", (16, 3)),
    "nextn.hc_head_up": ("hyper_connection_mixer.input_mix_weight_up.weight", (3, 16)),
    "attn_q": ("layers.0.self_attn.q_proj.weight", (8, 24)),
    "attn_k": ("layers.0.self_attn.k_proj.weight", (8, 8)),
    "attn_v": ("layers.0.self_attn.v_proj.weight", (8, 8)),
    "attn_output": ("layers.0.self_attn.o_proj.weight", (12, 8)),
    "attn_q_norm": ("layers.0.self_attn.q_norm.weight", (4,)),
    "attn_k_norm": ("layers.0.self_attn.k_norm.weight", (4,)),
    "indexer.qk_proj": ("layers.0.self_attn.indexer.index_qk_proj.weight", (8, 9)),
    "indexer.q_norm": ("layers.0.self_attn.indexer.q_layernorm.weight", (3,)),
    "indexer.k_norm": ("layers.0.self_attn.indexer.k_layernorm.weight", (3,)),
    "ffn_gate_inp": ("layers.0.mlp.gate.weight", (8, 3)),
    "ffn_gate_up_exps": ("layers.0.mlp.experts.gate_up_proj", (8, 10, 3)),
    "ffn_down_exps": ("layers.0.mlp.experts.down_proj", (5, 8, 3)),
    "ffn_gate_inp_shexp": ("layers.0.mlp.shared_expert_gate.weight", (8,)),
    "ffn_gate_shexp": ("layers.0.mlp.shared_expert.gate_proj.weight", (8, 7)),
    "ffn_up_shexp": ("layers.0.mlp.shared_expert.up_proj.weight", (8, 7)),
    "ffn_down_shexp": ("layers.0.mlp.shared_expert.down_proj.weight", (7, 8)),
}
for mixer, hf in (("hc_attn", "attn"), ("hc_ffn", "mlp")):
    for suffix, name, shape in (("norm", "hc_norm", (16,)), ("up", "input_mix_weight_up", (3, 16)),
                                ("down", "input_mix_weight_down", (16, 3)), ("inject", "block_inject_weight", (16, 2))):
        HEAD[f"{mixer}_{suffix}"] = (f"layers.0.{hf}_hyper_connection.{name}.weight", shape)

SPLIT = {name: shape for name, (_, shape) in HEAD.items() if name not in ("indexer.qk_proj", "ffn_gate_up_exps")}
SPLIT.update({"indexer.q_proj": (8, 6), "indexer.k_proj": (8, 3),
              "ffn_gate_exps": (8, 5, 3), "ffn_up_exps": (8, 5, 3)})
FUSED = dict(SPLIT)
PAIRS = [
    ("nextn.eh_proj", (16, 8), "nextn.fc_embedding", "nextn.fc_hidden"),
    ("hc_attn_down_inject", (16, 5), "hc_attn_down", "hc_attn_inject"),
    ("hc_ffn_down_inject", (16, 5), "hc_ffn_down", "hc_ffn_inject"),
    ("indexer.qk_proj", (8, 9), "indexer.q_proj", "indexer.k_proj"),
    ("ffn_gate_up_exps", (8, 10, 3), "ffn_gate_exps", "ffn_up_exps"),
    ("ffn_gate_up_shexp", (8, 14), "ffn_gate_shexp", "ffn_up_shexp"),
]
for combined, dims, first, second in PAIRS:
    del FUSED[first], FUSED[second]
    FUSED[combined] = dims


def safetensors(path, tensors):
    header, size = {}, 0
    for name, dims in tensors.items():
        end = size + 2 * math.prod(dims)
        header[name] = dict(dtype="BF16", shape=dims[::-1], data_offsets=[size, end])
        size = end
    data = json.dumps(header).encode()
    data += b" " * (-len(data) % 8)
    path.write_bytes(struct.pack("<Q", len(data)) + data + bytes(size))
    return path


def string(s):
    data = s.encode()
    return struct.pack("<Q", len(data)) + data


def gguf_head(path, shapes, **types):
    data = struct.pack("<4sIQQ", b"GGUF", 3, len(shapes), 0)
    offset = 0
    for name, dims in shapes.items():
        dtype = types.get(name, 0)  # F32 unless overridden
        data += string(f"blk.40.{name}.weight") + struct.pack("<I", len(dims))
        data += struct.pack("<" + "Q" * len(dims) + "IQ", *dims, dtype, offset)
        offset += math.prod(dims) * (2 if dtype in (1, 30) else 4)
        offset += -offset % 32
    path.write_bytes(data + bytes(-len(data) % 32 + offset))
    return path


def gguf_target(path, arch="qwen4exp", tokens=("a", "b", "c"), **changes):
    kv = [("general.architecture", 8, string(arch)),
          ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, len(tokens)) + b"".join(map(string, tokens))),
          ("tokenizer.ggml.scores", 9, struct.pack("<IQfff", 6, 3, 0, 0, 0)),
          ("qwen4exp.rope.freq_base", 6, struct.pack("<f", 10000))]
    for i, (key, value) in enumerate((GG | changes).items()):
        if isinstance(value, list):
            kind, raw = 9, struct.pack("<IQ" + "i" * len(value), 5, len(value), *value)
        else:
            kind, fmt = [(4, "I"), (5, "i"), (10, "Q"), (11, "q")][i % 4]
            raw = struct.pack("<" + fmt, value)
        kv.append(("qwen4exp." + key, kind, raw))
    # No tensor table, payload or sibling shard. A full GGUFFile load must fail.
    path.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 10000, len(kv)) +
                     b"".join(string(k) + struct.pack("<I", t) + v for k, t, v in kv))
    return path


def hf_target(path, **changes):
    path.mkdir(exist_ok=True)
    (path / "config.json").write_text(json.dumps(dict(model_type="qwen4_moe", text_config=HF | changes)))
    (path / "model.safetensors.index.json").write_text("must never be parsed")
    return path


class PreflightTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = cls.root = Path(temp.name)
        cls.probe, cls.cli = root / "preflight", root / "cli"
        compiler = ["g++", "-std=c++20", "-DB70_SHARED_HOST_ONLY", *include_flags(),
                    f"-I{ARCANE / 'src'}", f"-I{ARCANE / 'tools'}", "-x", "c++", "-"]
        subprocess.run([*compiler, "-O2", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                        "-no-pie", "-o", cls.probe], input=PROBE, text=True, check=True)
        subprocess.run([*compiler, "-o", cls.cli], input=cli_source(), text=True, check=True)
        cls.targets = [hf_target(root / "hf"), gguf_target(root / "base-00001-of-00002.gguf")]
        cls.head = gguf_head(root / "fused.gguf", FUSED)
        cls.split = gguf_head(root / "split.gguf", SPLIT, attn_k_norm=1)
        tensors = {"mtp." + name: shape for name, shape in HEAD.values()}
        cls.single = safetensors(root / "single.safetensors", tensors)
        cls.partial = root / "1207"
        cls.partial.mkdir()
        index = {f"model.layers.{i}.weight": f"model-{i:05}-of-00033.safetensors" for i in range(1, 31)}
        for i in range(3):
            shard = f"model-{31+i:05}-of-00033.safetensors"
            subset = dict(list(tensors.items())[i::3])
            safetensors(cls.partial / shard, subset)
            index.update(dict.fromkeys(subset, shard))
        (cls.partial / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=index)))

    def run_host(self, *args, code=0, env=None):
        proc = subprocess.run(args, capture_output=True, text=True, timeout=10, env=env or {})
        self.assertEqual(proc.returncode, code, proc.stderr)
        return proc

    def check(self, target, head, error=None):
        code = 2 if error else 0
        probe = self.run_host(self.probe, target, head, code=code)
        cli = self.run_host(self.cli, "--model", target, "--mtp-weights", head, "--print-dispatch", code=code)
        if error:
            self.assertIn(error, probe.stderr)
            self.assertIn("ERROR: --mtp-weights", cli.stderr)
            self.assertIn(error, cli.stderr)
            self.assertNotIn("DISPATCH", cli.stdout + cli.stderr)
        else:
            self.assertIn("DISPATCH backend=b70-universal arch=qwen4exp ", cli.stdout)
            self.assertIn(f" mtp_weights={head} ", cli.stdout)
            self.assertLess(float(probe.stdout), 50)
            return float(probe.stdout)

    def test_validator_lockstep(self):
        def body(path, name):
            source = (ARCANE / path).read_text().split("void " + name + "(", 1)[1]
            return source.split("\n}", 1)[0]
        self.assertEqual(body("include/loaders/qwen4_mtp_preflight.hpp", "validate_qwen4_mtp_layer_host"),
                         body("src/models/qwen4_tu.cpp", "validate_qwen4_mtp_layer"))
        self.assertIn("validate_qwen4_mtp_layer_host(reader.mtp_override, reader.cfg)",
                      (ARCANE / "src/engine.hpp").read_text())

    def test_compatible_and_timing(self):
        for target in self.targets:
            times = []
            for head in (self.partial, self.single, self.head, self.split):
                with self.subTest(target=target.name, head=head.name):
                    times.append(self.check(target, head))
            print(f"{target.name} preflight ms (partial, single, fused, split): {times}", flush=True)

    def test_target_arrays_and_embedded_mtp(self):
        target = gguf_target(self.root / "arrays.gguf", block_count=41, nextn_predict_layers=1,
                             **{"attention.head_count_kv": [2, 1], "attention.compress_ratios": [0, 4],
                                "attention.recurrent_layers": [1, 0], "expert_feed_forward_length": [5, 8]})
        self.check(target, self.head)
        self.check(hf_target(self.root / "trunk", mtp_num_hidden_layers=0), self.single)

    def test_late_geometry(self):
        # As in GSQ-RCO, layer counts follow the tokenizer. Exercise split length
        # prefixes, empty strings, and a payload larger than the read buffer.
        tokens = ["x" * (i % 29) for i in range(16000)]
        tokens[7000] = "z" * 42000
        target = gguf_target(self.root / "late.gguf", tokens=tokens)
        self.check(target, self.head)

    def test_hf_and_gguf_defaults(self):
        # HF defaults for HC and the indexer. GGUF supplies HC explicitly and
        # leaves the indexer defaults to the layer validator.
        target = hf_target(self.root / "defaults")
        config = dict(HF, model_type="qwen4exp")
        for key in ("hc_count", "hc_lowrank", "indexer_n_heads", "indexer_head_dim"):
            del config[key]
        (target / "config.json").write_text(json.dumps(config))
        shapes = FUSED | {
            "nextn.hnorm": (32,), "nextn.hc_head_norm": (32,), "nextn.hc_head_down": (32, 256),
            "nextn.hc_head_up": (256, 32), "indexer.q_norm": (128,), "indexer.k_norm": (128,),
            "indexer.qk_proj": (8, 640),
        }
        for prefix in ("hc_ffn", "hc_attn"):
            shapes[prefix + "_norm"] = (32,)
            shapes[prefix + "_up"] = (256, 32)
            shapes[prefix + "_down_inject"] = (32, 260)
        head = gguf_head(self.root / "default-head.gguf", shapes)
        self.check(target, head)
        gguf = gguf_target(self.root / "defaults.gguf", **{
            "hyper_connection.count": 4, "hyper_connection.low_rank": 256,
            "attention.indexer.head_count": 0, "attention.indexer.key_length": 0})
        self.check(gguf, head)

    def test_missing_or_empty(self):
        for key in ("attn_q", "nextn.enorm", "ffn_down_shexp"):
            with self.subTest(key=key):
                tensors = {"mtp." + name: shape for k, (name, shape) in HEAD.items() if k != key}
                head = safetensors(self.root / "missing.safetensors", tensors)
                self.check(self.targets[0], head, f"Missing required --mtp-weights tensor: blk.40.{key}.weight")
        self.check(self.targets[1], safetensors(self.root / "empty.safetensors", {}), "no valid Qwen4")

    def test_shapes_and_types(self):
        for shape in ((9, 24), (8, 25), (8, 24, 2), (8, 24, 1, 2)):
            with self.subTest(shape=shape):
                head = gguf_head(self.root / "shape.gguf", dict(FUSED, attn_q=shape))
                self.check(self.targets[1], head, "incompatible dimensions for blk.40.attn_q.weight")
        for key in ("num_experts", "moe_intermediate_size", "shared_expert_intermediate_size"):
            target = hf_target(self.root / "wrong", **{key: 17})
            self.check(target, self.single, "incompatible dimensions")
        self.check(self.targets[0], gguf_head(self.root / "int.gguf", FUSED, attn_k_norm=26),
                   "requires a floating-point vector for blk.40.attn_k_norm.weight")
        self.check(self.targets[1], gguf_head(self.root / "mixed.gguf", SPLIT, ffn_up_exps=1),
                   "routed gate and up expert types must match")

    def test_conflicts(self):
        for combined, _, first, second in PAIRS:
            for key in (first, second):
                with self.subTest(key=key):
                    head = gguf_head(self.root / "conflict.gguf", FUSED | {key: SPLIT[key]})
                    self.check(self.targets[1], head, "both fused and split tensors for " + combined)

    def test_wrong_target(self):
        for layers, mtp in ((39, 0), (41, 0), (40, 1), (42, 2), (2**31 - 1, 0)):
            target = gguf_target(self.root / "layers.gguf", block_count=layers, nextn_predict_layers=mtp)
            self.check(target, self.head, "40 trunk layers")
        self.check(hf_target(self.root / "short", num_hidden_layers=39), self.head, "40 trunk layers")
        for target in (hf_target(self.root / "other", model_type="llama"),
                       gguf_target(self.root / "other.gguf", arch="llama")):
            self.check(target, self.head, "requires qwen4exp (got llama)")
            p = self.run_host(self.cli, "--model", target, "--mtp-weights", self.single, code=2)
            self.assertIn("requires qwen4exp", p.stderr)

    def test_damaged_metadata(self):
        path = self.root / "truncated.gguf"
        path.write_bytes(self.targets[1].read_bytes()[:-1])
        self.check(path, self.single, "GGUF metadata")
        path.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 1) + string("array") +
                         struct.pack("<IIQ", 9, 10, 2**63))
        self.check(path, self.single, "GGUF metadata")
        path.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 1) + string("array") +
                         struct.pack("<IIQQ", 9, 8, 1, 2**64 - 1))
        self.check(path, self.head, "truncated GGUF metadata")

    def test_no_override_and_tokenize_only(self):
        target = gguf_target(self.root / "tokenizer.gguf", arch="llama")
        for base in (*self.targets, target):
            p = self.run_host(self.cli, "--model", base, "--print-dispatch")
            self.assertIn("DISPATCH ", p.stdout)
            self.assertIn(" mtp_weights=none ", p.stdout)
        broken = self.root / "broken.safetensors"
        broken.write_bytes(b"oops")
        for base in (self.targets[1], target):
            args = (self.cli, "--model", base, "--prompt", "abc", "--tokenize-only")
            for head in (self.root / "absent.gguf", broken):
                self.assertEqual(self.run_host(*args, "--mtp-weights", head).stdout, "TOKENS 0,1,2\n")
                self.assertEqual(self.run_host(*args, env={"B70_MTP_WEIGHTS": str(head)}).stdout, "TOKENS 0,1,2\n")

    def test_environment_override_and_flag_syntax(self):
        args = (self.cli, "--model", self.targets[1])
        bad = gguf_head(self.root / "env.gguf", dict(FUSED, attn_q=(8, 25)))
        p = self.run_host(*args, "--print-dispatch", env={"B70_MTP_WEIGHTS": str(bad)}, code=2)
        self.assertIn("ERROR: --mtp-weights has incompatible dimensions for blk.40.attn_q.weight", p.stderr)
        self.assertNotIn("DISPATCH", p.stdout)
        p = self.run_host(*args, "--tokenize-only", "--mtp-weights", code=2)
        self.assertIn("--mtp-weights needs a path", p.stderr)


if __name__ == "__main__":
    unittest.main()
