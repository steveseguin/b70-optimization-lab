#!/usr/bin/env python3
"""CPU-only conformance and latency tests for the Arcane JSON token mask.

Run with python3 -B arcane/tests/test_json_schema_mask_unit.py. Set CXX to
select a C++20 compiler. The standard suite generates its own 248,320 pieces.
Optionally pass --gguf PATH for an additional Qwen4 tokenizer metadata test.
Shared runners can pass --report-only-latency to print timings without enforcing
wall-clock budgets. The default still enforces the original latency budgets.
"""
import argparse
from decimal import Decimal
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile
import time


# Independent oracle. It never uses the mask to decide validity.
def _kind(x):
    if x is None:
        return "null"
    if isinstance(x, bool):
        return "boolean"
    if isinstance(x, dict):
        return "object"
    if isinstance(x, list):
        return "array"
    if isinstance(x, str):
        return "string"
    return "number"


def _equal(a, b):
    # Python conflates True, 1 and 1.0. JSON Schema only equates the last two.
    if _kind(a) != _kind(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_equal(i, j) for i, j in zip(a, b))
    if _kind(a) == "number":
        return Decimal(str(a)) == Decimal(str(b))
    return a == b


def _matches(s, x):
    if isinstance(s, bool):
        return s
    kind = _kind(x)
    types = s.get("type", kind)
    if isinstance(types, str):
        types = [types]
    if kind not in types:
        if "integer" not in types or kind != "number":
            return False
        d = Decimal(str(x))
        if d != d.to_integral_value():
            return False
    if "const" in s and not _equal(s["const"], x):
        return False
    if "enum" in s and not any(_equal(y, x) for y in s["enum"]):
        return False
    if "anyOf" in s and not any(_matches(i, x) for i in s["anyOf"]):
        return False
    if "oneOf" in s and sum(_matches(i, x) for i in s["oneOf"]) != 1:
        return False
    if kind == "object":
        props = s.get("properties", {})
        if not all(k in x for k in s.get("required", [])):
            return False
        other = s.get("additionalProperties", True)
        return all(_matches(props.get(k, other), v) for k, v in x.items())
    if kind == "array" and "items" in s:
        return all(_matches(s["items"], y) for y in x)
    return True


def _non_json_constant(spelling):
    raise ValueError(spelling)


def _oracle(schema, data):
    try:
        value = json.loads(data.decode("utf-8"), parse_int=Decimal, parse_float=Decimal,
                           parse_constant=_non_json_constant)
    except ValueError:
        return False
    return isinstance(value, dict) if schema is None else _matches(schema, value)


def _compare(driver, schema, data):
    want = _oracle(schema, data)
    assert driver.check(data) == want, ("whole text", schema, data, want)
    return want


_STOPS = 3 << 256
_WS = b" \t\r\n"


def _utf8_census(driver):
    # Python's Unicode scalar encoder supplies every legal edge. Grouping by
    # prefix checks overlongs, invalid lead bytes and the surrogate hole too.
    edges = {}
    for cp in range(0x80, 0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        raw = chr(cp).encode()
        stem = raw[:-1]
        edges[stem] = edges.get(stem, 0) | (1 << raw[-1])
    for length in (3, 2):
        for stem in list(edges):
            if len(stem) == length:
                head = stem[:-1]
                edges[head] = edges.get(head, 0) | (1 << stem[-1])
    driver.configure(None)
    start = b'{"key":"'
    driver.reset()
    assert driver.feed(start)
    first = set(range(32, 128)) | {p[0] for p in edges}
    assert driver.mask() == sum(1 << b for b in first)
    for stem, expected in edges.items():
        driver.reset()
        assert driver.feed(start + stem), ("partial UTF-8", stem)
        actual = driver.mask()
        assert actual == expected, ("UTF-8 continuation", stem, hex(actual ^ expected))
    print(f"UTF-8 census passed for {len(edges):,} nonempty incomplete prefixes and all next bytes")


def _all_encodings(ch):
    # Enumerate the complete finite set of JSON string spellings for one scalar.
    options = {json.dumps(ch, ensure_ascii=False).encode()}
    if ch == "/":
        options.add(b'"\\/"')
    u16 = ch.encode("utf-16-be").hex()
    digits = [sorted({d, d.upper()}) for d in u16]
    for variant in itertools.product(*digits):
        text = "".join(variant)
        groups = "".join("\\u" + text[i:i+4] for i in range(0, len(text), 4))
        options.add(('"' + groups + '"').encode())
    return sorted(options)


def _finite_language(driver):
    # Exact prefix oracle for this schema, including every escape case variant.
    # Whitespace is represented by self-loops outside strings.
    chars = ["/", "☃", "😀", "\t", "\\", '"', " "]
    values = [[c, [b]] for c in chars for b in (True, False)]
    schema = {"type": "array", "oneOf": [{"enum": values}, {"const": ["/", [False]]}]}
    space, done = -1, -2
    root = {}
    words = 0
    for c, (b,) in values:
        if not _matches(schema, [c, [b]]):
            continue
        for spelling in _all_encodings(c):
            node = root
            for atom in (b"[", spelling, b",", b"[", b"true" if b else b"false", b"]", b"]"):
                node[space] = True
                for byte in atom:
                    node = node.setdefault(byte, {})
            node[space] = node[done] = True
            words += 1

    pieces = [b"", b"\x00", b"\r\n", b' [ "', b'\\u', b"u002", b"uD83D\\uDE",
              b'\xf0\x9f', b'\x98\x80"', b'\xe2\x98\x83",', b'\\/",[false]]',
              b'", [ ', b'tru', b'true]]', b'false]', b'alse]]\r', b']]',
              b' ] \n ]\t', b'false]]x', b' ][', b' \t', b'\\"', b'\\',
              b'\\u002F",[false]]', b'\t[,', b'::', b'",[', b' [ "', b'[]']
    ids = driver.configure(schema, pieces)

    def viable(node, piece):
        if not piece:
            return False
        for byte in piece:
            if byte in _WS and space in node:
                continue
            if byte not in node:
                return False
            node = node[byte]
        return True

    count = 0
    pending = [(b"", root)]
    while pending:
        prefix, node = pending.pop()
        bits = _STOPS if done in node else 0
        if space in node:
            bits |= sum(1 << b for b in _WS)
        for b, child in node.items():
            if b >= 0:
                bits |= 1 << b
                pending.append((prefix + bytes([b]), child))
        for token, piece in zip(ids, pieces, strict=True):
            if viable(node, piece):
                bits |= 1 << token
        driver.reset()
        assert driver.feed(prefix), ("finite legal prefix", prefix)
        actual = driver.mask()
        assert actual == bits and bits, ("finite next mask", prefix, hex(actual ^ bits))
        assert driver.accepting() == (done in node), prefix
        count += 1
    print(f"Finite language passed for {words} spellings, {count:,} prefixes and every vocabulary bit")


def _adversarial(driver):
    count = 0
    driver.configure(True)
    for length in range(6):
        for digits in itertools.product(b"01+-.e", repeat=length):
            _compare(driver, True, bytes(digits))
            count += 1

    numbers = [b"1", b"01", b"-.1", b"1.", b"1e", b"-", b"1e+", b"-1.0E+0", b"1e-1",
               b"0e-1111", b"-0.00000", b"0.100e+1", b"100000e-5", b"10e-01", b"-12.5E2",
               b"1e10000", b"-1e-10000", b"1.0000000000000000000000000000000000001",
               b"9007199254740993", b"9007199254740992.0", b"900719925474099300e-2",
               b"0.125e+2", b"12.5000000000000", b"false", b"true", b"null", b'"1"']
    for schema in ({"type": "number"}, {"type": "integer"}, {"const": 0},
                   {"enum": [1, 12.5, 9007199254740993]},
                   {"oneOf": [{"type": "integer"}, {"type": "number"}]}):
        driver.configure(schema)
        for data in numbers:
            _compare(driver, schema, data)
            count += 1

    driver.configure(None)
    for raw in (b'{}', b'\t\n{}\r ', b'{"x":1,"x":2}', b'{"":{}}', b'{"x":1}{}', b'[]',
                b'\xef\xbb\xbf{}', b'\0{}', b'{\v}', b'{\f}', b'{\xc2\xa0}', b'{}true',
                b'{"x":1,}', b'{,"x":"y"}', b'{x:1}', b'{"x"1}', b'{"x":}', b'{"x":{}',
                b"{'k':2}", b'{}#', b'/* */{}', b'{"x":[{},[]]}', b'[{}]', b'null',
                b'{"x":' + b'[' * 256 + b'0' + b']' * 256 + b'}'):
        _compare(driver, None, raw)
        count += 1
    for inner in (b'[0,]', b'[0 0]', b'[,]', b'[[]', b']', b'True', b'falsE', b'nul',
                  b'truex', b'null0', b'NaN', b'Infinity', b'-Infinity', b'+0', b'0x0',
                  b'"\\u0000"', b'"\\v"', b'"\\x00"', b'"\\u1f"', b'"\\u00fg"',
                  b'"\xc0\x80"', b'"\xed\xa0\x80"', b'"\xf0\x90"', b'"\xf4\x90\x80\x80"',
                  b'"\xe0\x9f\x80"', b'"\xf4\x8f\xbf\xbf"', b'"\\uD83D\\uDE00"',
                  b'"\xef\xbb\xbf"', *numbers):
        _compare(driver, None, b'{"k":' + inner + b'}')
        count += 1

    # Every possible cut between two large tokens. Include bad tokens that
    # would complete a value successfully if their last byte were ignored.
    data = (b' \r\n{ "x\\u00e9": [null, true, false, -1.25E+03, 0, 9e-2, {"[]":"'
            + '雪😀'.encode() + b'\\uD83D\\uDE00\\r\\t\\b\\n\\f\\/\\\\\\""}], "": {} }\t')
    assert _oracle(None, data)
    parts = [p for i in range(1, len(data)) for p in (data[:i], data[i:], data[i:] + b"!")]
    ids = driver.configure(None, parts)
    for j in range(0, len(ids), 3):
        a, b, bad = ids[j:j+3]
        driver.reset()
        assert (driver.mask() >> a) & 1 and driver.step(a), parts[j]
        before = driver.mask()
        assert not (before >> bad) & 1 and not driver.step(bad), parts[j+2]
        assert before == driver.mask()
        assert (before >> b) & 1 and driver.step(b) and driver.accepting(), parts[j+1]
        assert driver.mask() & _STOPS == _STOPS
    print(f"Adversarial and bounded syntax checks passed for {count:,} texts and {len(ids)//3} BPE cuts")


def _prefix_cases(driver):
    # A valid prefix must have a completion, including when an exponent can
    # still change a number's value or a later member can break a oneOf tie.
    closed = {"type": "object", "properties": {"x": {"type": "null"}},
              "required": ["x"], "additionalProperties": False}
    cases = [
        (closed,
         [b'{', b'{"', b'{"\\u007', b'{"x":nu', b'{"x":null '],
         [b'{}', b'{"y', b'{"\\u006', b'{"x":false', b'{"x":null,']),
        ({"type": "integer"},
         [b'1.', b'1.25', b'1.25e+', b'100e-2', b'-0e-999'],
         [b'1.25 ', b'1e-1', b'1.25e-', b'0.1e-0', b'100e-3']),
        ({"const": 12.5},
         [b'0.', b'1', b'1250', b'125e-1', b'0.125e+2', b'12.5000e-00'],
         [b'2', b'125e+', b'12e', b'.', b'-', b'12.51', b'1.025']),
        ({"oneOf": [{"type": "integer"}, {"type": "number"}]},
         [b'1', b'1.0', b'1e-', b'10e-2'],
         [b'1 ', b'1e+', b'1e1', b'0e']),
        ({"oneOf": [{"type": "array", "items": {"type": kind}}
                    for kind in ("number", "integer")]},
         [b'[1,', b'[1,2.25]', b'[1.0', b'[1 ', b'[1,2'],
         [b'[]', b'[null', b'[1]', b'[1,2]']),
        ({"type": "object", "required": ["a"], "properties": {"a": {}, "b": {}},
          "additionalProperties": False, "oneOf": [{"required": ["a"]}, {"required": ["b"]}]},
         [b'{"a":1}', b'{"a": [', b'{"a":null'],
         [b'{"b', b'{"a":true,', b'{}']),
        ({"type": "array", "items": False}, [b'[', b'[ ]'], [b'[0', b'[n', b'["']),
    ]
    for schema, good, bad in cases:
        ids = driver.configure(schema, good + bad)
        initial = driver.mask()
        for j, (token, prefix) in enumerate(zip(ids, good + bad, strict=True)):
            expected = j < len(good)
            driver.reset()
            assert bool(initial & (1 << token)) == expected, ("prefix mask", schema, prefix, expected)
            assert driver.step(token) == expected, ("prefix step", schema, prefix, expected)
            if expected:
                assert driver.mask(), ("empty continuation", schema, prefix)
            else:
                assert driver.mask() == initial
                assert not driver.feed(prefix) and driver.mask() == initial
    print(f"Prefix viability and transactional rejection passed for {len(cases)} schemas")


_KEYS = ("", "a", "ab", "b", "\n", "é", "雪", '"\\', "😀")
_LEAVES = (None, False, True, 0, -1, 1, 12.5, -1.25e-7, 9007199254740993,
           "", "x", "xy", "é", "雪😀", "\0\b\v\f\\\"/", "e\u0301")


def _random_value(rng, depth):
    shape = rng.randrange(5) if depth else 0
    if shape == 4:
        return {k: _random_value(rng, depth-1) for k in rng.sample(_KEYS, rng.randrange(4))}
    if shape == 3:
        return [_random_value(rng, depth-1) for _ in range(rng.randrange(4))]
    return rng.choice(_LEAVES)


def _constraint(rng, value):
    """Produce a satisfiable random schema and preserve the given witness."""
    kind = _kind(value)
    s = {"type": kind}
    if isinstance(value, dict):
        s.update(properties={k: _constraint(rng, v) for k, v in value.items()},
                 required=rng.sample(list(value), rng.randrange(len(value)+1)),
                 additionalProperties=rng.choice([True, False]))
    elif isinstance(value, list):
        s["items"] = {"anyOf": [_constraint(rng, v) for v in value]} if value else False
    elif kind == "number" and isinstance(value, int) and rng.randrange(2):
        s["type"] = "integer"
    if rng.randrange(4) == 0:
        s["const"] = value
    other = {"type": "boolean" if kind == "null" else "null"}
    return rng.choice([s, {"oneOf": [s, other]}, {"anyOf": [s, {"type": kind}]}])


def _wire(rng, x):
    return (rng.choice([b" ", b"", b"\t\r"])
            + json.dumps(x, ensure_ascii=rng.choice([True, False]),
                         separators=rng.choice([(",", ":"), (",\n ", ": \t")]),
                         sort_keys=rng.choice([True, False])).encode()
            + rng.choice([b"", b"", b"\n"]))


def _schema_inputs(rng):
    # Fixed cases cover interactions a random generator will rarely visit.
    yield None, [{}, {"x": [True, "☃", {"": None}], "a": [1, 0.25]}]
    yield True, [None, 1, True, {}, [], "é"]
    yield {"enum": [False, 1, 2.5, {"x": 1, "a": [True, "é"]}]}, [
        False, True, 0, 1, 2.5, {"a": [True, "é"], "x": 1}, {"a": [1, "é"], "x": 1}]
    yield {"const": {"😀": [0, True], "a": {}}}, [
        {"a": {}, "😀": [0, True]}, {"😀": [0, 1], "a": {}}, {"😀": [0, True]}]
    yield {"type": "object", "required": ["absent"]}, [
        {"absent": None}, {"b": {}, "absent": 42}, {}, {"a": None}]
    yield {"properties": {"a": False}, "additionalProperties": False}, [
        1, [], {}, {"a": 1}, {"b": 2}]
    yield {"type": "array", "items": {"oneOf": [{"type": "number"}, {"enum": [1, True]}]}}, [
        [], [True], [1], [0.1, True, 2], [0, 1, 2]]
    yield {"type": "object", "oneOf": [{"required": ["a"]}, {"required": ["b"]}]}, [
        {"a": None, "é": True}, {"b": 2}, {"a": 1, "b": 2}, {}, {"é": True}]
    yield {"type": "object", "properties": {"a": {"enum": ["é", "e\u0301"]}},
           "anyOf": [{"required": ["a"]}, {"required": ["b"]}]}, [
        {"a": "é"}, {"b": True, "a": "e\u0301"}, {"b": True, "a": "e"}, {}, {"b": []}]
    yield {"type": "array", "items": {"type": "object", "properties": {
        "k": {"anyOf": [{"const": "ok"}, {"type": "integer"}]},
        "a": {"type": "array", "items": {"type": "null"}}},
        "required": ["k"], "additionalProperties": False}}, [
        [{"k": "ok"}, {"a": [None], "k": -1}], [{"k": 0.5}], [{"a": []}], [{"k": "ok", "": 0}]]
    for _ in range(96):
        witness = _random_value(rng, 3)
        yield _constraint(rng, witness), [witness]


def _random_bpe(driver):
    seed = 0xB70C0DE
    rng = random.Random(seed)
    accepted = rejected = steps = paths = schemas = 0
    for schema, fixed in _schema_inputs(rng):
        values = fixed + [_random_value(rng, 3) for _ in range(40)]
        texts = [_wire(rng, v) for v in values]
        # Mutate bytes inside JSON syntax and strings. Avoid changing escaped
        # surrogate halves or creating ambiguous duplicate keys.
        for text in texts[:12]:
            cut = rng.randrange(len(text))
            texts.extend([text[:cut], text[:cut] + b"\x00" + text[cut:], text + rng.randbytes(2)])
        valid = [text for text in texts if _oracle(schema, text)]
        assert valid, ("generator lost witness", schema, fixed)
        routes = []
        pieces = [b"", b"{}", b"{"*5, b'"', b"42", b"\x00", b"\xf5", b"}!", b'":']
        pieces += [rng.randbytes(rng.randint(1, 8)) for _ in range(20)]
        for _ in range(10):
            data = rng.choice(valid)
            pos, route = 0, []
            while pos < len(data):
                piece = data[pos:pos+rng.choice([1, 1, 2, 3, 4, 6, 12, 30])]
                pos += len(piece)
                route.append(len(pieces))
                pieces.append(piece)
            routes.append(route)
        ids = driver.configure(schema, pieces)
        schemas += 1
        for data in texts:
            if _compare(driver, schema, data):
                accepted += 1
            else:
                rejected += 1
        for route in routes:
            driver.reset()
            prefix = b""
            for part in route:
                mask = driver.mask()
                assert mask and not (mask >> 258) & 1
                assert (mask & _STOPS) == (_STOPS if _oracle(schema, prefix) else 0), (
                    "early or missing stop", schema, prefix)
                token = ids[part]
                assert (mask >> token) & 1 and driver.step(token), (
                    "lost valid transition", seed, schema, prefix, pieces[part])
                prefix += pieces[part]
                steps += 1
            assert driver.accepting() and driver.mask() & _STOPS == _STOPS, (schema, prefix)
            paths += 1
    print(f"BPE fuzz seed {seed:#x} passed for {schemas} configurations, "
          f"{accepted:,} accepted and {rejected:,} rejected texts, {paths:,} paths and {steps:,} steps")


INCLUDE = Path(__file__).resolve().parents[1] / "include"

CPP = r'''
#include "kernels/sampling/json_schema_mask.hpp"
#define B70_SHARED_HOST_ONLY
#include "kernels/sampling/xe2_sampler.hpp"
#ifdef ARCANE_GGUF
#include "tokenizer.hpp"
#endif
#include <cassert>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <source_location>
#include <sstream>
#include <thread>
#include <type_traits>

using namespace b70::json_schema;
using namespace std;
static string decode(const string& x) {
    if (x == "-") return {};
    assert(x.size() % 2 == 0);
    string s;
    for (size_t i = 0; i < x.size(); i += 2) {
        int a = detail::hex(x[i]), b = detail::hex(x[i+1]);
        assert(a >= 0 && b >= 0);
        s += char(16 * a + b);
    }
    return s;
}
static vector<string> singletons() {
    vector<string> v;
    for (int i = 0; i < 256; ++i) v.emplace_back(1, char(i));
    v.emplace_back("<|eos|>");
    v.emplace_back("<|eot|>");
    v.emplace_back();
    return v;
}
static void serve() {
    unique_ptr<Engine> e;
    string line;
    while (getline(cin, line)) {
        istringstream in(line);
        char cmd = 0;
        string x;
        in >> cmd >> x;
        try {
            if (cmd == 's' || cmd == 'r') {
                auto spec = cmd == 's' ? Schema::compile(decode(x)) : Schema::request(decode(x));
                auto pieces = singletons();
                while (in >> x) pieces.push_back(decode(x));
                e = make_unique<Engine>(Vocabulary(std::move(pieces), 256, 257), std::move(spec));
                cout << 1;
            } else if (cmd == 'm') {
                auto& row = e->allowed_mask();
                cout << hex << setfill('0');
                for (auto it = row.rbegin(); it != row.rend(); ++it) cout << setw(8) << *it;
                cout << dec;
            } else if (cmd == 'a') cout << e->accepting();
            else if (cmd == 't') cout << e->step(uint32_t(stoul(x)));
            else if (cmd == 'f') cout << e->feed(decode(x));
            else if (cmd == 'c') cout << e->check(decode(x));
            else if (cmd == 'z') { e->reset(); cout << 1; }
            else if (cmd == 'q') return;
            else throw logic_error("unknown test command");
        } catch (const invalid_argument& error) {
            cout << "!" << error.what();
        }
        cout << endl;
    }
}
'''

class Driver:
    def __init__(self, executable):
        self.p = subprocess.Popen([executable, "serve"], cwd=executable.parent, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1)
        self.calls = 0

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.write("q\n")
        self.p.stdin.close()
        self.p.stdout.close()
        if self.p.wait(timeout=10):
            raise RuntimeError(f"C++ driver exit {self.p.returncode}")

    def call(self, line):
        self.calls += 1
        self.p.stdin.write(line + "\n")
        reply = self.p.stdout.readline().strip()
        if reply.startswith("!"):
            raise ValueError(reply[1:])
        if not reply:
            raise RuntimeError(f"driver exited on {line[:140]!r}")
        return reply

    def raw(self, data, extras=(), request=False):
        extras = list(extras)
        response = self.call(" ".join(["r" if request else "s", data.hex() or "-"]
                                      + [x.hex() or "-" for x in extras]))
        assert response == "1"
        return range(259, 259 + len(extras))

    def configure(self, schema, extras=()):
        data = {"response_format": {"type": "json_object"}} if schema is None else schema
        return self.raw(json.dumps(data).encode(), extras, request=schema is None)

    def reset(self):
        assert self.call("z") == "1"

    def mask(self):
        return int(self.call("m"), 16)

    def accepting(self):
        return self.call("a") == "1"

    def step(self, token):
        return self.call(f"t {token}") == "1"

    def feed(self, data):
        return self.call("f " + (data.hex() or "-")) == "1"

    def check(self, data):
        return self.call("c " + (data.hex() or "-")) == "1"


def build(directory, gguf):
    path = Path(directory) / "json_schema_mask"
    command = [os.environ.get("CXX", "g++"), "-std=c++20", "-O2", "-pthread",
               "-Wall", "-Wextra", "-Werror", "-I", str(INCLUDE)]
    if gguf:
        command += ["-DARCANE_GGUF", "-isystem", str(INCLUDE / "runtime"),
                    "-isystem", str(INCLUDE / "loaders")]
    command += ["-x", "c++", "-", "-o", str(path)]
    subprocess.run(command, env=dict(os.environ, TMPDIR=directory), cwd=directory,
                   input=CPP + NATIVE, text=True, check=True, timeout=180)
    return path


NATIVE = r'''
static void sampler_check(const Mask& row, uint32_t n) {
    assert(row.size() == (n + 31) / 32);
    if (n % 32) assert(!(row.back() >> (n % 32)));
    assert(row.size() == b70::sampler::mask_words(n));
    vector<float> logits(n, 1.f);
    for (uint32_t i = 0; i < n;) {
        uint32_t length = min(n-i, uint32_t(83));
        b70::sampler::apply_allowed_mask_cpu(logits.data()+i, length, i, row.data(), 0, n);
        i += length;
    }
    for (uint32_t i = 0; i < n; ++i) {
        bool set = allows(row, i);
        assert(set == b70::sampler::mask_allows(row.data(), 0, n, i));
        assert(logits[i] == (set ? 1.f : -numeric_limits<float>::infinity()));
    }
    assert(!b70::sampler::mask_allows(row.data(), 0, n, n));
}
template<typename F> static void rejects(F test, source_location loc = source_location::current()) {
    try { test(); } catch (const invalid_argument&) { return; }
    throw logic_error("expected invalid_argument at C++ line " + to_string(loc.line()));
}
static void verify_rank_mask_slices() {
    using namespace b70::sampler;
    size_t checked = 0;
    for (uint32_t bits : {31u,32u,33u,521u,248320u,248321u}) {
        for (unsigned fill : {0u,1u,2u}) {
            vector<uint32_t> row(mask_words(bits));
            for (uint32_t i=0; i<row.size(); ++i)
                row[i] = fill == 0 ? 0u : fill == 1 ? ~0u : (0x9e3779b9u * (i+1));
            for (uint32_t tp : {1u,2u,4u}) {
                size_t uploaded = 0;
                for (uint32_t r=0; r<tp; ++r) {
                    const uint32_t off = bits*r/tp, end = bits*(r+1)/tp;
                    const uint32_t local = end - off + (r+1 == tp ? 5 : 0);
                    const auto slice = single_row_mask_slice(row, bits, off, local);
                    assert(!slice.words.empty());
                    assert(slice.words.data() == row.data() + slice.base/32);
                    uploaded += slice.words.size_bytes();
                    for (uint32_t i=0; i<local; ++i) {
                        assert(mask_allows(slice.words.data(), slice.base, slice.bits, off+i)
                            == mask_allows(row.data(), 0, bits, off+i));
                        ++checked;
                    }
                }
                if (bits == 248320) assert(uploaded == 31040);
            }
            assert(single_row_mask_slice(row, bits, bits, 10).words.empty());
            assert(single_row_mask_slice(row, bits, 0, 0).words.empty());
            assert(single_row_mask_slice({}, bits, 0, 1).words.empty());
        }
    }
    cout << "Rank-local masked IDs checked: " << checked << endl;
}
static void unit() {
    verify_rank_mask_slices();
    auto v = singletons();
    v[256] = "literal";
    v[257] = "}";
    for (int i = 259; i <= 321; ++i) v.emplace_back(i % 3 == 0 ? "{}" : "{");
    v[319] = "{}";
    v[320] = "{}";
    const auto s = Schema::json_object();
    for (int n : {287, 288, 289, 320, 321, 322}) {
        Vocabulary vocab(vector<string>(v.begin(), v.begin()+n), 256, 257);
        Engine e(vocab, s, 2);
        for (const char* fragment : {"", "{", "\"key\":", "\"literal", "\"}", " "}) {
            assert(e.feed(fragment));
            auto mask = e.allowed_mask();
            sampler_check(mask, n);
            for (int id = 0; id < n; ++id) assert(allows(mask, id) == Engine(e).step(id));
            assert(!e.step(n) && !e.step(UINT32_MAX));
            assert(e.cached() <= 2);
            assert(e.allowed_mask() == mask);
        }
        assert(e.accepting());
        assert(!e.step(258) && !e.step('x') && !e.step(319));
        assert(e.step(257));
        assert(e.stopped() && e.accepting() && !e.feed(" ") && !e.step(256));
        bool caught = false;
        try { (void)e.allowed_mask(); } catch (const logic_error&) { caught = true; }
        assert(caught);
        e.reset();
        assert(!e.stopped() && e.step(256) == false && e.step(259) && e.step('}') && e.step(256));
    }
    // 256 is an ordinary string token, 257 can close an object, 258 is
    // empty, 319 is a complete object. Exercise all three classification
    // paths with different stop sets on the very same base.
    const auto base = VocabBase::from_pieces(v);
    const int32_t n = int32_t(v.size());
    auto request = [&](vector<int32_t> stops) {
        return Engine(Vocabulary::from_base(base, n, std::move(stops), 256, 257), s);
    };
    Engine custom = request({319, 258, 319});
    Engine defaults = request({});
    assert(!allows(custom.allowed_mask(), 319) && !custom.step(319));
    assert(allows(defaults.allowed_mask(), 319));
    assert(custom.step('{') && allows(custom.allowed_mask(), 257));
    assert(custom.step(257) && custom.accepting() && !custom.stopped());
    const auto& mask = custom.allowed_mask();
    for (int id = 256; id < n; ++id)
        assert(allows(mask, id) == (id == 258 || id == 319));
    assert(!custom.step(257) && !custom.step(256) && custom.step(258) && custom.stopped());
    custom.reset();
    assert(custom.feed("{\"k\":\"") && allows(custom.allowed_mask(), 256));
    assert(custom.step(256) && custom.feed("\"}") && custom.step(319) && custom.stopped());

    assert(defaults.step('{') && !allows(defaults.allowed_mask(), 257) && !defaults.step(257));
    assert(defaults.feed("\"k\":\"") && !allows(defaults.allowed_mask(), 256));
    assert(!defaults.step(256) && defaults.feed("\"}"));
    for (int id = 256; id < n; ++id)
        assert(allows(defaults.allowed_mask(), id) == (id == 256 || id == 257));
    Engine branch = defaults;
    assert(branch.step(256) && branch.stopped() && !defaults.stopped());
    assert(defaults.step(257) && defaults.stopped());

    Engine same(Vocabulary::from_base(base, n, {}, 257, 257), s);
    assert(same.feed("{}") && same.step(257));
    Engine eot_only(Vocabulary::from_base(base, n, {}, -1, 257), s);
    assert(eot_only.feed("{}") && eot_only.step(257));
    Engine override_ids(Vocabulary::from_base(base, n, {258}, n, n + 7), s);
    assert(override_ids.feed("{}") && override_ids.step(258));

    rejects([&]{ (void)request({-1}); });
    rejects([&]{ (void)request({258, n}); });
    rejects([&]{ (void)request({']'}); });
    rejects([&]{ (void)request({0xb0}); });
    rejects([&]{ Vocabulary::from_base({}, n, {257}); });
    rejects([&]{ Vocabulary::from_base(base, -1, {257}); });
    rejects([&]{ Vocabulary::from_base(base, n-1, {257}); });
    rejects([&]{ Vocabulary::from_base(base, n, {}, -1, -1); });
    rejects([&]{ Vocabulary::from_base(base, n, {}, 256, n); });
    rejects([&]{ auto sparse = v; sparse[0xb0].clear(); VocabBase::from_pieces(std::move(sparse)); });
    rejects([&]{ Engine bad(Vocabulary::from_base(base, n, {256}), s, 0); });

    // A stop can consume a required byte only while another ID still covers it.
    auto alias = request({'}', '}'});
    assert(alias.step('{') && !alias.step('}') && alias.step(257));
    assert(alias.step('}') && alias.stopped());
    rejects([&]{ (void)request({'}', 257}); });

    Engine padded(Vocabulary::from_base(base, 357, {356}), s);
    assert(padded.feed("{\"k\":\""));
    for (int i = n; i < 357; ++i) {
        assert(!allows(padded.allowed_mask(), i) && !padded.step(i));
    }
    const auto before = padded.misses();
    for (int i = 0; i < 1024; ++i)
        assert(padded.step('a') && allows(padded.allowed_mask(), 'a'));
    assert(padded.misses() == before);
    assert(padded.feed("\"}") && !padded.step(355));
    sampler_check(padded.allowed_mask(), 357);
    assert(allows(padded.allowed_mask(), 356) && padded.step(356) && padded.stopped());

    // No shared mutable stop flags or mask state between concurrent sequences.
    vector<jthread> workers;
    for (int i = 0; i < 4; ++i) {
        workers.emplace_back([&, i] {
            for (int j = 0; j < 32; ++j) {
                const int id = 259 + i * 10 + j % 7;
                auto e = request({id});
                assert(!allows(e.allowed_mask(), id) && !e.step(id));
                assert(e.feed("{}"));
                for (int k = 256; k < n; ++k) assert(allows(e.allowed_mask(), k) == (k == id));
                assert(e.step(id) && e.stopped());
            }
        });
    }
    workers.clear();
    cout << "Stop overrides, byte aliases, concurrent requests, cache eviction, padding, "
            "rollback and Arcane host sampler on unaligned shards passed" << endl;
}

using Clock = chrono::steady_clock;
static double micros(Clock::time_point start) {
    return chrono::duration<double, micro>(Clock::now()-start).count();
}

static constexpr int n_vocab = 248320;
struct SyntheticTokenizer {
    vector<string> prefix = singletons();
    mutable int32_t calls = 0;
    int32_t vocab_size() const { return n_vocab; }
    string piece_bytes(int32_t i, bool skip) const {
        assert(!skip && i == calls);
        ++calls;
        if (i < int32_t(prefix.size())) return prefix[i];
        string s = to_string(i);
        switch (i % 32) {
        case 0: return "\"name\":\"" + s;
        case 1: return " " + s;
        case 2: return "x\\u00" + s;
        case 3: return "😀" + s;
        case 4: return "\"," + s;
        default: return "word" + s;
        }
    }
};

static void derivation(const shared_ptr<const VocabBase>& base, bool enforce_latency) {
    constexpr int iterations = 10000;
    uint64_t checksum = 0;
    auto t = Clock::now();
    for (int i = 0; i < iterations; ++i) {
        const int id = 259 + (i * 7919) % (n_vocab - 259);
        const auto v = Vocabulary::from_base(base, n_vocab + (i % 64), {id, 258, id}, 256, 257);
        checksum += v.words();
    }
    const double mean = micros(t) / iterations;
    cout << fixed << setprecision(3) << iterations << " Vocabulary derivations, mean "
         << mean << " us per request, checksum " << checksum << endl;
    if (enforce_latency) assert(mean < 100.0);
    assert(checksum >= uint64_t(iterations) * 7760);

    for (int id : {259, 65536, n_vocab - 1}) {
        auto v = Vocabulary::from_base(base, n_vocab, {id}, 256, 257);
        Engine e(v, Schema::compile(R"({"type":"string"})"));
        assert(e.step('"') && !allows(e.allowed_mask(), id) && !e.step(id));
        assert(allows(e.allowed_mask(), 256) && allows(e.allowed_mask(), 257));
        assert(e.step('"') && e.accepting());
        const auto& row = e.allowed_mask();
        assert(!allows(row, 256) && !allows(row, 257) && allows(row, id));
        assert(e.step(id) && e.stopped());
    }
}

static void timing(const Vocabulary& vocab, const Schema& schema, string_view label,
                   const vector<vector<int32_t>>& paths, int32_t stop, bool enforce_latency) {
    Engine e(vocab, schema);
    assert(vocab.size() == n_vocab && vocab.words() == 7760);
    vector<double> times;
    double with_copy = 0;
    Mask copy(vocab.words());
    uint64_t sink = 0;
    auto decode = [&](const auto& ids, bool measure) {
        e.reset();
        for (auto id : ids) {
            auto t = Clock::now();
            auto& row = e.allowed_mask();
            // Time the returned mask and also report the cost with a
            // separate 31,040-byte copy into a sampler staging buffer.
            double mask_us = micros(t);
            copy = row;
            if (measure) {
                with_copy += micros(t);
                times.push_back(mask_us);
            }
            assert(allows(copy, id) && e.step(id));
            sink += copy[(sink + id) % copy.size()];
        }
        assert(e.stopped() && e.accepting());
    };
    auto first = Clock::now();
    decode(paths.front(), false);
    double cold = micros(first) / paths.front().size();
    const size_t cold_misses = e.misses();
    for (size_t i = 1; i < 32; ++i) decode(paths[i], false);
    size_t hits = e.hits(), misses = e.misses();
    auto start = Clock::now();
    for (size_t i = 32; i < paths.size(); ++i) decode(paths[i], true);
    double step = micros(start) / times.size();
    sort(times.begin(), times.end());
    auto pct = [&](size_t n) { return times[times.size()*n/100]; };
    double mean = accumulate(times.begin(), times.end(), 0.) / times.size();
    cout << fixed << setprecision(3) << label << ", " << vocab.size() << " ids, "
         << paths.front().size() << " first-doc tokens, " << cold_misses
         << " misses, first-doc mean incl step " << cold << " us\n"
         << "  steady " << times.size() << " allowed_mask calls, mean " << mean
         << " us, p50 " << pct(50) << ", p95 " << pct(95) << ", p99 " << pct(99)
         << ", mean with host copy " << with_copy/times.size()
         << " us, with copy and step " << step << " us, hits " << e.hits()-hits << ", misses "
         << e.misses()-misses << ", checksum " << sink << endl;
    if (enforce_latency) assert(mean < 1.0 && with_copy / times.size() < 1.0);
    assert(e.hits()-hits + e.misses()-misses == times.size());
    e.reset();
    assert(!allows(e.allowed_mask(), stop));
    sampler_check(e.allowed_mask(), vocab.size());
}
template<class Encode> static void bench(const Vocabulary& v, int32_t stop,
                                         bool enforce_latency, Encode encode) {
    auto s = Schema::compile(R"({
        "type":"object","additionalProperties":false,
        "required":["name","ok","ids","note"],
        "properties":{"name":{"type":"string"},"ok":{"type":"boolean"},
           "ids":{"type":"array","items":{"type":"integer"}},
           "note":{"anyOf":[{"enum":["done","later"]},{"type":"null"}]}}
    })");
    vector<vector<int32_t>> paths;
    for (int i = 0; i < 1056; ++i) {
        string doc = "{\"name\":\"Record " + to_string(i) + " ☃ 😀 says \\\"hi\\\"\",\"ok\":"
            + (i % 2 ? "false" : "true") + ",\"ids\":[" + to_string(i)
            + ",-12,0,345],\"note\":" + (i % 3 == 0 ? "null" : i % 3 == 1 ? "\"later\"" : "\"done\"") + "}";
        paths.push_back(encode(doc));
        paths.back().push_back(stop);
    }
    timing(v, Schema::json_object(), "json_object", paths, stop, enforce_latency);
    timing(v, s, "json_schema", paths, stop, enforce_latency);
}

static void benchmark([[maybe_unused]] const char* file, bool enforce_latency) {
    cout << "Latency budgets: " << (enforce_latency ? "enforced" : "report only") << endl;
#ifdef ARCANE_GGUF
    if (file) {
        auto tok = b70::GGUFTokenizer::from_gguf(file);
        const auto t = Clock::now();
        auto base = VocabBase::from_arcane(tok);
        auto v = Vocabulary::from_base(base, n_vocab, tok.default_stop_ids(), tok.eos_id, tok.eot_id);
        assert(tok.vocab_size() == n_vocab);
        cout << "Arcane Qwen4 GGUF raw piece table, EOS " << tok.eos_id << ", EOT " << tok.eot_id
             << ", table build " << micros(t)/1000 << " ms" << endl;
        bench(v, tok.eos_id, enforce_latency, [&](const string& doc) {
            auto ids = tok.encode(doc, false, false);
            string raw;
            for (int id : ids) raw += tok.piece_bytes(id, false);
            assert(raw == doc);
            return ids;
        });
        return;
    }
#endif
    SyntheticTokenizer tok;
    const auto t = Clock::now();
    auto base = VocabBase::from_arcane(tok);
    static_assert(is_same_v<decltype(base), shared_ptr<const VocabBase>>);
    assert(tok.calls == n_vocab && base->size() == n_vocab);
    cout << "One synthetic VocabBase build, " << tok.calls << " pieces, "
         << micros(t)/1000 << " ms" << endl;
    derivation(base, enforce_latency);
    bench(Vocabulary::from_base(base, n_vocab, {}, 256, 257), 256, enforce_latency,
          [](const string& doc) {
        vector<int32_t> ids;
        for (unsigned char c : doc) ids.push_back(c);
        return ids;
    });
    assert(tok.calls == n_vocab); // no rescans, including schema compilation
}
int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    if (argc > 1 && string_view(argv[1]) == "serve") serve();
    else if (argc > 1 && (string_view(argv[1]) == "benchmark" || string_view(argv[1]) == "benchmark-report"))
        benchmark(argc > 2 ? argv[2] : nullptr, string_view(argv[1]) == "benchmark");
    else unit();
}
'''


def _formats(driver):
    for obj in ({"format": "json"}, "json", {"type": "json_object"},
                {"model": "x", "response_format": {"type": "json_object"}}):
        driver.raw(json.dumps(obj).encode(), request=True)
        assert driver.check(b'{"any":[-0, 1e2, "ok", false]}')
        assert not driver.check(b'[]')
    s = {"type": "integer"}
    for obj in ({"format": s}, {"response_format": {"type": "json_schema",
                 "json_schema": {"strict": True, "name": "id", "schema": s}}}):
        driver.raw(json.dumps(obj).encode(), request=True)
        assert driver.check(b"123.00") and not driver.check(b"1.2")
    for invalid in (b'{"type":"xml"}', b'{"type":"json_schema"}', b'{"format":"xml"}',
                    b'{"format":"json","response_format":{"type":"json_object"}}'):
        try:
            driver.raw(invalid, request=True)
        except ValueError:
            continue
        raise AssertionError(invalid)
    invalid_schemas = [
        b"", b"nul", b"null", b"[]", b'{"type":"object",}', b"t", b"false", b"true junk",
        b'{"type":"\\x00"}', b'{"type":"\x00"}', b'{"type":"\xc1\xbf"}',
        b'{"type":["number","number"]}', b'{"type":[]}', b'{"type":[["null"]]}',
        b'{"type":"number","type":"null"}', b'{"type":"bool"}', b'{"type":42}',
        b'{"enum":[]}', b'{"const":01}', b'{"const":-0.}', b'{"const":1e-}',
        b'{"oneOf":[]}', b'{"oneOf":[{},{}]}', b'{"anyOf":[false]}', b'{"const":"abc',
        b'{"type":"integer","enum":[0.5,"1",true]}', b'{"type":"array","const":{}}',
        b'{"required":["a","a"]}', b'{"required":[1]}', b'{"properties":[]}',
        b'{"properties":{"x":{"type":"bad"}}}', b'{"items":[]}', b'{"pattern":"x"}',
        b'{"type":"object","required":["x"],"additionalProperties":false}',
        b'{"type":"object","required":["x"],"properties":{"x":false}}',
        b'{"type":"array","oneOf":[{"items":true},{"items":true}]}',
        b'{"oneOf":[{"const":{"x":1}},{"const":{"x":1.0}}]}',
        b'{"oneOf":[{"const":[1,2,3]},{"const":[1.0,2.00,30e-1]}]}',
        b'{"type":"array","items":false,"oneOf":[true,{"const":[]}]}',
        b'{"oneOf":[{"enum":[1,2]},{"enum":[1,2]}]}',
        b'{"additionalProperties":{}}', b'{"$ref":"x"}',
    ]
    for invalid in invalid_schemas:
        try:
            driver.raw(invalid)
        except ValueError:
            continue
        raise AssertionError(("should fail at setup", invalid))

    for names in (["integer", "number"], ["number", "integer"]):
        schema = {"type": names}
        driver.configure(schema)
        for data in (b"1", b"1.5", b"true", b"null"):
            _compare(driver, schema, data)
    driver.configure({"properties": {"ab": True}})
    assert driver.check(b'{"a":1,"a":2}') and driver.check(b'{"x":1,"x":2}')
    driver.raw(b'{"type":["null","integer"]}')
    assert driver.check(b"null") and driver.check(b"1.0") and not driver.check(b"true")
    driver.raw(b'{"const":1e999999999999999999999999999999999}')
    assert driver.check(b"0.1e1000000000000000000000000000000000")
    assert not driver.check(b"1e1000000000000000000000000000000000")
    driver.raw(b'{"const":-12e-1000000000000000000000000000000000}')
    assert driver.check(b"-1.2e-999999999999999999999999999999999")
    driver.raw(br'{"const":"\ud800"}')
    assert driver.check(br'"\uD800"') and not driver.check(b'"\xed\xa0\x80"')
    driver.configure({"type": "object", "properties": {"a": True}})
    assert not driver.check(br'{"a":1,"\u0061":2}')
    driver.configure(None)
    assert driver.check(b'{"x":' + b'[' * 4096 + b'{}' + b']' * 4096 + b'}')
    print(f"Format handling, {len(invalid_schemas)} invalid/unsatisfiable schemas, "
          "large exponents and deep iterative parsing passed")


def _mask_walks(driver):
    # No reference output or forced valid route. Sample from the returned
    # bitset, then take a terminating continuation using only exposed bits.
    rng = random.Random(0x5EEDB70)
    finite = {"type": "object", "properties": {
        "what": {"enum": ["yes", "😎", "no", "\t"]},
        "data": {"enum": [[], [None, True], ["z", {}], {"n": False}]},
        "flag": {"type": "boolean"}}, "required": ["what"], "additionalProperties": False}
    schemas = [None, True, finite, {"type": "array", "items": {"type": "integer"}},
               {"type": "array", "oneOf": [{"items": {"type": "boolean"}}, {"const": []}]},
               {"oneOf": [{"const": {"x": True}}, {"const": {"x": False}}, {"const": None}]}]
    extras = [b'{"', b'{"what":"', b'{"data":', b'{"x":', b'":', b'":[]', b'":[', b'":{',
              b'{"what":"yes"}', b'"}', b'":[]}', b'{"what":', b'true', b'false', b'null',
              b'true,', b'false]', b'[]', b'][', b'\xff', b'\x00', b'1.', b'-5e', b'0E-',
              b'\t ', b'0,', b'42]', b'1.5e2', b'1e9999999', b'\\u', br'\"', b'\xe2\x98',
              b'\xf0\x9f', b'\x98\x80', b'\x8e"', b'\r\n', b'", "', b'{}', b'}}', b']]}']
    extras += [rng.randbytes(rng.randint(1, 9)) for _ in range(100)]
    pieces = [bytes([i]) for i in range(256)] + [b""] * 3 + extras
    steps = merged = completed = 0
    for schema in schemas:
        driver.configure(schema, extras)
        for _ in range(110):
            driver.reset()
            data = b""
            budget = rng.randrange(1, 29)
            for j in range(512):
                mask = driver.mask()
                assert mask > 0 and mask.bit_length() <= len(pieces), (schema, data)
                assert not mask & (1 << 258)
                assert mask & _STOPS == (_STOPS if _oracle(schema, data) else 0), (schema, data)
                if mask & _STOPS and (j >= budget or rng.randrange(2)):
                    stop = rng.choice((256, 257))
                    assert driver.step(stop) and driver.accepting() and not driver.step(stop)
                    assert _oracle(schema, data)
                    completed += 1
                    break
                if j < budget:
                    candidates = [i for i, x in enumerate(pieces) if x and mask & (1 << i)]
                    merged_tokens = [i for i in candidates if i >= 259]
                    token = rng.choice(merged_tokens if merged_tokens and rng.randrange(2) else candidates)
                else:
                    # Close before opening another object, complete numbers
                    # with a large digit and prefer literal letters to escapes.
                    priority = b'}]":e9ntf,0abcdefghijklmnopqrstuvwxyz[{\\'
                    if not mask & (1 << 9):  # no structural whitespace, may be inside a string
                        priority = b'"' + priority
                    token = next((b for b in priority if mask & (1 << b)), None)
                    if token is None:
                        token = next(b for b in range(256) if mask & (1 << b) and b not in _WS)
                assert driver.step(token), (schema, data, token)
                data += pieces[token]
                merged += len(pieces[token]) > 1
                steps += 1
            else:
                raise AssertionError(("could not complete sampled prefix", schema, data))
    print(f"Mask-driven walks passed, {completed:,} valid stops, {steps:,} steps, "
          f"{merged:,} merged tokens, no empty masks")


def _overlaps(driver):
    # Exhaust all small objects, ordered key permutations, and short arrays
    # in a fixed universe. In particular a single item may need to disprove
    # several nested universal constraints at once.
    objects = []
    for length in range(4):
        for keys in itertools.permutations("abc", length):
            for values in itertools.product((None, True, 0, 1), repeat=length):
                objects.append(dict(zip(keys, values)))
    arrays = [list(a) for n in range(5)
              for a in itertools.product((True, False, 1, None, "n"), repeat=n)]
    obj = [
        {"required": ["a"], "properties": {"b": {"const": True}}},
        {"required": ["b"], "properties": {"a": {"enum": [None, 1]}}},
        {"properties": {"a": True, "c": True}, "additionalProperties": False},
        {"const": {"a": 1, "b": True}},
    ]
    arr = [
        {"items": {"type": "boolean"}}, {"items": {"enum": [1, None, True]}},
        {"enum": [[True], [1, True], [False, None], []]}, {"items": {"const": 1}},
    ]
    n = 0
    for kind, clauses, values in (("object", obj, objects), ("array", arr, arrays)):
        for variant in [{"oneOf": clauses}, {"oneOf": [True, {"oneOf": clauses}]},
                        {"oneOf": [True, {"anyOf": clauses}]},
                        {"anyOf": [{"oneOf": clauses[:2]}, {"oneOf": clauses[1:]}]}]:
            schema = dict(variant, type=kind)
            driver.configure(schema)
            for value in values:
                _compare(driver, schema, json.dumps(value, separators=(",", ":")).encode())
                n += 1
    print(f"Overlapping oneOf/anyOf passed for {n:,} exhaustive small containers")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so Python assertions are active")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, help="additional 248,320-token Qwen4 GGUF fixture")
    parser.add_argument("--report-only-latency", action="store_true",
                        help="report timings without asserting CPU latency budgets; keep correctness checks")
    args = parser.parse_args()
    gguf = args.gguf.resolve(strict=True) if args.gguf else None
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="json-mask-") as directory:
        exe = build(directory, gguf)
        subprocess.run([exe], cwd=directory, check=True, timeout=60)
        suites = (_formats, _overlaps, _mask_walks, _adversarial, _prefix_cases,
                  _finite_language, _random_bpe, _utf8_census)
        driver = Driver(exe)
        try:
            for suite in suites:
                suite(driver)
        finally:
            driver.close()
        print(f"All {len(suites)} oracle suites passed, {driver.calls:,} driver calls", flush=True)
        benchmark_mode = "benchmark-report" if args.report_only_latency else "benchmark"
        subprocess.run([exe, benchmark_mode], cwd=directory, check=True, timeout=180)
        if gguf:
            subprocess.run([exe, benchmark_mode, gguf], cwd=directory, check=True, timeout=180)
    print(f"PASS in {time.monotonic() - start:.2f}s, temporary build removed")


if __name__ == "__main__":
    main()
