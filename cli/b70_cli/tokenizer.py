"""Zero-dependency pure-Python GGUF BPE / SentencePiece tokenizer for b70 CLI.

Reads tokenizer.ggml.* metadata directly from GGUF v2/v3 headers (never loads tensor weights).
Supports Qwen4 (qwen4exp), Qwen3.5/3.6/3.8, Qwen2/3, Llama-3 (gpt2 byte-level BPE),
Gemma-4 (gemma4 BPE), and Llama-2 / Phi-3 (SentencePiece score-BPE).
"""
from __future__ import annotations

import codecs
import heapq
import struct
import unicodedata
from pathlib import Path
from typing import Any

from .gguf import GGUF_MAGIC, _SCALAR_FMT, _read_exact, _read_str, _skip_value

TOK_TYPE_NORMAL = 1
TOK_TYPE_UNKNOWN = 2
TOK_TYPE_CONTROL = 3
TOK_TYPE_USER_DEFINED = 4
TOK_TYPE_UNUSED = 5
TOK_TYPE_BYTE = 6


def _build_gpt2_byte_tables() -> tuple[dict[int, str], dict[str, int]]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {chr(c): b for b, c in zip(bs, cs)}
    return b2u, u2b


_GPT2_B2U, _GPT2_U2B = _build_gpt2_byte_tables()


class Utf8StreamDecoder:
    """Incremental UTF-8 streaming decoder that cleanly buffers split multi-byte characters."""

    def __init__(self) -> None:
        self._dec = codecs.getincrementaldecoder("utf-8")("replace")

    def push(self, raw: bytes) -> str:
        if not raw:
            return ""
        return self._dec.decode(raw, final=False)

    def flush(self) -> str:
        return self._dec.decode(b"", final=True)


def _is_letter_or_mark(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return cat[0] in ("L", "M")


def _is_number(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "N"


def _is_ws(ch: str) -> bool:
    return ch.isspace()


def pretokenize_qwen(text: str, max_digits: int = 1) -> list[str]:
    """Exact Qwen2/3/3.5/4 (max_digits=1) & Llama-3 (max_digits=3) pre-tokenizer (stdlib only)."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        # 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if ch == "'" and i + 1 < n:
            if i + 2 < n and text[i + 1 : i + 3].lower() in ("re", "ve", "ll"):
                out.append(text[i : i + 3])
                i += 3
                continue
            if text[i + 1].lower() in ("s", "t", "m", "d"):
                out.append(text[i : i + 2])
                i += 2
                continue
        # 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if _is_letter_or_mark(ch):
            j = i + 1
            while j < n and _is_letter_or_mark(text[j]):
                j += 1
            out.append(text[i:j])
            i = j
            continue
        if ch not in ("\r", "\n") and not _is_number(ch) and i + 1 < n and _is_letter_or_mark(text[i + 1]):
            j = i + 2
            while j < n and _is_letter_or_mark(text[j]):
                j += 1
            out.append(text[i:j])
            i = j
            continue
        # 3. \p{N}{1,max_digits}
        if _is_number(ch):
            j = i + 1
            while j < n and (j - i) < max_digits and _is_number(text[j]):
                j += 1
            out.append(text[i:j])
            i = j
            continue
        # 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        is_sym = not _is_ws(ch) and not _is_letter_or_mark(ch) and not _is_number(ch)
        if is_sym or (
            ch == " "
            and i + 1 < n
            and not _is_ws(text[i + 1])
            and not _is_letter_or_mark(text[i + 1])
            and not _is_number(text[i + 1])
        ):
            j = i + (1 if ch == " " else 0)
            while j < n and not _is_ws(text[j]) and not _is_letter_or_mark(text[j]) and not _is_number(text[j]):
                j += 1
            while j < n and text[j] in ("\r", "\n"):
                j += 1
            out.append(text[i:j])
            i = j
            continue
        # 5. \s*[\r\n]+  |  6. \s+(?!\S)  |  7. \s+
        if _is_ws(ch):
            j = i
            last_nl = -1
            while j < n and _is_ws(text[j]):
                if text[j] in ("\r", "\n"):
                    last_nl = j
                j += 1
            if last_nl >= 0:
                out.append(text[i : last_nl + 1])
                i = last_nl + 1
                continue
            if j == n:
                out.append(text[i:j])
                i = j
                continue
            if j - i > 1:
                out.append(text[i : j - 1])
                i = j - 1
                continue
            out.append(text[i : i + 1])
            i += 1
            continue
        out.append(ch)
        i += 1
    return out


class GGUFTokenizer:
    """Zero-dependency native GGUF tokenizer supporting Qwen4/3.5/3/2, Llama-3, Gemma-4, Phi-3."""

    def __init__(
        self,
        *,
        arch: str,
        model_name: str,
        model_type: str,
        pre_type: str,
        tokens: list[str],
        merges: list[str],
        token_types: list[int],
        scores: list[float],
        bos_id: int = -1,
        eos_id: int = -1,
        eot_id: int = -1,
        pad_id: int = -1,
        unk_id: int = -1,
        add_bos: bool = False,
        add_eos: bool = False,
        add_space_prefix: bool | None = None,
        chat_template: str = "",
    ) -> None:
        self.arch = arch
        self.model_name = model_name
        self.model_type = model_type or "gpt2"
        self.pre_type = pre_type or ""
        self.tokens = tokens
        self.token_types = token_types
        self.scores = scores
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.eot_id = eot_id
        self.pad_id = pad_id
        self.unk_id = unk_id
        self.add_bos = add_bos
        self.add_eos = add_eos
        self.add_space_prefix = add_space_prefix
        self.chat_template = chat_template

        self.token_to_id: dict[str, int] = {}
        self.decoded_pieces: list[bytes] = [b""] * len(tokens)
        self.byte_to_id: dict[int, int] = {}
        self._special_by_first: dict[str, list[tuple[str, int]]] = {}
        self._has_specials = False

        for i, tok in enumerate(tokens):
            tt = token_types[i] if i < len(token_types) else TOK_TYPE_NORMAL
            if tt != TOK_TYPE_UNUSED and tok not in self.token_to_id:
                self.token_to_id[tok] = i
            if tt in (TOK_TYPE_CONTROL, TOK_TYPE_USER_DEFINED):
                if tok:
                    self._special_by_first.setdefault(tok[0], []).append((tok, i))
                    self._has_specials = True
                self.decoded_pieces[i] = tok.encode("utf-8")
            elif tt == TOK_TYPE_UNUSED:
                self.decoded_pieces[i] = b""
            elif tt == TOK_TYPE_BYTE and len(tok) == 6 and tok.startswith("<0x") and tok.endswith(">"):
                bval = int(tok[3:5], 16)
                self.byte_to_id[bval] = i
                self.decoded_pieces[i] = bytes([bval])
            elif self.model_type == "gpt2":
                buf = bytearray()
                for ch in tok:
                    bval = _GPT2_U2B.get(ch)
                    if bval is not None:
                        buf.append(bval)
                    else:
                        buf.extend(ch.encode("utf-8"))
                self.decoded_pieces[i] = bytes(buf)
            else:
                self.decoded_pieces[i] = tok.replace("▁", " ").encode("utf-8")

        if self.model_type == "gpt2":
            for b in range(256):
                tid = self.token_to_id.get(_GPT2_B2U[b])
                if tid is not None:
                    self.byte_to_id[b] = tid
        else:
            for b in range(256):
                if b not in self.byte_to_id:
                    tid = self.token_to_id.get(f"<0x{b:02X}>")
                    if tid is not None:
                        self.byte_to_id[b] = tid

        for bucket in self._special_by_first.values():
            bucket.sort(key=lambda kv: (-len(kv[0]), kv[1]))

        self._merges: dict[tuple[int, int], tuple[int, int]] = {}
        t2i = self.token_to_id
        for rank, m in enumerate(merges):
            sp = m.find(" ")
            if sp <= 0 or sp + 1 >= len(m):
                continue
            a = m[:sp]
            b = m[sp + 1 :]
            ida = t2i.get(a)
            idb = t2i.get(b)
            if ida is None or idb is None:
                continue
            idm = t2i.get(a + b)
            if idm is not None:
                self._merges.setdefault((ida, idb), (rank, idm))

    @classmethod
    def from_gguf(cls, path: str | Path) -> "GGUFTokenizer":
        p = Path(path)
        arch = "llama"
        model_name = p.stem
        model_type = "gpt2"
        pre_type = ""
        chat_template = ""
        tokens: list[str] = []
        merges: list[str] = []
        token_types: list[int] = []
        scores: list[float] = []
        bos_id = eos_id = eot_id = pad_id = unk_id = -1
        add_bos = False
        add_eos = False
        add_space_prefix: bool | None = None

        with p.open("rb") as fh:
            if _read_exact(fh, 4) != GGUF_MAGIC:
                raise ValueError(f"Not a GGUF file: {p}")
            ver, _nt, nkv = struct.unpack("<IQQ", _read_exact(fh, 20))
            if ver not in (2, 3):
                raise ValueError(f"Unsupported GGUF version: {ver}")

            for _ in range(nkv):
                key = _read_str(fh).decode("utf-8", errors="replace")
                (vtype,) = struct.unpack("<I", _read_exact(fh, 4))
                if vtype == 8:
                    val = _read_str(fh).decode("utf-8", errors="replace")
                    if key == "general.architecture":
                        arch = val
                    elif key == "general.name":
                        model_name = val
                    elif key == "tokenizer.ggml.model":
                        model_type = val
                    elif key == "tokenizer.ggml.pre":
                        pre_type = val
                    elif key == "tokenizer.chat_template":
                        chat_template = val
                elif vtype == 9:
                    atype, count = struct.unpack("<IQ", _read_exact(fh, 12))
                    if key == "tokenizer.ggml.tokens" and atype == 8:
                        tokens = [_read_str(fh).decode("utf-8", errors="replace") for _ in range(count)]
                    elif key == "tokenizer.ggml.merges" and atype == 8:
                        merges = [_read_str(fh).decode("utf-8", errors="replace") for _ in range(count)]
                    elif key == "tokenizer.ggml.token_type" and atype in (4, 5):
                        fmt, sz = _SCALAR_FMT[atype]
                        raw = _read_exact(fh, sz * count)
                        token_types = [struct.unpack_from(fmt, raw, i * sz)[0] for i in range(count)]
                    elif key == "tokenizer.ggml.scores" and atype == 6:
                        raw = _read_exact(fh, 4 * count)
                        scores = [struct.unpack_from("<f", raw, i * 4)[0] for i in range(count)]
                    else:
                        if atype == 8:
                            for _ in range(count):
                                (sl,) = struct.unpack("<Q", _read_exact(fh, 8))
                                fh.seek(sl, 1)
                        else:
                            _, sz = _SCALAR_FMT[atype]
                            fh.seek(sz * count, 1)
                else:
                    if key.startswith("tokenizer.ggml."):
                        fmt, sz = _SCALAR_FMT[vtype]
                        val = struct.unpack(fmt, _read_exact(fh, sz))[0]
                        if key == "tokenizer.ggml.bos_token_id":
                            bos_id = int(val)
                        elif key == "tokenizer.ggml.eos_token_id":
                            eos_id = int(val)
                        elif key == "tokenizer.ggml.eot_token_id":
                            eot_id = int(val)
                        elif key == "tokenizer.ggml.padding_token_id":
                            pad_id = int(val)
                        elif key == "tokenizer.ggml.unknown_token_id":
                            unk_id = int(val)
                        elif key == "tokenizer.ggml.add_bos_token":
                            add_bos = bool(val)
                        elif key == "tokenizer.ggml.add_eos_token":
                            add_eos = bool(val)
                        elif key == "tokenizer.ggml.add_space_prefix":
                            add_space_prefix = bool(val)
                    else:
                        _skip_value(fh, vtype)

        if not tokens:
            raise ValueError(f"GGUF file has no tokenizer.ggml.tokens: {p}")

        return cls(
            arch=arch,
            model_name=model_name,
            model_type=model_type,
            pre_type=pre_type,
            tokens=tokens,
            merges=merges,
            token_types=token_types,
            scores=scores,
            bos_id=bos_id,
            eos_id=eos_id,
            eot_id=eot_id,
            pad_id=pad_id,
            unk_id=unk_id,
            add_bos=add_bos,
            add_eos=add_eos,
            add_space_prefix=add_space_prefix,
            chat_template=chat_template,
        )

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def _max_digits(self) -> int:
        if self.pre_type in ("llama-bpe", "llama3", "deepseek-llm", "deepseek-v3", "gpt-4o", "smaug-bpe"):
            return 3
        return 1

    def _bpe_merge_ids(self, ids: list[int]) -> list[int]:
        n = len(ids)
        if n <= 1 or not self._merges:
            return ids
        merges = self._merges
        prev = [i - 1 for i in range(n)]
        nxt = [i + 1 if i + 1 < n else -1 for i in range(n)]
        ver = [0] * n
        alive = [True] * n
        cur_ids = list(ids)

        heap: list[tuple[int, int, int, int, int, int]] = []
        for i in range(n - 1):
            m = merges.get((cur_ids[i], cur_ids[i + 1]))
            if m is not None:
                heapq.heappush(heap, (m[0], i, i + 1, 0, 0, m[1]))

        while heap:
            _rank, l, r, vl, vr, mid = heapq.heappop(heap)
            if not alive[l] or not alive[r] or nxt[l] != r or ver[l] != vl or ver[r] != vr:
                continue
            cur_ids[l] = mid
            ver[l] += 1
            nr = nxt[r]
            nxt[l] = nr
            alive[r] = False
            if nr >= 0:
                prev[nr] = l
            pl = prev[l]
            if pl >= 0:
                m = merges.get((cur_ids[pl], mid))
                if m is not None:
                    heapq.heappush(heap, (m[0], pl, l, ver[pl], ver[l], m[1]))
            if nr >= 0:
                m = merges.get((mid, cur_ids[nr]))
                if m is not None:
                    heapq.heappush(heap, (m[0], l, nr, ver[l], ver[nr], m[1]))

        out: list[int] = []
        c = 0
        while c >= 0:
            if alive[c]:
                out.append(cur_ids[c])
            c = nxt[c]
        return out

    def _encode_segment(self, seg: str, is_start: bool) -> list[int]:
        if not seg:
            return []
        if self.model_type == "gpt2":
            out: list[int] = []
            b2i = self.byte_to_id
            unk = self.unk_id
            for piece in pretokenize_qwen(seg, max_digits=self._max_digits()):
                raw = piece.encode("utf-8")
                pids = [b2i[b] if b in b2i else unk for b in raw if b in b2i or unk >= 0]
                out.extend(self._bpe_merge_ids(pids))
            return out

        # SentencePiece / Gemma4 mode
        prefix_sp = self.add_space_prefix if self.add_space_prefix is not None else (self.model_type == "llama")
        norm = ("▁" if (is_start and prefix_sp and not seg.startswith(" ")) else "") + seg.replace(" ", "▁")
        pids = []
        t2i = self.token_to_id
        b2i = self.byte_to_id
        for ch in norm:
            tid = t2i.get(ch)
            if tid is not None:
                pids.append(tid)
            else:
                for b in ch.encode("utf-8"):
                    if b in b2i:
                        pids.append(b2i[b])
                    elif self.unk_id >= 0:
                        pids.append(self.unk_id)
        if self._merges:
            return self._bpe_merge_ids(pids)
        # Score-based SPM merge fallback
        if self.scores and len(pids) > 1:
            while len(pids) > 1:
                best_sc = -1e30
                best_id = -1
                best_idx = -1
                for i in range(len(pids) - 1):
                    comb = self.tokens[pids[i]] + self.tokens[pids[i + 1]]
                    cid = t2i.get(comb)
                    if cid is not None:
                        sc = self.scores[cid] if cid < len(self.scores) else 0.0
                        if best_id < 0 or sc > best_sc:
                            best_sc = sc
                            best_id = cid
                            best_idx = i
                if best_id < 0:
                    break
                pids[best_idx] = best_id
                del pids[best_idx + 1]
        return pids

    def encode(self, text: str, add_special: bool = False, parse_special: bool = True) -> list[int]:
        out: list[int] = []
        if add_special and self.add_bos and self.bos_id >= 0:
            out.append(self.bos_id)

        if not parse_special or not self._has_specials:
            out.extend(self._encode_segment(text, True))
        else:
            pos = 0
            seg_start = 0
            n = len(text)
            first_seg = True
            by_first = self._special_by_first
            while pos < n:
                bucket = by_first.get(text[pos])
                matched_id = -1
                matched_len = 0
                if bucket:
                    for sp_txt, sp_id in bucket:
                        if text.startswith(sp_txt, pos):
                            matched_id = sp_id
                            matched_len = len(sp_txt)
                            break
                if matched_id >= 0:
                    if pos > seg_start:
                        out.extend(self._encode_segment(text[seg_start:pos], first_seg))
                        first_seg = False
                    out.append(matched_id)
                    pos += matched_len
                    seg_start = pos
                    first_seg = False
                else:
                    pos += 1
            if seg_start < n:
                out.extend(self._encode_segment(text[seg_start:n], first_seg))

        if add_special and self.add_eos and self.eos_id >= 0:
            out.append(self.eos_id)
        return out

    def piece_bytes(self, tid: int, skip_special: bool = False) -> bytes:
        if tid < 0 or tid >= len(self.tokens):
            return b""
        tt = self.token_types[tid] if tid < len(self.token_types) else TOK_TYPE_NORMAL
        if tt == TOK_TYPE_UNUSED:
            return b""
        if skip_special and tt in (TOK_TYPE_CONTROL, TOK_TYPE_USER_DEFINED):
            return b""
        return self.decoded_pieces[tid]

    def decode(self, ids: list[int], skip_special: bool = False) -> str:
        dec = Utf8StreamDecoder()
        parts = [dec.push(self.piece_bytes(tid, skip_special=skip_special)) for tid in ids]
        tail = dec.flush()
        if tail:
            parts.append(tail)
        return "".join(parts)

    def default_stop_ids(self) -> list[int]:
        stops: list[int] = []
        for cand in (self.eos_id, self.eot_id):
            if cand >= 0 and cand not in stops:
                stops.append(cand)
        arch = self.arch.lower()
        if arch in ("qwen4exp", "qwen35", "qwen35moe", "qwen3", "qwen3moe", "qwen2"):
            stop_strs = ("<|im_end|>", "<|endoftext|>")
        elif arch == "gemma4":
            stop_strs = ("<turn|>", "<eos>")
        elif arch == "phi3":
            stop_strs = ("<|end|>", "<|endoftext|>")
        else:
            stop_strs = ("<|eot_id|>", "<|end_of_text|>")
        for s in stop_strs:
            tid = self.token_to_id.get(s)
            if tid is not None and tid not in stops:
                stops.append(tid)
        return stops

    def encode_chat(
        self,
        messages: list[dict[str, Any]],
        enable_thinking: bool = False,
    ) -> tuple[list[int], list[int]]:
        """Anti-injection chat encoding returning (prompt_ids, stop_ids)."""
        arch = self.arch.lower()
        ids: list[int] = []

        def emit(text: str, allow_special: bool) -> None:
            if text:
                ids.extend(self.encode(text, add_special=False, parse_special=allow_special))

        if arch in ("qwen4exp", "qwen35", "qwen35moe", "qwen3", "qwen3moe", "qwen2"):
            for m in messages:
                role = str(m.get("role") or "user")
                if role == "developer":
                    role = "system"
                content = str(m.get("content") or "")
                emit("<|im_start|>", True)
                emit(f"{role}\n", False)
                emit(content, False)
                emit("<|im_end|>", True)
                emit("\n", False)
            emit("<|im_start|>", True)
            emit("assistant\n", False)
            if arch in ("qwen4exp", "qwen35", "qwen35moe"):
                if enable_thinking:
                    emit("<think>", True)
                    emit("\n", False)
                else:
                    emit("<think>", True)
                    emit("\n\n", False)
                    emit("</think>", True)
                    emit("\n\n", False)
        elif arch == "gemma4":
            if self.bos_id >= 0:
                ids.append(self.bos_id)
            sys_txt = ""
            for m in messages:
                role = str(m.get("role") or "user")
                content = str(m.get("content") or "")
                if role in ("system", "developer"):
                    sys_txt += content + "\n\n"
                elif role == "user":
                    emit("<|turn>", True)
                    emit(f"user\n{sys_txt}{content}", False)
                    emit("<turn|>", True)
                    emit("\n", False)
                    sys_txt = ""
                elif role == "assistant":
                    emit("<|turn>", True)
                    emit(f"model\n{content}", False)
                    emit("<turn|>", True)
                    emit("\n", False)
            emit("<|turn>", True)
            emit("model\n", False)
        else:
            emit("<|begin_of_text|>", True)
            for m in messages:
                role = str(m.get("role") or "user")
                content = str(m.get("content") or "")
                emit("<|start_header_id|>", True)
                emit(role, False)
                emit("<|end_header_id|>", True)
                emit(f"\n\n{content}", False)
                emit("<|eot_id|>", True)
            emit("<|start_header_id|>", True)
            emit("assistant", False)
            emit("<|end_header_id|>", True)
            emit("\n\n", False)

        return ids, self.default_stop_ids()
