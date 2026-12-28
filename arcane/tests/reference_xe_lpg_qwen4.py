"""Regenerate the CPU comparison using an isolated source archive on Windows.
The executable and the upstream source stay outside the Arcane build.
Requires a VS x64 developer shell, Python 3.12, Ninja and CMake.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile

REVISION = "fd36a77cf9f29abaabf0ab43dbd0667110077e15"
ARCHIVE_HASH = "cac336733e96583746d5fb6b2a284c392d2272103f7d412924ea507ffbbd2bbf"
HERE = Path(__file__).resolve().parent
SOURCE = r"""// CPU-only independent greedy-token check for explicit, pretokenized prompts.
#include "llama.h"
#include <algorithm>
#include <iostream>
#include <sstream>
#include <vector>
#include <cmath>
int main(int argc, char ** argv) {
    if (argc<4) return 2;
    llama_backend_init();
    auto m=llama_model_default_params();
    m.n_gpu_layers=0;
    m.load_mode=LLAMA_LOAD_MODE_MMAP;
    auto model=llama_model_load_from_file(argv[1],m);
    if (!model) return 3;
    auto v=llama_vocab_n_tokens(llama_model_get_vocab(model));
    for(int a=3;a<argc;++a) {
        auto p=llama_context_default_params();
#ifdef CHECK_SPARSE
        p.n_ctx=32768;
#elif defined(CHECK_CONTEXT)
        p.n_ctx=2048;
#else
        p.n_ctx=512;
#endif
        p.n_batch=512; p.n_ubatch=128;
        p.n_threads=8; p.n_threads_batch=8;
        p.type_k=p.type_v=GGML_TYPE_F16;
        p.offload_kqv=false;
        auto ctx=llama_init_from_model(model,p);
        if (!ctx) return 4;
        std::istringstream csv(argv[a]);
        std::vector<llama_token> tokens;
        std::string s;
        while(std::getline(csv,s,',')) tokens.push_back(std::stoi(s));
        std::cout<<"INPUT "<<argv[a]<<std::endl;
#ifdef SERIAL_PROMPT
        // Use the same one-token graph for every position. Avoid depending on
        // CPU prompt batching or its fused implementations for the reference.
        for(size_t j=0;j+1<tokens.size();++j) {
            auto b=llama_batch_get_one(&tokens[j],1);
            if(llama_decode(ctx,b))return 5;
#ifdef CHECK_CONTEXT
            const auto n=j+1;
            if(n%128==0 || n==511 || n==513 || n==1023 || n==1025 || n==1537 || n==1793 || n==2042 ||
                n==2051 || n==2052 || n==2053 || n==2056 || n==2111) {
                auto scores=llama_get_logits_ith(ctx,-1);
                if(!scores || !std::all_of(scores, scores+v, [](float x){ return std::isfinite(x); }))return 7;
                std::cout<<"CHECK "<<n<<" "<<(std::max_element(scores,scores+v)-scores)<<std::endl;
            }
#endif
        }
        tokens={tokens.back()};
#endif
        std::cout<<"TOKENS";
        for(int i=0;i<std::stoi(argv[2]);++i) {
            auto b=llama_batch_get_one(tokens.data(),(int)tokens.size());
            if(llama_decode(ctx,b))return 5;
            auto logits=llama_get_logits_ith(ctx,-1);
            if(!logits) return 6;
            auto top=std::max_element(logits,logits+v);
            if (!std::all_of(logits, logits + v, [](float x){ return std::isfinite(x); })) return 7;
            auto id=static_cast<llama_token>(top-logits);
            std::cout<<" "<<id<<std::flush;
            tokens={id};
        }
        std::cout<<std::endl;
        llama_free(ctx);
    }
    llama_model_free(model);llama_backend_free();
}"""


def fp32_activations(cpu):
    """Each quantized row is expanded independently to avoid quantizing the input to Q8."""
    text = cpu.read_text(encoding="utf-8")
    anchor = "static const struct ggml_type_traits_cpu type_traits_cpu[GGML_TYPE_COUNT] = {"
    if text.count(anchor) != 1:
        raise RuntimeError("Unexpected CPU dispatch table")
    helpers = []
    for typ in ("Q4_K", "Q5_K", "Q6_K", "Q8_0", "BF16", "IQ4_NL"):
        tag = "GGML_TYPE_" + typ
        start = text.index("[" + tag + "] = {", text.index(anchor))
        end = text.index("\n    },", start)
        old = text[start:end]
        updated, n = re.subn(r"\.vec_dot\s*=\s*[^,]+,", ".vec_dot = reference_" + typ + ",", old)
        if n != 1:
            raise RuntimeError("Unexpected CPU dot dispatch for " + typ)
        updated, n = re.subn(r"\.vec_dot_type\s*=\s*\w+,", ".vec_dot_type = GGML_TYPE_F32,", updated)
        if n != 1:
            raise RuntimeError("Unexpected CPU dot dispatch for " + typ)
        text = text[:start] + updated + text[end:]
        helpers.append("""
    static void reference_%s(int n, float *s, size_t bs, const void *x, size_t bx, const void *y, size_t by, int rows) {
        GGML_ASSERT(rows == 1 && n > 0 && n <= 32768);
        float buf[32768];
        ggml_get_type_traits(%s)->to_float(x, buf, n);
        ggml_vec_dot_f32(n, s, bs, buf, bx, (const float *)y, by, rows);
    }
    """ % (typ, tag))
    cpu.write_bytes(text.replace(anchor, "".join(helpers) + anchor).encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help=f"https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{REVISION}")
    parser.add_argument("main_shard", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stock", action="store_true", help="Upstream CPU activation quantization and batched prompts")
    mode.add_argument("--batch-diagnostic", action="store_true",
                      help="Reproduce the experimental CPU batch discrepancy. Never used to set expected IDs.")
    mode.add_argument("--icx-diagnostic", action="store_true",
                      help="Check the same token IDs with IntelLLVM in a oneAPI developer shell")
    mode.add_argument("--context", action="store_true",
                      help="Check serial FP32 predictions through a 2044-token prompt at 2048 context")
    mode.add_argument("--sparse", action="store_true",
                      help="Check the transition into sparse attention at 32768 context")
    args = parser.parse_args()
    ref = json.loads((HERE / "xe_lpg_qwen4_reference.json").read_text())
    with args.archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != ARCHIVE_HASH:
            parser.error("Archive SHA-256 mismatch")
    model = args.main_shard.resolve()
    shards = [model, model.with_name(model.name.replace("00001-of-00002", "00002-of-00002"))]
    for path, expected in zip(shards, ref["gguf_sha256"], strict=True):
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                parser.error(f"Weight mismatch for {path}")
    with tempfile.TemporaryDirectory(prefix="qwen4-reference-") as tmp:
        root = Path(tmp)
        with tarfile.open(args.archive) as src:
            src.extractall(root, filter="data")
        upstream = root / ("llama.cpp-" + REVISION)
        if not args.stock:
            fp32_activations(upstream / "ggml/src/ggml-cpu/ggml-cpu.c")
        (root / "oracle.cpp").write_text(SOURCE, encoding="utf-8")
        (root / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.21)\nproject(xe1_cpu_oracle LANGUAGES C CXX)\n"
            "set(CMAKE_CXX_STANDARD 17)\nset(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)\n"
            f"add_subdirectory({upstream.name} ref EXCLUDE_FROM_ALL)\n"
            "add_executable(oracle oracle.cpp)\ntarget_link_libraries(oracle PRIVATE llama)\n"
            + ("" if args.stock or args.batch_diagnostic else "target_compile_definitions(oracle PRIVATE SERIAL_PROMPT)\n"))
        if args.context or args.sparse:
            with (root / "CMakeLists.txt").open("a", encoding="utf-8") as out:
                out.write("target_compile_definitions(oracle PRIVATE CHECK_CONTEXT)\n")
                if args.sparse:
                    out.write("target_compile_definitions(oracle PRIVATE CHECK_SPARSE)\n")
        extra = [] if args.stock else ["-DGGML_CPU_REPACK=OFF", "-DGGML_LLAMAFILE=OFF"]
        # The original fixture was generated with VS 2022 MSVC 19.44.
        # A oneAPI shell can put icx first in Ninja's compiler search.
        compiler = "icx.exe" if args.icx_diagnostic else "cl.exe"
        subprocess.run(["cmake", "-S", ".", "-B", "cpu", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
                        f"-DCMAKE_C_COMPILER={compiler}", f"-DCMAKE_CXX_COMPILER={compiler}",
                        "-DBUILD_SHARED_LIBS=OFF", "-DLLAMA_OPENSSL=OFF", "-DGGML_NATIVE=ON",
                        "-DLLAMA_BUILD_COMMON=OFF", *extra], cwd=root, check=True)
        subprocess.run(["cmake", "--build", "cpu", "--target", "oracle", "--parallel", "4"], cwd=root, check=True)
        chats = [] if args.stock or args.batch_diagnostic else ref["chats"]
        rows = ref["cases"] + chats
        if args.context or args.sparse:
            fixture = "xe_lpg_qwen4_sparse.json" if args.sparse else "xe_lpg_qwen4_context.json"
            rows = [json.loads((HERE / fixture).read_text(encoding="utf-8"))]
            ref["limit"] = len(rows[0]["output"])
        prompts = [",".join(map(str, row["input"])) for row in rows]
        result = subprocess.check_output(
            [root / "cpu/bin/oracle.exe", model, str(ref["limit"]), *prompts], text=True)
        print(result, end="", flush=True)
        ids = [list(map(int, s.split()[1:])) for s in result.splitlines() if s.startswith("TOKENS ")]
        if len(ids) != len(rows) or any(len(seq) != ref["limit"] for seq in ids):
            raise SystemExit("Incomplete CPU output")
        if args.context or args.sparse:
            observed = [[int(n), int(t)] for n, t in re.findall(r"^CHECK (\d+) (\d+)$", result, re.M)]
            if observed != rows[0]["checkpoints"] or ids[0] != rows[0]["output"]:
                raise SystemExit("Serial CPU context predictions differ from the reference")
            print("PASS", len(observed), "context checkpoints and", len(ids[0]), "completion IDs")
            return
        if args.batch_diagnostic:
            if ids != [row["output"] for row in ref["cases"]]:
                raise SystemExit("Experimental batched CPU path differs from serial FP32 reference")
            return
        field = "stock" if args.stock else "output"
        for i in range(len(ref["cases"]), len(ids)):
            if ref["chat_end"] in ids[i]:
                ids[i] = ids[i][:ids[i].index(ref["chat_end"]) + 1]
        for index, (seq, row) in enumerate(zip(ids, rows, strict=True)):
            if seq != row[field]:
                raise SystemExit(f"Reference token sequence changed for {row.get('name', index)}: "
                                 f"expected {row[field]}, got {seq}")
        print("PASS", sum(map(len, ids)), "CPU greedy IDs")


if __name__ == "__main__":
    main()
