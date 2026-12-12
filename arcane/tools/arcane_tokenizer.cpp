// CPU-only native tokenizer subprocess (PR #281, Wave-16D): pure host C++20, no SYCL, no GPU.
// Build: g++ -O2 -std=c++20 -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders
//        arcane/tools/arcane_tokenizer.cpp -o arcane_tokenizer
// Wire: same V / E / E0 / Q lines as `b70_engine --serve` (b70::tokenizer_pipe), so universal_server.py can
// tokenize prompts here while the GPU worker is busy decoding.
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1  // gguf.hpp: parse-only, never pull in SYCL
#endif
#include "b70_cli_args.hpp"
#include "tokenizer_pipe.hpp"
#include "platform.hpp"

#include <cstdio>
#include <exception>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (!b70::set_binary_stdio()) {
        std::fprintf(stderr, "Cannot set binary mode on stdin/stdout\n");
        return 1;
    }
    if (argc != 2) {
        std::fprintf(stderr, "Usage: arcane-tokenizer <model.gguf or tokenizer directory>\n");
        return 2;
    }
    try {
        const auto tok = b70::GGUFTokenizer::from_gguf(argv[1]);
        auto reply = [](const std::string& text) {
            std::printf("%s\n", text.c_str());
            std::fflush(stdout);
        };
        reply("@@READY tokenizer");
        std::string line;
        while (std::getline(std::cin, line)) {
            const auto fields = b70::cli::split_fields(line);
            if (fields.empty()) continue;
            if (fields[0] == "Q") {
                reply("@@BYE");
                return 0;
            }
            if (!b70::tokenizer_pipe::handle(fields, &tok, reply)) reply("@@ERR unknown_tokenizer_command");
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "arcane-tokenizer: %s\n", e.what());
        return 1;
    }
}
