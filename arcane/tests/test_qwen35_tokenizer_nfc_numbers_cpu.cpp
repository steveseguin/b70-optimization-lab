// Issue #282. Exercise the same E/E0 implementation as the worker and CPU helper.
#include "../tools/b70_cli_args.hpp"
#include "tokenizer_pipe.hpp"

#include <chrono>
#include <iostream>

int main(int argc, char** argv) try {
    if (argc != 3) return 2;
    using Tok = b70::GGUFTokenizer;
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const std::string_view loader(argv[2]);
    const auto tok = [&] {
        if (loader == "auto") return Tok::from_gguf(argv[1]);
        if (loader == "hf") return Tok::from_hf_dir(argv[1]);
        if (loader == "legacy") return Tok::from_hf_dir(argv[1], Tok::HfProfile::legacy);
        throw std::invalid_argument("unknown loader");
    }();
    const auto ready = Clock::now();
    std::cout << tok.pre_type << '\n';
    std::string line;
    while (std::getline(std::cin, line)) {
        const auto fields = b70::cli::split_fields(line);
        if (fields.empty() || (fields[0] != "E" && fields[0] != "E0")) return 2;
        b70::tokenizer_pipe::handle(fields, &tok, [](const std::string& reply) {
            std::cout << reply << '\n';
        });
    }
    using Millis = std::chrono::duration<double, std::milli>;
    std::cerr << "load_ms=" << Millis(ready - start).count()
              << " pipe_ms=" << Millis(Clock::now() - ready).count() << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
