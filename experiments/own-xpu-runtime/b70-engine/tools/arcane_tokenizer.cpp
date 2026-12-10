// CPU-only native tokenizer subprocess. Compile with c++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY.
#include "../../shared/tokenizer_pipe.hpp"
#include "b70_cli_args.hpp"

#include <exception>
#include <iostream>

int main(int argc, char** argv) {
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
            if (fields.size() == 1 && fields[0] == "Q") {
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
