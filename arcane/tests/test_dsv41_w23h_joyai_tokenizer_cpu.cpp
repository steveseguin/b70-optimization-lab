// Wave-23H #525. Host-only probe, built with -fno-access-control to inspect
// byte spans before BPE as well as the public encode/decode path.
#include "tokenizer.hpp"
#include <iostream>

using b70::GGUFTokenizer;

static void real_gguf(const GGUFTokenizer& tok) {
    if (tok.pre_type != "joyai-llm") throw std::runtime_error("unexpected GGUF pre_type: " + tok.pre_type);
    constexpr std::string_view text = "ORD-1-0001 | qty=11 | unit_price=2.50";
    const auto ids = tok.encode(text);
    if (tok.decode(ids) != text) throw std::runtime_error("GGUF decode mismatch");
    std::vector<std::string> pieces;
    for (auto id : ids) pieces.push_back(tok.piece_bytes(id));
    for (const char* want : {"000", "11", "50"}) {
        if (std::find(pieces.begin(), pieces.end(), want) == pieces.end())
            throw std::runtime_error(std::string("missing GGUF token ") + want);
    }
    std::cout << "PASS real joyai-llm GGUF round-trip";
    for (const auto& piece : pieces) std::cout << " [" << piece << "]";
    std::cout << '\n';
}

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) return 2;
    const auto tok = GGUFTokenizer::from_gguf(argv[1]);
    if (argc == 2) {
        real_gguf(tok);
        return 0;
    }
    if (tok.pre_type != argv[2] || tok.pre_max_digits() != 3) return 3;
    std::string hex;
    while (std::getline(std::cin, hex)) {
        std::string text;
        for (size_t i = 0; i < hex.size(); i += 2)
            text.push_back(static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16)));
        std::vector<std::pair<size_t, size_t>> spans;
        tok.pretokenize_qwen(text, spans);
        size_t pos = 0;
        for (auto [start, end] : spans) {
            if (start != pos || end <= start || end > text.size()) return 4;
            std::cout << end - start << ' ';
            pos = end;
        }
        if (pos != text.size()) return 5;
        const auto ids = tok.encode(text);
        if (tok.decode(ids) != text) throw std::runtime_error("decode mismatch: " + hex);
        std::cout << '|';
        for (auto id : ids) std::cout << ' ' << id;
        std::cout << '\n';
    }
}
