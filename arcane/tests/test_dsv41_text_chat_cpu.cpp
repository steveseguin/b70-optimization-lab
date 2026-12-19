// Compare native text formatting and IDs to independently rendered HTTP segments.
#include "b70_cli_args.hpp"
#include "tokenizer_pipe.hpp"
#include <iostream>
#include <sstream>

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    const auto tok = b70::GGUFTokenizer::from_gguf(argv[1]);
    const auto bos = tok.token_id("<｜begin▁of▁sentence｜>"), eos = tok.token_id("<｜end▁of▁sentence｜>");
    if (tok.arch != "deepseek41" || bos < 0 || eos < 0) throw std::runtime_error("Missing DeepSeek controls");
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream stream(line);
        std::string effort, field, rendered;
        std::vector<b70::ChatMessage> msgs;
        std::vector<int32_t> expected, stops;
        stream >> effort;
        if (effort == "-") effort.clear();
        while (stream >> field) {
            auto sep = field.find(':');
            std::string text;
            if (sep == field.npos || !b70::tokenizer_pipe::hex_decode(field.substr(sep + 1), text))
                throw std::runtime_error("Bad test input");
            const auto kind = field.substr(0, sep);
            if (kind == "0" || kind == "1") {
                rendered += text;
                auto part = tok.encode(text, false, kind == "1");
                expected.insert(expected.end(), part.begin(), part.end());
            } else {
                msgs.push_back({kind, text});
            }
        }
        auto ids = tok.encode_chat_effort(msgs, effort, &stops);
        if (ids.empty() || ids.front() != bos || std::count(ids.begin(), ids.end(), bos) != 1 ||
            std::find(stops.begin(), stops.end(), eos) == stops.end() || ids != expected ||
            tok.format_chat_effort(msgs, effort) != rendered)
            throw std::runtime_error("Formatting, stop or segment mismatch for " + line);
        if ((effort == "none" || effort == "high") &&
            (ids != tok.encode_chat(msgs, effort == "high") || rendered != tok.format_chat(msgs, effort == "high")))
            throw std::runtime_error("Thinking switch mismatch");
        std::cout << "TOKENS ";
        for (size_t i = 0; i < ids.size(); ++i) std::cout << (i ? "," : "") << ids[i];
        std::cout << '\n';
    }
    for (const auto& value : {"0", "000", "101", "0001", "01x", "-3", "0.5", "bad"}) {
        try { (void)tok.encode_chat_effort({{"user", "Hello"}}, value); }
        catch (const std::invalid_argument&) { continue; }
        throw std::runtime_error("Unexpected reasoning effort succeeded");
    }
    for (const auto& bad : {"tool", "other"}) {
        try { (void)tok.encode_chat({{bad, "not a text role"}}); }
        catch (const std::invalid_argument&) { continue; }
        throw std::runtime_error("Unexpected chat role succeeded");
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
