#include "model_factories.hpp"
#include "qwen4_wide_cache_api.hpp"
#include "qwen4_xe1_probe.hpp"
#include "tokenizer.hpp"
#include <chrono>
#include <iostream>
#include <sstream>
using namespace b70;
int main(int argc, char **argv) {
    if (argc < 4) {
        std::cerr << "Use: q4probe model.gguf N_TOKENS prompt... (or ids:2,3,4)\n";
        return 2;
    }
    try {
        for (const char *k : {"B70_XMX_PREFILL",
                              "B70_MOE_XMX",
                              "B70_ESIMD_XMX",
                              "B70_GDN_XMX_PREFILL",
                              "B70_GDN_FUSED",
                              "B70_Q8_PLANAR",
                              "B70_KQUANT_PLANAR",
                              "B70_GGUF_FAST_ESIMD",
                              "B70_ESIMD_DECODE",
                              "B70_QSA_FAST",
                              "B70_PREWARM",
                              "B70_ROUTER_BF16",
                              "B70_PROMPT_LOOKUP",
                              "B70_PLE_VRAM",
                              "B70_VMM_KV",
                              "B70_GDN_XMX",
                              "B70_ESIMD_GDN",
                              "B70_GDN_CHUNK",
                              "B70_QWEN4_GDN_STATE_F16",
                              "B70_HC_DPAS_NONLOSSLESS",
                              "B70_KQUANT_MOE_DPAS",
                              "B70_DENSE_KQUANT_DPAS"})
            _putenv_s(k, "0");
        using clock = std::chrono::steady_clock;
        auto sec = [](auto t) { return std::chrono::duration<double>(clock::now() - t).count(); };
        const int n = std::stoi(argv[2]);
        if (n < 0 || n > 128)
            throw std::invalid_argument("0..128 tokens");
        const auto start = clock::now();
        const auto tok = GGUFTokenizer::from_gguf(argv[1]);
        GGUFFile gguf(argv[1]);
        std::cerr << "Qwen4-35B Xe1 loading...\n";
        auto g = std::make_unique<Qwen4Graph>(gguf, std::vector<int>{0}, 512, false, 0, 1);
        std::cerr << "LOAD_SECONDS " << sec(start) << " VRAM_BYTES " << g->total_vram_bytes() << '\n';
        if (!n)
            return 0;
        for (int i = 3; i < argc; ++i) {
            std::string s = argv[i];
            std::vector<int32_t> ids;
            if (s.starts_with("ids:")) {
                std::istringstream list(s.substr(4));
                for (std::string x; std::getline(list, x, ',');)
                    ids.push_back(std::stoi(x));
            } else
                ids = tok.encode(s, false, true);
            if (ids.empty() || ids.size() > 256 || ids.size() + n > 512)
                throw std::invalid_argument("prompt: 1..256 ids; limit 512");
            for (auto id : ids)
                if (id < 0 || id >= gguf.cfg.vocab_size)
                    throw std::invalid_argument("bad id");
            if (i > 3)
                g->reset();
            std::cerr << "INPUT";
            for (auto id : ids)
                std::cerr << ' ' << id;
            std::cerr << '\n';
            auto st = clock::now();
            int32_t cur = g->forward_chunk(ids.data(), int(ids.size()), true);
            auto first = clock::now();
            std::cerr << "TTFT " << sec(st) << " OUTPUT";
            std::vector<int32_t> gen;
            for (int j = 0; j < n; ++j) {
                if (j)
                    cur = g->forward_chunk(&cur, 1, true);
                if (cur < 0 || cur >= gguf.cfg.vocab_size)
                    throw std::runtime_error("invalid argmax");
                gen.push_back(cur);
                std::cerr << ' ' << cur;
                if (cur == tok.eos_id || cur == tok.eot_id)
                    break;
            }
            std::cerr << "\nSECONDS " << sec(st) << " DECODE_SECONDS " << sec(first) << " VRAM_BYTES "
                      << g->total_vram_bytes() << "\n";
            std::cout << tok.decode(gen) << std::endl;
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "ERROR " << e.what() << '\n';
        return 1;
    }
}
