#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "tokenizer.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <array>
int main(int argc, char** argv) {
    if (argc!=2) return 1;
    using T = b70::GGUFTokenizer;
    auto t=T::from_hf_dir(argv[1],T::HfProfile::qwen35_unicode_15_1);
    using clock=std::chrono::steady_clock;
    const std::array texts = {
        std::pair{"ascii", "return run(task, input); The desk is near the window, time is 14:49. "},
        std::pair{"cjk", "中文分詞 日本語 韓国語 한글 今天我們要測量延遲和記憶體。"},
        std::pair{"latin_nfc", "école française, Straße, İstanbul, Montréal, Việt Nam, già đẹp café. "},
        std::pair{"decomposed", "école française, Montréal, ñ, 한, 👍🏽, தமிழ் ௧. "},
        std::pair{"emoji", "🙂👩🏽‍💻 🌿🏳️‍🌈 🚝 Québec 😊 🇨🇦 👩🏻‍🔬 "},
    };
    for (const auto& [name,unit]:texts) {
        for (const int mult:{1,100}) {
            std::string s;
            for(int i=0;i<mult;++i) s+=unit;
            auto times = std::array<double,7>{};
            uint64_t hash=0;
            const int loops = mult==1?3000:40;
            (void)t.encode(s,false,false);
            for (double& ms:times) {
                auto start=clock::now();
                for (int j=0;j<loops;++j) {
                    auto ids=t.encode(s,false,false);
                    for (int id:ids) hash = (hash * 11400714819323198485ull) + uint32_t(id);
                }
                ms=std::chrono::duration<double,std::micro>(clock::now()-start).count()/loops;
            }
            std::sort(times.begin(),times.end());
            std::cout<<name<<' '<<mult<<' '<<std::fixed<<std::setprecision(3)<<times[3]<<' '<<times[0]<<' '<<times[6]<<' '<<hash<<'\n';
        }
    }
}
