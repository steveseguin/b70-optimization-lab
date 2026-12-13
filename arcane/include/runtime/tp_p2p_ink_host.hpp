#pragma once
// shared/tp_p2p_ink_host.hpp — the host-only parts of the Inkling-2-Mini expert-sharded TP (shared/tp_p2p_ink.hpp):
// expert placements, the fixed partial-sum tree, the sum-mode rule the CLI reports, the ordered peer self-test plan
// and the bookkeeping of the process-owned exchange buffers. No SYCL here, so test_shared_cpu checks all of it with g++.

#include "platform.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace b70::ink_p2p {

constexpr int max_ranks = 4;
constexpr int experts = 128;
constexpr int width = 2304;

// ---- Expert placement -------------------------------------------------------------------------------------------
// Per physical MoE layer (24), each expert is held by one rank ('0'..'3') or by every rank ('*', a shared expert). A
// shared expert's slots are evaluated by the rank with the least work in that step (slot_ranks for one-token NVFP4
// steps, AssignStep otherwise), so the slowest rank of a step has fewer slots to stream; non-shared experts split
// evenly. Placement never changes a value: every slot is computed with the one-card arithmetic by the rank that
// evaluates it, every rank derives the same assignment from the routed ids, and the exact sums read each slot from that
// rank. Default at TP = 2 and TP = 4 with exact sums: the built-in balanced table (trained_rows, nothing shared);
// INK_TP_PLACE=0 contiguous ranges, 2 the built-in table with 16 shared experts, <file> 24 lines of 128 characters. Exact sums only
// (partial sums, INK_TP_EXACT=0, keep contiguous ranges: placement would change their association).
// Device table, per rank, [24][128] int32: holder + 1 in bits 0..3 (0 = shared), this rank's local index + 1 from bit 4
// (0 = not held here). Local indices follow expert order, so the contiguous table gives e - lo as before.
constexpr int moe_layers = 24;
inline int entry_owner(int32_t v) { return int(v & 15) - 1; }
inline int entry_local(int32_t v) { return int(v >> 4) - 1; }

// Built-in TP = 2 placements (Wave-8V), from one-card routing traces (every routed row of prompts and one-token steps)
// of five 1.5K-token windows of the lab's n200k prompt text, positions 30K-190K, which share no text with any benchmark
// prompt (4-gram overlap with long / p300 / code / haiku at most 1.1 %): holders by pair swaps minimizing the slowest
// rank's slots, shared experts = the most routed of the layer (/tmp/bench_w8v_ink2_p2p_placegen.py). Held-out (the
// benchmark prompts' one-token rows) extra slots on the slowest rank: contiguous 1.09, balanced 0.81, 16 shared 0.27.
// Built-in TP = 4 placements (Wave-17U): same swap optimization on 6 disjoint technical-doc prompts (< 1% 4-gram overlap
// with canon3/warmup/p256; 2,592 m=1 + 7,728 m=2..8 layer-steps), shared = 0 (32 held/card, 0.873x cost) and shared = 16
// (44 held/card, 0.755x cost). shared = 0 or 16.
inline std::vector<std::string> trained_rows(int tp, int shared) {
    if (tp == 2) {
        if (shared == 0)
            return {
            "11001001100000000000111000111001101110100000000101010100101000001110000110001001011110110001110110111011101011111111110110111100",
            "01010010100110001100011000001001010010110101001011110000100110000101000111011111110111111000101111110110000110000111111010000011",
            "11011100011101100100011111011000001001100011011011001100010011001010001000000100010101000110101011010111100111111010111010110010",
            "00001100000100011010000111110001010001100001000011101111111000101000000001001011010111101110001011011101110101110011111110110110",
            "00111100000011001001000101011011001011001100101100001101101001000111010010000101111100101001000111111110111110111001001010010011",
            "10011000110111101110100011110100010000010011000000000100000110111010011010100101011101111110011000110011111001100111101110000110",
            "01110000010011010001010101101000111101000111000100000001001000000111001011000011111101101111111111000100000011111101101111010110",
            "00011011001100011110000000011010001011010011011011110000110011011101001000000101111011010111100110011101000101111110010110001010",
            "01111111000000001000000001100001011011100000101101000010000010011110001101111110111011110111000010011101111101111100111000011001",
            "01101110000011001001101000000011111110001100000000100100100000101101100010110001011110111110111111100000001111110101011010011111",
            "10100000010001000011000000001011010000010110101111000010110001001101111011101011111010111111011111011110000100100110101110100011",
            "10100100000111101101100100010001000000010101010011101001001101010100001011110001110101101110110111110111101011011100000001010111",
            "11101001100010000000110110010000100000010001110000010001000000001101101011111111111110101001110010111100110111101111101010011110",
            "00000000110010001000001001010000101101000100010101001101000001000101111101111101101111100111010000100111111111111101111110011001",
            "01000011101111011010000000110011011000001000110110000101010000000101111111111011010101110100001111011001001000101011100111110011",
            "01011001101011000000001100100100001111001110110100100100000100001111001000010011110001110111110111110101001011110110100111011001",
            "00111010000010111111001001010010110100011001001000011010000110110001111101011011101101000111100101101110111001110010100100110000",
            "00000100001000110001010001100001010101110010011111101001111100001110100010111000100110110100110010110011010011110111001011111101",
            "00000100011111010010000111010100011100101001111001110100010100000011111011110000111000000101010110110110010110100110101011111011",
            "11101111000100000000101000010011100000111000000000011100100011111001111011001010011001010111111111011100111000111110001010101011",
            "00101010111111100100010111001100011110110000100100100110000000001101011000110110111001011001000110001111110100111100001100111011",
            "01100100100100000000110100110111100000100101101100000000110011110100111111111111101110100010110100000101111110011001100100110011",
            "01100010011101001000011100000000011000000110111110111100010100001110111110010111100101100100001111100011111000011110100011111010",
            "00011101001111001001000001100001000101100111100011100001111000001110100111101001010111011010111111011100110000111001101010100001",
        };
    if (shared == 16)
        return {
            "0101001000*01110110001101*1*1110100011100*1001001100001110*000*1011*0111111*0111110*1010001**10100001011*001010*0100*100011*1*10",
            "0000010*01*1010*1111110011010*00100011*101001000100011111*0100*0111100111000*010**0***11000001**0111111000111010*101001110111010",
            "0011011**1000100000001101000111101100000010110000000**10*11*00111101111*010010*11**110100*0111*1010*1011010*00*111011110011101*0",
            "*11011*001010000101*110000*11*00001001011110*1011*0101000011001110101111*000001*001101*00100111*1*11000*110011101*1110*011*00010",
            "0000010*100*11101001001100011*00*10000101001000*10101110111011*000101001110001*111*1110111010*10011*0101**01*11010*10100*1110*01",
            "11010110010*011001101*100001*0101*00*0*10110110*00000010*01*0*10001011101111001111111001*110101*01010111*00100001101*11*1*001000",
            "000101**11*101000001001*1101*00010110111010*001101*10000001010*000011011111*0001*011011011101101*1000110*111*010100110**1001011*",
            "**001001*1000101111*01100*10011**0100001001**01010*0100001010110**1000111101101100111101001100101010110*10100**111001101011100*1",
            "00011100110*01010000000001000110100010*000**0011000101110**100*11*1*110110010111*100111*01*1*11010010111*0011001*1111111101*0100",
            "001*1010*00000010*1*00000**00101011111010*0011010000011101110001111*1110111*11111011**0000001001*11100011*1*001*01110100100110*1",
            "011001000100*11000101*0**0000*01*10*00001111**0011010010100*001010*11*11011011111110010**1111001010111010100110111101000011010**",
            "1*001000*1*1101101010001001000*00100*001011011101101010101001111*01110*110*00*1*1100100011110*1110*1*11010001*01100*11001001100*",
            "0001010011*1001101011000001*110100010*011*0100*10*0001100*0010100*1000**011111110**1000011110010110**011*11010111110*10111100110",
            "0000010*1000*010001000*00*0101110*11*010*10110*1001*1*00011*0100000101101100*0011000*11101111100111001101*1111111011*110100*1011",
            "*0000001110101010100011*10010010001101101*0*110100*0001**00110011101101*11000000011100010*110001011*01*100*10011*01111111111**1*",
            "1*0010*01011010*0111*000110*0111110000000111001*0*010**111*01000*00*0110*111110010011*101010001111101000101*011011000110001011*1",
            "0011110*0001101111010*0*10110000110000001001*0100*10101000000110*10*11*101010101111110101110**1110101*01*101011010***01*00111000",
            "001*101*111010000010000111000000101010110*1*011*000001010100110*00111101*101111101101*0111010110*1000110**0011**000111*00101**11",
            "*10*000000000000*11010100000011100011101111000110*101*010000111000*1*1101001100110100*10010101111001*111*11111100*1*11*011*011**",
            "1110011*01110100***1000011000101111*0000010100011*00*0000111001*110111010001*00010*01111001*1010001*011110**0011*01011111100011*",
            "01*000000100100100100011000000011101011011100001*1000*1110101110*100010*011111*1*00*11110*1111*0010101100*1100***10*111110101*01",
            "0001111011**1**1001*0001000011011000100*10**01110*010*00100010000010101010110011*10011100111100*0011111*1*11*000111001111010011*",
            "00*100*00001*001100100111*1000*0100000*01110111011011000*001*00*00101111101*1101010011101**011011110101*10101001*1*11000001*1111",
            "*0001011*1*0101000111*101*000*0**01110011011100110011001000*1000011011*1*111001*01100010*101**110111011001010001111101*000010001",
        };
    }
    if (tp == 4) {
        if (shared == 0)
            return {
                "32310010232302210033122103000313221212112102001013310113311022123221220312121330232030220222321033132330330130101000032313100113",
                "00010002201012221212311302132011221030301100121333133122300022001311302103210113132330020323113100222232022332121233333103321030",
                "12000120302303033112332031300232311332213132102221311013211022202330230302011121310200211232301113313221003022320303120001011023",
                "01221332012032010211033131311201210032030232210302002113012332132123220130222231123311120230300221331030010132010101033310332023",
                "20223022132330122101322131310013003233023023203332131011300311110122030201312120303122020201031230130323110111322012301200302312",
                "30231102102233011303122113320030000233033203110023122122230112103121130012332332123102001101033321203132212012301100313003222102",
                "03121013103203211303123132100102101203133311132312022222332301023123132101132000110300230102212323220132212130220030023033100301",
                "32033323030231120022320121113301000301230201121010223302333130232023122100211100321210111001130122103303211032220333031032231221",
                "03132111110200032133030332300021032220320313022203302023113012333101200301131322001033101220211113233021310123122122302222100113",
                "12333231213013000012123133311003000033022002121213031002330111320331223132310202231310211211202211330132201033132320211222020000",
                "01033112313102201330000323021033012313210331120210203212122112030133031102021031030023133113223101311223230312100230102022232202",
                "01021232232110030332303312201211102301111033311222303321201012100030233221200302332301332113001130220221131033310220101302013220",
                "21322200223332031221003030111101303102131120303033220023231123111012113002131301120303013100030133321122213030322312002222212003",
                "21030223322111010110101110321222010233233332322300211232322002101313303002032001011322120301211313012030131232310002303112032303",
                "31022231012133212232311110130102222122001200133200321303321221303010023023200130131003312221130131320112032013230123300310301023",
                "32302120033101100023210313110103012231022222200011212011312201322103320022333011021333103202330213103332103111332000231023123012",
                "03101313302320203011202103322120301332312110323101133210312000330012130032210123200133112212132303202130221122130302202031102013",
                "30210231133120321102213222313100122112211313121213221000310201301103310303003022002111310303002222300113320333023003330022221231",
                "13022201122023233101302100131100311021122201233011323010101323302030300232213012100313220323012130311012201033232002331213013223",
                "11200323030202230100002333220123231021332121201031102320013101313201132100312221302131020011312002232323003332201110132103332113",
                "30311301030300032230233233123222331221101303023302030122011102220133311000121320022120123331211101232302101002102132011113302320",
                "12012023320113201003130310313102330302023121213331321113132101130300210020213012223022222310001030322230103331101210122322031302",
                "30210320301012313013213033131310123001312310112200023032102121032031223320311003003123231200231022310123012122223112310022301320",
                "20233010311120222133323000302313332031302031113102011230123003321200121232310130331331013201212010202021212201300123100220123123",
            };
        if (shared == 16)
            return {
                "3122012321*00**3*32313322*01313321*020233*1323033130100003*013*312230012110*1311111*13202001*30221101122**22231020*00320322*2300",
                "23211*3200*2013*2222232300201*2011*0313001201123*00*22202*0021*10111233332**12331101*00*11*0332*31301033233023103*31031031102232",
                "1202202*1022103*311113*1*032*01030*33321*111102200012312*11*22002001110*0222210333**2213123300*0300*3302233221*22313331*30031330",
                "00*330033*2233333*33203130*10203322311010301233102021223*100122102121131*230011021*021*10022033*1*22*10*32303102***11213*1122020",
                "*12203*0020*00131202033102210*11*10233303231230013122*32202311*231221111*032*0213333*30222022122311*2300**01*113*033003100313*10",
                "302023013*3230012213*2220323*3100120*2133311*020*3111030103*323010020222102101*232*00*01*11011*131*31332*021123130*2*32221033230",
                "202112*323*221321200301*2111212200010203332012001333*00*0320*231*0023131**1122*0123030*3212*301010321103*132231303*221*1301*3330",
                "31200110*0*232*2310*231303313233221*310023*1220103*0*322001*321*1*21311*312303323320131211022202210*31200110013*22311000200*033*",
                "023212032133303301102*112*03312220131202*2*21023*00121321010231*33**20*322**2110312013013123*1*130213302*30*1030*112313320000002",
                "0*3*10313*3113122*013**12221322*3123020*3*3032*20213220001011001000133002211*3032020301012032**113031332203201*31*13212312220*31",
                "31021222*1313*00012*110303311200203**32201320*022*020031320312211**322*11330313102*1*21**20320312231*32123101010230003033233011*",
                "0032231120*003*20**303031230*11301*2301022011230*00120032*101120331222113333**1*223022111032*111*2*2021*3300232113330130231*2320",
                "1133231103323201323*30211011230021*13*3321310030203220100031233*2*230***312023*3120300022121*11131*3*013*120000*2211*20120*22023",
                "22*20111300013320010*23*223010323312301330**101122333*3112100**21333101**230*202*032201020313323100201031*1211322112*233100*220*",
                "1032*2300*22032*1232201*3**3031202223101*13123102113123*03212*22310*0*333001203*1310012303231*10113*1220220013210001330*00113*23",
                "31031211*312303*103112322022122*1*002313123023**1101100302**0213*32*32222213031202*031**0100013120031100202*03001331*2333*312230",
                "2200200*323213320000110113322*13101*2**1303100321*303231012*3132*32103*2302*02211212131*0112**131122*30200130330030*2*0021132323",
                "020*002*30302133112032022023*1302333*2*01*3*1*10101211232232323*10100100111012310231220103011032*13*0210*3213*3*2*3013313222*320",
                "*000122*22*033***23302332010101312123*323203021231130*23102303311200*3232121**1330001120*3010211*3021001*23133002021131*130212*2",
                "33303020232**021*0*33302002231*122301*20131012313231001011*02*2*101332330011222103*33001*12*12011122*01*31*323201200011333202*23",
                "1**00*2*322213120300223230130113122221331110203*3*130*10*3323302*3201*20223111*3331*2101300320032130120*1**32002101*331000102221",
                "0110213*010*32*0122*130030210310330*23*200210211032*11231320313200223332203*201**2033233303*1121231321**0123**00132011212120103*",
                "0*1*13*322*322311113302*021203*1203000*210200212033132110*3110233031022030211320*033*322211*33120**3202001312*120121*01313303*02",
                "3*10010*113*22*222110**230330011100013000*3112032311*2*211332233213*12233101220331*03023*112**002*200103221022233033111*30023302",
            };
    }
    return {};
}
struct Placement {
    int tp = 1, shared = 0;
    std::vector<std::string> rows;   // [moe_layers] x experts characters
    std::string source = "contiguous";
    int held() const { return (experts - shared) / tp + shared; }
    bool holds(int layer, int rank, int e) const {
        const char c = rows.at(size_t(layer))[size_t(e)];
        return c == '*' || c - '0' == rank;
    }
    static Placement make(int tp, std::vector<std::string> rows, std::string source) {
        if (tp != 2 && tp != 4) throw std::invalid_argument("Inkling placement: TP is 2 or 4");
        if (rows.size() != size_t(moe_layers)) throw std::invalid_argument("Inkling placement: needs 24 layers");
        Placement p;
        p.tp = tp;
        p.source = std::move(source);
        for (int l = 0; l < moe_layers; ++l) {
            const auto &row = rows[size_t(l)];
            if (row.size() != size_t(experts)) throw std::invalid_argument("Inkling placement: needs 128 experts per layer");
            int shared = 0, count[max_ranks]{};
            for (char c : row) {
                if (c == '*') ++shared;
                else if (c >= '0' && c < '0' + tp) ++count[c - '0'];
                else throw std::invalid_argument("Inkling placement: unknown holder");
            }
            if (l == 0) p.shared = shared;
            if (shared != p.shared || (experts - shared) % tp)
                throw std::invalid_argument("Inkling placement: shared experts must be the same count on every layer");
            for (int r = 0; r < tp; ++r)
                if (count[r] != (experts - shared) / tp)
                    throw std::invalid_argument("Inkling placement: unbalanced layer");
        }
        p.rows = std::move(rows);
        return p;
    }
    static Placement contiguous(int tp) {
        if (tp != 2 && tp != 4) throw std::invalid_argument("Inkling placement: TP is 2 or 4");
        std::vector<std::string> rows(size_t(moe_layers), std::string(size_t(experts), '0'));
        for (auto &row : rows)
            for (int e = 0; e < experts; ++e) row[size_t(e)] = char('0' + e / (experts / tp));
        return make(tp, std::move(rows), "contiguous");
    }
    // This rank's device table (see above).
    std::vector<int32_t> table(int rank) const {
        std::vector<int32_t> t(size_t(moe_layers) * experts);
        for (int l = 0; l < moe_layers; ++l) {
            int next = 0;
            for (int e = 0; e < experts; ++e) {
                const char c = rows[size_t(l)][size_t(e)];
                const int owner = c == '*' ? -1 : c - '0';
                const int local = holds(l, rank, e) ? next++ : -1;
                t[size_t(l) * experts + size_t(e)] = int32_t(((local + 1) << 4) | (owner + 1));
            }
        }
        return t;
    }
    // The one-token kernels' mode (SlotPlace): 0 contiguous ranges, 1 one holder per expert, 2 shared experts.
    int mode() const {
        if (shared) return 2;
        const auto c = contiguous(tp);
        return rows == c.rows ? 0 : 1;
    }
    // Local index of expert e on rank `rank` (-1: not held).
    int local(int layer, int rank, int e) const {
        if (!holds(layer, rank, e)) return -1;
        int i = 0;
        for (int j = 0; j < e; ++j) i += holds(layer, rank, j);
        return i;
    }
};
// INK_TP_PLACE (value v; null or empty = unset):
//   unset or 1: the built-in balanced placement where one exists (TP = 2 or 4 with exact sums), otherwise contiguous
//               ranges (partial sums) — explicit 1 means exactly what unset means;
//   0: contiguous ranges;
//   2: the built-in placement with 16 shared experts per layer (TP = 2: 72 held/card; TP = 4: 44 held/card). Partial
//      sums cannot use one, so 2 fails there with the reason (give a table file);
//   otherwise: a table file (24 lines of 128 holders, '#' lines skipped), exact sums only.
inline Placement placement_for(const char *v, int tp, bool exact) {
    if (tp != 2 && tp != 4) throw std::invalid_argument("Inkling placement: TP is 2 or 4");
    const std::string_view mode = v && *v ? std::string_view(v) : std::string_view("1");
    if (mode == "0") return Placement::contiguous(tp);
    if (mode == "1") {
        auto rows = exact ? trained_rows(tp, 0) : std::vector<std::string>{};
        if (rows.empty()) return Placement::contiguous(tp);
        return Placement::make(tp, std::move(rows), "built-in");
    }
    if (mode == "2") {
        if (!exact) throw std::invalid_argument("INK_TP_PLACE=2 needs exact sums (INK_TP_EXACT=1)");
        auto rows = trained_rows(tp, 16);
        if (rows.empty())
            throw std::invalid_argument("INK_TP_PLACE=2: the built-in table with shared experts is for TP = 2 or 4 only; "
                                        "use INK_TP_PLACE=1 or 0, or give a TP = " + std::to_string(tp) + " table file");
        return Placement::make(tp, std::move(rows), "built-in, shared");
    }
    if (!exact) throw std::invalid_argument("INK_TP_PLACE needs exact sums (INK_TP_EXACT=1)");
    std::ifstream in{std::string(mode)};
    if (!in) throw std::invalid_argument("INK_TP_PLACE: cannot read " + std::string(mode));
    std::vector<std::string> rows;
    for (std::string line; std::getline(in, line);)
        if (!line.empty() && line[0] != '#') rows.push_back(line);
    return Placement::make(tp, std::move(rows), std::string(mode));
}
inline Placement placement(int tp, bool exact) { return placement_for(std::getenv("INK_TP_PLACE"), tp, exact); }

// ---- Sum mode ---------------------------------------------------------------------------------------------------
// Expert-sharded TP adds the ranks' outputs exactly in the one-card slot order unless INK_TP_EXACT=0, which adds
// per-rank partials in the fixed tree below: fewer bytes exchanged, but FP32 association differs from one card and can
// flip near-tied expert choices and tokens. That is lossy, so it never runs under --mode lossless: the caller must
// ask for a non-lossless mode and then reports the mode and "tp_sums=partial" everywhere it reports its mode. Since
// Wave-15F the launcher picks partial sums itself for --mode balanced / speed on 2 or 4 cards (resolve_sum_plan below).
inline bool exact_sums_requested() { return env_flag("INK_TP_EXACT", true); }
inline bool replicated_requested() {
    const char *v = std::getenv("INK_TP_REPLICATED");
    return v && std::string_view(v) == "1";
}
// True when a graph over `world` cards would add partial sums (lossy) with the current environment.
inline bool partial_sums_selected(int world) {
    return world > 1 && !replicated_requested() && !exact_sums_requested();
}
// Empty when the requested quality mode admits the sum mode; otherwise the reason to refuse the run.
inline std::string sum_mode_error(bool partial_sums, bool lossless_mode) {
    if (partial_sums && lossless_mode)
        return "INK_TP_EXACT=0 (partial TP sums, FP32 reassociation: can change tokens) is lossy and cannot run "
               "--mode lossless; unset INK_TP_EXACT, or pass --mode balanced or speed to accept it";
    return {};
}
// True when INK_TP_PLACE (value v; null or empty = unset) names a placement partial sums can run: unset, 1 (the same as
// unset) or 0 (contiguous ranges). placement_for refuses 2 and table files without exact sums, so those keep exact sums.
inline bool placement_admits_partial(const char *v) {
    if (!v || !*v) return true;
    const std::string_view s(v);
    return s == "0" || s == "1";
}
// The launcher's sum-mode decision (Wave-15F), made before --print-dispatch and before a graph loads.
//   INK_TP_EXACT set (non-empty): honoured verbatim (exact_env "0" selects partial sums on a one-sequence graph over
//     2+ sharded cards; sum_mode_error then refuses it under --mode lossless). automatic = false.
//   INK_TP_EXACT unset or empty: partial sums are chosen automatically only for a one-sequence graph (!wide) on 2 or 4
//     cards, a non-lossless requested mode (the --mode / B70_MODE request, never the KV-derived mode), experts sharded
//     (INK_TP_REPLICATED != 1) and a placement partial sums admit (placement_admits_partial). Otherwise exact sums.
// The caller sets INK_TP_EXACT=0 for the graph only when `automatic` and only for a real launch (after the dispatch
// is printed). Whether the experts are sharded at all also depends on the GGUF's tensor layout (the graph's
// is_official_layout); a general layout replicates the experts and adds exactly whatever this says, and the engine
// then reports mode=lossless with no tp_sums=partial (NativeInklingEngine::partial_sums).
struct SumPlan {
    bool partial = false;     // partial (lossy) TP sums
    bool automatic = false;   // chosen by the mode, not by INK_TP_EXACT
};
inline SumPlan resolve_sum_plan(const char *exact_env, const char *place_env, const char *replicated_env, int world,
                                bool wide, bool lossless_requested) {
    const bool replicated = replicated_env && std::string_view(replicated_env) == "1";
    if (exact_env && *exact_env)
        return {!wide && world > 1 && !replicated && std::atoi(exact_env) == 0, false};
    const bool partial = !wide && (world == 2 || world == 4) && !lossless_requested && !replicated &&
                         placement_admits_partial(place_env);
    return {partial, partial};
}
inline SumPlan resolve_sum_plan(int world, bool wide, bool lossless_requested) {
    return resolve_sum_plan(std::getenv("INK_TP_EXACT"), std::getenv("INK_TP_PLACE"), std::getenv("INK_TP_REPLICATED"),
                            world, wide, lossless_requested);
}

// ---- Attention heads (INK_TP_HEADS) -----------------------------------------------------------------------------
// Empty when v (INK_TP_HEADS; unset or empty = the default "1") names a head mode: 1 (split every layer), full (the
// full-attention layers only) or 0 (replicated); otherwise the reason to refuse the run. Checked by the launcher
// before it prints a dispatch or loads anything, and by the graph.
inline std::string tp_heads_error(const char *v) {
    if (!v || !*v) return {};
    const std::string_view s(v);
    if (s == "0" || s == "1" || s == "full") return {};
    return "INK_TP_HEADS=" + std::string(s) + ": expected 0, 1 or full";
}

// ---- Reduce (the fixed tree) ------------------------------------------------------------------------------------
template<int TP> inline float tree_sum(float a, float b, float c, float d) {
    static_assert(TP == 2 || TP == 4, "Inkling TP is 2 or 4");
    if constexpr (TP == 2) {
        (void)c; (void)d;
        return a + b;
    } else {
        const float ab = a + b;
        const float cd = c + d;
        return ab + cd;
    }
}
inline float tree_sum_n(int tp, float a, float b, float c, float d) {
    return tp == 2 ? tree_sum<2>(a, b, 0.0f, 0.0f) : tree_sum<4>(a, b, c, d);
}

// ---- Peer self-test plan (PeerMap::self_test) -----------------------------------------------------------------------
// Every rank r's phase buffer ph (own[r] + ph * cap) starts with a distinct power-of-two tag(r, ph) in floats [0, 4)
// and NaN in the rest of the test region. Each job runs the production reduce kernel on one reader over 4 floats from
// tp sources (a source is rank k's phase buffer at an offset, read through the reader's mapping of rank k) into the
// reader's own phase buffer; the expected values are exact (powers of two). Stage 1, per reader and phase: the full
// tree of every rank's tag (the old sum-only check), then each ordered (reader, source) pair alone: all tp inputs read
// rank k's tag, so a mapping that reads another rank's or the other phase's buffer gives a different value (the sum of
// all tags is the same under any permutation, so the full tree alone cannot see swapped mappings). Stage 2, per reader,
// phase and source: rank k's own stage-1 output for itself, written by rank k's kernel, read through the mapping, so
// kernel writes on one card are seen by every peer's reads. Stages run with every queue drained in between.
namespace selftest {
constexpr size_t rows = 4;                 // floats per job
constexpr size_t region = 8 + 8 * max_ranks;   // floats of one phase buffer the test uses
constexpr size_t min_cap = 64;             // the test needs this many floats per phase
inline float tag(int rank, int phase) { return float(1u << unsigned(rank + 4 * phase)); }
inline size_t full_at() { return 4; }
inline size_t pair_at(int k) { return 8 + 4 * size_t(k); }
inline size_t seen_at(int tp, int k) { return 8 + 4 * size_t(tp) + 4 * size_t(k); }
struct Ref {
    int rank = 0, phase = 0;
    size_t offset = 0;   // floats from the rank's phase buffer
};
struct Job {
    int reader = 0;
    std::array<Ref, max_ranks> src{};   // [0, tp)
    Ref dst{};                          // on the reader
    float want = 0.0f;
    std::string what;
};
inline std::vector<std::vector<Job>> plan(int tp) {
    if (tp != 2 && tp != 4) throw std::invalid_argument("Inkling peer self-test: TP is 2 or 4");
    std::vector<std::vector<Job>> stages(2);
    for (int r = 0; r < tp; ++r)
        for (int ph = 0; ph < 2; ++ph) {
            Job full;
            full.reader = r;
            float t[max_ranks]{};
            for (int k = 0; k < tp; ++k) {
                full.src[size_t(k)] = {k, ph, 0};
                t[k] = tag(k, ph);
            }
            full.dst = {r, ph, full_at()};
            full.want = tree_sum_n(tp, t[0], t[1], t[2], t[3]);
            full.what = "rank " + std::to_string(r) + " phase " + std::to_string(ph) + " tree of every rank";
            stages[0].push_back(full);
            for (int k = 0; k < tp; ++k) {
                Job pair;
                pair.reader = r;
                for (int i = 0; i < tp; ++i) pair.src[size_t(i)] = {k, ph, 0};
                pair.dst = {r, ph, pair_at(k)};
                const float v = tag(k, ph);
                pair.want = tree_sum_n(tp, v, v, v, v);
                pair.what = "rank " + std::to_string(r) + " reading rank " + std::to_string(k) + " phase " +
                            std::to_string(ph);
                stages[0].push_back(pair);
                Job seen;
                seen.reader = r;
                for (int i = 0; i < tp; ++i) seen.src[size_t(i)] = {k, ph, pair_at(k)};
                seen.dst = {r, ph, seen_at(tp, k)};
                const float w = pair.want;   // rank k's own pair job for itself has the same value
                seen.want = tree_sum_n(tp, w, w, w, w);
                seen.what = "rank " + std::to_string(r) + " reading rank " + std::to_string(k) + "'s kernel output, phase " +
                            std::to_string(ph);
                stages[1].push_back(seen);
            }
        }
    return stages;
}
// Initial contents of one phase buffer's test region.
inline std::vector<float> initial_region(int rank, int phase) {
    std::vector<float> v(region, std::numeric_limits<float>::quiet_NaN());
    for (size_t i = 0; i < rows; ++i) v[i] = tag(rank, phase);
    return v;
}
// Empty when the job's 4 output floats (got) hold its expected value; otherwise the mismatch.
inline std::string check(const Job &job, const float *got) {
    for (size_t i = 0; i < rows; ++i)
        if (!(got[i] == job.want))
            return "peer self-test mismatch: " + job.what + " (got " + std::to_string(got[i]) + ", want " +
                   std::to_string(job.want) + ")";
    return {};
}
} // namespace selftest

// ---- Process-owned exchange buffers -------------------------------------------------------------------------------
// Direct peer reads export each rank's exchange buffer once (zeMemGetIpcHandle) and never put the handle back: Intel
// NEO caches imported mappings by dma-buf FD number, so a returned FD would be reused by the next export and alias a
// stale buffer (shared/tp_allreduce.hpp). The export also holds host pages 1:1 with the exported allocation for as
// long as its FD lives. So exported buffers belong to the process, not to a graph: a graph leases one per card, and a
// later graph on that card reuses an idle one (the same allocation, the same cached export handle) instead of
// exporting a new allocation. ExchangeBook is the bookkeeping: at most max_per_device buffers per card; a lease takes
// the smallest idle buffer that fits; a card at its bound first frees idle buffers that were never exported; when the
// card is still at its bound the lease fails and the caller stages through host memory instead (bounded host pins).
class ExchangeBook {
public:
    static constexpr int max_per_device = 2;
    struct Entry {
        int device = -1;
        size_t bytes = 0;
        void *ptr = nullptr;
        bool busy = false, exported = false;
    };
    struct Lease {
        void *ptr = nullptr;
        size_t bytes = 0;
        bool fresh = false;   // allocated by this lease (the caller's free memory just dropped by `bytes`)
    };
    // alloc(bytes) -> void* (nullptr: no room), release(ptr) frees an idle never-exported buffer.
    template<class Alloc, class Free> Lease lease(int device, size_t bytes, Alloc &&alloc, Free &&release) {
        std::lock_guard<std::mutex> lock(mu);
        if (device < 0 || !bytes) return {};
        Entry *best = nullptr;
        for (auto &e : book)
            if (e.device == device && !e.busy && e.bytes >= bytes && (!best || e.bytes < best->bytes)) best = &e;
        if (best) {
            best->busy = true;
            return {best->ptr, best->bytes, false};
        }
        for (size_t i = 0; i < book.size() && count_unlocked(device) >= max_per_device;) {
            const Entry &e = book[i];
            if (e.device == device && !e.busy && !e.exported) {
                release(e.ptr);
                book.erase(book.begin() + std::ptrdiff_t(i));
            } else {
                ++i;
            }
        }
        if (count_unlocked(device) >= max_per_device) return {};
        void *p = alloc(bytes);
        if (!p) return {};
        book.push_back({device, bytes, p, true, false});
        return {p, bytes, true};
    }
    // The lease ends (every queue that used the buffer has drained and every import of it is closed).
    void give_back(void *ptr) noexcept {
        std::lock_guard<std::mutex> lock(mu);
        for (auto &e : book)
            if (e.ptr == ptr) e.busy = false;
    }
    void mark_exported(void *ptr) noexcept {
        std::lock_guard<std::mutex> lock(mu);
        for (auto &e : book)
            if (e.ptr == ptr) e.exported = true;
    }
    bool owns(const void *ptr, size_t *bytes = nullptr, bool *exported = nullptr) const {
        std::lock_guard<std::mutex> lock(mu);
        for (const auto &e : book)
            if (e.ptr == ptr) {
                if (bytes) *bytes = e.bytes;
                if (exported) *exported = e.exported;
                return true;
            }
        return false;
    }
    int count(int device) const {
        std::lock_guard<std::mutex> lock(mu);
        return count_unlocked(device);
    }
    size_t size() const {
        std::lock_guard<std::mutex> lock(mu);
        return book.size();
    }

private:
    mutable std::mutex mu;
    std::vector<Entry> book;
    int count_unlocked(int device) const noexcept {
        int n = 0;
        for (const auto &e : book) n += e.device == device;
        return n;
    }
};

} // namespace b70::ink_p2p
