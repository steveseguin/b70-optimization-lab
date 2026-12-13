#pragma once
// Host-only C++20. Decode the raw pieces once at engine load, then share
// the immutable base across requests. Each sequence owns its own Engine.
//
//   using namespace b70::json_schema;
//   auto base = VocabBase::from_arcane(tok);
//   auto v = Vocabulary::from_base(base, cfg.vocab_size, stops, cfg.eos_id, cfg.eot_id);
//   Engine e(std::move(v), Schema::request(request_json));
//   auto const& words = e.allowed_mask();   // upload before sampling each row
//   if (!e.step(sampled_id)) ...;           // rejection leaves e unchanged
//   if (e.stopped()) ...;                   // never append the stop piece to output
//
// Global mask_base = 0, mask_bits = logits vocabulary size, stride = words.size().
// Call before both greedy and non-greedy picks, including the prefill pick. For a
// speculative path simulate each ancestor on a copy, commit only verified steps.
// A returned row is borrowed until the next mutating call. No row after a stop.
//
// Liveness is prefix extendibility, not a deadline. JSON admits unbounded strings,
// whitespace, arrays etc. Keep a generation budget and check accepting() on truncation.
// Byte fallback and at least one stop are checked at setup. This lets every legal
// byte continuation be emitted, even when a merged token ends inside a code point.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace b70 {
struct JsonVerifyPlan;
}

namespace b70::json_schema {
namespace detail {

using std::size_t;
using std::string;
using std::string_view;
using std::vector;
using Text = std::u16string;
using Names = std::set<Text>;
using Ids = vector<int>;
using Terms = vector<Ids>;

[[noreturn]] inline void invalid(const string& message) {
    throw std::invalid_argument("json mask: " + message);
}
inline bool ws(unsigned c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }
inline bool digit(unsigned c) { return c >= '0' && c <= '9'; }
inline int hex(unsigned c) {
    if (digit(c)) return int(c - '0');
    if (c >= 'a' && c <= 'f') return int(c - 'a') + 10;
    if (c >= 'A' && c <= 'F') return int(c - 'A') + 10;
    return -1;
}

// RFC 8259 strings compare by decoded UTF-16 units. This also preserves lone
// escaped surrogates permitted by the ABNF. Raw UTF-8 must encode scalar values.
struct Quoted {
    enum Mode { Plain, Slash, Unicode, Utf8 } mode = Plain;
    uint32_t cp = 0, left = 0, lo = 128, hi = 191;
    Text text;
    bool other = false; // already differs from every distinguished literal/key
    void emit(uint32_t u) {
        if (!other) {
            if (u >= 65536) {
                u -= 65536;
                text.push_back(char16_t(0xd800 + (u >> 10)));
                u = 0xdc00 + (u & 1023);
            }
            text.push_back(char16_t(u));
        }
        mode = Plain;
        cp = left = 0;
        lo = 128;
        hi = 191;
    }
    // The caller consumes the closing quote in Plain.
    bool push(unsigned c) {
        if (mode == Unicode) {
            int h = hex(c);
            if (h < 0) return false;
            cp = cp * 16 + unsigned(h);
            if (!--left) emit(cp);
        } else if (mode == Slash) {
            switch (c) {
            case 'u': mode = Unicode; left = 4; break;
            case '"': case '\\': case '/': emit(c); break;
            case 'b': emit(8); break;
            case 'f': emit(12); break;
            case 'n': emit(10); break;
            case 'r': emit(13); break;
            case 't': emit(9); break;
            default: return false;
            }
        } else if (mode == Utf8) {
            if (c < lo || c > hi) return false;
            lo = 128;
            hi = 191;
            cp = cp * 64 + (c & 63);
            if (!--left) emit(cp);
        } else if (c == '\\') {
            mode = Slash;
        } else if (c < 32 || c == '"') {
            return false;
        } else if (c < 128) {
            emit(c);
        } else {
            if (c < 194 || c > 244) return false;
            mode = Utf8;
            left = c < 224 ? 1 : c < 240 ? 2 : 3;
            cp = c & (63u >> left);
            if (c == 224) lo = 160;
            if (c == 237) hi = 159;
            if (c == 240) lo = 144;
            if (c == 244) hi = 143;
        }
        return true;
    }
    bool matches(const Text& target, bool final) const {
        if (other || !target.starts_with(text)) return false;
        if (final) return target.size() == text.size() && mode == Plain;
        if (mode == Plain) return true;
        if (target.size() == text.size()) return false;
        uint32_t u = target[text.size()];
        if (mode == Slash) return true;
        if (mode == Unicode) return (u >> (4 * left)) == cp;
        if (u >= 0xd800 && u <= 0xdfff) {
            if (u >= 0xdc00 || target.size() <= text.size() + 1) return false;
            uint32_t v = target[text.size() + 1];
            if (v < 0xdc00 || v > 0xdfff) return false;
            u = 65536 + ((u - 0xd800) << 10) + v - 0xdc00;
        }
        uint32_t next = 128 + ((u >> (6 * (left - 1))) & 63);
        return (u >> (6 * left)) == cp && next >= lo && next <= hi;
    }
};

enum class Num { Start, Minus, Zero, Whole, Dot, Fraction, E, Sign, Exp };
inline bool complete(Num n) {
    return n == Num::Zero || n == Num::Whole || n == Num::Fraction || n == Num::Exp;
}
inline bool advance(Num& n, unsigned c) {
    if (digit(c)) {
        switch (n) {
        case Num::Zero: return false;
        case Num::Start: case Num::Minus: n = c == '0' ? Num::Zero : Num::Whole; break;
        case Num::Dot: n = Num::Fraction; break;
        case Num::E: case Num::Sign: n = Num::Exp; break;
        default: break;
        }
    } else if (c == '-' && n == Num::Start) n = Num::Minus;
    else if ((c == '+' || c == '-') && n == Num::E) n = Num::Sign;
    else if (c == '.' && (n == Num::Zero || n == Num::Whole)) n = Num::Dot;
    else if ((c == 'e' || c == 'E') && complete(n) && n != Num::Exp) n = Num::E;
    else return false;
    return true;
}

// Exact decimal comparisons, including arbitrary-length signed exponents.
// The exponent is never used as an allocation size or converted to double.
inline string_view significant(string_view digits) {
    size_t n = digits.find_first_not_of('0');
    return n == string_view::npos ? string_view{} : digits.substr(n);
}
inline string offset(string a, int64_t shift) {
    if (!shift) return a;
    bool negative = a[0] == '-';
    if (negative) a.erase(0, 1);
    string b = std::to_string(shift < 0 ? -shift : shift);
    bool subtract = negative != (shift < 0);
    if (a.size() < b.size() || (a.size() == b.size() && a < b)) {
        a.swap(b);
        negative = shift < 0;
    }
    int carry = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        char& d = a[a.size() - 1 - i];
        int v = d - '0' + carry;
        if (i < b.size()) v += (subtract ? -1 : 1) * (b[b.size() - 1 - i] - '0');
        carry = v < 0 ? -1 : v / 10;
        d = char('0' + v - 10 * carry);
    }
    if (carry) a.insert(a.begin(), '1');
    string_view mag = significant(a);
    if (mag.empty()) return "0";
    return (negative ? "-" : "") + string(mag);
}

struct Decimal {
    bool negative = false;
    string digits, power = "0";
    bool integer() const { return power[0] != '-'; }
    bool operator==(const Decimal&) const = default;
};

struct Mantissa {
    bool neg, has_e, exp_neg, signed_exp;
    string digits;
    string_view exp;
    int64_t base = 0;
    explicit Mantissa(string_view s) {
        neg = s.starts_with('-');
        if (neg) s.remove_prefix(1);
        size_t e = s.find_first_of("eE");
        has_e = e != string_view::npos;
        exp = has_e ? s.substr(e + 1) : string_view{};
        exp_neg = exp.starts_with('-');
        signed_exp = exp_neg || exp.starts_with('+') || !exp.empty();
        if (exp_neg || exp.starts_with('+')) exp.remove_prefix(1);
        exp = significant(exp);
        s = s.substr(0, e);
        auto dot = s.find('.');
        if (dot != string_view::npos) base = -int64_t(s.size() - dot - 1);
        for (char c : s)
            if (c != '.' && (c != '0' || !digits.empty())) digits += c;
    }
    void normalize() {
        while (!digits.empty() && digits.back() == '0') {
            digits.pop_back();
            ++base;
        }
    }
    Decimal value() const {
        if (digits.empty()) return {};
        string e = exp.empty() ? "0" : (exp_neg ? "-" : "") + string(exp);
        return {neg, digits, offset(e, base)};
    }
    bool reaches(const Decimal& d) const {
        if (d.digits.empty()) return digits.empty();
        if (neg != d.negative) return false;
        if (!has_e) {
            if (d.digits.starts_with(digits)) return true;
            return digits.starts_with(d.digits) &&
                   digits.find_first_not_of('0', d.digits.size()) == string::npos;
        }
        if (digits != d.digits) return false;
        string wanted = offset(d.power, -base);
        if (wanted == "0") return exp.empty();
        if (signed_exp && exp_neg != (wanted[0] == '-')) return false;
        return string_view(wanted).substr(wanted[0] == '-').starts_with(exp);
    }
    // For a fixed nonzero mantissa, integrality iff exponent >= -base.
    // An unbounded interval survives every finite exclusion. Otherwise scan
    // only prefix-compatible magnitudes, at most exclusions.size()+1 trials.
    bool reaches_other(bool integer, const vector<Decimal>& exclusions) const {
        if (!has_e) return true;
        if (digits.empty())
            return integer && std::find(exclusions.begin(), exclusions.end(), Decimal{}) == exclusions.end();
        if (!signed_exp || integer != exp_neg) return true;
        int64_t limit = integer ? base : -base - 1;
        if (limit < 0) return false;
        string bound = std::to_string(limit);
        if (exp.size() > bound.size() || (exp.size() == bound.size() && exp > bound)) return false;
        int64_t low = 0;
        for (char c : exp) low = 10 * low + c - '0';
        int64_t high = exp.empty() ? limit : low;
        for (;;) {
            for (int64_t i = low; i <= high; ++i) {
                Decimal test{neg, digits, std::to_string(base + (exp_neg ? -i : i))};
                if (std::find(exclusions.begin(), exclusions.end(), test) == exclusions.end()) return true;
            }
            if (!low || low > limit / 10) break;
            low *= 10;
            high = std::min(limit, high * 10 + 9);
        }
        return false;
    }
};

enum Kind { Object, Array, String, Int, Real, True, False, Null, Number };
struct Value {
    Kind kind = Null;
    Text text;
    Decimal num;
    vector<Value> list;
    std::map<Text, Value> members;
    const Value* get(const Text& key) const {
        auto i = members.find(key);
        return i == members.end() ? nullptr : &i->second;
    }
    const Value& at(const Text& key) const {
        if (auto p = get(key)) return *p;
        invalid("missing format field");
    }
    bool is(const Text& s) const { return kind == String && text == s; }
};

// The recursive reader is only for the schema/request. Generated data uses
// the iterative pushdown machine below and has no fixed nesting limit.
struct Reader {
    string_view in;
    void space() { while (!in.empty() && ws(in.front())) in.remove_prefix(1); }
    bool take(string_view s) {
        space();
        if (!in.starts_with(s)) return false;
        in.remove_prefix(s.size());
        return true;
    }
    Text quoted() {
        if (!take("\"")) invalid("expected quoted string");
        Quoted q;
        while (!in.empty()) {
            unsigned char c = in.front();
            in.remove_prefix(1);
            if (c == '"' && q.mode == Quoted::Plain) return q.text;
            if (!q.push(c)) invalid("bad string");
        }
        invalid("unterminated string");
    }
    Value parse(unsigned depth = 0) {
        if (depth > 256) invalid("schema/request too deep");
        Value v;
        if (take("{")) {
            v.kind = Object;
            if (!take("}")) {
                do {
                    Text key = quoted();
                    if (!take(":")) invalid("missing colon");
                    if (!v.members.emplace(std::move(key), parse(depth + 1)).second)
                        invalid("duplicate request/schema key");
                } while (take(","));
                if (!take("}")) invalid("missing }");
            }
        } else if (take("[")) {
            v.kind = Array;
            if (!take("]")) {
                do { v.list.push_back(parse(depth + 1)); } while (take(","));
                if (!take("]")) invalid("missing ]");
            }
        } else if (take("true")) v.kind = True;
        else if (take("false")) v.kind = False;
        else if (take("null")) v.kind = Null;
        else if (in.starts_with('"')) {
            v.kind = String;
            v.text = quoted();
        } else {
            Num n = Num::Start;
            size_t i = 0;
            while (i < in.size() && advance(n, in[i])) ++i;
            if (!complete(n)) invalid("bad JSON value");
            Mantissa m(in.substr(0, i));
            m.normalize();
            v.num = m.value();
            v.kind = v.num.integer() ? Int : Real;
            in.remove_prefix(i);
        }
        return v;
    }
    Value read() {
        Value v = parse();
        space();
        if (!in.empty()) invalid("trailing JSON");
        return v;
    }
};


// A goal is a conjunction of signed schema IDs. Type-specialized Boolean
// expansion makes a union of plans. Every retained plan has a witness.
// In particular, oneOf compiles to exactly-one, even when branches overlap.
struct Plan {
    Kind kind;
    bool fixed = false;
    Text text;
    Names except;
    Decimal number;
    vector<Decimal> excluded;

    bool open = true;
    Names required;
    std::map<Text, int> keys; // 0 = forbidden, 1 = unconstrained
    vector<Names> outside;   // each needs at least one key outside this set

    bool tuple = false;
    Ids positions;
    int items = 1;
    Ids witnesses;          // each goal must be met by some array element
    Terms mismatches;       // per forbidden tuple, goals that disprove equality
    size_t horizon = 0;
    explicit Plan(Kind k) : kind(k) {}
    int property(const Text& key) const {
        auto it = keys.find(key);
        return it != keys.end() ? it->second : int(open);
    }
};
struct Program {
    vector<Plan> plans;
    Terms goals{{}, {}};
    int root = 0;
};
enum Op { All, Any, One, Type, Literal, Required, Property, Closed, Items, Sequence };
struct Node {
    Op op;
    Ids args;
    Text name;
    Names names;
    Decimal number;
    unsigned types = 0;
    explicit Node(Op o, Ids a = {}) : op(o), args(std::move(a)) {}
};

class Builder {
    vector<Node> nodes{Node(All)};
    std::map<Ids, int> known;
    std::map<std::pair<int, Kind>, Terms> expanded;
    Program out;
    static constexpr size_t max_terms = 65536;

    int add(Node node) {
        nodes.push_back(std::move(node));
        return int(nodes.size() - 1);
    }
    int type(unsigned mask) {
        Node n(Type);
        n.types = mask;
        return add(std::move(n));
    }
    static unsigned types(const Value& v) {
        if (v.kind == Array && !v.list.empty()) {
            unsigned mask = 0;
            Names seen;
            for (const auto& x : v.list) {
                // "number" includes "integer", but the two names are distinct.
                if (x.kind != String || !seen.insert(x.text).second) invalid("bad type array");
                mask |= types(x);
            }
            return mask;
        }
        if (v.is(u"object")) return 1 << Object;
        if (v.is(u"array")) return 1 << Array;
        if (v.is(u"string")) return 1 << String;
        if (v.is(u"integer")) return 1 << Int;
        if (v.is(u"number")) return (1 << Int) | (1 << Real);
        if (v.is(u"boolean")) return (1 << True) | (1 << False);
        if (v.is(u"null")) return 1 << Null;
        invalid("unsupported type");
    }
    int named(Op op, const Text& s, Ids a = {}) {
        Node n(op, std::move(a));
        n.name = s;
        return add(std::move(n));
    }
    int constant(const Value& v) {
        if (v.kind == String || v.kind == Int || v.kind == Real) {
            Node n(Literal);
            n.types = 1 << v.kind;
            n.name = v.text;
            n.number = v.num;
            return add(std::move(n));
        }
        int t = type(1 << v.kind);
        if (v.kind == Object) {
            Node n(All, {t}), closed(Closed);
            for (const auto& [key, val] : v.members) {
                closed.names.insert(key);
                n.args.push_back(named(Required, key));
                n.args.push_back(named(Property, key, {constant(val)}));
            }
            n.args.push_back(add(std::move(closed)));
            return add(std::move(n));
        }
        if (v.kind == Array) {
            Node seq(Sequence);
            for (const auto& x : v.list) seq.args.push_back(constant(x));
            return add(Node(All, {t, add(std::move(seq))}));
        }
        return t;
    }
    int schema(const Value& v) {
        if (v.kind == True || v.kind == False) return add(Node(v.kind == True ? All : Any));
        if (v.kind != Object) invalid("schema must be an object or boolean");
        Node n(All), closed(Closed);
        for (const auto& [k, x] : v.members) {
            if (k == u"type") n.args.push_back(type(types(x)));
            else if (k == u"const") n.args.push_back(constant(x));
            else if (k == u"properties") {
                if (x.kind != Object) invalid("bad properties");
                for (const auto& [key, val] : x.members) {
                    closed.names.insert(key);
                    n.args.push_back(named(Property, key, {schema(val)}));
                }
            } else if (k == u"required") {
                if (x.kind != Array) invalid("bad required");
                Names seen;
                for (const auto& key : x.list) {
                    if (key.kind != String || !seen.insert(key.text).second) invalid("bad required key");
                    n.args.push_back(named(Required, key.text));
                }
            } else if (k == u"additionalProperties") {
                if (x.kind != True && x.kind != False) invalid("additionalProperties must be boolean");
            } else if (k == u"items") n.args.push_back(add(Node(Items, {schema(x)})));
            else if (k == u"enum" || k == u"anyOf" || k == u"oneOf") {
                if (x.kind != Array || x.list.empty()) invalid("expected nonempty list");
                Node choices(k == u"oneOf" ? One : Any);
                for (const auto& c : x.list)
                    choices.args.push_back(k == u"enum" ? constant(c) : schema(c));
                n.args.push_back(add(std::move(choices)));
            } else if (k != u"title" && k != u"description" && k != u"$comment" &&
                       k != u"default" && k != u"examples" && k != u"$schema" && k != u"$id") {
                invalid("unsupported schema keyword");
            }
        }
        if (auto p = v.get(u"additionalProperties"); p && p->kind == False)
            n.args.push_back(add(std::move(closed)));
        return add(std::move(n));
    }

    static bool canonical(Ids& ids) {
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        for (int id : ids) {
            if (id >= 0) break;
            if (std::binary_search(ids.begin(), ids.end(), -id)) return false;
        }
        return true;
    }
    static void append(Terms& to, const Terms& from) {
        if (to.size() + from.size() > max_terms) invalid("schema expansion too large");
        to.insert(to.end(), from.begin(), from.end());
    }
    static Terms product(const Terms& a, const Terms& b) {
        if (a.empty() || b.empty()) return {};
        if (a.size() == 1 && a.front().empty()) return b;
        if (b.size() == 1 && b.front().empty()) return a;
        if (a.size() > max_terms / b.size()) invalid("schema product too large");
        Terms result;
        for (const auto& x : a) for (const auto& y : b) {
            auto z = x;
            z.insert(z.end(), y.begin(), y.end());
            if (canonical(z)) result.push_back(std::move(z));
        }
        return result;
    }
    const Node& node(int id) const { return nodes[id < 0 ? -id : id]; }
    const Terms& expand(int id, Kind k) {
        auto [it, fresh] = expanded.try_emplace({id, k});
        Terms& d = it->second;
        if (!fresh) return d;
        const Node& n = node(id);
        bool pos = id > 0;
        if (n.op == All || n.op == Any) {
            bool conjunction = (n.op == All) == pos;
            if (conjunction) d.emplace_back();
            for (int child : n.args) {
                const auto& part = expand(pos ? child : -child, k);
                if (conjunction) {
                    d = product(d, part);
                    if (d.empty()) break;
                } else {
                    if (part.size() == 1 && part[0].empty()) {
                        d = Terms(1);
                        break;
                    }
                    append(d, part);
                }
            }
        } else if (n.op == One) {
            // Negation is zero or at least two. Keep branch multiplicity.
            if (!pos) {
                Terms none(1);
                for (int c : n.args) none = product(none, expand(-c, k));
                append(d, none);
            }
            for (size_t i = 0; i < n.args.size(); ++i) {
                Terms chosen = expand(n.args[i], k);
                if (chosen.empty()) continue;
                if (pos) {
                    for (size_t j = 0; j < n.args.size() && !chosen.empty(); ++j)
                        if (j != i) chosen = product(chosen, expand(-n.args[j], k));
                    append(d, chosen);
                } else {
                    for (size_t j = i + 1; j < n.args.size(); ++j)
                        append(d, product(chosen, expand(n.args[j], k)));
                }
            }
        } else if (n.op == Type || n.op == Literal) {
            bool applies = (n.types & (1u << k)) != 0;
            if (applies && n.op == Literal) d.push_back({id});
            else if (applies == pos) d.emplace_back();
        } else if (k == ((n.op == Items || n.op == Sequence) ? Array : Object)) {
            d.push_back({id});
        } else if (pos) {
            d.emplace_back(); // e.g. "items" holds vacuously on a string
        }
        if (d.size() > 1) {
            std::sort(d.begin(), d.end());
            d.erase(std::unique(d.begin(), d.end()), d.end());
            if (d.front().empty()) d.resize(1);
        }
        return d;
    }

    bool object(Plan& p, const Ids& atoms) {
        std::map<Text, Ids> conditions;
        Names banned;
        for (int a : atoms) {
            const Node& n = node(a);
            if (n.op == Required) {
                (a > 0 ? p.required : banned).insert(n.name);
                conditions[n.name];
            } else if (n.op == Property) {
                if (a < 0) p.required.insert(n.name);
                conditions[n.name].push_back(a > 0 ? n.args[0] : -n.args[0]);
            } else if (a > 0) {
                p.open = false;
                for (auto& name : n.names) conditions[name];
            } else {
                p.outside.push_back(n.names);
                for (auto& name : n.names) conditions[name];
            }
        }
        for (auto& [key, constraints] : conditions) {
            bool ok = !banned.contains(key);
            for (int a : atoms)
                if (a > 0 && node(a).op == Closed && !node(a).names.contains(key)) ok = false;
            if (ok) p.keys[key] = goal(constraints);
            else p.keys[key] = 0;
            if (!p.keys[key] && p.required.contains(key)) return false;
        }
        // All keys can be supplied together. An open object can always
        // discharge every outstanding negative closed-set test with a fresh key.
        if (!p.open) for (auto& set : p.outside) {
            bool ok = false;
            for (auto& [key, g] : p.keys) if (g && !set.contains(key)) ok = true;
            if (!ok) return false;
        }
        return true;
    }
    bool array(Plan& p, const Ids& atoms) {
        Ids all, neg;
        const Ids* tuple = nullptr;
        Terms forbidden;
        for (int a : atoms) {
            const Node& n = node(a);
            if (n.op == Items) {
                if (a > 0) all.push_back(n.args[0]);
                else neg.push_back(-n.args[0]);
            } else if (a < 0) forbidden.push_back(n.args);
            else if (!tuple) tuple = &n.args;
            else {
                if (tuple->size() != n.args.size()) return false;
                for (size_t i = 0; i < tuple->size(); ++i)
                    if (!goal({(*tuple)[i], n.args[i]})) return false;
            }
        }
        if (tuple) {
            // A positive constant fixes every item, so all other conjuncts
            // can be decided at compile time.
            p.tuple = true;
            for (int t : *tuple) {
                Ids g = all;
                g.push_back(t);
                if (!goal(g)) return false;
                p.positions.push_back(goal({t}));
            }
            for (int n : neg) {
                bool hit = false;
                for (int t : *tuple) if (goal({t, n})) hit = true;
                if (!hit) return false;
            }
            for (auto& f : forbidden) if (f.size() == tuple->size()) {
                bool differs = false;
                for (size_t i = 0; i < f.size(); ++i)
                    if (goal({(*tuple)[i], -f[i]})) differs = true;
                if (!differs) return false;
            }
            p.horizon = tuple->size();
            return true;
        }
        p.items = goal(all);
        // With no length bound, independent witnesses can always be appended
        // and the result extended beyond all forbidden constant lengths.
        auto extra = [&](int child) {
            auto g = all;
            g.push_back(child);
            return goal(g);
        };
        for (int n : neg) {
            int g = extra(n);
            if (!g) return false;
            p.witnesses.push_back(g);
        }
        for (const auto& f : forbidden) {
            if (f.empty() && !p.items) return false;
            Ids row;
            for (int item : f) row.push_back(extra(-item));
            p.mismatches.push_back(std::move(row));
            p.horizon = std::max(p.horizon, f.size() + 1);
        }
        return true;
    }
    bool fill(Plan& p, const Ids& atoms) {
        if (p.kind == Object) return object(p, atoms);
        if (p.kind == Array) return array(p, atoms);
        for (int id : atoms) {
            const Node& n = node(id);
            if (id < 0) {
                if (p.kind == String) p.except.insert(n.name);
                else p.excluded.push_back(n.number);
            } else {
                if (p.fixed && (p.text != n.name || p.number != n.number)) return false;
                p.fixed = true;
                p.text = n.name;
                p.number = n.number;
            }
        }
        return !p.fixed || (!p.except.contains(p.text) &&
                std::find(p.excluded.begin(), p.excluded.end(), p.number) == p.excluded.end());
    }
    int goal(Ids ids) {
        if (!canonical(ids)) return 0;
        auto [it, fresh] = known.try_emplace(ids, 0);
        if (!fresh) return it->second;
        if (ids.empty()) it->second = 1; // unconstrained arrays recurse into the universal goal
        Ids choices;
        bool any_int = false;
        for (Kind k : {Object, Array, String, Int, Real, True, False, Null}) {
            Terms terms(1);
            for (int id : ids) {
                terms = product(terms, expand(id, k));
                if (terms.empty()) break;
            }
            for (const auto& atoms : terms) {
                if (k == Int && atoms.empty()) any_int = true;
                if (k == Real && atoms.empty() && any_int) {
                    out.plans[choices.back()].kind = Number;
                    continue;
                }
                Plan p(k);
                if (!fill(p, atoms)) continue;
                choices.push_back(int(out.plans.size()));
                out.plans.push_back(std::move(p));
            }
        }
        if (choices.empty()) return 0;
        int result = ids.empty() ? 1 : int(out.goals.size());
        if (!ids.empty()) out.goals.emplace_back();
        out.goals[result] = std::move(choices);
        return it->second = result;
    }
public:
    Program build(const Value& spec) {
        goal({});
        out.root = goal({schema(spec)});
        if (!out.root) invalid("unsatisfiable schema");
        return std::move(out);
    }
};

} // namespace detail

// Supported assertions: boolean schemas, type (including unions), properties,
// required, boolean additionalProperties, items, const, enum, anyOf and oneOf.
// Reject unsupported assertions and unsatisfiable schemas at setup.
class Schema {
    friend class Engine;
    std::shared_ptr<const detail::Program> program_;
    explicit Schema(const detail::Value& s)
        : program_(std::make_shared<detail::Program>(detail::Builder{}.build(s))) {}
    static Schema format(const detail::Value& f) {
        if (f.is(u"json") || f.at(u"type").is(u"json_object")) return json_object();
        if (!f.at(u"type").is(u"json_schema")) detail::invalid("unsupported response_format");
        return Schema(f.at(u"json_schema").at(u"schema"));
    }
public:
    static Schema json_object() { return compile(R"({"type":"object"})"); }
    static Schema compile(std::string_view schema) { return Schema(detail::Reader{schema}.read()); }
    // Full OpenAI/Ollama request, bare OpenAI response_format or bare "json".
    // Use compile() for a bare schema, including Ollama's object-valued format.
    static Schema request(std::string_view json) {
        auto v = detail::Reader{json}.read();
        if (auto f = v.get(u"format")) {
            if (v.get(u"response_format")) detail::invalid("ambiguous format");
            if (f->is(u"json")) return json_object();
            return Schema(*f);
        }
        if (auto f = v.get(u"response_format")) return format(*f);
        return format(v);
    }
};


namespace detail {

// Determinization by sets of live plans. Each child returns the tags of ALL
// satisfied goals, so one item can discharge several negative items predicates.
// No backtracking, reparsing of completed values, or guessed key order.
struct Tag {
    size_t parent = 0, witness = 0;
    bool operator==(const Tag&) const = default;
};
struct Branch {
    int plan;
    Tag tag;
    vector<size_t> pending;
};
using Branches = vector<Branch>;
struct Frame {
    Branches live;
    Names seen; // only names that affect the schema. Plain JSON permits repeats.
    Text key;
    bool unknown = false, other_key = false;
    size_t index = 0;
};
enum Phase { Want, Done, FirstKey, NextKey, Key, Colon, FirstItem, After,
             Str, Numeric, Keyword };

// Without numeric literals, the actual coefficient is irrelevant. Keep only
// the decimal position of its last nonzero digit and a saturated exponent.
// Thus e.g. 123 and 456 share a mask, but 120 and 123 need distinct masks.
struct Scale {
    bool nonzero = false, minus = false;
    int64_t base = 0, fractional = 0, exponent = 0;

    void update(Num n, unsigned c) {
        if (n == Num::Sign) minus = c == '-';
        if (!digit(c)) return;
        if (n == Num::Exp) {
            int64_t limit = (base < 0 ? -base : base) + 1;
            if (exponent < limit) {
                int64_t d = c - '0';
                exponent = exponent > limit / 10 ? limit : std::min(limit, exponent * 10 + d);
            }
        } else {
            if (n == Num::Fraction) ++fractional;
            if (c != '0') {
                nonzero = true;
                base = -fractional;
            } else if (nonzero && n != Num::Fraction) ++base;
        }
    }
    bool permits(Num n, bool integer, bool final) const {
        if (!final && n != Num::E && n != Num::Sign && n != Num::Exp) return true;
        if (!nonzero) return integer;
        if (!final && (n == Num::E || integer != minus)) return true;
        return integer == (minus ? base >= exponent : base >= -exponent);
    }
};

struct State {
    const Program* code;
    vector<Frame> stack;
    Branches live;
    Phase phase = Want;
    Quoted q;
    Num num = Num::Start;
    bool track = false, exact = false;
    Scale scale;
    string raw;
    string_view tail;
    explicit State(const Program& p) : code(&p) {}
    const Plan& plan(const Branch& b) const { return code->plans[b.plan]; }
    bool object(const Frame& f) const { return plan(f.live.front()).kind == Object; }

    bool can_close(const Frame& f, const Branch& b) const {
        const auto& p = plan(b);
        if (p.kind == Object) {
            for (const auto& name : p.required) if (!f.seen.contains(name)) return false;
            if (!f.unknown) for (const auto& set : p.outside) {
                bool found = false;
                for (const auto& name : f.seen) if (!set.contains(name)) found = true;
                if (!found) return false;
            }
        } else {
            if (p.tuple) return f.index == p.positions.size();
            for (auto i : b.pending) {
                if (i < p.witnesses.size()) return false;
                if (f.index == p.mismatches[i - p.witnesses.size()].size()) return false;
            }
        }
        return true;
    }
    bool more(const Frame& f) const {
        for (const auto& b : f.live) {
            const auto& p = plan(b);
            if (p.kind == Object) {
                if (p.open) return true;
                for (const auto& [name, g] : p.keys) if (g && !f.seen.contains(name)) return true;
            } else if (p.tuple ? f.index < p.positions.size() : p.items != 0) return true;
        }
        return false;
    }
    // Tags with witness 0 establish membership. Other tags update obligations
    // on the same surviving parent branch.
    bool finish(const Branches& matches) {
        if (matches.empty()) return false;
        if (stack.empty()) {
            phase = Done;
            return true;
        }
        Frame& f = stack.back();
        auto has = [&](Tag tag) {
            return std::any_of(matches.begin(), matches.end(), [&](auto& b) { return b.tag == tag; });
        };
        size_t kept = 0, horizon = 0;
        for (size_t i = 0; i < f.live.size(); ++i) {
            if (!has({i, 0})) continue;
            Branch& b = f.live[i];
            horizon = std::max(horizon, plan(b).horizon);
            std::erase_if(b.pending, [&](size_t j) { return has({i, j + 1}); });
            if (kept != i) f.live[kept] = std::move(b);
            ++kept;
        }
        if (!kept) return false;
        f.live.resize(kept);
        f.index = std::min(f.index + 1, horizon);
        f.key.clear();
        f.other_key = false;
        phase = After;
        return true;
    }
    bool end_scalar() {
        Branches matches;
        matches.swap(live);
        q = {};
        num = Num::Start;
        raw.clear();
        track = exact = false;
        scale = {};
        return finish(matches);
    }
    bool close() {
        Frame& f = stack.back();
        Branches matches;
        for (auto& b : f.live) if (can_close(f, b)) matches.push_back(std::move(b));
        stack.pop_back();
        return finish(matches);
    }
    bool key(bool final) {
        auto& f = stack.back();
        if (final) {
            if (!q.other) {
                if (f.seen.contains(q.text)) return false;
                // A proper prefix of a known name can still be an unrelated key.
                q.other = std::none_of(f.live.begin(), f.live.end(), [&](const Branch& b) {
                    return plan(b).keys.contains(q.text);
                });
            }
            std::erase_if(f.live, [&](auto& b) {
                return q.other ? !plan(b).open : !plan(b).property(q.text);
            });
            if (f.live.empty()) return false;
            if (q.other) f.unknown = true;
            else f.seen.insert(q.text);
            if (!q.other) f.key = std::move(q.text);
            f.other_key = q.other;
            q = {};
            phase = Colon;
            return true;
        }
        if (q.other) return true;
        bool viable = false, distinguished = false;
        for (const auto& b : f.live) {
            const auto& p = plan(b);
            viable |= p.open;
            for (const auto& [name, g] : p.keys) if (q.matches(name, false)) {
                distinguished = true;
                if (g && !f.seen.contains(name)) viable = true;
            }
        }
        for (auto& name : f.seen) if (q.matches(name, false)) distinguished = true;
        if (!distinguished) {
            q.other = true;
            q.text.clear();
        }
        return viable;
    }
    bool string_value(bool final) {
        bool distinguished = false;
        std::erase_if(live, [&](const auto& b) {
            const auto& p = plan(b);
            if (p.fixed) {
                bool match = q.matches(p.text, final);
                distinguished |= match;
                return !match;
            }
            if (!q.other) {
                if (final) return p.except.contains(q.text);
                for (auto& t : p.except) if (q.matches(t, false)) distinguished = true;
            }
            return false;
        });
        if (live.empty()) return false;
        if (final) return end_scalar();
        if (!distinguished) {
            q.other = true;
            q.text.clear();
        }
        return true;
    }
    bool number(bool final) {
        if (final && !complete(num)) return false;
        if (!track) return true;
        if (!exact) {
            std::erase_if(live, [&](const auto& b) {
                Kind k = plan(b).kind;
                return k != Number && !scale.permits(num, k == Int, final);
            });
            return !live.empty();
        }
        Mantissa m(raw);
        if (m.has_e || final) m.normalize();
        Decimal d;
        if (final) d = m.value();
        std::erase_if(live, [&](auto& b) {
            const auto& p = plan(b);
            if (p.kind == Number) return false;
            if (p.fixed) return final ? d != p.number : !m.reaches(p.number);
            if (!final) return !m.reaches_other(p.kind == Int, p.excluded);
            return d.integer() != (p.kind == Int) ||
                   std::find(p.excluded.begin(), p.excluded.end(), d) != p.excluded.end();
        });
        return !live.empty();
    }
    bool accepting() const {
        if (phase == Done) return true;
        if (phase != Numeric || !stack.empty() || !complete(num)) return false;
        if (!track) return true;
        State copy = *this;
        return copy.number(true);
    }
    void select(Kind k, int g, Tag tag) {
        for (int id : code->goals[g]) {
            auto& p = code->plans[id];
            if (p.kind != k && !(k == Number && (p.kind == Int || p.kind == Real))) continue;
            Branch b{id, tag, {}};
            for (size_t i = 0; i < p.witnesses.size() + p.mismatches.size(); ++i)
                b.pending.push_back(i);
            if (k == Number && p.kind != Number) {
                track = true;
                exact |= p.fixed || !p.excluded.empty();
            }
            live.push_back(std::move(b));
        }
    }
    void choose(Kind k) {
        if (stack.empty()) {
            select(k, code->root, {});
            return;
        }
        const Frame& f = stack.back();
        for (size_t i = 0; i < f.live.size(); ++i) {
            const auto& b = f.live[i];
            const auto& p = plan(b);
            if (p.kind == Object) {
                select(k, f.other_key ? int(p.open) : p.property(f.key), {i, 0});
            } else if (p.tuple) {
                if (f.index < p.positions.size()) select(k, p.positions[f.index], {i, 0});
            } else {
                select(k, p.items, {i, 0});
                for (auto j : b.pending) {
                    if (j < p.witnesses.size()) select(k, p.witnesses[j], {i, j + 1});
                    else {
                        const auto& row = p.mismatches[j - p.witnesses.size()];
                        if (f.index < row.size()) select(k, row[f.index], {i, j + 1});
                    }
                }
            }
        }
    }
    bool start(unsigned c) {
        Kind k;
        if (c == '{') k = Object;
        else if (c == '[') k = Array;
        else if (c == '"') k = String;
        else if (c == '-' || digit(c)) k = Number;
        else if (c == 't') k = True;
        else if (c == 'f') k = False;
        else if (c == 'n') k = Null;
        else return false;
        choose(k);
        if (live.empty()) return false;
        if (k == Object || k == Array) {
            stack.emplace_back();
            stack.back().live.swap(live);
            phase = k == Object ? FirstKey : FirstItem;
        } else if (k == String) {
            phase = Str;
            return string_value(false);
        } else if (k == Number) {
            phase = Numeric;
            if (!advance(num, c)) return false;
            if (exact) raw += char(c);
            else if (track) scale.update(num, c);
            return number(false);
        } else {
            phase = Keyword;
            tail = k == True ? "rue" : k == False ? "alse" : "ull";
        }
        return true;
    }
    // May modify on failure. Public entry points only commit successful probes.
    bool push(unsigned c) {
        if (phase == Str || phase == Key) {
            bool final = c == '"' && q.mode == Quoted::Plain;
            if (!final && !q.push(c)) return false;
            if (!final && q.other) return true;
            return phase == Key ? key(final) : string_value(final);
        }
        if (phase == Keyword) {
            if (c != unsigned(tail.front())) return false;
            tail.remove_prefix(1);
            return !tail.empty() || end_scalar();
        }
        if (phase == Numeric) {
            if (advance(num, c)) {
                if (exact) raw += char(c);
                else if (track) scale.update(num, c);
                return number(false);
            }
            if (!ws(c) && c != ',' && c != '}' && c != ']') return false;
            // The delimiter belongs to the enclosing production.
            if (!number(true) || !end_scalar()) return false;
        }
        if (ws(c)) return true;
        switch (phase) {
        case FirstKey: case NextKey:
            if (c == '}' && phase == FirstKey) return close();
            if (c != '"') return false;
            phase = Key;
            return key(false);
        case Colon:
            if (c != ':') return false;
            phase = Want;
            return true;
        case FirstItem:
            if (c == ']') return close();
            return start(c);
        case Want: return start(c);
        case After: {
            bool obj = object(stack.back());
            if (c == unsigned(obj ? '}' : ']')) return close();
            if (c != ',' || !more(stack.back())) return false;
            phase = obj ? NextKey : Want;
            return true;
        }
        default: return false;
        }
    }
    bool consume(string_view bytes) {
        for (unsigned char c : bytes) if (!push(c)) return false;
        return true;
    }

    // Collision-free binary key, including all parent continuations. Unrestricted
    // string contents, irrelevant key names, unbounded array counts and ordinary
    // unconstrained number digits have already been elided by the machine.
    void identity(string& key) const {
        key.clear();
        auto put = [&](auto x) { key.append(reinterpret_cast<const char*>(&x), sizeof(x)); };
        auto text = [&](const Text& t) {
            put(t.size());
            key.append(reinterpret_cast<const char*>(t.data()), t.size() * sizeof(char16_t));
        };
        auto branches = [&](const Branches& bs) {
            put(bs.size());
            for (const auto& b : bs) {
                put(b.plan); put(b.tag.parent); put(b.tag.witness);
                put(b.pending.size());
                for (auto i : b.pending) put(i);
            }
        };
        put(phase); put(num); put(track); put(exact);
        if (track && !exact) {
            put(scale.nonzero); put(scale.minus); put(scale.base);
            put(scale.fractional); put(scale.exponent);
        }
        put(q.mode); put(q.other); put(q.left); put(q.lo); put(q.hi);
        if (!q.other) { put(q.cp); text(q.text); }
        put(tail.size());
        if (!tail.empty()) key.append(tail);
        put(raw.size()); key += raw;
        branches(live);
        put(stack.size());
        for (const auto& f : stack) {
            branches(f.live);
            put(f.index); put(f.unknown); put(f.other_key);
            text(f.key);
            put(f.seen.size());
            for (auto& name : f.seen) text(name);
        }
    }
};

} // namespace detail


using Mask = std::vector<uint32_t>;
inline bool allows(const Mask& mask, uint32_t id) noexcept {
    return id / 32 < mask.size() && ((mask[id >> 5] >> (id & 31)) & 1u);
}
inline void enable(Mask& mask, uint32_t id) {
    mask[id >> 5] |= uint32_t{1} << (id & 31);
}

// Stop-independent classification of raw token bytes, including empty holes
// and tokens ending mid-codepoint. No tokenizer references survive construction.
class VocabBase {
    friend class Vocabulary;
    friend class Engine;
    std::vector<std::string> pieces_;
    Mask plain_;
    using Buckets = std::array<std::vector<uint32_t>, 256>;
    Buckets normal_, special_, outside_;
    // Legal ASCII and continuation bytes suffice. Missing UTF-8 leads can
    // always be spelled with Unicode escapes. Count aliases for stop overrides.
    std::array<uint32_t, 192> fallback_{};

    static bool required_byte(unsigned c) noexcept {
        return c < 192 && (c >= 32 || detail::ws(c));
    }
    [[noreturn]] static void missing_byte(unsigned c) {
        detail::invalid("missing non-stop byte fallback " + std::to_string(c));
    }

    // A piece starting outside a string can enter one only at a quote.
    // Before then, every alphabetic run is a fragment of a JSON keyword
    // or a decimal exponent marker. This cheap necessary condition avoids
    // rescanning the vocabulary's large " space + word" buckets on misses.
    static bool structural(std::string_view s) {
        while (!s.empty()) {
            unsigned char c = s[0];
            if (c == '"') return true;
            if (detail::ws(c) || detail::digit(c) ||
                std::string_view("{}[]:,+-.").find(char(c)) != std::string_view::npos) {
                s.remove_prefix(1);
                continue;
            }
            std::size_t n = 0;
            for (char a : s) {
                if (!((a >= 'A' && a <= 'Z') || (a >= 'a' && a <= 'z'))) break;
                ++n;
            }
            if (!n) return false;
            auto w = s.substr(0, n);
            if (w != "e" && w != "E" && std::string_view("false").find(w) == std::string_view::npos &&
                std::string_view("true").find(w) == std::string_view::npos &&
                std::string_view("null").find(w) == std::string_view::npos) return false;
            s.remove_prefix(n);
        }
        return true;
    }

    explicit VocabBase(std::vector<std::string> pieces) : pieces_(std::move(pieces)) {
        if (pieces_.size() > std::numeric_limits<int32_t>::max())
            detail::invalid("vocabulary too large");
        plain_.resize((pieces_.size() + 31) / 32);
        for (uint32_t id = 0; id < pieces_.size(); ++id) {
            const auto& s = pieces_[id];
            if (s.empty()) continue;
            const unsigned char first = s.front();
            if (s.size() == 1 && required_byte(first)) ++fallback_[first];
            if (structural(s)) outside_[first].push_back(id);

            // Plain pieces can be accepted wholesale in an unrestricted string.
            detail::Quoted test;
            test.other = true;
            bool plain = true;
            for (unsigned char c : s) {
                if (c == '\\' || !test.push(c)) { plain = false; break; }
            }
            plain = plain && test.mode == detail::Quoted::Plain;
            if (plain) enable(plain_, id);
            (plain ? normal_ : special_)[first].push_back(id);
        }
        for (unsigned c = 0; c < fallback_.size(); ++c)
            if (required_byte(c) && !fallback_[c]) missing_byte(c);
    }

public:
    VocabBase(const VocabBase&) = delete;
    VocabBase& operator=(const VocabBase&) = delete;

    static std::shared_ptr<const VocabBase> from_pieces(std::vector<std::string> pieces) {
        return std::shared_ptr<const VocabBase>(new VocabBase(std::move(pieces)));
    }

    template<class Tokenizer>
    static std::shared_ptr<const VocabBase> from_arcane(const Tokenizer& tok) {
        const auto n = tok.vocab_size();
        if (n <= 0 || !std::in_range<int32_t>(n)) detail::invalid("invalid tokenizer size");
        std::vector<std::string> pieces(static_cast<std::size_t>(n));
        for (int32_t id = 0; id < static_cast<int32_t>(n); ++id)
            pieces[id] = tok.piece_bytes(id, false);
        return from_pieces(std::move(pieces));
    }

    uint32_t size() const noexcept { return static_cast<uint32_t>(pieces_.size()); }
};

// Request-local stop overlay. A nonempty list replaces both defaults. Only
// the requested IDs are inspected, even when logits include padding slots.
class Vocabulary {
    friend class Engine;
    std::shared_ptr<const VocabBase> base_;
    uint32_t size_;
    std::vector<int32_t> stops_;

    Vocabulary(std::shared_ptr<const VocabBase> base, int32_t logits_vocab,
               std::vector<int32_t> stops, int32_t eos, int32_t eot)
        : base_(std::move(base)), size_(static_cast<uint32_t>(logits_vocab)),
          stops_(std::move(stops)) {
        if (!base_ || logits_vocab <= 0 || size_ < base_->size())
            detail::invalid("vocabulary size mismatch");
        init_stops(eos, eot);
    }

    void init_stops(int32_t eos, int32_t eot) {
        if (stops_.empty()) {
            if (eos >= 0) stops_.push_back(eos);
            if (eot >= 0) stops_.push_back(eot);
        }
        if (stops_.empty()) detail::invalid("no stop token");
        std::sort(stops_.begin(), stops_.end());
        stops_.erase(std::unique(stops_.begin(), stops_.end()), stops_.end());
        auto remaining = base_->fallback_;
        for (int32_t id : stops_) {
            if (id < 0 || uint32_t(id) >= size_) detail::invalid("invalid stop id");
            if (uint32_t(id) >= base_->size()) continue; // padding can be a stop
            const auto& piece = base_->pieces_[id];
            if (piece.size() != 1) continue;
            const unsigned char c = piece.front();
            if (VocabBase::required_byte(c) && --remaining[c] == 0) VocabBase::missing_byte(c);
        }
    }

    bool terminal(uint32_t id) const noexcept {
        return std::binary_search(stops_.begin(), stops_.end(), static_cast<int32_t>(id));
    }

public:
    static Vocabulary from_base(std::shared_ptr<const VocabBase> base, int32_t logits_vocab,
                                std::vector<int32_t> stops, int32_t eos = -1, int32_t eot = -1) {
        return Vocabulary(std::move(base), logits_vocab, std::move(stops), eos, eot);
    }

    // Convenience for standalone callers supplying a raw piece table once.
    explicit Vocabulary(std::vector<std::string> pieces, int32_t eos, int32_t eot = -1,
                        std::vector<int32_t> stops = {})
        : base_(VocabBase::from_pieces(std::move(pieces))), size_(base_->size()),
          stops_(std::move(stops)) {
        init_stops(eos, eot);
    }

    uint32_t size() const noexcept { return size_; }
    uint32_t words() const noexcept { return (size_ + 31) / 32; }
};

class Engine {
    Vocabulary vocab_;
    Schema schema_;
    detail::State state_;
    bool stopped_ = false;
    std::size_t capacity_, next_ = 0, hits_ = 0, misses_ = 0;
    // Speculative Engine copies can reuse immutable rows without copying
    // every mask. State, lookup scratch and eviction order stay sequence-local.
    std::string key_;
    std::unordered_map<std::string, std::shared_ptr<const Mask>> rows_;
    std::vector<std::string> fifo_;

    Mask compute() const {
        using namespace detail;
        const auto& t = *vocab_.base_;
        bool outside = state_.phase != Str && state_.phase != Key;
        bool free = !outside && state_.q.other && state_.q.mode == Quoted::Plain;
        Mask row(vocab_.words());
        if (free) std::copy(t.plain_.begin(), t.plain_.end(), row.begin());
        for (unsigned c = 0; c < 256; ++c) {
            if (outside ? t.outside_[c].empty() : (t.special_[c].empty() && (free || t.normal_[c].empty())))
                continue;
            State first = state_;
            if (!first.push(c)) continue;
            auto scan = [&](auto& bucket) {
                for (auto id : bucket) {
                    string_view rest(t.pieces_[id]);
                    rest.remove_prefix(1);
                    if (rest.empty() || State(first).consume(rest)) enable(row, id);
                }
            };
            if (outside) {
                scan(t.outside_[c]);
                continue;
            }
            scan(t.special_[c]);
            if (free) continue;
            if (c < 128 && (first.phase == Str || first.phase == Key) && first.q.other &&
                first.q.mode == Quoted::Plain) {
                for (auto id : t.normal_[c]) enable(row, id);
            } else scan(t.normal_[c]);
        }
        // Stops override all piece classifications, even the bulk plain mask.
        const bool accepting = state_.accepting();
        for (uint32_t id : vocab_.stops_) {
            if (accepting) enable(row, id);
            else row[id >> 5] &= ~(uint32_t{1} << (id & 31));
        }
        if (std::none_of(row.begin(), row.end(), [](auto w) { return w != 0; }))
            throw std::logic_error("json mask invariant failed: no legal next token");
        return row;
    }
    friend struct ::b70::JsonVerifyPlan;
    detail::State checkpoint() const {
        if (stopped_) throw std::logic_error("json mask: already stopped");
        return state_;
    }
    void restore_checkpoint(const detail::State& state) {
        state_ = state;
        stopped_ = false;
    }
public:
    Engine(Vocabulary vocabulary, Schema schema, std::size_t cache_rows = 256)
        : vocab_(std::move(vocabulary)), schema_(std::move(schema)),
          state_(*schema_.program_), capacity_(cache_rows) {
        if (!cache_rows) detail::invalid("empty cache");
    }
    void reset() {
        state_ = detail::State(*schema_.program_);
        stopped_ = false;
    }
    bool stopped() const noexcept { return stopped_; }
    bool accepting() const { return state_.accepting(); }
    // Complete-text validation from the root, independent of decode history.
    bool check(std::string_view data) const {
        detail::State s(*schema_.program_);
        return s.consume(data) && s.accepting();
    }
    bool feed(std::string_view data) {
        if (stopped_) return false;
        auto candidate = state_;
        if (!candidate.consume(data)) return false;
        state_ = std::move(candidate);
        return true;
    }
    bool step(uint32_t id) {
        if (stopped_ || id >= vocab_.size()) return false;
        if (vocab_.terminal(id)) {
            if (!accepting()) return false;
            stopped_ = true;
            return true;
        }
        if (id >= vocab_.base_->size()) return false;
        const auto& piece = vocab_.base_->pieces_[id];
        return !piece.empty() && feed(piece);
    }
    const Mask& allowed_mask() {
        if (stopped_) throw std::logic_error("json mask: already stopped");
        state_.identity(key_);
        auto it = rows_.find(key_);
        if (it != rows_.end()) {
            ++hits_;
            return *it->second;
        }
        auto row = std::make_shared<const Mask>(compute());
        ++misses_;
        if (fifo_.size() == capacity_) {
            rows_.erase(fifo_[next_]);
            fifo_[next_] = key_;
            next_ = (next_ + 1) % capacity_;
        } else fifo_.push_back(key_);
        return *rows_.emplace(key_, std::move(row)).first->second;
    }
    std::size_t hits() const noexcept { return hits_; }
    std::size_t misses() const noexcept { return misses_; }
    std::size_t cached() const noexcept { return rows_.size(); }
};

} // namespace b70::json_schema
