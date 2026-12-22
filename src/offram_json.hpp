#ifndef OFFRAM_JSON_HPP
#define OFFRAM_JSON_HPP

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>
#ifdef __APPLE__
#include <xlocale.h>
#endif

namespace offram {

// Portable C-locale decimal double parser: Apple libc++ < Xcode 26 lacks float std::from_chars.
inline bool parse_ascii_double(const char* begin, const char* end, double& out) {
    if (begin == nullptr || end == nullptr || begin >= end) return false;
#if defined(__APPLE__)
    const char c0 = *begin;
    if (c0 == '+' || c0 == ' ' || c0 == '\t' || c0 == '\r' || c0 == '\n') return false;
    for (const char* p = begin; p < end; ++p) {
        if (*p == 'x' || *p == 'X' || *p == 'p' || *p == 'P') return false;
    }
    const std::string tmp(begin, end);
    errno = 0;
    char* endptr = nullptr;
    const double val = ::strtod_l(tmp.c_str(), &endptr, nullptr);
    if (errno != 0 || endptr != tmp.c_str() + tmp.size() || !std::isfinite(val)) {
        return false;
    }
    out = val;
    return true;
#else
    double val = 0.0;
    auto [ptr, ec] = std::from_chars(begin, end, val);
    if (ec != std::errc{} || ptr != end || !std::isfinite(val)) {
        return false;
    }
    out = val;
    return true;
#endif
}

struct JsonValue {
    enum class Kind { Null, Bool, Number, String, Array, Object };

    Kind kind = Kind::Null;
    bool bool_val = false;
    double num_val = 0.0;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::vector<std::pair<std::string, JsonValue>> obj_val;

    const JsonValue* find(std::string_view key) const {
        if (kind != Kind::Object) return nullptr;
        // Reverse scan implements RFC 8259 last-key-wins semantics for duplicate keys.
        for (auto it = obj_val.rbegin(); it != obj_val.rend(); ++it) {
            if (it->first == key) return &it->second;
        }
        return nullptr;
    }

    std::string as_string(const std::string& def = "") const {
        return (kind == Kind::String) ? str_val : def;
    }

    double as_number(double def = 0.0) const {
        return (kind == Kind::Number) ? num_val : def;
    }

    bool as_bool(bool def = false) const {
        return (kind == Kind::Bool) ? bool_val : def;
    }

    int64_t as_int(int64_t def = 0) const {
        if (kind != Kind::Number || !std::isfinite(num_val)) return def;
        // Guard against undefined behavior from out-of-range float-to-int64 conversion.
        constexpr double kMinI64 = -9223372036854775808.0;
        constexpr double kMaxExclusiveI64 = 9223372036854775808.0;
        if (num_val < kMinI64 || num_val >= kMaxExclusiveI64) return def;
        return static_cast<int64_t>(num_val);
    }
};

inline std::string json_escape(std::string_view s) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4) & 0xF]);
                    out.push_back(kHex[c & 0xF]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

namespace detail {

class JsonParser {
public:
    explicit JsonParser(std::string_view input, std::string* err)
        : input_(input), err_(err) {}

    bool parse(JsonValue& out) {
        out = JsonValue{};
        skip_ws();
        if (!parse_value(out, 0)) {
            out = JsonValue{};
            return false;
        }
        skip_ws();
        if (pos_ != input_.size()) {
            out = JsonValue{};
            return fail("trailing characters after JSON root value");
        }
        return true;
    }

private:
    static constexpr int kMaxDepth = 64;
    static constexpr size_t kMaxNodes = 100000;

    std::string_view input_;
    size_t pos_ = 0;
    size_t node_count_ = 0;
    std::string* err_ = nullptr;

    bool fail(const char* msg) {
        if (err_) {
            *err_ = std::string(msg) + " at byte " + std::to_string(pos_);
        }
        return false;
    }

    static bool is_ws(char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    }

    static bool is_digit(char c) {
        return c >= '0' && c <= '9';
    }

    static int hex_val(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    }

    void skip_ws() {
        while (pos_ < input_.size() && is_ws(input_[pos_])) {
            ++pos_;
        }
    }

    bool parse_value(JsonValue& out, int depth) {
        if (depth > kMaxDepth) return fail("maximum JSON nesting depth exceeded");
        if (++node_count_ > kMaxNodes) return fail("maximum JSON node count exceeded");
        if (pos_ >= input_.size()) return fail("unexpected end of JSON input");

        char c = input_[pos_];
        switch (c) {
            case 'n': return parse_literal("null", JsonValue::Kind::Null, false, out);
            case 't': return parse_literal("true", JsonValue::Kind::Bool, true, out);
            case 'f': return parse_literal("false", JsonValue::Kind::Bool, false, out);
            case '"': return parse_string_value(out);
            case '[': return parse_array(out, depth);
            case '{': return parse_object(out, depth);
            default:
                if (c == '-' || is_digit(c)) return parse_number(out);
                return fail("unexpected character in JSON value");
        }
    }

    bool parse_literal(std::string_view lit, JsonValue::Kind kind, bool bool_val, JsonValue& out) {
        if (input_.substr(pos_, lit.size()) != lit) {
            return fail("invalid JSON literal");
        }
        pos_ += lit.size();
        out = JsonValue{};
        out.kind = kind;
        out.bool_val = bool_val;
        return true;
    }

    bool parse_hex4(uint32_t& code_unit) {
        if (pos_ + 4 > input_.size()) return fail("incomplete \\uXXXX escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            int d = hex_val(input_[pos_ + i]);
            if (d < 0) return fail("invalid hex digit in \\uXXXX escape");
            v = (v << 4) | static_cast<uint32_t>(d);
        }
        pos_ += 4;
        code_unit = v;
        return true;
    }

    static void append_utf8(std::string& dst, uint32_t cp) {
        if (cp <= 0x7Fu) {
            dst.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            dst.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            dst.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            dst.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_raw_string(std::string& out) {
        if (pos_ >= input_.size() || input_[pos_] != '"') {
            return fail("expected '\"'");
        }
        ++pos_;
        out.clear();

        while (pos_ < input_.size()) {
            unsigned char uc = static_cast<unsigned char>(input_[pos_]);
            if (uc == '"') {
                ++pos_;
                return true;
            }
            if (uc < 0x20) {
                return fail("unescaped control character in JSON string");
            }
            if (uc != '\\') {
                out.push_back(static_cast<char>(uc));
                ++pos_;
                continue;
            }

            ++pos_;
            if (pos_ >= input_.size()) return fail("unterminated escape sequence in JSON string");
            char esc = input_[pos_++];
            switch (esc) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(cp)) return false;
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (pos_ + 2 > input_.size() || input_[pos_] != '\\' || input_[pos_ + 1] != 'u') {
                            return fail("unpaired high UTF-16 surrogate in JSON string");
                        }
                        pos_ += 2;
                        uint32_t low = 0;
                        if (!parse_hex4(low)) return false;
                        if (low < 0xDC00u || low > 0xDFFFu) {
                            return fail("invalid low UTF-16 surrogate in JSON string");
                        }
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        return fail("unexpected low UTF-16 surrogate in JSON string");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    return fail("invalid escape sequence in JSON string");
            }
        }
        return fail("unterminated JSON string");
    }

    bool parse_string_value(JsonValue& out) {
        out = JsonValue{};
        out.kind = JsonValue::Kind::String;
        return parse_raw_string(out.str_val);
    }

    bool parse_number(JsonValue& out) {
        const size_t start = pos_;
        if (input_[pos_] == '-') {
            ++pos_;
            if (pos_ >= input_.size()) return fail("invalid number after '-'");
        }

        if (input_[pos_] == '0') {
            ++pos_;
            if (pos_ < input_.size() && is_digit(input_[pos_])) {
                return fail("leading zero not allowed in JSON number");
            }
        } else if (input_[pos_] >= '1' && input_[pos_] <= '9') {
            ++pos_;
            while (pos_ < input_.size() && is_digit(input_[pos_])) {
                ++pos_;
            }
        } else {
            return fail("invalid JSON number");
        }

        if (pos_ < input_.size() && input_[pos_] == '.') {
            ++pos_;
            if (pos_ >= input_.size() || !is_digit(input_[pos_])) {
                return fail("expected digit after '.' in JSON number");
            }
            while (pos_ < input_.size() && is_digit(input_[pos_])) {
                ++pos_;
            }
        }

        if (pos_ < input_.size() && (input_[pos_] == 'e' || input_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < input_.size() && (input_[pos_] == '+' || input_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= input_.size() || !is_digit(input_[pos_])) {
                return fail("expected digit in JSON number exponent");
            }
            while (pos_ < input_.size() && is_digit(input_[pos_])) {
                ++pos_;
            }
        }

        double val = 0.0;
        const char* begin = input_.data() + start;
        const char* end = input_.data() + pos_;
        if (!parse_ascii_double(begin, end, val)) {
            return fail("JSON number out of range");
        }

        out = JsonValue{};
        out.kind = JsonValue::Kind::Number;
        out.num_val = val;
        return true;
    }

    bool parse_array(JsonValue& out, int depth) {
        ++pos_; // skip '['
        out = JsonValue{};
        out.kind = JsonValue::Kind::Array;

        skip_ws();
        if (pos_ < input_.size() && input_[pos_] == ']') {
            ++pos_;
            return true;
        }

        while (true) {
            JsonValue elem;
            if (!parse_value(elem, depth + 1)) return false;
            out.arr_val.push_back(std::move(elem));

            skip_ws();
            if (pos_ >= input_.size()) return fail("unterminated JSON array");
            if (input_[pos_] == ']') {
                ++pos_;
                return true;
            }
            if (input_[pos_] != ',') {
                return fail("expected ',' or ']' in JSON array");
            }
            ++pos_;
            skip_ws();
        }
    }

    bool parse_object(JsonValue& out, int depth) {
        ++pos_; // skip '{'
        out = JsonValue{};
        out.kind = JsonValue::Kind::Object;

        skip_ws();
        if (pos_ < input_.size() && input_[pos_] == '}') {
            ++pos_;
            return true;
        }

        while (true) {
            skip_ws();
            if (pos_ >= input_.size() || input_[pos_] != '"') {
                return fail("expected string key in JSON object");
            }
            std::string key;
            if (!parse_raw_string(key)) return false;

            skip_ws();
            if (pos_ >= input_.size() || input_[pos_] != ':') {
                return fail("expected ':' after key in JSON object");
            }
            ++pos_;
            skip_ws();

            JsonValue val;
            if (!parse_value(val, depth + 1)) return false;
            out.obj_val.emplace_back(std::move(key), std::move(val));

            skip_ws();
            if (pos_ >= input_.size()) return fail("unterminated JSON object");
            if (input_[pos_] == '}') {
                ++pos_;
                return true;
            }
            if (input_[pos_] != ',') {
                return fail("expected ',' or '}' in JSON object");
            }
            ++pos_;
        }
    }
};

} // namespace detail

inline bool parse_json(std::string_view input, JsonValue& out, std::string* err = nullptr) {
    detail::JsonParser parser(input, err);
    return parser.parse(out);
}

} // namespace offram

#endif // OFFRAM_JSON_HPP
