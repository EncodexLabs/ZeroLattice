#include "zl_grammar.h"

#include <algorithm>
#include <cstring>
#include <fstream>

namespace zl {

namespace {

inline bool is_ws_char(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

inline bool is_pure_ws(const std::string& s) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (!is_ws_char(c)) return false;
    }
    return true;
}

inline bool is_pure_str_safe(const std::string& s) {
    if (s.empty()) return false;
    if (s.find("[INST]") != std::string::npos || s.find("[/INST]") != std::string::npos ||
        s.find("[THINK]") != std::string::npos || s.find("[/THINK]") != std::string::npos ||
        s.find("[TOOL_CALLS]") != std::string::npos || s.find("[ARGS]") != std::string::npos) {
        return false;
    }
    for (unsigned char c : s) {
        if (c < 0x20 || c == '"' || c == '\\') return false;
    }
    return true;
}

inline bool is_pure_digits(const std::string& s) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (c < '0' || c > '9') return false;
    }
    return true;
}

} // namespace

bool JsonVocabTables::load_from_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t v = 0;
    f.read(reinterpret_cast<char*>(&v), 4);
    if (!f || v == 0 || v > static_cast<uint32_t>(kVocab)) return false;
    std::vector<std::string> pieces(kVocab);
    for (uint32_t i = 0; i < v; ++i) {
        uint16_t len = 0;
        f.read(reinterpret_cast<char*>(&len), 2);
        if (!f) return false;
        std::string s(len, '\0');
        if (len > 0) f.read(s.data(), len);
        if (!f) return false;
        pieces[i] = std::move(s);
    }
    return build_from_pieces(std::move(pieces));
}

bool JsonVocabTables::build_from_pieces(std::vector<std::string> pieces) {
    if (pieces.size() > static_cast<std::size_t>(kVocab)) pieces.resize(kVocab);
    if (pieces.size() < static_cast<std::size_t>(kVocab)) pieces.resize(kVocab);
    pieces_ = std::move(pieces);
    str_to_id_.clear();
    str_to_id_.reserve(kVocab);
    m_ws_.fill(0);
    m_str_safe_.fill(0);
    m_digits_.fill(0);
    m_val_start_.fill(0);
    m_obj_open_.fill(0);
    m_obj_close_.fill(0);
    m_colon_.fill(0);
    m_comma_.fill(0);
    m_quote_.fill(0);
    m_eos_.fill(0);

    for (int id = 0; id < kVocab; ++id) {
        const std::string& s = pieces_[id];
        if (id >= 1000 && !s.empty()) {
            // Keep shortest/first valid token mapping per UTF-8 piece.
            str_to_id_.try_emplace(s, id);
            if (is_pure_ws(s)) set_bit(m_ws_, id);
            if (is_pure_str_safe(s)) set_bit(m_str_safe_, id);
            if (is_pure_digits(s)) {
                set_bit(m_digits_, id);
                set_bit(m_val_start_, id);
            }
            if (s == "{") { set_bit(m_obj_open_, id); set_bit(m_val_start_, id); }
            if (s == "}") set_bit(m_obj_close_, id);
            if (s == ":") set_bit(m_colon_, id);
            if (s == ",") set_bit(m_comma_, id);
            if (s == "\"") { set_bit(m_quote_, id); set_bit(m_val_start_, id); }
            if (s == "[" || s == "-" || s == "true" || s == "false" || s == "null") {
                set_bit(m_val_start_, id);
            }
        }
    }
    set_bit(m_eos_, TOK_EOS);
    loaded_ = true;
    return true;
}

int32_t JsonVocabTables::find_token(const std::string& s) const {
    auto it = str_to_id_.find(s);
    return (it == str_to_id_.end()) ? -1 : it->second;
}

void JsonVocabTables::encode_greedy(const std::string& s, std::vector<int64_t>& out_ids) const {
    out_ids.clear();
    std::size_t pos = 0;
    while (pos < s.size()) {
        std::size_t max_len = std::min<std::size_t>(32, s.size() - pos);
        int32_t hit = -1;
        std::size_t hit_len = 0;
        for (std::size_t len = max_len; len >= 1; --len) {
            int32_t id = find_token(s.substr(pos, len));
            if (id >= 0) {
                hit = id;
                hit_len = len;
                break;
            }
        }
        if (hit < 0) return; // cannot encode cleanly with regular tokens
        out_ids.push_back(hit);
        pos += hit_len;
    }
}

JsonGrammarGuide::JsonGrammarGuide(
    const JsonVocabTables& vocab, std::vector<std::string> schema_keys, int eos_id
)
    : vocab_(vocab), schema_keys_(std::move(schema_keys)), eos_id_(eos_id) {}

void JsonGrammarGuide::compute_mask(uint32_t out_words[JsonVocabTables::kMaskWords]) const {
    std::memset(out_words, 0, JsonVocabTables::kMaskWords * sizeof(uint32_t));
    if (!vocab_.loaded()) {
        std::memset(out_words, 0xFF, JsonVocabTables::kMaskWords * sizeof(uint32_t));
        return;
    }
    auto or_mask = [&](const std::array<uint32_t, JsonVocabTables::kMaskWords>& src) {
        for (int i = 0; i < JsonVocabTables::kMaskWords; ++i) out_words[i] |= src[i];
    };
    auto allow_id = [&](int32_t id) {
        if (id >= 0 && id < JsonVocabTables::kVocab) out_words[id >> 5] |= (1u << (id & 31));
    };

    // If Jump-Forward literal is active, allow its next greedy token (strict deterministic!).
    std::vector<int64_t> ff;
    if (compute_jump_forward(ff, 1) && !ff.empty()) {
        allow_id(static_cast<int32_t>(ff[0]));
        return;
    }

    switch (st_.state) {
        case State::EXPECT_OBJ_OPEN:
            or_mask(vocab_.mask_obj_open());
            break;
        case State::EXPECT_KEY_OR_END:
            or_mask(vocab_.mask_quote());
            or_mask(vocab_.mask_obj_close());
            break;
        case State::IN_KEY_STR:
        case State::IN_STR:
            or_mask(vocab_.mask_str_safe());
            or_mask(vocab_.mask_quote());
            break;
        case State::EXPECT_COLON:
            or_mask(vocab_.mask_colon());
            break;
        case State::EXPECT_VALUE:
            or_mask(vocab_.mask_json_val_start());
            break;
        case State::IN_NUM:
            or_mask(vocab_.mask_digits());
            if (st_.num_started) {
                if (!schema_keys_.empty() && st_.depth == 1) {
                    if (st_.schema_key_idx + 1 < static_cast<int>(schema_keys_.size())) {
                        or_mask(vocab_.mask_comma());
                    } else {
                        or_mask(vocab_.mask_obj_close());
                    }
                } else {
                    or_mask(vocab_.mask_comma());
                    or_mask(vocab_.mask_obj_close());
                }
            }
            break;
        case State::AFTER_VAL:
            if (st_.depth > 0) {
                or_mask(vocab_.mask_comma());
                or_mask(vocab_.mask_obj_close());
            } else {
                allow_id(eos_id_);
            }
            break;
        case State::DONE:
            allow_id(eos_id_);
            break;
    }
}

bool JsonGrammarGuide::is_allowed(int64_t token_id) const {
    if (token_id < 0 || token_id >= JsonVocabTables::kVocab) return false;
    uint32_t m[JsonVocabTables::kMaskWords];
    compute_mask(m);
    return ((m[token_id >> 5] >> (token_id & 31)) & 1u) != 0;
}

bool JsonGrammarGuide::compute_jump_forward(std::vector<int64_t>& forced_toks, int max_toks) const {
    forced_toks.clear();
    if (!vocab_.loaded() || schema_keys_.empty()) return false;
    if (st_.depth > 1) return false;

    std::string lit;
    if (st_.state == State::EXPECT_OBJ_OPEN && st_.schema_key_idx == 0) {
        lit = "{\"" + schema_keys_[0] + "\":";
    } else if (st_.state == State::EXPECT_KEY_OR_END && st_.depth == 1 &&
               st_.schema_key_idx < static_cast<int>(schema_keys_.size())) {
        lit = "\"" + schema_keys_[st_.schema_key_idx] + "\":";
    } else if (st_.state == State::IN_KEY_STR && st_.depth == 1 &&
               st_.schema_key_idx < static_cast<int>(schema_keys_.size())) {
        const std::string& target = schema_keys_[st_.schema_key_idx];
        if (target.size() >= st_.key_buf.size() &&
            target.compare(0, st_.key_buf.size(), st_.key_buf) == 0) {
            lit = target.substr(st_.key_buf.size()) + "\":";
        } else {
            return false;
        }
    } else if (st_.state == State::EXPECT_COLON && st_.depth == 1) {
        lit = ":";
    } else if (st_.state == State::AFTER_VAL && st_.depth == 1) {
        if (st_.schema_key_idx < static_cast<int>(schema_keys_.size())) {
            lit = ",\"" + schema_keys_[st_.schema_key_idx] + "\":";
        } else {
            lit = "}";
        }
    } else if (st_.state == State::DONE) {
        forced_toks.push_back(eos_id_);
        return true;
    } else {
        return false;
    }
    vocab_.encode_greedy(lit, forced_toks);
    if (static_cast<int>(forced_toks.size()) > max_toks) {
        forced_toks.resize(max_toks);
    }
    return !forced_toks.empty();
}

bool JsonGrammarGuide::feed_char(unsigned char c) {
    switch (st_.state) {
        case State::EXPECT_OBJ_OPEN:
            if (is_ws_char(c)) return true;
            if (c == '{') {
                st_.stack.push_back('{');
                st_.depth = static_cast<int>(st_.stack.size());
                st_.state = State::EXPECT_KEY_OR_END;
                return true;
            }
            return false;
        case State::EXPECT_KEY_OR_END:
            if (is_ws_char(c)) return true;
            if (c == '"') {
                st_.key_buf.clear();
                st_.state = State::IN_KEY_STR;
                st_.in_escape = false;
                return true;
            }
            if (c == '}') {
                if (st_.stack.empty() || st_.stack.back() != '{') return false;
                st_.stack.pop_back();
                st_.depth = static_cast<int>(st_.stack.size());
                st_.state = (st_.depth == 0) ? State::DONE : State::AFTER_VAL;
                return true;
            }
            return false;
        case State::IN_KEY_STR:
            if (st_.in_escape) { st_.in_escape = false; st_.key_buf.push_back(static_cast<char>(c)); return true; }
            if (c == '\\') { st_.in_escape = true; return true; }
            if (c == '"') {
                st_.state = State::EXPECT_COLON;
                return true;
            }
            if (c < 0x20) return false;
            st_.key_buf.push_back(static_cast<char>(c));
            return true;
        case State::EXPECT_COLON:
            if (is_ws_char(c)) return true;
            if (c == ':') {
                st_.state = State::EXPECT_VALUE;
                return true;
            }
            return false;
        case State::EXPECT_VALUE:
            if (is_ws_char(c)) return true;
            if (c == '"') {
                st_.state = State::IN_STR;
                st_.in_escape = false;
                return true;
            }
            if (c == '{') {
                st_.stack.push_back('{');
                st_.depth = static_cast<int>(st_.stack.size());
                st_.state = State::EXPECT_KEY_OR_END;
                return true;
            }
            if (c == '[') {
                st_.stack.push_back('[');
                st_.depth = static_cast<int>(st_.stack.size());
                st_.state = State::EXPECT_VALUE;
                return true;
            }
            if (c == '-' || (c >= '0' && c <= '9')) {
                st_.state = State::IN_NUM;
                st_.num_started = (c >= '0' && c <= '9');
                return true;
            }
            if (c == 't' || c == 'f' || c == 'n') {
                st_.pending_literal = (c == 't') ? "rue" : ((c == 'f') ? "alse" : "ull");
                st_.pending_pos = 0;
                return true;
            }
            if (!st_.pending_literal.empty() && st_.pending_pos < st_.pending_literal.size() &&
                static_cast<char>(c) == st_.pending_literal[st_.pending_pos]) {
                st_.pending_pos += 1;
                if (st_.pending_pos == st_.pending_literal.size()) {
                    st_.pending_literal.clear();
                    st_.pending_pos = 0;
                    if (st_.depth == 1) st_.schema_key_idx += 1;
                    st_.state = State::AFTER_VAL;
                }
                return true;
            }
            return false;
        case State::IN_STR:
            if (st_.in_escape) { st_.in_escape = false; return true; }
            if (c == '\\') { st_.in_escape = true; return true; }
            if (c == '"') {
                if (st_.depth == 1) st_.schema_key_idx += 1;
                st_.state = State::AFTER_VAL;
                return true;
            }
            return c >= 0x20;
        case State::IN_NUM:
            if (c >= '0' && c <= '9') { st_.num_started = true; return true; }
            if (st_.num_started && (c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-')) return true;
            if (st_.num_started && (c == ',' || c == '}' || c == ']' || is_ws_char(c))) {
                if (st_.depth == 1) st_.schema_key_idx += 1;
                st_.state = State::AFTER_VAL;
                return is_ws_char(c) ? true : feed_char(c);
            }
            return false;
        case State::AFTER_VAL:
            if (is_ws_char(c)) return true;
            if (c == ',') {
                if (st_.stack.empty()) return false;
                st_.state = (st_.stack.back() == '{') ? State::EXPECT_KEY_OR_END : State::EXPECT_VALUE;
                return true;
            }
            if ((c == '}' && !st_.stack.empty() && st_.stack.back() == '{') ||
                (c == ']' && !st_.stack.empty() && st_.stack.back() == '[')) {
                int prev_depth = st_.depth;
                st_.stack.pop_back();
                st_.depth = static_cast<int>(st_.stack.size());
                if (prev_depth == 2 && st_.depth == 1) st_.schema_key_idx += 1;
                st_.state = (st_.depth == 0) ? State::DONE : State::AFTER_VAL;
                return true;
            }
            return false;
        case State::DONE:
            return is_ws_char(c);
    }
    return false;
}

bool JsonGrammarGuide::feed_token(int64_t token_id) {
    if (token_id == eos_id_) {
        return st_.state == State::DONE;
    }
    if (!vocab_.loaded() || token_id < 0 || token_id >= JsonVocabTables::kVocab) return false;
    const std::string& p = vocab_.piece(static_cast<int32_t>(token_id));
    for (unsigned char c : p) {
        if (!feed_char(c)) return false;
    }
    return true;
}

} // namespace zl
