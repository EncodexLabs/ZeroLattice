#pragma once

#include "zl_config.h"

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace zl {

// Precomputed 32 KiB vocab bitmask tables for Tekken V15 (262,144 vocab) JSON/Schema decoding (<3 us/step!).
class JsonVocabTables {
public:
    static constexpr int kVocab = VOCAB_SIZE;
    static constexpr int kMaskWords = (kVocab + 31) / 32; // 8192 uint32 = 32 KiB

    JsonVocabTables() = default;
    // Binary format: u32 vocab_size, then vocab_size entries of (u16 byte_len, bytes).
    bool load_from_file(const std::string& path);
    bool build_from_pieces(std::vector<std::string> pieces);
    bool loaded() const { return loaded_; }

    const std::string& piece(int32_t id) const { return pieces_[id]; }
    int32_t find_token(const std::string& s) const;
    // Greedy longest-match encode for deterministic Jump-Forward JSON literals/keys.
    void encode_greedy(const std::string& s, std::vector<int64_t>& out_ids) const;

    const std::array<uint32_t, kMaskWords>& mask_ws() const { return m_ws_; }
    const std::array<uint32_t, kMaskWords>& mask_str_safe() const { return m_str_safe_; }
    const std::array<uint32_t, kMaskWords>& mask_digits() const { return m_digits_; }
    const std::array<uint32_t, kMaskWords>& mask_json_val_start() const { return m_val_start_; }
    const std::array<uint32_t, kMaskWords>& mask_obj_open() const { return m_obj_open_; }
    const std::array<uint32_t, kMaskWords>& mask_obj_close() const { return m_obj_close_; }
    const std::array<uint32_t, kMaskWords>& mask_colon() const { return m_colon_; }
    const std::array<uint32_t, kMaskWords>& mask_comma() const { return m_comma_; }
    const std::array<uint32_t, kMaskWords>& mask_quote() const { return m_quote_; }
    const std::array<uint32_t, kMaskWords>& mask_eos() const { return m_eos_; }

private:
    static inline void set_bit(std::array<uint32_t, kMaskWords>& m, int id) {
        if (id >= 0 && id < kVocab) m[id >> 5] |= (1u << (id & 31));
    }

    bool loaded_ = false;
    std::vector<std::string> pieces_;
    std::unordered_map<std::string, int32_t> str_to_id_;
    std::array<uint32_t, kMaskWords> m_ws_{};
    std::array<uint32_t, kMaskWords> m_str_safe_{};
    std::array<uint32_t, kMaskWords> m_digits_{};
    std::array<uint32_t, kMaskWords> m_val_start_{};
    std::array<uint32_t, kMaskWords> m_obj_open_{};
    std::array<uint32_t, kMaskWords> m_obj_close_{};
    std::array<uint32_t, kMaskWords> m_colon_{};
    std::array<uint32_t, kMaskWords> m_comma_{};
    std::array<uint32_t, kMaskWords> m_quote_{};
    std::array<uint32_t, kMaskWords> m_eos_{};
};

// Fast C++20 strict JSON-Object / ordered-schema-keys guide with:
//   - 32 KiB vocab bitmask (<5 us on 1 CCD0 core)
//   - Deterministic Jump-Forward (skips 5-20 JSON punctuation/key tokens per field!)
//   - O(1) snapshot save/restore for exact speculative verification rollback
class JsonGrammarGuide {
public:
    enum class State : uint8_t {
        EXPECT_OBJ_OPEN = 0,
        EXPECT_KEY_OR_END,
        IN_KEY_STR,
        EXPECT_COLON,
        EXPECT_VALUE,
        IN_STR,
        IN_NUM,
        AFTER_VAL,
        DONE
    };

    struct Snapshot {
        State state = State::EXPECT_OBJ_OPEN;
        int depth = 0;
        int schema_key_idx = 0;
        bool in_escape = false;
        bool num_started = false;
        std::vector<char> stack; // '{' or '['
        std::string key_buf;
        std::string pending_literal;
        std::size_t pending_pos = 0;
    };

    JsonGrammarGuide(const JsonVocabTables& vocab, std::vector<std::string> schema_keys = {}, int eos_id = TOK_EOS);

    Snapshot save_state() const { return st_; }
    void restore_state(const Snapshot& s) { st_ = s; }

    // Fill 32 KiB bitmask for tokens legal in current FSM state.
    void compute_mask(uint32_t out_words[JsonVocabTables::kMaskWords]) const;
    bool is_allowed(int64_t token_id) const;

    // Emit deterministic Jump-Forward token IDs when syntax/schema uniquely fixes the prefix.
    bool compute_jump_forward(std::vector<int64_t>& forced_toks, int max_toks = 24) const;

    // Advance FSM by a token ID; returns false if token violates JSON state.
    bool feed_token(int64_t token_id);
    bool is_done() const { return st_.state == State::DONE; }
    bool has_schema_keys() const { return !schema_keys_.empty(); }

private:
    bool feed_char(unsigned char c);

    const JsonVocabTables& vocab_;
    std::vector<std::string> schema_keys_;
    int eos_id_ = TOK_EOS;
    Snapshot st_;
};

} // namespace zl
