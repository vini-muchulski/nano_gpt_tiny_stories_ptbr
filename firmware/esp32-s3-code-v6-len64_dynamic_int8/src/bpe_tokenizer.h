#pragma once

#include <cstddef>
#include <cstdint>

class BpeTokenizer
{
public:
  BpeTokenizer() = default;
  ~BpeTokenizer();

  BpeTokenizer(const BpeTokenizer &) = delete;
  BpeTokenizer &operator=(const BpeTokenizer &) = delete;

  bool load_from_file(const char *path, int expected_vocab_size);
  void reset();

  size_t encode(const char *text, int32_t *out_ids, size_t max_len) const;
  size_t decode(const int32_t *ids, size_t count, char *out_text, size_t out_size) const;
  const char *token_bytes(int32_t id, size_t *out_len) const;

  int vocab_size() const { return vocab_size_; }
  int merges_count() const { return merges_count_; }

private:
  struct MergeSlot
  {
    uint32_t key;
    uint16_t rank;
    uint16_t merged_id;
  };

  static constexpr size_t kHashCapacity = 16384;
  static constexpr uint32_t kEmptyMergeKey = 0xFFFFFFFFu;
  static constexpr int32_t kPadId = 0;
  static constexpr int32_t kStartId = 2;
  static constexpr int32_t kEndId = 3;
  static constexpr int32_t kLastSpecialId = 3;

  bool find_merge(int32_t left, int32_t right, uint16_t *out_rank, int32_t *out_merged) const;
  bool insert_merge_entry(int32_t left, int32_t right, uint16_t rank, int32_t merged_id);
  size_t encode_chunk(const char *chunk, size_t len, int32_t *dst, size_t dst_cap) const;

  char *token_blob_ = nullptr;
  const char **id_to_str_ = nullptr;
  uint16_t *token_lens_ = nullptr;
  MergeSlot *merge_table_ = nullptr;
  int32_t byte_to_id_[256] = {};
  int vocab_size_ = 0;
  int merges_count_ = 0;
};
