#include "bpe_tokenizer.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "cJSON.h"
#include "esp_heap_caps.h"

namespace
{

constexpr size_t kMaxWordSymbols = 128;

void *psram_malloc(size_t size)
{
  void *ptr = heap_caps_malloc(size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!ptr)
  {
    ptr = malloc(size);
  }
  return ptr;
}

void psram_free(void *ptr)
{
  free(ptr);
}

uint32_t fnv1a_bytes(const char *data, size_t len)
{
  uint32_t hash = 2166136261u;
  for (size_t i = 0; i < len; ++i)
  {
    hash ^= static_cast<uint8_t>(data[i]);
    hash *= 16777619u;
  }
  return hash;
}

uint32_t hash_pair_key(uint32_t key)
{
  return (key * 2654435761u) >> 19;
}

char *read_file_text_psram(const char *path)
{
  FILE *f = fopen(path, "rb");
  if (!f)
  {
    printf("ERRO: Falha ao abrir %s\n", path);
    return nullptr;
  }
  if (fseek(f, 0, SEEK_END) != 0)
  {
    fclose(f);
    return nullptr;
  }
  long sz = ftell(f);
  if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0)
  {
    fclose(f);
    printf("ERRO: Arquivo vazio ou invalido: %s\n", path);
    return nullptr;
  }
  char *buf = static_cast<char *>(psram_malloc(static_cast<size_t>(sz) + 1));
  if (!buf)
  {
    fclose(f);
    printf("ERRO: Falha ao alocar %ld bytes para %s\n", sz, path);
    return nullptr;
  }
  size_t rd = fread(buf, 1, static_cast<size_t>(sz), f);
  fclose(f);
  if (rd != static_cast<size_t>(sz))
  {
    free(buf);
    printf("ERRO: Leitura incompleta de %s\n", path);
    return nullptr;
  }
  buf[sz] = '\0';
  return buf;
}

cJSON *parse_json_file_psram(const char *path)
{
  char *raw = read_file_text_psram(path);
  if (!raw)
  {
    return nullptr;
  }
  cJSON_Hooks hooks = {psram_malloc, psram_free};
  cJSON_InitHooks(&hooks);
  cJSON *root = cJSON_Parse(raw);
  free(raw);
  if (!root)
  {
    cJSON_InitHooks(nullptr);
    printf("ERRO: JSON invalido em %s\n", path);
    return nullptr;
  }
  return root;
}

void delete_json_psram(cJSON *root)
{
  if (root)
  {
    cJSON_Delete(root);
  }
  cJSON_InitHooks(nullptr);
}

bool load_vocab_arrays(const cJSON *vocab_obj,
                       int expected_vocab_size,
                       char **out_blob,
                       const char ***out_id_to_str,
                       uint16_t **out_lens,
                       int *out_vocab_size)
{
  if (!cJSON_IsObject(vocab_obj))
  {
    return false;
  }

  int max_id = -1;
  int count = 0;
  size_t total_bytes = 0;
  const cJSON *entry = nullptr;
  cJSON_ArrayForEach(entry, vocab_obj)
  {
    if (!entry->string || !cJSON_IsNumber(entry))
    {
      return false;
    }
    const int id = entry->valueint;
    if (id < 0 || id >= expected_vocab_size)
    {
      return false;
    }
    const size_t len = strlen(entry->string);
    if (len > 65535)
    {
      return false;
    }
    if (id > max_id)
    {
      max_id = id;
    }
    total_bytes += len + 1;
    ++count;
  }

  if (count != expected_vocab_size || max_id != expected_vocab_size - 1)
  {
    return false;
  }

  char *blob = static_cast<char *>(psram_malloc(total_bytes));
  const char **id_to_str = static_cast<const char **>(
      psram_malloc(static_cast<size_t>(expected_vocab_size) * sizeof(const char *)));
  uint16_t *lens = static_cast<uint16_t *>(
      psram_malloc(static_cast<size_t>(expected_vocab_size) * sizeof(uint16_t)));
  if (!blob || !id_to_str || !lens)
  {
    free(blob);
    free(id_to_str);
    free(lens);
    return false;
  }

  memset(id_to_str, 0, static_cast<size_t>(expected_vocab_size) * sizeof(const char *));
  memset(lens, 0, static_cast<size_t>(expected_vocab_size) * sizeof(uint16_t));

  char *cursor = blob;
  cJSON_ArrayForEach(entry, vocab_obj)
  {
    const int id = entry->valueint;
    if (id_to_str[id] != nullptr)
    {
      free(blob);
      free(id_to_str);
      free(lens);
      return false;
    }
    const size_t len = strlen(entry->string);
    memcpy(cursor, entry->string, len + 1);
    id_to_str[id] = cursor;
    lens[id] = static_cast<uint16_t>(len);
    cursor += len + 1;
  }

  *out_blob = blob;
  *out_id_to_str = id_to_str;
  *out_lens = lens;
  *out_vocab_size = expected_vocab_size;
  return true;
}

uint32_t next_utf8_codepoint(const char *s, size_t len, size_t *pos, size_t *char_bytes)
{
  const size_t i = *pos;
  const uint8_t b0 = static_cast<uint8_t>(s[i]);
  if ((b0 & 0x80u) == 0)
  {
    *char_bytes = 1;
    *pos = i + 1;
    return b0;
  }
  if ((b0 & 0xE0u) == 0xC0u && i + 1 < len)
  {
    const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
    if ((b1 & 0xC0u) == 0x80u)
    {
      *char_bytes = 2;
      *pos = i + 2;
      return ((static_cast<uint32_t>(b0 & 0x1Fu)) << 6) | static_cast<uint32_t>(b1 & 0x3Fu);
    }
  }
  if ((b0 & 0xF0u) == 0xE0u && i + 2 < len)
  {
    const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
    const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u)
    {
      *char_bytes = 3;
      *pos = i + 3;
      return ((static_cast<uint32_t>(b0 & 0x0Fu)) << 12) |
             ((static_cast<uint32_t>(b1 & 0x3Fu)) << 6) |
             static_cast<uint32_t>(b2 & 0x3Fu);
    }
  }
  if ((b0 & 0xF8u) == 0xF0u && i + 3 < len)
  {
    const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
    const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
    const uint8_t b3 = static_cast<uint8_t>(s[i + 3]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u)
    {
      *char_bytes = 4;
      *pos = i + 4;
      return ((static_cast<uint32_t>(b0 & 0x07u)) << 18) |
             ((static_cast<uint32_t>(b1 & 0x3Fu)) << 12) |
             ((static_cast<uint32_t>(b2 & 0x3Fu)) << 6) |
             static_cast<uint32_t>(b3 & 0x3Fu);
    }
  }
  *char_bytes = 1;
  *pos = i + 1;
  return 0xFFFDu;
}

bool is_whitespace_cp(uint32_t cp)
{
  return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' ||
         cp == '\v' || cp == '\f' || cp == 0x00A0u ||
         (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x2028u ||
         cp == 0x2029u || cp == 0x3000u;
}

bool is_word_cp(uint32_t cp)
{
  return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') ||
         (cp >= '0' && cp <= '9') || cp == '_' ||
         (cp >= 0x00C0u && cp <= 0x00D6u) ||
         (cp >= 0x00D8u && cp <= 0x00F6u) ||
         (cp >= 0x00F8u && cp <= 0x024Fu);
}

enum class CharClass
{
  kSpace,
  kWord,
  kPunct
};

CharClass classify_cp(uint32_t cp)
{
  if (is_whitespace_cp(cp))
  {
    return CharClass::kSpace;
  }
  return is_word_cp(cp) ? CharClass::kWord : CharClass::kPunct;
}

}

BpeEncoder::~BpeEncoder()
{
  reset();
}

void BpeEncoder::reset()
{
  free(token_blob_);
  free(id_to_str_);
  free(token_lens_);
  free(vocab_table_);
  free(merge_table_);
  token_blob_ = nullptr;
  id_to_str_ = nullptr;
  token_lens_ = nullptr;
  vocab_table_ = nullptr;
  merge_table_ = nullptr;
  vocab_size_ = 0;
  merges_count_ = 0;
}

bool BpeEncoder::insert_vocab_entry(int32_t id)
{
  const char *str = id_to_str_[id];
  const size_t len = token_lens_[id];
  const uint32_t h = fnv1a_bytes(str, len);
  size_t idx = h & (kHashCapacity - 1);
  for (size_t probe = 0; probe < kHashCapacity; ++probe)
  {
    if (vocab_table_[idx].id < 0)
    {
      vocab_table_[idx].hash = h;
      vocab_table_[idx].id = id;
      return true;
    }
    idx = (idx + 1) & (kHashCapacity - 1);
  }
  return false;
}

int32_t BpeEncoder::find_vocab_id(const char *data, size_t len) const
{
  const uint32_t h = fnv1a_bytes(data, len);
  size_t idx = h & (kHashCapacity - 1);
  for (size_t probe = 0; probe < kHashCapacity; ++probe)
  {
    const int32_t id = vocab_table_[idx].id;
    if (id < 0)
    {
      return -1;
    }
    if (vocab_table_[idx].hash == h &&
        token_lens_[id] == len &&
        memcmp(id_to_str_[id], data, len) == 0)
    {
      return id;
    }
    idx = (idx + 1) & (kHashCapacity - 1);
  }
  return -1;
}

bool BpeEncoder::insert_merge_entry(int32_t left, int32_t right, uint16_t rank, int32_t merged_id)
{
  const uint32_t key = (static_cast<uint32_t>(left) << 16) | static_cast<uint32_t>(right);
  size_t idx = hash_pair_key(key) & (kHashCapacity - 1);
  for (size_t probe = 0; probe < kHashCapacity; ++probe)
  {
    if (merge_table_[idx].key == kEmptyMergeKey)
    {
      merge_table_[idx].key = key;
      merge_table_[idx].rank = rank;
      merge_table_[idx].merged_id = static_cast<uint16_t>(merged_id);
      return true;
    }
    if (merge_table_[idx].key == key)
    {
      return true;
    }
    idx = (idx + 1) & (kHashCapacity - 1);
  }
  return false;
}

bool BpeEncoder::find_merge(int32_t left, int32_t right, uint16_t *out_rank, int32_t *out_merged) const
{
  const uint32_t key = (static_cast<uint32_t>(left) << 16) | static_cast<uint32_t>(right);
  size_t idx = hash_pair_key(key) & (kHashCapacity - 1);
  for (size_t probe = 0; probe < kHashCapacity; ++probe)
  {
    const uint32_t slot_key = merge_table_[idx].key;
    if (slot_key == kEmptyMergeKey)
    {
      return false;
    }
    if (slot_key == key)
    {
      *out_rank = merge_table_[idx].rank;
      *out_merged = static_cast<int32_t>(merge_table_[idx].merged_id);
      return true;
    }
    idx = (idx + 1) & (kHashCapacity - 1);
  }
  return false;
}

bool BpeEncoder::load_from_file(const char *path, int expected_vocab_size)
{
  reset();
  cJSON *root = parse_json_file_psram(path);
  if (!root)
  {
    return false;
  }

  const cJSON *model = cJSON_GetObjectItemCaseSensitive(root, "model");
  const cJSON *vocab = model ? cJSON_GetObjectItemCaseSensitive(model, "vocab") : nullptr;
  const cJSON *merges = model ? cJSON_GetObjectItemCaseSensitive(model, "merges") : nullptr;
  if (!cJSON_IsObject(vocab) || !cJSON_IsArray(merges))
  {
    delete_json_psram(root);
    printf("ERRO: Estrutura BPE ausente em %s\n", path);
    return false;
  }

  if (!load_vocab_arrays(vocab, expected_vocab_size,
                         &token_blob_, &id_to_str_, &token_lens_, &vocab_size_))
  {
    delete_json_psram(root);
    reset();
    printf("ERRO: Vocabulario invalido em %s\n", path);
    return false;
  }

  vocab_table_ = static_cast<VocabSlot *>(psram_malloc(kHashCapacity * sizeof(VocabSlot)));
  merge_table_ = static_cast<MergeSlot *>(psram_malloc(kHashCapacity * sizeof(MergeSlot)));
  if (!vocab_table_ || !merge_table_)
  {
    delete_json_psram(root);
    reset();
    printf("ERRO: Falha ao alocar tabelas BPE em PSRAM\n");
    return false;
  }

  for (size_t i = 0; i < kHashCapacity; ++i)
  {
    vocab_table_[i].hash = 0;
    vocab_table_[i].id = -1;
    merge_table_[i].key = kEmptyMergeKey;
    merge_table_[i].rank = 0;
    merge_table_[i].merged_id = 0;
  }

  for (int i = 0; i < vocab_size_; ++i)
  {
    if (!insert_vocab_entry(i))
    {
      delete_json_psram(root);
      reset();
      return false;
    }
  }

  int rank = 0;
  char merged_buf[64];
  const cJSON *item = nullptr;
  cJSON_ArrayForEach(item, merges)
  {
    const char *a = nullptr;
    const char *b = nullptr;
    size_t len_a = 0;
    size_t len_b = 0;

    if (cJSON_IsArray(item) && cJSON_GetArraySize(item) == 2)
    {
      const cJSON *ja = cJSON_GetArrayItem(item, 0);
      const cJSON *jb = cJSON_GetArrayItem(item, 1);
      if (!cJSON_IsString(ja) || !cJSON_IsString(jb) || !ja->valuestring || !jb->valuestring)
      {
        delete_json_psram(root);
        reset();
        return false;
      }
      a = ja->valuestring;
      b = jb->valuestring;
      len_a = strlen(a);
      len_b = strlen(b);
    }
    else if (cJSON_IsString(item) && item->valuestring)
    {
      const char *sp = strchr(item->valuestring, ' ');
      if (!sp)
      {
        delete_json_psram(root);
        reset();
        return false;
      }
      a = item->valuestring;
      len_a = static_cast<size_t>(sp - a);
      b = sp + 1;
      len_b = strlen(b);
    }
    else
    {
      delete_json_psram(root);
      reset();
      return false;
    }

    if (len_a + len_b >= sizeof(merged_buf))
    {
      delete_json_psram(root);
      reset();
      return false;
    }

    memcpy(merged_buf, a, len_a);
    memcpy(merged_buf + len_a, b, len_b);
    const int32_t id_a = find_vocab_id(a, len_a);
    const int32_t id_b = find_vocab_id(b, len_b);
    const int32_t id_ab = find_vocab_id(merged_buf, len_a + len_b);
    if (id_a < 0 || id_b < 0 || id_ab < 0)
    {
      delete_json_psram(root);
      reset();
      printf("ERRO: Merge fora do vocabulario em %s (rank=%d)\n", path, rank);
      return false;
    }
    if (!insert_merge_entry(id_a, id_b, static_cast<uint16_t>(rank), id_ab))
    {
      delete_json_psram(root);
      reset();
      return false;
    }
    ++rank;
  }

  merges_count_ = rank;
  delete_json_psram(root);
  printf("BpeEncoder carregado: vocab=%d merges=%d\n", vocab_size_, merges_count_);
  return true;
}

size_t BpeEncoder::encode_pretoken(const char *word, size_t len, int32_t *dst, size_t dst_cap) const
{
  int32_t syms[kMaxWordSymbols];
  size_t n = 0;
  size_t pos = 0;
  while (pos < len && n < kMaxWordSymbols)
  {
    const size_t start = pos;
    size_t cbytes = 0;
    next_utf8_codepoint(word, len, &pos, &cbytes);
    const int32_t id = find_vocab_id(word + start, cbytes);
    syms[n++] = (id >= 0) ? id : kUnkId;
  }

  while (n >= 2)
  {
    bool found = false;
    uint16_t best_rank = 0xFFFFu;
    int32_t best_left = -1;
    int32_t best_right = -1;
    int32_t best_merged = -1;

    for (size_t i = 0; i + 1 < n; ++i)
    {
      uint16_t r = 0;
      int32_t m = -1;
      if (find_merge(syms[i], syms[i + 1], &r, &m) && (!found || r < best_rank))
      {
        found = true;
        best_rank = r;
        best_left = syms[i];
        best_right = syms[i + 1];
        best_merged = m;
      }
    }

    if (!found)
    {
      break;
    }

    size_t out_n = 0;
    size_t i = 0;
    while (i < n)
    {
      if (i + 1 < n && syms[i] == best_left && syms[i + 1] == best_right)
      {
        syms[out_n++] = best_merged;
        i += 2;
      }
      else
      {
        syms[out_n++] = syms[i];
        i += 1;
      }
    }
    n = out_n;
  }

  const size_t to_copy = (n < dst_cap) ? n : dst_cap;
  for (size_t i = 0; i < to_copy; ++i)
  {
    dst[i] = syms[i];
  }
  return to_copy;
}

size_t BpeEncoder::encode(const char *text, int32_t *out_ids, size_t max_len) const
{
  if (!out_ids || max_len < 2)
  {
    return 0;
  }

  for (size_t i = 0; i < max_len; ++i)
  {
    out_ids[i] = kPadId;
  }
  out_ids[0] = kStartId;

  if (!text || vocab_size_ <= 0)
  {
    out_ids[1] = kEndId;
    return 2;
  }

  const size_t text_len = strlen(text);
  size_t out_count = 1;
  size_t pos = 0;

  while (pos < text_len && out_count < max_len - 1)
  {
    const size_t start = pos;
    size_t cbytes = 0;
    const uint32_t cp = next_utf8_codepoint(text, text_len, &pos, &cbytes);
    const CharClass cls = classify_cp(cp);
    if (cls == CharClass::kSpace)
    {
      continue;
    }

    size_t end = pos;
    while (end < text_len)
    {
      size_t probe = end;
      size_t next_bytes = 0;
      const uint32_t next_cp = next_utf8_codepoint(text, text_len, &probe, &next_bytes);
      if (classify_cp(next_cp) != cls)
      {
        break;
      }
      end = probe;
    }

    const size_t cap = (max_len - 1) - out_count;
    out_count += encode_pretoken(text + start, end - start, out_ids + out_count, cap);
    pos = end;
  }

  out_ids[out_count++] = kEndId;
  return out_count;
}

BpeDecoder::~BpeDecoder()
{
  reset();
}

void BpeDecoder::reset()
{
  free(token_blob_);
  free(id_to_str_);
  free(token_lens_);
  token_blob_ = nullptr;
  id_to_str_ = nullptr;
  token_lens_ = nullptr;
  vocab_size_ = 0;
}

bool BpeDecoder::load_from_file(const char *path, int expected_vocab_size)
{
  reset();
  cJSON *root = parse_json_file_psram(path);
  if (!root)
  {
    return false;
  }

  const cJSON *model = cJSON_GetObjectItemCaseSensitive(root, "model");
  const cJSON *vocab = model ? cJSON_GetObjectItemCaseSensitive(model, "vocab") : nullptr;
  if (!cJSON_IsObject(vocab))
  {
    delete_json_psram(root);
    printf("ERRO: Vocabulario ausente em %s\n", path);
    return false;
  }

  if (!load_vocab_arrays(vocab, expected_vocab_size,
                         &token_blob_, &id_to_str_, &token_lens_, &vocab_size_))
  {
    delete_json_psram(root);
    reset();
    printf("ERRO: Vocabulario invalido em %s\n", path);
    return false;
  }

  delete_json_psram(root);
  printf("BpeDecoder carregado: vocab=%d\n", vocab_size_);
  return true;
}

const char *BpeDecoder::token_str(int32_t id) const
{
  if (id <= kLastSpecialId || id >= vocab_size_ || !id_to_str_)
  {
    return nullptr;
  }
  return id_to_str_[id];
}

size_t BpeDecoder::decode(const int32_t *ids, size_t count, char *out_text, size_t out_size) const
{
  if (!out_text || out_size == 0)
  {
    return 0;
  }

  size_t pos = 0;
  bool first = true;
  for (size_t i = 0; i < count; ++i)
  {
    const int32_t id = ids[i];
    if (id <= kLastSpecialId || id >= vocab_size_)
    {
      continue;
    }
    const char *tok = id_to_str_[id];
    const size_t tok_len = token_lens_[id];
    const size_t needed = (first ? 0 : 1) + tok_len;
    if (pos + needed >= out_size)
    {
      break;
    }
    if (!first)
    {
      out_text[pos++] = ' ';
    }
    memcpy(out_text + pos, tok, tok_len);
    pos += tok_len;
    first = false;
  }
  out_text[pos] = '\0';
  return pos;
}
