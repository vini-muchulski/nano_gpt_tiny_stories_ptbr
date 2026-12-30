#include "bpe_tokenizer.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "cJSON.h"
#include "esp_heap_caps.h"

namespace
{

constexpr size_t kMaxChunkBytes = 256;
constexpr size_t kGpt2TableSize = 324;
constexpr size_t kVocabHashCapacity = 16384;

struct VocabSlot
{
  uint32_t hash;
  int32_t id;
};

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
  return (key * 2654435761u) >> 18;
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

uint32_t peek_utf8_codepoint(const char *s, size_t len, size_t pos, size_t *next_pos)
{
  if (pos >= len)
  {
    *next_pos = pos;
    return 0;
  }
  const uint8_t b0 = static_cast<uint8_t>(s[pos]);
  if ((b0 & 0x80u) == 0)
  {
    *next_pos = pos + 1;
    return b0;
  }
  if ((b0 & 0xE0u) == 0xC0u && pos + 1 < len)
  {
    const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
    if ((b1 & 0xC0u) == 0x80u)
    {
      *next_pos = pos + 2;
      return ((static_cast<uint32_t>(b0 & 0x1Fu)) << 6) | static_cast<uint32_t>(b1 & 0x3Fu);
    }
  }
  if ((b0 & 0xF0u) == 0xE0u && pos + 2 < len)
  {
    const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
    const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u)
    {
      *next_pos = pos + 3;
      return ((static_cast<uint32_t>(b0 & 0x0Fu)) << 12) |
             ((static_cast<uint32_t>(b1 & 0x3Fu)) << 6) |
             static_cast<uint32_t>(b2 & 0x3Fu);
    }
  }
  if ((b0 & 0xF8u) == 0xF0u && pos + 3 < len)
  {
    const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
    const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
    const uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u)
    {
      *next_pos = pos + 4;
      return ((static_cast<uint32_t>(b0 & 0x07u)) << 18) |
             ((static_cast<uint32_t>(b1 & 0x3Fu)) << 12) |
             ((static_cast<uint32_t>(b2 & 0x3Fu)) << 6) |
             static_cast<uint32_t>(b3 & 0x3Fu);
    }
  }
  *next_pos = pos + 1;
  return 0xFFFDu;
}

void build_gpt2_cp_to_byte(int16_t cp_to_byte[kGpt2TableSize])
{
  for (size_t i = 0; i < kGpt2TableSize; ++i)
  {
    cp_to_byte[i] = -1;
  }
  bool direct[256] = {};
  for (int b = 33; b <= 126; ++b)
  {
    direct[b] = true;
    cp_to_byte[b] = static_cast<int16_t>(b);
  }
  for (int b = 161; b <= 172; ++b)
  {
    direct[b] = true;
    cp_to_byte[b] = static_cast<int16_t>(b);
  }
  for (int b = 174; b <= 255; ++b)
  {
    direct[b] = true;
    cp_to_byte[b] = static_cast<int16_t>(b);
  }
  int next_cp = 256;
  for (int b = 0; b < 256; ++b)
  {
    if (!direct[b])
    {
      cp_to_byte[next_cp++] = static_cast<int16_t>(b);
    }
  }
}

bool decode_gpt2_utf8_to_raw(const char *src, size_t src_len,
                             char *dst, size_t dst_cap,
                             const int16_t cp_to_byte[kGpt2TableSize],
                             size_t *out_len)
{
  size_t pos = 0;
  size_t n = 0;
  while (pos < src_len)
  {
    size_t next_pos = pos;
    const uint32_t cp = peek_utf8_codepoint(src, src_len, pos, &next_pos);
    if (cp >= kGpt2TableSize || cp_to_byte[cp] < 0 || n >= dst_cap)
    {
      return false;
    }
    dst[n++] = static_cast<char>(static_cast<uint8_t>(cp_to_byte[cp]));
    pos = next_pos;
  }
  *out_len = n;
  return true;
}

bool insert_vocab_slot(VocabSlot *table,
                       const char *const *id_to_str,
                       const uint16_t *lens,
                       int32_t id)
{
  const uint32_t h = fnv1a_bytes(id_to_str[id], lens[id]);
  size_t idx = h & (kVocabHashCapacity - 1);
  for (size_t probe = 0; probe < kVocabHashCapacity; ++probe)
  {
    if (table[idx].id < 0)
    {
      table[idx].hash = h;
      table[idx].id = id;
      return true;
    }
    idx = (idx + 1) & (kVocabHashCapacity - 1);
  }
  return false;
}

int32_t find_vocab_slot(const VocabSlot *table,
                        const char *const *id_to_str,
                        const uint16_t *lens,
                        const char *data,
                        size_t len)
{
  const uint32_t h = fnv1a_bytes(data, len);
  size_t idx = h & (kVocabHashCapacity - 1);
  for (size_t probe = 0; probe < kVocabHashCapacity; ++probe)
  {
    const int32_t id = table[idx].id;
    if (id < 0)
    {
      return -1;
    }
    if (table[idx].hash == h &&
        lens[id] == len &&
        memcmp(id_to_str[id], data, len) == 0)
    {
      return id;
    }
    idx = (idx + 1) & (kVocabHashCapacity - 1);
  }
  return -1;
}

bool is_space_cp(uint32_t cp)
{
  return cp == 0x09u || cp == 0x0Au || cp == 0x0Bu || cp == 0x0Cu ||
         cp == 0x0Du || cp == 0x20u || cp == 0x85u || cp == 0xA0u ||
         cp == 0x1680u || (cp >= 0x2000u && cp <= 0x200Au) ||
         cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu ||
         cp == 0x205Fu || cp == 0x3000u;
}

bool is_letter_cp(uint32_t cp)
{
  if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z'))
  {
    return true;
  }
  if (cp < 0x80u)
  {
    return false;
  }
  return (cp >= 0x00C0u && cp <= 0x00D6u) ||
         (cp >= 0x00D8u && cp <= 0x00F6u) ||
         (cp >= 0x00F8u && cp <= 0x024Fu) ||
         cp == 0x00AAu || cp == 0x00B5u || cp == 0x00BAu ||
         (cp >= 0x1E00u && cp <= 0x1EFFu);
}

bool is_number_cp(uint32_t cp)
{
  return (cp >= '0' && cp <= '9') ||
         cp == 0x00B2u || cp == 0x00B3u || cp == 0x00B9u ||
         (cp >= 0x00BCu && cp <= 0x00BEu);
}

bool is_other_cp(uint32_t cp)
{
  return !is_space_cp(cp) && !is_letter_cp(cp) && !is_number_cp(cp);
}

}

BpeTokenizer::~BpeTokenizer()
{
  reset();
}

void BpeTokenizer::reset()
{
  free(token_blob_);
  free(id_to_str_);
  free(token_lens_);
  free(merge_table_);
  token_blob_ = nullptr;
  id_to_str_ = nullptr;
  token_lens_ = nullptr;
  merge_table_ = nullptr;
  for (int i = 0; i < 256; ++i)
  {
    byte_to_id_[i] = -1;
  }
  vocab_size_ = 0;
  merges_count_ = 0;
}

bool BpeTokenizer::insert_merge_entry(int32_t left, int32_t right, uint16_t rank, int32_t merged_id)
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

bool BpeTokenizer::find_merge(int32_t left, int32_t right, uint16_t *out_rank, int32_t *out_merged) const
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

bool BpeTokenizer::load_from_file(const char *path, int expected_vocab_size)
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

  int16_t cp_to_byte[kGpt2TableSize];
  build_gpt2_cp_to_byte(cp_to_byte);

  int max_id = -1;
  int count = 0;
  size_t total_bytes = 0;
  const cJSON *entry = nullptr;
  cJSON_ArrayForEach(entry, vocab)
  {
    if (!entry->string || !cJSON_IsNumber(entry))
    {
      delete_json_psram(root);
      printf("ERRO: Vocabulario invalido em %s\n", path);
      return false;
    }
    const int id = entry->valueint;
    if (id < 0 || id >= expected_vocab_size)
    {
      delete_json_psram(root);
      printf("ERRO: ID de vocabulario fora da faixa em %s\n", path);
      return false;
    }
    const size_t len = strlen(entry->string);
    if (len > 65535)
    {
      delete_json_psram(root);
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
    delete_json_psram(root);
    printf("ERRO: Tamanho do vocabulario divergente em %s (%d/%d)\n", path, count, expected_vocab_size);
    return false;
  }

  token_blob_ = static_cast<char *>(psram_malloc(total_bytes));
  id_to_str_ = static_cast<const char **>(
      psram_malloc(static_cast<size_t>(expected_vocab_size) * sizeof(const char *)));
  token_lens_ = static_cast<uint16_t *>(
      psram_malloc(static_cast<size_t>(expected_vocab_size) * sizeof(uint16_t)));
  merge_table_ = static_cast<MergeSlot *>(psram_malloc(kHashCapacity * sizeof(MergeSlot)));
  VocabSlot *vocab_table = static_cast<VocabSlot *>(
      psram_malloc(kVocabHashCapacity * sizeof(VocabSlot)));

  if (!token_blob_ || !id_to_str_ || !token_lens_ || !merge_table_ || !vocab_table)
  {
    free(vocab_table);
    delete_json_psram(root);
    reset();
    printf("ERRO: Falha ao alocar tabelas BPE em PSRAM\n");
    return false;
  }

  memset(id_to_str_, 0, static_cast<size_t>(expected_vocab_size) * sizeof(const char *));
  memset(token_lens_, 0, static_cast<size_t>(expected_vocab_size) * sizeof(uint16_t));
  for (size_t i = 0; i < kHashCapacity; ++i)
  {
    merge_table_[i].key = kEmptyMergeKey;
    merge_table_[i].rank = 0;
    merge_table_[i].merged_id = 0;
  }
  for (size_t i = 0; i < kVocabHashCapacity; ++i)
  {
    vocab_table[i].hash = 0;
    vocab_table[i].id = -1;
  }

  char *cursor = token_blob_;
  char raw_tmp[64];
  cJSON_ArrayForEach(entry, vocab)
  {
    const int id = entry->valueint;
    if (id_to_str_[id] != nullptr)
    {
      free(vocab_table);
      delete_json_psram(root);
      reset();
      return false;
    }
    const size_t src_len = strlen(entry->string);
    if (id <= kLastSpecialId)
    {
      memcpy(cursor, entry->string, src_len + 1);
      id_to_str_[id] = cursor;
      token_lens_[id] = static_cast<uint16_t>(src_len);
      cursor += src_len + 1;
      continue;
    }

    size_t raw_len = 0;
    if (!decode_gpt2_utf8_to_raw(entry->string, src_len, raw_tmp, sizeof(raw_tmp),
                                 cp_to_byte, &raw_len))
    {
      free(vocab_table);
      delete_json_psram(root);
      reset();
      printf("ERRO: Token ByteLevel invalido em %s (id=%d)\n", path, id);
      return false;
    }
    memcpy(cursor, raw_tmp, raw_len);
    cursor[raw_len] = '\0';
    id_to_str_[id] = cursor;
    token_lens_[id] = static_cast<uint16_t>(raw_len);
    cursor += raw_len + 1;

    if (raw_len == 1)
    {
      byte_to_id_[static_cast<uint8_t>(raw_tmp[0])] = id;
    }
    if (!insert_vocab_slot(vocab_table, id_to_str_, token_lens_, id))
    {
      free(vocab_table);
      delete_json_psram(root);
      reset();
      return false;
    }
  }

  for (int b = 0; b < 256; ++b)
  {
    if (byte_to_id_[b] < 0)
    {
      free(vocab_table);
      delete_json_psram(root);
      reset();
      printf("ERRO: Byte %d ausente no vocabulario ByteLevel\n", b);
      return false;
    }
  }

  vocab_size_ = expected_vocab_size;

  int rank = 0;
  char raw_a[64];
  char raw_b[64];
  char raw_ab[128];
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
        free(vocab_table);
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
        free(vocab_table);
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
      free(vocab_table);
      delete_json_psram(root);
      reset();
      return false;
    }

    size_t raw_len_a = 0;
    size_t raw_len_b = 0;
    if (!decode_gpt2_utf8_to_raw(a, len_a, raw_a, sizeof(raw_a), cp_to_byte, &raw_len_a) ||
        !decode_gpt2_utf8_to_raw(b, len_b, raw_b, sizeof(raw_b), cp_to_byte, &raw_len_b) ||
        raw_len_a + raw_len_b > sizeof(raw_ab))
    {
      free(vocab_table);
      delete_json_psram(root);
      reset();
      return false;
    }

    memcpy(raw_ab, raw_a, raw_len_a);
    memcpy(raw_ab + raw_len_a, raw_b, raw_len_b);

    const int32_t id_a = find_vocab_slot(vocab_table, id_to_str_, token_lens_, raw_a, raw_len_a);
    const int32_t id_b = find_vocab_slot(vocab_table, id_to_str_, token_lens_, raw_b, raw_len_b);
    const int32_t id_ab = find_vocab_slot(vocab_table, id_to_str_, token_lens_, raw_ab, raw_len_a + raw_len_b);
    if (id_a < 0 || id_b < 0 || id_ab < 0)
    {
      free(vocab_table);
      delete_json_psram(root);
      reset();
      printf("ERRO: Merge fora do vocabulario em %s (rank=%d)\n", path, rank);
      return false;
    }
    if (!insert_merge_entry(id_a, id_b, static_cast<uint16_t>(rank), id_ab))
    {
      free(vocab_table);
      delete_json_psram(root);
      reset();
      return false;
    }
    ++rank;
  }

  free(vocab_table);
  merges_count_ = rank;
  delete_json_psram(root);
  printf("BpeTokenizer ByteLevel carregado: vocab=%d merges=%d\n", vocab_size_, merges_count_);
  return true;
}

size_t BpeTokenizer::encode_chunk(const char *chunk, size_t len, int32_t *dst, size_t dst_cap) const
{
  size_t total_written = 0;
  size_t offset = 0;
  while (offset < len && total_written < dst_cap)
  {
    const size_t piece_len = (len - offset > kMaxChunkBytes) ? kMaxChunkBytes : (len - offset);
    int32_t syms[kMaxChunkBytes];
    size_t n = piece_len;
    for (size_t i = 0; i < piece_len; ++i)
    {
      syms[i] = byte_to_id_[static_cast<uint8_t>(chunk[offset + i])];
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

    const size_t remaining = dst_cap - total_written;
    const size_t to_copy = (n < remaining) ? n : remaining;
    for (size_t i = 0; i < to_copy; ++i)
    {
      dst[total_written + i] = syms[i];
    }
    total_written += to_copy;
    offset += piece_len;
  }
  return total_written;
}

size_t BpeTokenizer::encode(const char *text, int32_t *out_ids, size_t max_len) const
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
    size_t next_pos = pos;
    const uint32_t cp = peek_utf8_codepoint(text, text_len, pos, &next_pos);
    size_t chunk_end = next_pos;

    if (cp == 0x27u && next_pos < text_len)
    {
      size_t p1 = next_pos;
      const uint32_t c1 = peek_utf8_codepoint(text, text_len, next_pos, &p1);
      if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd')
      {
        chunk_end = p1;
      }
      else if (p1 < text_len)
      {
        size_t p2 = p1;
        const uint32_t c2 = peek_utf8_codepoint(text, text_len, p1, &p2);
        if ((c1 == 'r' && c2 == 'e') ||
            (c1 == 'v' && c2 == 'e') ||
            (c1 == 'l' && c2 == 'l'))
        {
          chunk_end = p2;
        }
      }
    }

    if (chunk_end == next_pos)
    {
      if (cp == 0x20u && next_pos < text_len)
      {
        size_t p1 = next_pos;
        const uint32_t c1 = peek_utf8_codepoint(text, text_len, next_pos, &p1);
        if (is_letter_cp(c1))
        {
          size_t end = p1;
          while (end < text_len)
          {
            size_t probe = end;
            if (!is_letter_cp(peek_utf8_codepoint(text, text_len, end, &probe)))
            {
              break;
            }
            end = probe;
          }
          chunk_end = end;
        }
        else if (is_number_cp(c1))
        {
          size_t end = p1;
          while (end < text_len)
          {
            size_t probe = end;
            if (!is_number_cp(peek_utf8_codepoint(text, text_len, end, &probe)))
            {
              break;
            }
            end = probe;
          }
          chunk_end = end;
        }
        else if (!is_space_cp(c1))
        {
          size_t end = p1;
          while (end < text_len)
          {
            size_t probe = end;
            if (!is_other_cp(peek_utf8_codepoint(text, text_len, end, &probe)))
            {
              break;
            }
            end = probe;
          }
          chunk_end = end;
        }
      }

      if (chunk_end == next_pos)
      {
        if (is_letter_cp(cp))
        {
          size_t end = next_pos;
          while (end < text_len)
          {
            size_t probe = end;
            if (!is_letter_cp(peek_utf8_codepoint(text, text_len, end, &probe)))
            {
              break;
            }
            end = probe;
          }
          chunk_end = end;
        }
        else if (is_number_cp(cp))
        {
          size_t end = next_pos;
          while (end < text_len)
          {
            size_t probe = end;
            if (!is_number_cp(peek_utf8_codepoint(text, text_len, end, &probe)))
            {
              break;
            }
            end = probe;
          }
          chunk_end = end;
        }
        else if (!is_space_cp(cp))
        {
          size_t end = next_pos;
          while (end < text_len)
          {
            size_t probe = end;
            if (!is_other_cp(peek_utf8_codepoint(text, text_len, end, &probe)))
            {
              break;
            }
            end = probe;
          }
          chunk_end = end;
        }
        else
        {
          size_t last_ws_start = pos;
          size_t end = next_pos;
          size_t ws_count = 1;
          while (end < text_len)
          {
            size_t probe = end;
            if (!is_space_cp(peek_utf8_codepoint(text, text_len, end, &probe)))
            {
              break;
            }
            last_ws_start = end;
            end = probe;
            ++ws_count;
          }
          chunk_end = (end < text_len && ws_count > 1) ? last_ws_start : end;
        }
      }
    }

    const size_t cap = (max_len - 1) - out_count;
    out_count += encode_chunk(text + pos, chunk_end - pos, out_ids + out_count, cap);
    pos = chunk_end;
  }

  out_ids[out_count++] = kEndId;
  return out_count;
}

const char *BpeTokenizer::token_bytes(int32_t id, size_t *out_len) const
{
  if (id <= kLastSpecialId || id >= vocab_size_ || !id_to_str_ || !token_lens_)
  {
    if (out_len)
    {
      *out_len = 0;
    }
    return nullptr;
  }
  if (out_len)
  {
    *out_len = token_lens_[id];
  }
  return id_to_str_[id];
}

size_t BpeTokenizer::decode(const int32_t *ids, size_t count, char *out_text, size_t out_size) const
{
  if (!out_text || out_size == 0)
  {
    return 0;
  }

  size_t pos = 0;
  for (size_t i = 0; i < count; ++i)
  {
    const int32_t id = ids[i];
    if (id <= kLastSpecialId || id >= vocab_size_)
    {
      continue;
    }
    const char *tok = id_to_str_[id];
    const size_t tok_len = token_lens_[id];
    if (pos + tok_len >= out_size)
    {
      break;
    }
    memcpy(out_text + pos, tok, tok_len);
    pos += tok_len;
  }
  out_text[pos] = '\0';
  return pos;
}
