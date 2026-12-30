#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "bpe_tokenizer.h"
#include "cJSON.h"
#include "dl_model_base.hpp"
#include "esp_event.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "esp_littlefs.h"
#include "esp_netif.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/task.h"
#include "nvs_flash.h"

const char *ssid = "internet_Vini";
const char *password = "diversao";
const int serverPort = 80;

constexpr const char *kAppName = "TinyStories EN-PT v08 ESP-DL KV-Cache";
constexpr const char *kMountPath = "/littlefs";
constexpr const char *kTokenizerPath = "/littlefs/tokenizer.json";
constexpr const char *kEmbTablePath = "/littlefs/emb_table.bin";
constexpr const char *kEncoderPartition = "enc_mod";
constexpr const char *kDecoderPartition = "dec_mod";

constexpr uint32_t kEmbMagicInt8 = 0x384D4556u;
constexpr uint32_t kEmbMagicInt16 = 0x324D4556u;

constexpr int kSeqLen = 64;
constexpr int kPastSeqLen = kSeqLen - 1;
constexpr int kDModel = 128;
constexpr int kNumDecoderLayers = 2;
constexpr int kNumKvHeads = 2;
constexpr int kHeadDepth = 32;
constexpr int kHalfHeadDepth = kHeadDepth / 2;
constexpr float kRopeTheta = 10000.0f;
constexpr int kVocabSize = 8192;
constexpr int kKvTensorCount = kNumDecoderLayers * 2;
constexpr size_t kCrossKvElements =
    static_cast<size_t>(kNumKvHeads) * kSeqLen * kHeadDepth;
constexpr size_t kPastSelfKvElements =
    static_cast<size_t>(kNumKvHeads) * kPastSeqLen * kHeadDepth;

constexpr int32_t kPadId = 0;
constexpr int32_t kStartId = 2;
constexpr int32_t kEndId = 3;
constexpr float kMaskValue = -20.0f;
constexpr float kDefaultRepetitionPenalty = 1.0f;

constexpr bool kParamCopyToPsram = true;
constexpr bool kRunSelfTestOnBoot = true;
constexpr dl::runtime_mode_t kDefaultRuntimeMode = dl::RUNTIME_MODE_MULTI_CORE;

constexpr size_t kMaxRequestBytes = 4096;
constexpr size_t kMaxTranslationBytes = 1024;

constexpr const char *kCrossKvNames[kKvTensorCount] = {
    "cross_k_0",
    "cross_v_0",
    "cross_k_1",
    "cross_v_1",
};

constexpr const char *kPastSelfKvNames[kKvTensorCount] = {
    "past_self_k_0",
    "past_self_v_0",
    "past_self_k_1",
    "past_self_v_1",
};

constexpr const char *kNewSelfKvNames[kKvTensorCount] = {
    "new_self_k_0",
    "new_self_v_0",
    "new_self_k_1",
    "new_self_v_1",
};

struct EmbTableHeader
{
  uint32_t magic;
  uint32_t vocab_size;
  uint32_t d_model;
  int32_t exponent;
};

static_assert(sizeof(EmbTableHeader) == 16, "EmbTableHeader deve ter 16 bytes");

struct EmbTable
{
  uint8_t *data;
  size_t bytes;
  dl::dtype_t dtype;
  int bits;
  int exponent;
  int vocab_size;
  int d_model;
};

struct RopeBuffers
{
  uint8_t *cos_data;
  uint8_t *sin_data;
  size_t cos_row_bytes;
  size_t sin_row_bytes;
};

struct EncoderTensors
{
  dl::TensorBase *embeds;
  dl::TensorBase *attn_bias;
  dl::TensorBase *cross_kv[kKvTensorCount];
};

struct DecoderTensors
{
  dl::TensorBase *token_embed;
  dl::TensorBase *rope_cos;
  dl::TensorBase *rope_sin;
  dl::TensorBase *self_attn_bias;
  dl::TensorBase *cross_attn_bias;
  dl::TensorBase *past_self_kv[kKvTensorCount];
  dl::TensorBase *cross_kv[kKvTensorCount];
  dl::TensorBase *logits;
  dl::TensorBase *new_self_kv[kKvTensorCount];
};

struct KvCacheBuffers
{
  uint8_t *cross_kv[kKvTensorCount];
  size_t cross_kv_bytes[kKvTensorCount];
  uint8_t *past_self_kv[kKvTensorCount];
  size_t past_self_kv_bytes[kKvTensorCount];
};

struct AppContext
{
  dl::Model *enc_model;
  dl::Model *dec_model;
  size_t enc_partition_bytes;
  size_t dec_partition_bytes;
  bool enc_self_test_ok;
  bool dec_self_test_ok;
  EmbTable emb_table;
  RopeBuffers rope_bufs;
  EncoderTensors enc_tensors;
  DecoderTensors dec_tensors;
  KvCacheBuffers kv_bufs;
  BpeTokenizer tokenizer;
  bool initialized;
};

struct TranslationResult
{
  bool success = false;
  char error_message[128] = {0};
  int32_t source_ids[kSeqLen] = {0};
  int32_t target_ids[kSeqLen] = {0};
  size_t num_source_tokens = 0;
  size_t num_generated_tokens = 0;
  bool stopped_by_eos = false;
  char translation[kMaxTranslationBytes] = {0};
  uint32_t enc_output_hash = 0;
  const char *runtime_mode_name = "multi";
  int64_t tokenize_us = 0;
  int64_t encoder_us = 0;
  int64_t decoder_us = 0;
  int64_t detokenize_us = 0;
  int64_t total_us = 0;
  size_t internal_after = 0;
  size_t psram_after = 0;
};

static AppContext app_ctx = {};
static EventGroupHandle_t s_wifi_event_group;

static char g_req_buf[kMaxRequestBytes + 1];
static char g_escaped_text[kMaxTranslationBytes * 6 + 1];
static char g_resp_buf[kMaxTranslationBytes * 6 + 2048];
static float g_logits_f32[kVocabSize];
static TranslationResult g_result;

#define WIFI_CONNECTED_BIT BIT0
#define WIFI_FAIL_BIT BIT1

static uint32_t fnv1a_32(const void *data, size_t size, uint32_t hash = 2166136261u)
{
  const uint8_t *bytes = static_cast<const uint8_t *>(data);
  for (size_t i = 0; i < size; ++i)
  {
    hash ^= bytes[i];
    hash *= 16777619u;
  }
  return hash;
}

static void set_error(TranslationResult &result, const char *msg)
{
  snprintf(result.error_message, sizeof(result.error_message), "%s", msg);
  result.success = false;
}

static size_t dtype_byte_size(dl::dtype_t dtype)
{
  switch (dtype)
  {
  case dl::DATA_TYPE_INT8:
  case dl::DATA_TYPE_UINT8:
  case dl::DATA_TYPE_BOOL:
    return 1;
  case dl::DATA_TYPE_INT16:
  case dl::DATA_TYPE_UINT16:
  case dl::DATA_TYPE_FLOAT16:
    return 2;
  case dl::DATA_TYPE_INT32:
  case dl::DATA_TYPE_UINT32:
  case dl::DATA_TYPE_FLOAT:
    return 4;
  case dl::DATA_TYPE_INT64:
  case dl::DATA_TYPE_UINT64:
  case dl::DATA_TYPE_DOUBLE:
    return 8;
  default:
    return 0;
  }
}

static const char *dtype_name(dl::dtype_t dtype)
{
  switch (dtype)
  {
  case dl::DATA_TYPE_INT8:
    return "int8";
  case dl::DATA_TYPE_INT16:
    return "int16";
  case dl::DATA_TYPE_FLOAT:
    return "float32";
  case dl::DATA_TYPE_INT64:
    return "int64";
  default:
    return "other";
  }
}

static const char *runtime_mode_to_str(dl::runtime_mode_t mode)
{
  switch (mode)
  {
  case dl::RUNTIME_MODE_SINGLE_CORE:
    return "single";
  case dl::RUNTIME_MODE_AUTO:
    return "auto";
  case dl::RUNTIME_MODE_MULTI_CORE:
    return "multi";
  default:
    return "unknown";
  }
}

static dl::runtime_mode_t parse_runtime_mode(const cJSON *item)
{
  if (!cJSON_IsString(item) || !item->valuestring)
  {
    return kDefaultRuntimeMode;
  }
  if (strcmp(item->valuestring, "single") == 0)
  {
    return dl::RUNTIME_MODE_SINGLE_CORE;
  }
  if (strcmp(item->valuestring, "auto") == 0)
  {
    return dl::RUNTIME_MODE_AUTO;
  }
  if (strcmp(item->valuestring, "multi") == 0)
  {
    return dl::RUNTIME_MODE_MULTI_CORE;
  }
  return kDefaultRuntimeMode;
}

static const char *detected_quant_mode()
{
  if (!app_ctx.initialized || !app_ctx.dec_tensors.logits)
  {
    return "unknown";
  }
  const dl::dtype_t dt = app_ctx.dec_tensors.logits->get_dtype();
  if (dt == dl::DATA_TYPE_INT8)
  {
    return "w8a8";
  }
  if (dt == dl::DATA_TYPE_INT16)
  {
    return "w8a16";
  }
  if (dt == dl::DATA_TYPE_FLOAT)
  {
    return "fp32";
  }
  return "other";
}

static bool is_supported_activation_dtype(dl::dtype_t dtype)
{
  return dtype == dl::DATA_TYPE_INT8 ||
         dtype == dl::DATA_TYPE_INT16 ||
         dtype == dl::DATA_TYPE_FLOAT;
}

static uint8_t *tensor_raw_ptr(dl::TensorBase *tensor)
{
  switch (tensor->get_dtype())
  {
  case dl::DATA_TYPE_INT8:
    return reinterpret_cast<uint8_t *>(tensor->get_element_ptr<int8_t>());
  case dl::DATA_TYPE_INT16:
    return reinterpret_cast<uint8_t *>(tensor->get_element_ptr<int16_t>());
  case dl::DATA_TYPE_FLOAT:
    return reinterpret_cast<uint8_t *>(tensor->get_element_ptr<float>());
  case dl::DATA_TYPE_INT64:
    return reinterpret_cast<uint8_t *>(tensor->get_element_ptr<int64_t>());
  default:
    return nullptr;
  }
}

static void *allocate_aligned_psram(size_t size)
{
  void *ptr = heap_caps_aligned_alloc(16, size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!ptr)
  {
    ptr = heap_caps_aligned_alloc(16, size, MALLOC_CAP_8BIT);
  }
  return ptr;
}

static void write_quant_scalar(uint8_t *dst_raw, dl::dtype_t dst_dtype,
                               int dst_exp, size_t idx, float value)
{
  if (dst_dtype == dl::DATA_TYPE_FLOAT)
  {
    reinterpret_cast<float *>(dst_raw)[idx] = value;
    return;
  }
  const float scaled = value * std::ldexp(1.0f, -dst_exp);
  const float q = std::floor(scaled + 0.5f);
  if (dst_dtype == dl::DATA_TYPE_INT8)
  {
    reinterpret_cast<int8_t *>(dst_raw)[idx] =
        static_cast<int8_t>(std::clamp(q, -128.0f, 127.0f));
  }
  else if (dst_dtype == dl::DATA_TYPE_INT16)
  {
    reinterpret_cast<int16_t *>(dst_raw)[idx] =
        static_cast<int16_t>(std::clamp(q, -32768.0f, 32767.0f));
  }
}

static void copy_quant_raw(uint8_t *dst_raw,
                           dl::dtype_t dst_dtype,
                           int dst_exp,
                           size_t dst_offset,
                           const uint8_t *src_raw,
                           dl::dtype_t src_dtype,
                           int src_exp,
                           size_t src_offset,
                           size_t count)
{
  if (src_dtype == dst_dtype && (dst_dtype == dl::DATA_TYPE_FLOAT || src_exp == dst_exp))
  {
    const size_t elem_sz = dtype_byte_size(dst_dtype);
    memcpy(dst_raw + dst_offset * elem_sz,
           src_raw + src_offset * elem_sz,
           count * elem_sz);
    return;
  }

  const float src_scale = (src_dtype == dl::DATA_TYPE_FLOAT) ? 1.0f : std::ldexp(1.0f, src_exp);
  const float inv_dst_scale = (dst_dtype == dl::DATA_TYPE_FLOAT) ? 1.0f : std::ldexp(1.0f, -dst_exp);
  const float combined = src_scale * inv_dst_scale;

  const int8_t *src_i8 =
      (src_dtype == dl::DATA_TYPE_INT8) ? reinterpret_cast<const int8_t *>(src_raw) + src_offset : nullptr;
  const int16_t *src_i16 =
      (src_dtype == dl::DATA_TYPE_INT16) ? reinterpret_cast<const int16_t *>(src_raw) + src_offset : nullptr;
  const float *src_f32 =
      (src_dtype == dl::DATA_TYPE_FLOAT) ? reinterpret_cast<const float *>(src_raw) + src_offset : nullptr;

  int8_t *dst_i8 =
      (dst_dtype == dl::DATA_TYPE_INT8) ? reinterpret_cast<int8_t *>(dst_raw) + dst_offset : nullptr;
  int16_t *dst_i16 =
      (dst_dtype == dl::DATA_TYPE_INT16) ? reinterpret_cast<int16_t *>(dst_raw) + dst_offset : nullptr;
  float *dst_f32 =
      (dst_dtype == dl::DATA_TYPE_FLOAT) ? reinterpret_cast<float *>(dst_raw) + dst_offset : nullptr;

  for (size_t i = 0; i < count; ++i)
  {
    float val = 0.0f;
    if (src_i8)
    {
      val = static_cast<float>(src_i8[i]) * combined;
    }
    else if (src_i16)
    {
      val = static_cast<float>(src_i16[i]) * combined;
    }
    else if (src_f32)
    {
      val = src_f32[i] * combined;
    }

    if (dst_i8)
    {
      const float q = std::floor(val + 0.5f);
      dst_i8[i] = static_cast<int8_t>(std::clamp(q, -128.0f, 127.0f));
    }
    else if (dst_i16)
    {
      const float q = std::floor(val + 0.5f);
      dst_i16[i] = static_cast<int16_t>(std::clamp(q, -32768.0f, 32767.0f));
    }
    else if (dst_f32)
    {
      dst_f32[i] = val;
    }
  }
}

static void copy_quant_elements(uint8_t *dst_raw,
                                dl::dtype_t dst_dtype,
                                int dst_exp,
                                size_t dst_offset,
                                dl::TensorBase *src,
                                size_t src_offset,
                                size_t count)
{
  copy_quant_raw(dst_raw, dst_dtype, dst_exp, dst_offset,
                 tensor_raw_ptr(src), src->get_dtype(), src->get_exponent(),
                 src_offset, count);
}

static void write_embedding_row(dl::TensorBase *dst_tensor, size_t dst_row, int32_t token_id)
{
  const int32_t safe_id = (token_id >= 0 && token_id < app_ctx.emb_table.vocab_size) ? token_id : kPadId;
  const size_t src_offset = static_cast<size_t>(safe_id) * kDModel;
  const size_t dst_offset = dst_row * kDModel;
  copy_quant_raw(tensor_raw_ptr(dst_tensor),
                 dst_tensor->get_dtype(),
                 dst_tensor->get_exponent(),
                 dst_offset,
                 app_ctx.emb_table.data,
                 app_ctx.emb_table.dtype,
                 app_ctx.emb_table.exponent,
                 src_offset,
                 kDModel);
}

static bool load_embedding_table(const char *path)
{
  FILE *f = fopen(path, "rb");
  if (!f)
  {
    printf("ERRO: Falha ao abrir tabela de embeddings %s\n", path);
    return false;
  }

  EmbTableHeader hdr = {};
  if (fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr))
  {
    fclose(f);
    printf("ERRO: Cabecalho invalido em %s\n", path);
    return false;
  }

  dl::dtype_t dtype = dl::DATA_TYPE_UNDEFINED;
  int bits = 0;
  if (hdr.magic == kEmbMagicInt8)
  {
    dtype = dl::DATA_TYPE_INT8;
    bits = 8;
  }
  else if (hdr.magic == kEmbMagicInt16)
  {
    dtype = dl::DATA_TYPE_INT16;
    bits = 16;
  }
  else
  {
    fclose(f);
    printf("ERRO: Magic invalido em %s (0x%08x)\n", path, static_cast<unsigned>(hdr.magic));
    return false;
  }

  if (hdr.vocab_size != static_cast<uint32_t>(kVocabSize) ||
      hdr.d_model != static_cast<uint32_t>(kDModel))
  {
    fclose(f);
    printf("ERRO: Dimensoes de embedding incompativeis (%u x %u)\n",
           static_cast<unsigned>(hdr.vocab_size),
           static_cast<unsigned>(hdr.d_model));
    return false;
  }

  const size_t body_bytes =
      static_cast<size_t>(hdr.vocab_size) * hdr.d_model * dtype_byte_size(dtype);
  uint8_t *buf = static_cast<uint8_t *>(allocate_aligned_psram(body_bytes));
  if (!buf)
  {
    fclose(f);
    printf("ERRO: Falha ao alocar %u B em PSRAM para %s\n",
           static_cast<unsigned>(body_bytes), path);
    return false;
  }

  const size_t rd = fread(buf, 1, body_bytes, f);
  fclose(f);
  if (rd != body_bytes)
  {
    free(buf);
    printf("ERRO: Leitura incompleta de %s (%u/%u)\n",
           path, static_cast<unsigned>(rd), static_cast<unsigned>(body_bytes));
    return false;
  }

  app_ctx.emb_table.data = buf;
  app_ctx.emb_table.bytes = body_bytes;
  app_ctx.emb_table.dtype = dtype;
  app_ctx.emb_table.bits = bits;
  app_ctx.emb_table.exponent = static_cast<int>(hdr.exponent);
  app_ctx.emb_table.vocab_size = static_cast<int>(hdr.vocab_size);
  app_ctx.emb_table.d_model = static_cast<int>(hdr.d_model);

  printf("Embeddings carregados: %dx%d | int%d | exp=%d | %u B\n",
         app_ctx.emb_table.vocab_size,
         app_ctx.emb_table.d_model,
         app_ctx.emb_table.bits,
         app_ctx.emb_table.exponent,
         static_cast<unsigned>(app_ctx.emb_table.bytes));
  return true;
}

static bool init_rope_tables()
{
  const dl::dtype_t cos_dt = app_ctx.dec_tensors.rope_cos->get_dtype();
  const dl::dtype_t sin_dt = app_ctx.dec_tensors.rope_sin->get_dtype();
  const int cos_exp = app_ctx.dec_tensors.rope_cos->get_exponent();
  const int sin_exp = app_ctx.dec_tensors.rope_sin->get_exponent();

  app_ctx.rope_bufs.cos_row_bytes = static_cast<size_t>(kHalfHeadDepth) * dtype_byte_size(cos_dt);
  app_ctx.rope_bufs.sin_row_bytes = static_cast<size_t>(kHalfHeadDepth) * dtype_byte_size(sin_dt);

  const size_t cos_total = static_cast<size_t>(kSeqLen) * app_ctx.rope_bufs.cos_row_bytes;
  const size_t sin_total = static_cast<size_t>(kSeqLen) * app_ctx.rope_bufs.sin_row_bytes;

  app_ctx.rope_bufs.cos_data = static_cast<uint8_t *>(allocate_aligned_psram(cos_total));
  app_ctx.rope_bufs.sin_data = static_cast<uint8_t *>(allocate_aligned_psram(sin_total));
  if (!app_ctx.rope_bufs.cos_data || !app_ctx.rope_bufs.sin_data)
  {
    printf("ERRO: Falha ao alocar tabelas RoPE\n");
    return false;
  }

  float inv_freq[kHalfHeadDepth];
  for (int j = 0; j < kHalfHeadDepth; ++j)
  {
    inv_freq[j] = 1.0f / std::pow(kRopeTheta,
                                  static_cast<float>(2 * j) / static_cast<float>(kHeadDepth));
  }

  for (int pos = 0; pos < kSeqLen; ++pos)
  {
    for (int j = 0; j < kHalfHeadDepth; ++j)
    {
      const float angle = static_cast<float>(pos) * inv_freq[j];
      const size_t idx = static_cast<size_t>(pos) * kHalfHeadDepth + static_cast<size_t>(j);
      write_quant_scalar(app_ctx.rope_bufs.cos_data, cos_dt, cos_exp, idx, std::cos(angle));
      write_quant_scalar(app_ctx.rope_bufs.sin_data, sin_dt, sin_exp, idx, std::sin(angle));
    }
  }
  return true;
}

static void wifi_event_handler(void *arg, esp_event_base_t event_base,
                               int32_t event_id, void *event_data)
{
  if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START)
  {
    esp_wifi_connect();
  }
  else if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED)
  {
    printf("WiFi desconectado - tentando reconectar...\n");
    esp_wifi_connect();
  }
  else if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP)
  {
    ip_event_got_ip_t *event = static_cast<ip_event_got_ip_t *>(event_data);
    printf("WiFi conectado! IP: " IPSTR " Porta: %d\n",
           IP2STR(&event->ip_info.ip), serverPort);
    xEventGroupSetBits(s_wifi_event_group, WIFI_CONNECTED_BIT);
  }
}

static bool connect_wifi()
{
  printf("=== Conectando ao WiFi ===\n");
  printf("SSID: %s\n", ssid);

  ESP_ERROR_CHECK(esp_netif_init());
  ESP_ERROR_CHECK(esp_event_loop_create_default());
  esp_netif_create_default_wifi_sta();

  wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
  ESP_ERROR_CHECK(esp_wifi_init(&cfg));

  esp_event_handler_instance_t instance_any_id;
  esp_event_handler_instance_t instance_got_ip;
  ESP_ERROR_CHECK(esp_event_handler_instance_register(
      WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL, &instance_any_id));
  ESP_ERROR_CHECK(esp_event_handler_instance_register(
      IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL, &instance_got_ip));

  wifi_config_t wifi_config = {};
  strncpy(reinterpret_cast<char *>(wifi_config.sta.ssid), ssid, sizeof(wifi_config.sta.ssid));
  strncpy(reinterpret_cast<char *>(wifi_config.sta.password), password, sizeof(wifi_config.sta.password));
  ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
  ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_config));
  ESP_ERROR_CHECK(esp_wifi_start());

  EventBits_t bits = xEventGroupWaitBits(s_wifi_event_group,
                                         WIFI_CONNECTED_BIT | WIFI_FAIL_BIT,
                                         pdFALSE, pdFALSE, pdMS_TO_TICKS(30000));
  if (bits & WIFI_CONNECTED_BIT)
  {
    return true;
  }
  printf("Falha na conexao WiFi (timeout)\n");
  return false;
}

static void print_mem_telemetry()
{
  printf("Free heap (geral): %u bytes\n",
         static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_8BIT)));
  printf("Free PSRAM: %u bytes\n",
         static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)));
  printf("Free INTERNAL: %u bytes\n",
         static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));
  printf("Largest PSRAM block: %u bytes\n",
         static_cast<unsigned>(heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM)));
}

static bool validate_tensor_shape_and_dtype(dl::TensorBase *tensor,
                                            const char *name,
                                            const std::vector<int> &expected_shape,
                                            dl::dtype_t required_dtype,
                                            bool allow_quant_act)
{
  if (!tensor)
  {
    printf("ERRO: Tensor ausente: %s\n", name);
    return false;
  }
  const dl::dtype_t actual_dtype = tensor->get_dtype();
  const bool dtype_ok = allow_quant_act
                            ? is_supported_activation_dtype(actual_dtype)
                            : (actual_dtype == required_dtype);
  if (!dtype_ok || tensor->get_shape() != expected_shape)
  {
    printf("ERRO: Contrato invalido em %s (dtype=%s)\n", name, dtype_name(actual_dtype));
    return false;
  }
  return true;
}

static bool validate_encoder_tensors(dl::Model &model, EncoderTensors &t)
{
  t.embeds = model.get_input("encoder_embeds");
  t.attn_bias = model.get_input("encoder_attn_bias");

  if (!validate_tensor_shape_and_dtype(
          t.embeds, "encoder_embeds", {1, kSeqLen, kDModel}, dl::DATA_TYPE_INT8, true) ||
      !validate_tensor_shape_and_dtype(
          t.attn_bias, "encoder_attn_bias", {1, 1, 1, kSeqLen}, dl::DATA_TYPE_FLOAT, false))
  {
    return false;
  }

  const std::vector<int> cross_shape = {1, kNumKvHeads, kSeqLen, kHeadDepth};
  for (int i = 0; i < kKvTensorCount; ++i)
  {
    t.cross_kv[i] = model.get_output(kCrossKvNames[i]);
    if (!validate_tensor_shape_and_dtype(
            t.cross_kv[i], kCrossKvNames[i], cross_shape, dl::DATA_TYPE_INT8, true))
    {
      return false;
    }
  }
  return true;
}

static bool validate_decoder_tensors(dl::Model &model, DecoderTensors &t)
{
  t.token_embed = model.get_input("token_embed");
  t.rope_cos = model.get_input("rope_cos");
  t.rope_sin = model.get_input("rope_sin");
  t.self_attn_bias = model.get_input("self_attn_bias");
  t.cross_attn_bias = model.get_input("cross_attn_bias");
  t.logits = model.get_output("logits");

  if (!validate_tensor_shape_and_dtype(
          t.token_embed, "token_embed", {1, 1, kDModel}, dl::DATA_TYPE_INT8, true) ||
      !validate_tensor_shape_and_dtype(
          t.rope_cos, "rope_cos", {1, 1, 1, kHalfHeadDepth}, dl::DATA_TYPE_INT8, true) ||
      !validate_tensor_shape_and_dtype(
          t.rope_sin, "rope_sin", {1, 1, 1, kHalfHeadDepth}, dl::DATA_TYPE_INT8, true) ||
      !validate_tensor_shape_and_dtype(
          t.self_attn_bias, "self_attn_bias", {1, 1, 1, kSeqLen}, dl::DATA_TYPE_FLOAT, false) ||
      !validate_tensor_shape_and_dtype(
          t.cross_attn_bias, "cross_attn_bias", {1, 1, 1, kSeqLen}, dl::DATA_TYPE_FLOAT, false) ||
      !validate_tensor_shape_and_dtype(
          t.logits, "logits", {1, kVocabSize}, dl::DATA_TYPE_INT8, true))
  {
    return false;
  }

  const std::vector<int> cross_shape = {1, kNumKvHeads, kSeqLen, kHeadDepth};
  const std::vector<int> past_shape = {1, kNumKvHeads, kPastSeqLen, kHeadDepth};
  const std::vector<int> new_shape = {1, kNumKvHeads, 1, kHeadDepth};

  for (int i = 0; i < kKvTensorCount; ++i)
  {
    t.cross_kv[i] = model.get_input(kCrossKvNames[i]);
    t.past_self_kv[i] = model.get_input(kPastSelfKvNames[i]);
    t.new_self_kv[i] = model.get_output(kNewSelfKvNames[i]);

    if (!validate_tensor_shape_and_dtype(
            t.cross_kv[i], kCrossKvNames[i], cross_shape, dl::DATA_TYPE_INT8, true) ||
        !validate_tensor_shape_and_dtype(
            t.past_self_kv[i], kPastSelfKvNames[i], past_shape, dl::DATA_TYPE_INT8, true) ||
        !validate_tensor_shape_and_dtype(
            t.new_self_kv[i], kNewSelfKvNames[i], new_shape, dl::DATA_TYPE_INT8, true))
    {
      return false;
    }
  }
  return true;
}

static bool allocate_kv_cache_buffers()
{
  for (int i = 0; i < kKvTensorCount; ++i)
  {
    const size_t cross_bytes =
        kCrossKvElements * dtype_byte_size(app_ctx.dec_tensors.cross_kv[i]->get_dtype());
    const size_t past_bytes =
        kPastSelfKvElements * dtype_byte_size(app_ctx.dec_tensors.past_self_kv[i]->get_dtype());

    app_ctx.kv_bufs.cross_kv[i] = static_cast<uint8_t *>(allocate_aligned_psram(cross_bytes));
    app_ctx.kv_bufs.past_self_kv[i] = static_cast<uint8_t *>(allocate_aligned_psram(past_bytes));
    app_ctx.kv_bufs.cross_kv_bytes[i] = cross_bytes;
    app_ctx.kv_bufs.past_self_kv_bytes[i] = past_bytes;

    if (!app_ctx.kv_bufs.cross_kv[i] || !app_ctx.kv_bufs.past_self_kv[i])
    {
      printf("ERRO: Falha ao alocar buffers de KV-cache (%d)\n", i);
      return false;
    }
  }
  return true;
}

static bool verify_model_partition(const char *label, size_t *out_size)
{
  const esp_partition_t *part = esp_partition_find_first(
      ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_DATA_SPIFFS, label);
  if (!part)
  {
    printf("ERRO: Particao Flash '%s' (data/spiffs) nao encontrada\n", label);
    return false;
  }
  *out_size = part->size;
  printf("Particao '%s' encontrada | offset=0x%06x | size=%u B\n",
         label,
         static_cast<unsigned>(part->address),
         static_cast<unsigned>(part->size));
  return true;
}

static bool init_encoder_model()
{
  if (!verify_model_partition(kEncoderPartition, &app_ctx.enc_partition_bytes))
  {
    return false;
  }

  app_ctx.enc_model = new dl::Model(
      kEncoderPartition,
      fbs::MODEL_LOCATION_IN_FLASH_PARTITION,
      0,
      dl::MEMORY_MANAGER_GREEDY,
      nullptr,
      kParamCopyToPsram);

  if (!app_ctx.enc_model || !app_ctx.enc_model->is_built())
  {
    printf("ERRO: Falha ao construir encoder da particao '%s'\n", kEncoderPartition);
    return false;
  }

  if (!validate_encoder_tensors(*app_ctx.enc_model, app_ctx.enc_tensors))
  {
    return false;
  }

  if (kRunSelfTestOnBoot)
  {
    const esp_err_t test_ret = app_ctx.enc_model->test();
    app_ctx.enc_self_test_ok = (test_ret == ESP_OK);
    printf("Encoder self-test: %s (code=%d)\n",
           app_ctx.enc_self_test_ok ? "OK" : "SKIP/FAIL", test_ret);
  }

  printf("Encoder pronto | emb_in=%s(exp=%d) | cross_kv=%s exps=[%d,%d,%d,%d]\n",
         dtype_name(app_ctx.enc_tensors.embeds->get_dtype()),
         app_ctx.enc_tensors.embeds->get_exponent(),
         dtype_name(app_ctx.enc_tensors.cross_kv[0]->get_dtype()),
         app_ctx.enc_tensors.cross_kv[0]->get_exponent(),
         app_ctx.enc_tensors.cross_kv[1]->get_exponent(),
         app_ctx.enc_tensors.cross_kv[2]->get_exponent(),
         app_ctx.enc_tensors.cross_kv[3]->get_exponent());
  return true;
}

static bool init_decoder_model()
{
  if (!verify_model_partition(kDecoderPartition, &app_ctx.dec_partition_bytes))
  {
    return false;
  }

  app_ctx.dec_model = new dl::Model(
      kDecoderPartition,
      fbs::MODEL_LOCATION_IN_FLASH_PARTITION,
      0,
      dl::MEMORY_MANAGER_GREEDY,
      nullptr,
      kParamCopyToPsram);

  if (!app_ctx.dec_model || !app_ctx.dec_model->is_built())
  {
    printf("ERRO: Falha ao construir decoder da particao '%s'\n", kDecoderPartition);
    return false;
  }

  if (!validate_decoder_tensors(*app_ctx.dec_model, app_ctx.dec_tensors))
  {
    return false;
  }

  if (kRunSelfTestOnBoot)
  {
    const esp_err_t test_ret = app_ctx.dec_model->test();
    app_ctx.dec_self_test_ok = (test_ret == ESP_OK);
    printf("Decoder self-test: %s (code=%d)\n",
           app_ctx.dec_self_test_ok ? "OK" : "SKIP/FAIL", test_ret);
  }

  printf("Decoder pronto | emb_in=%s(exp=%d) | logits=%s(exp=%d) | rope_exp=[%d,%d]\n",
         dtype_name(app_ctx.dec_tensors.token_embed->get_dtype()),
         app_ctx.dec_tensors.token_embed->get_exponent(),
         dtype_name(app_ctx.dec_tensors.logits->get_dtype()),
         app_ctx.dec_tensors.logits->get_exponent(),
         app_ctx.dec_tensors.rope_cos->get_exponent(),
         app_ctx.dec_tensors.rope_sin->get_exponent());
  return true;
}

static bool initialize_app()
{
  printf("=== Inicializando %s ===\n", kAppName);

  if (!app_ctx.tokenizer.load_from_file(kTokenizerPath, kVocabSize))
  {
    return false;
  }
  if (!load_embedding_table(kEmbTablePath))
  {
    return false;
  }
  if (!init_encoder_model())
  {
    return false;
  }
  if (!init_decoder_model())
  {
    return false;
  }
  if (!init_rope_tables())
  {
    return false;
  }
  if (!allocate_kv_cache_buffers())
  {
    return false;
  }

  app_ctx.initialized = true;
  printf("=== Inicializacao concluida (param_copy=%s, mode=%s) ===\n",
         kParamCopyToPsram ? "true" : "false",
         runtime_mode_to_str(kDefaultRuntimeMode));
  print_mem_telemetry();
  return true;
}

static int32_t argmax_i8(const int8_t *data, int count)
{
  int32_t best_idx = 0;
  int8_t best_val = data[0];
  for (int i = 1; i < count; ++i)
  {
    if (data[i] > best_val)
    {
      best_val = data[i];
      best_idx = i;
    }
  }
  return best_idx;
}

static int32_t argmax_i16(const int16_t *data, int count)
{
  int32_t best_idx = 0;
  int16_t best_val = data[0];
  for (int i = 1; i < count; ++i)
  {
    if (data[i] > best_val)
    {
      best_val = data[i];
      best_idx = i;
    }
  }
  return best_idx;
}

static int32_t argmax_f32(const float *data, int count)
{
  int32_t best_idx = 0;
  float best_val = data[0];
  for (int i = 1; i < count; ++i)
  {
    if (data[i] > best_val)
    {
      best_val = data[i];
      best_idx = i;
    }
  }
  return best_idx;
}

static void apply_repetition_penalty(float *logits, const int32_t *generated,
                                     size_t gen_count, float penalty)
{
  if (penalty <= 1.0f || gen_count == 0)
  {
    return;
  }
  for (size_t i = 0; i < gen_count; ++i)
  {
    const int32_t id = generated[i];
    if (id <= kEndId || id >= kVocabSize)
    {
      continue;
    }
    bool seen = false;
    for (size_t j = 0; j < i; ++j)
    {
      if (generated[j] == id)
      {
        seen = true;
        break;
      }
    }
    if (seen)
    {
      continue;
    }
    if (logits[id] > 0.0f)
    {
      logits[id] /= penalty;
    }
    else
    {
      logits[id] *= penalty;
    }
  }
}

static int32_t select_next_token(dl::TensorBase *logits_tensor,
                                 const int32_t *generated,
                                 size_t gen_count,
                                 float repetition_penalty)
{
  const dl::dtype_t dtype = logits_tensor->get_dtype();
  if (repetition_penalty <= 1.0f)
  {
    if (dtype == dl::DATA_TYPE_INT8)
    {
      return argmax_i8(logits_tensor->get_element_ptr<int8_t>(), kVocabSize);
    }
    if (dtype == dl::DATA_TYPE_INT16)
    {
      return argmax_i16(logits_tensor->get_element_ptr<int16_t>(), kVocabSize);
    }
    return argmax_f32(logits_tensor->get_element_ptr<float>(), kVocabSize);
  }

  const float scale = (dtype == dl::DATA_TYPE_FLOAT)
                          ? 1.0f
                          : std::ldexp(1.0f, logits_tensor->get_exponent());
  if (dtype == dl::DATA_TYPE_INT8)
  {
    const int8_t *src = logits_tensor->get_element_ptr<int8_t>();
    for (int i = 0; i < kVocabSize; ++i)
    {
      g_logits_f32[i] = static_cast<float>(src[i]) * scale;
    }
  }
  else if (dtype == dl::DATA_TYPE_INT16)
  {
    const int16_t *src = logits_tensor->get_element_ptr<int16_t>();
    for (int i = 0; i < kVocabSize; ++i)
    {
      g_logits_f32[i] = static_cast<float>(src[i]) * scale;
    }
  }
  else
  {
    memcpy(g_logits_f32, logits_tensor->get_element_ptr<float>(), sizeof(g_logits_f32));
  }

  apply_repetition_penalty(g_logits_f32, generated, gen_count, repetition_penalty);
  return argmax_f32(g_logits_f32, kVocabSize);
}

static void update_past_self_kv_cache(int step)
{
  if (step < 0 || step >= kPastSeqLen)
  {
    return;
  }
  for (int i = 0; i < kKvTensorCount; ++i)
  {
    dl::TensorBase *src_new = app_ctx.dec_tensors.new_self_kv[i];
    dl::TensorBase *dst_meta = app_ctx.dec_tensors.past_self_kv[i];
    uint8_t *dst_buf = app_ctx.kv_bufs.past_self_kv[i];
    const dl::dtype_t dst_dtype = dst_meta->get_dtype();
    const int dst_exp = dst_meta->get_exponent();

    for (int h = 0; h < kNumKvHeads; ++h)
    {
      const size_t src_off = static_cast<size_t>(h) * kHeadDepth;
      const size_t dst_off =
          (static_cast<size_t>(h) * kPastSeqLen + static_cast<size_t>(step)) * kHeadDepth;
      copy_quant_elements(dst_buf, dst_dtype, dst_exp, dst_off, src_new, src_off, kHeadDepth);
    }
  }
}

static void run_translation_from_ids(const int32_t *source_ids,
                                     size_t num_source_tokens,
                                     int max_new_tokens,
                                     float repetition_penalty,
                                     dl::runtime_mode_t runtime_mode,
                                     TranslationResult &result)
{
  result.runtime_mode_name = runtime_mode_to_str(runtime_mode);
  const int64_t t_enc0 = esp_timer_get_time();

  float *enc_bias = app_ctx.enc_tensors.attn_bias->get_element_ptr<float>();
  float cross_attn_bias[kSeqLen];

  for (int i = 0; i < kSeqLen; ++i)
  {
    const int32_t id = source_ids[i];
    result.source_ids[i] = id;
    write_embedding_row(app_ctx.enc_tensors.embeds, static_cast<size_t>(i), id);
    const float bias = (id == kPadId) ? kMaskValue : 0.0f;
    enc_bias[i] = bias;
    cross_attn_bias[i] = bias;
  }
  result.num_source_tokens = num_source_tokens;

  app_ctx.enc_model->run(runtime_mode);
  result.encoder_us = esp_timer_get_time() - t_enc0;

  uint32_t enc_hash = 2166136261u;
  for (int i = 0; i < kKvTensorCount; ++i)
  {
    dl::TensorBase *dec_cross = app_ctx.dec_tensors.cross_kv[i];
    copy_quant_elements(app_ctx.kv_bufs.cross_kv[i],
                        dec_cross->get_dtype(),
                        dec_cross->get_exponent(),
                        0,
                        app_ctx.enc_tensors.cross_kv[i],
                        0,
                        kCrossKvElements);
    enc_hash = fnv1a_32(app_ctx.kv_bufs.cross_kv[i], app_ctx.kv_bufs.cross_kv_bytes[i], enc_hash);
    memset(app_ctx.kv_bufs.past_self_kv[i], 0, app_ctx.kv_bufs.past_self_kv_bytes[i]);
  }
  result.enc_output_hash = enc_hash;

  for (int i = 0; i < kSeqLen; ++i)
  {
    result.target_ids[i] = kPadId;
  }
  result.target_ids[0] = kStartId;

  float self_attn_bias[kSeqLen];
  for (int i = 0; i < kPastSeqLen; ++i)
  {
    self_attn_bias[i] = kMaskValue;
  }
  self_attn_bias[kSeqLen - 1] = 0.0f;

  const int steps_limit = std::max(1, std::min(kSeqLen - 1, max_new_tokens));
  int32_t current_token = kStartId;
  size_t gen_count = 0;
  int64_t decoder_us = 0;

  printf("PT: ");
  fflush(stdout);

  for (int step = 0; step < steps_limit; ++step)
  {
    const int64_t t_step0 = esp_timer_get_time();
    if (step > 0)
    {
      self_attn_bias[step - 1] = 0.0f;
    }

    write_embedding_row(app_ctx.dec_tensors.token_embed, 0, current_token);
    memcpy(tensor_raw_ptr(app_ctx.dec_tensors.rope_cos),
           app_ctx.rope_bufs.cos_data + static_cast<size_t>(step) * app_ctx.rope_bufs.cos_row_bytes,
           app_ctx.rope_bufs.cos_row_bytes);
    memcpy(tensor_raw_ptr(app_ctx.dec_tensors.rope_sin),
           app_ctx.rope_bufs.sin_data + static_cast<size_t>(step) * app_ctx.rope_bufs.sin_row_bytes,
           app_ctx.rope_bufs.sin_row_bytes);
    memcpy(app_ctx.dec_tensors.self_attn_bias->get_element_ptr<float>(),
           self_attn_bias, sizeof(self_attn_bias));
    memcpy(app_ctx.dec_tensors.cross_attn_bias->get_element_ptr<float>(),
           cross_attn_bias, sizeof(cross_attn_bias));

    for (int i = 0; i < kKvTensorCount; ++i)
    {
      memcpy(tensor_raw_ptr(app_ctx.dec_tensors.past_self_kv[i]),
             app_ctx.kv_bufs.past_self_kv[i],
             app_ctx.kv_bufs.past_self_kv_bytes[i]);
      memcpy(tensor_raw_ptr(app_ctx.dec_tensors.cross_kv[i]),
             app_ctx.kv_bufs.cross_kv[i],
             app_ctx.kv_bufs.cross_kv_bytes[i]);
    }

    app_ctx.dec_model->run(runtime_mode);

    const int32_t next_id = select_next_token(
        app_ctx.dec_tensors.logits, result.target_ids + 1, gen_count, repetition_penalty);

    if (next_id != kEndId && step + 1 < steps_limit)
    {
      update_past_self_kv_cache(step);
    }

    decoder_us += esp_timer_get_time() - t_step0;

    if (next_id == kEndId)
    {
      result.stopped_by_eos = true;
      break;
    }
    result.target_ids[step + 1] = next_id;
    current_token = next_id;
    ++gen_count;

    size_t tok_len = 0;
    const char *tok = app_ctx.tokenizer.token_bytes(next_id, &tok_len);
    if (tok && tok_len > 0)
    {
      printf("%.*s", static_cast<int>(tok_len), tok);
      fflush(stdout);
    }
  }

  printf("\n");
  fflush(stdout);

  result.decoder_us = decoder_us;
  result.num_generated_tokens = gen_count;

  const int64_t t_detok0 = esp_timer_get_time();
  app_ctx.tokenizer.decode(result.target_ids, gen_count + 1,
                           result.translation, sizeof(result.translation));
  result.detokenize_us = esp_timer_get_time() - t_detok0;
  result.success = true;
}

static void run_translate_text(const char *text, int max_new_tokens,
                               float repetition_penalty,
                               dl::runtime_mode_t runtime_mode,
                               TranslationResult &result)
{
  result = TranslationResult{};
  if (!app_ctx.initialized)
  {
    set_error(result, "Modelos nao inicializados");
    return;
  }

  printf("EN: %s\n", text);
  fflush(stdout);

  const int64_t t_total0 = esp_timer_get_time();
  int32_t src_ids[kSeqLen];
  const int64_t t_tok0 = esp_timer_get_time();
  const size_t src_count = app_ctx.tokenizer.encode(text, src_ids, kSeqLen);
  result.tokenize_us = esp_timer_get_time() - t_tok0;

  run_translation_from_ids(src_ids, src_count, max_new_tokens,
                           repetition_penalty, runtime_mode, result);
  result.total_us = esp_timer_get_time() - t_total0;
  result.internal_after = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
  result.psram_after = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
}

static void run_translate_ids(const int32_t *src_ids, size_t src_count,
                              int max_new_tokens, float repetition_penalty,
                              dl::runtime_mode_t runtime_mode,
                              TranslationResult &result)
{
  result = TranslationResult{};
  if (!app_ctx.initialized)
  {
    set_error(result, "Modelos nao inicializados");
    return;
  }

  const int64_t t_total0 = esp_timer_get_time();
  run_translation_from_ids(src_ids, src_count, max_new_tokens,
                           repetition_penalty, runtime_mode, result);
  result.total_us = esp_timer_get_time() - t_total0;
  result.internal_after = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
  result.psram_after = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
}

static void escape_json_string(const char *src, char *dst, size_t dst_size)
{
  size_t out = 0;
  for (size_t i = 0; src[i] != '\0' && out + 7 < dst_size; ++i)
  {
    const unsigned char c = static_cast<unsigned char>(src[i]);
    if (c == '"' || c == '\\')
    {
      dst[out++] = '\\';
      dst[out++] = static_cast<char>(c);
    }
    else if (c == '\b')
    {
      dst[out++] = '\\';
      dst[out++] = 'b';
    }
    else if (c == '\f')
    {
      dst[out++] = '\\';
      dst[out++] = 'f';
    }
    else if (c == '\n')
    {
      dst[out++] = '\\';
      dst[out++] = 'n';
    }
    else if (c == '\r')
    {
      dst[out++] = '\\';
      dst[out++] = 'r';
    }
    else if (c == '\t')
    {
      dst[out++] = '\\';
      dst[out++] = 't';
    }
    else if (c < 0x20)
    {
      out += static_cast<size_t>(snprintf(dst + out, dst_size - out, "\\u%04x", c));
    }
    else
    {
      dst[out++] = static_cast<char>(c);
    }
  }
  dst[out] = '\0';
}

static size_t append_int32_array(char *buf, size_t cap, size_t pos,
                                 const int32_t *values, size_t count)
{
  if (pos + 2 >= cap)
  {
    return pos;
  }
  buf[pos++] = '[';
  for (size_t i = 0; i < count && pos + 16 < cap; ++i)
  {
    pos += static_cast<size_t>(snprintf(buf + pos, cap - pos, "%s%ld",
                                        i ? "," : "", static_cast<long>(values[i])));
  }
  if (pos + 1 < cap)
  {
    buf[pos++] = ']';
  }
  buf[pos] = '\0';
  return pos;
}

static bool recv_request_body(httpd_req_t *req, char *dst, size_t max_bytes)
{
  if (req->content_len <= 0 || static_cast<size_t>(req->content_len) > max_bytes)
  {
    return false;
  }

  size_t remaining = static_cast<size_t>(req->content_len);
  size_t off = 0;
  int timeouts = 0;
  while (remaining > 0)
  {
    const int r = httpd_req_recv(req, dst + off, remaining);
    if (r == HTTPD_SOCK_ERR_TIMEOUT)
    {
      if (++timeouts > 3)
      {
        return false;
      }
      continue;
    }
    if (r <= 0)
    {
      return false;
    }
    off += static_cast<size_t>(r);
    remaining -= static_cast<size_t>(r);
  }
  dst[off] = '\0';
  return true;
}

static esp_err_t send_error_json(httpd_req_t *req, const char *msg)
{
  char body[256];
  snprintf(body, sizeof(body), "{\"success\":false,\"error_message\":\"%s\"}", msg);
  httpd_resp_set_type(req, "application/json; charset=utf-8");
  return httpd_resp_sendstr(req, body);
}

static esp_err_t send_translation_response(httpd_req_t *req, const TranslationResult &res)
{
  if (!res.success)
  {
    return send_error_json(req, res.error_message);
  }

  escape_json_string(res.translation, g_escaped_text, sizeof(g_escaped_text));
  const int64_t dec_steps =
      static_cast<int64_t>(res.num_generated_tokens + (res.stopped_by_eos ? 1 : 0));
  const int64_t us_per_token = dec_steps > 0 ? (res.decoder_us / dec_steps) : 0;

  size_t pos = static_cast<size_t>(snprintf(
      g_resp_buf, sizeof(g_resp_buf),
      "{\"success\":true,\"translation\":\"%s\","
      "\"runtime_mode\":\"%s\","
      "\"num_source_tokens\":%u,\"num_generated_tokens\":%u,"
      "\"stopped_by_eos\":%s,\"enc_output_fnv1a\":\"%08x\","
      "\"tokenize_us\":%lld,\"encoder_us\":%lld,\"decoder_us\":%lld,"
      "\"decoder_us_per_token\":%lld,\"detokenize_us\":%lld,\"total_us\":%lld,"
      "\"internal_free\":%u,\"psram_free\":%u,\"source_ids\":",
      g_escaped_text,
      res.runtime_mode_name,
      static_cast<unsigned>(res.num_source_tokens),
      static_cast<unsigned>(res.num_generated_tokens),
      res.stopped_by_eos ? "true" : "false",
      static_cast<unsigned>(res.enc_output_hash),
      static_cast<long long>(res.tokenize_us),
      static_cast<long long>(res.encoder_us),
      static_cast<long long>(res.decoder_us),
      static_cast<long long>(us_per_token),
      static_cast<long long>(res.detokenize_us),
      static_cast<long long>(res.total_us),
      static_cast<unsigned>(res.internal_after),
      static_cast<unsigned>(res.psram_after)));

  pos = append_int32_array(g_resp_buf, sizeof(g_resp_buf), pos,
                           res.source_ids, res.num_source_tokens);
  if (pos + 16 < sizeof(g_resp_buf))
  {
    pos += static_cast<size_t>(snprintf(
        g_resp_buf + pos, sizeof(g_resp_buf) - pos, ",\"target_ids\":"));
  }
  pos = append_int32_array(g_resp_buf, sizeof(g_resp_buf), pos,
                           res.target_ids + 1, res.num_generated_tokens);
  if (pos + 2 < sizeof(g_resp_buf))
  {
    g_resp_buf[pos++] = '}';
    g_resp_buf[pos] = '\0';
  }

  httpd_resp_set_type(req, "application/json; charset=utf-8");
  return httpd_resp_sendstr(req, g_resp_buf);
}

static esp_err_t status_handler(httpd_req_t *req)
{
  char body[1024];
  snprintf(body, sizeof(body),
           "{\"success\":%s,\"model_initialized\":%s,"
           "\"runtime\":\"esp-dl\",\"kv_cache\":true,\"external_embedding\":true,"
           "\"seq_len\":%d,\"past_seq_len\":%d,\"d_model\":%d,"
           "\"vocab_size_en\":%d,\"vocab_size_pt\":%d,"
           "\"mask_value\":%.2f,\"quant_mode\":\"%s\","
           "\"emb_table_bits\":%d,\"emb_table_exp\":%d,\"emb_table_bytes\":%u,"
           "\"param_copy\":%s,\"default_runtime_mode\":\"%s\","
           "\"enc_partition_bytes\":%u,\"dec_partition_bytes\":%u,"
           "\"enc_self_test_ok\":%s,\"dec_self_test_ok\":%s,"
           "\"heap_free\":%u,\"internal_free\":%u,"
           "\"psram_free\":%u,\"largest_psram_block\":%u}",
           app_ctx.initialized ? "true" : "false",
           app_ctx.initialized ? "true" : "false",
           kSeqLen, kPastSeqLen, kDModel,
           app_ctx.tokenizer.vocab_size(),
           app_ctx.tokenizer.vocab_size(),
           static_cast<double>(kMaskValue),
           detected_quant_mode(),
           app_ctx.emb_table.bits,
           app_ctx.emb_table.exponent,
           static_cast<unsigned>(app_ctx.emb_table.bytes),
           kParamCopyToPsram ? "true" : "false",
           runtime_mode_to_str(kDefaultRuntimeMode),
           static_cast<unsigned>(app_ctx.enc_partition_bytes),
           static_cast<unsigned>(app_ctx.dec_partition_bytes),
           app_ctx.enc_self_test_ok ? "true" : "false",
           app_ctx.dec_self_test_ok ? "true" : "false",
           static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_8BIT)),
           static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)),
           static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)),
           static_cast<unsigned>(heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM)));
  httpd_resp_set_type(req, "application/json; charset=utf-8");
  return httpd_resp_sendstr(req, body);
}

static esp_err_t profile_handler(httpd_req_t *req)
{
  if (!app_ctx.initialized)
  {
    return send_error_json(req, "Modelos nao inicializados");
  }

  int32_t dummy_src[kSeqLen];
  for (int i = 0; i < kSeqLen; ++i)
  {
    dummy_src[i] = kPadId;
  }
  dummy_src[0] = kStartId;
  dummy_src[1] = 10;
  dummy_src[2] = 20;
  dummy_src[3] = kEndId;

  run_translation_from_ids(dummy_src, 4, 1, 1.0f, dl::RUNTIME_MODE_SINGLE_CORE, g_result);

  printf("\n=== PROFILE ENCODER ===\n");
  app_ctx.enc_model->profile_memory();
  app_ctx.enc_model->profile_module(true);

  printf("\n=== PROFILE DECODER (1 TOKEN KV-CACHE) ===\n");
  app_ctx.dec_model->profile_memory();
  app_ctx.dec_model->profile_module(true);

  char body[384];
  snprintf(body, sizeof(body),
           "{\"success\":true,\"message\":\"Perfil impresso na serial\","
           "\"internal_free\":%u,\"psram_free\":%u,\"largest_psram_block\":%u}",
           static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)),
           static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)),
           static_cast<unsigned>(heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM)));
  httpd_resp_set_type(req, "application/json; charset=utf-8");
  return httpd_resp_sendstr(req, body);
}

static esp_err_t root_handler(httpd_req_t *req)
{
  char body[640];
  snprintf(body, sizeof(body),
           "<!DOCTYPE html><html><body><h1>%s API</h1>"
           "<p><b>GET /status</b></p>"
           "<p><b>GET /profile</b></p>"
           "<p><b>POST /translate</b>: {\"text\":\"...\",\"max_new_tokens\":63,\"runtime_mode\":\"multi\"}</p>"
           "<p><b>POST /translate_ids</b>: {\"source_ids\":[2,...,3],\"max_new_tokens\":63,\"runtime_mode\":\"multi\"}</p>"
           "</body></html>",
           kAppName);
  httpd_resp_set_type(req, "text/html; charset=utf-8");
  return httpd_resp_sendstr(req, body);
}

static esp_err_t translate_handler(httpd_req_t *req)
{
  if (!app_ctx.initialized)
  {
    return send_error_json(req, "Modelos nao inicializados");
  }
  if (!recv_request_body(req, g_req_buf, kMaxRequestBytes))
  {
    return send_error_json(req, "Corpo da requisicao invalido");
  }

  cJSON *root = cJSON_Parse(g_req_buf);
  if (!root)
  {
    return send_error_json(req, "JSON invalido");
  }

  const cJSON *j_text = cJSON_GetObjectItemCaseSensitive(root, "text");
  if (!cJSON_IsString(j_text) || !j_text->valuestring)
  {
    cJSON_Delete(root);
    return send_error_json(req, "Campo 'text' obrigatorio");
  }

  int max_new_tokens = kSeqLen - 1;
  const cJSON *j_max = cJSON_GetObjectItemCaseSensitive(root, "max_new_tokens");
  if (cJSON_IsNumber(j_max))
  {
    max_new_tokens = j_max->valueint;
  }

  float repetition_penalty = kDefaultRepetitionPenalty;
  const cJSON *j_rep = cJSON_GetObjectItemCaseSensitive(root, "repetition_penalty");
  if (cJSON_IsNumber(j_rep) && j_rep->valuedouble >= 1.0 && j_rep->valuedouble <= 10.0)
  {
    repetition_penalty = static_cast<float>(j_rep->valuedouble);
  }

  const dl::runtime_mode_t runtime_mode =
      parse_runtime_mode(cJSON_GetObjectItemCaseSensitive(root, "runtime_mode"));

  run_translate_text(j_text->valuestring, max_new_tokens,
                     repetition_penalty, runtime_mode, g_result);
  cJSON_Delete(root);

  printf("Translate %s | mode=%s | src=%u | gen=%u | enc=%.1fms | dec=%.1fms | total=%.1fms | psram=%u\n",
         g_result.success ? "OK" : "ERRO",
         g_result.runtime_mode_name,
         static_cast<unsigned>(g_result.num_source_tokens),
         static_cast<unsigned>(g_result.num_generated_tokens),
         static_cast<double>(g_result.encoder_us) / 1000.0,
         static_cast<double>(g_result.decoder_us) / 1000.0,
         static_cast<double>(g_result.total_us) / 1000.0,
         static_cast<unsigned>(g_result.psram_after));

  return send_translation_response(req, g_result);
}

static esp_err_t translate_ids_handler(httpd_req_t *req)
{
  if (!app_ctx.initialized)
  {
    return send_error_json(req, "Modelos nao inicializados");
  }
  if (!recv_request_body(req, g_req_buf, kMaxRequestBytes))
  {
    return send_error_json(req, "Corpo da requisicao invalido");
  }

  cJSON *root = cJSON_Parse(g_req_buf);
  if (!root)
  {
    return send_error_json(req, "JSON invalido");
  }

  const cJSON *j_ids = cJSON_GetObjectItemCaseSensitive(root, "source_ids");
  if (!cJSON_IsArray(j_ids))
  {
    cJSON_Delete(root);
    return send_error_json(req, "Campo 'source_ids' deve ser array");
  }

  const int raw_len = cJSON_GetArraySize(j_ids);
  if (raw_len <= 0 || raw_len > kSeqLen)
  {
    cJSON_Delete(root);
    return send_error_json(req, "Tamanho de 'source_ids' fora de [1, 64]");
  }

  int32_t src_ids[kSeqLen];
  for (int i = 0; i < kSeqLen; ++i)
  {
    src_ids[i] = kPadId;
  }

  for (int i = 0; i < raw_len; ++i)
  {
    const cJSON *item = cJSON_GetArrayItem(j_ids, i);
    if (!cJSON_IsNumber(item) || item->valueint < 0 || item->valueint >= kVocabSize)
    {
      cJSON_Delete(root);
      return send_error_json(req, "Token ID invalido em 'source_ids'");
    }
    src_ids[i] = static_cast<int32_t>(item->valueint);
  }

  int max_new_tokens = kSeqLen - 1;
  const cJSON *j_max = cJSON_GetObjectItemCaseSensitive(root, "max_new_tokens");
  if (cJSON_IsNumber(j_max))
  {
    max_new_tokens = j_max->valueint;
  }

  float repetition_penalty = kDefaultRepetitionPenalty;
  const cJSON *j_rep = cJSON_GetObjectItemCaseSensitive(root, "repetition_penalty");
  if (cJSON_IsNumber(j_rep) && j_rep->valuedouble >= 1.0 && j_rep->valuedouble <= 10.0)
  {
    repetition_penalty = static_cast<float>(j_rep->valuedouble);
  }

  const dl::runtime_mode_t runtime_mode =
      parse_runtime_mode(cJSON_GetObjectItemCaseSensitive(root, "runtime_mode"));

  cJSON_Delete(root);
  run_translate_ids(src_ids, static_cast<size_t>(raw_len), max_new_tokens,
                    repetition_penalty, runtime_mode, g_result);

  printf("TranslateIDs %s | mode=%s | src=%u | gen=%u | enc=%.1fms | dec=%.1fms | total=%.1fms\n",
         g_result.success ? "OK" : "ERRO",
         g_result.runtime_mode_name,
         static_cast<unsigned>(g_result.num_source_tokens),
         static_cast<unsigned>(g_result.num_generated_tokens),
         static_cast<double>(g_result.encoder_us) / 1000.0,
         static_cast<double>(g_result.decoder_us) / 1000.0,
         static_cast<double>(g_result.total_us) / 1000.0);

  return send_translation_response(req, g_result);
}

static void start_server()
{
  httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
  cfg.server_port = serverPort;
  cfg.stack_size = 16384;
  cfg.max_uri_handlers = 8;
  cfg.max_resp_headers = 32;
  cfg.recv_wait_timeout = 60;
  cfg.send_wait_timeout = 60;
  cfg.core_id = 0;

  httpd_handle_t server = NULL;
  if (httpd_start(&server, &cfg) != ESP_OK)
  {
    printf("ERRO: Falha ao iniciar servidor HTTP\n");
    return;
  }

  httpd_uri_t uri_translate = {
      .uri = "/translate",
      .method = HTTP_POST,
      .handler = translate_handler,
      .user_ctx = NULL};
  httpd_uri_t uri_translate_ids = {
      .uri = "/translate_ids",
      .method = HTTP_POST,
      .handler = translate_ids_handler,
      .user_ctx = NULL};
  httpd_uri_t uri_status = {
      .uri = "/status",
      .method = HTTP_GET,
      .handler = status_handler,
      .user_ctx = NULL};
  httpd_uri_t uri_profile = {
      .uri = "/profile",
      .method = HTTP_GET,
      .handler = profile_handler,
      .user_ctx = NULL};
  httpd_uri_t uri_root = {
      .uri = "/",
      .method = HTTP_GET,
      .handler = root_handler,
      .user_ctx = NULL};

  httpd_register_uri_handler(server, &uri_translate);
  httpd_register_uri_handler(server, &uri_translate_ids);
  httpd_register_uri_handler(server, &uri_status);
  httpd_register_uri_handler(server, &uri_profile);
  httpd_register_uri_handler(server, &uri_root);

  printf("=== Servidor HTTP iniciado ===\n");
}

static void init_littlefs()
{
  printf("=== Montando LittleFS ===\n");
  esp_vfs_littlefs_conf_t conf = {};
  conf.base_path = kMountPath;
  conf.partition_label = "littlefs";
  conf.format_if_mount_failed = true;

  esp_err_t ret = esp_vfs_littlefs_register(&conf);
  if (ret != ESP_OK)
  {
    printf("ERRO: Falha ao montar littlefs (%d)\n", ret);
    return;
  }

  size_t total = 0;
  size_t used = 0;
  esp_littlefs_info(conf.partition_label, &total, &used);
  printf("LittleFS montado: %u bytes total, %u bytes usados\n",
         static_cast<unsigned>(total),
         static_cast<unsigned>(used));
}

extern "C" void app_main()
{
  esp_err_t nvs_ret = nvs_flash_init();
  if (nvs_ret == ESP_ERR_NVS_NO_FREE_PAGES ||
      nvs_ret == ESP_ERR_NVS_NEW_VERSION_FOUND)
  {
    ESP_ERROR_CHECK(nvs_flash_erase());
    nvs_ret = nvs_flash_init();
  }
  ESP_ERROR_CHECK(nvs_ret);

  s_wifi_event_group = xEventGroupCreate();

  printf("\n=== %s WiFi API (ESP-IDF) ===\n", kAppName);
  print_mem_telemetry();

  init_littlefs();
  connect_wifi();

  if (!initialize_app())
  {
    printf("Falha na inicializacao dos modelos! Parando.\n");
    while (true)
    {
      vTaskDelay(pdMS_TO_TICKS(1000));
    }
  }

  start_server();
}
