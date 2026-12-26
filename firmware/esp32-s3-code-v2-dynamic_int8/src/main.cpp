#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

#include "bpe_tokenizer.h"
#include "cJSON.h"
#include "esp_event.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "esp_littlefs.h"
#include "esp_netif.h"
#include "esp_nn_multicore.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/task.h"
#include "nvs_flash.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

const char *ssid = "internet_Vini";
const char *password = "diversao";
const int serverPort = 80;

constexpr const char *kAppName = "TinyStories EN-PT Dynamic INT8";
constexpr const char *kMountPath = "/littlefs";
constexpr const char *kEncoderModelPath = "/littlefs/enc_dyn8.tflite";
constexpr const char *kDecoderModelPath = "/littlefs/dec_dyn8.tflite";
constexpr const char *kTokenizerEnPath = "/littlefs/tokenizer_en.json";
constexpr const char *kTokenizerPtPath = "/littlefs/tokenizer_pt.json";

constexpr int kSeqLen = 64;
constexpr int kDModel = 64;
constexpr int kVocabSize = 4096;
constexpr int32_t kPadId = 0;
constexpr int32_t kStartId = 2;
constexpr int32_t kEndId = 3;
constexpr float kMaskValue = -20.0f;
constexpr float kDefaultRepetitionPenalty = 1.0f;

constexpr size_t kEncoderArenaSize = 384 * 1024;
constexpr size_t kDecoderArenaSize = 512 * 1024;
constexpr size_t kMaxRequestBytes = 4096;
constexpr size_t kMaxTranslationBytes = 1024;

struct EncoderTensors
{
  TfLiteTensor *source_ids;
  TfLiteTensor *attn_bias;
  TfLiteTensor *outputs;
};

struct DecoderTensors
{
  TfLiteTensor *decoder_ids;
  TfLiteTensor *cross_attn_bias;
  TfLiteTensor *encoder_outputs;
  TfLiteTensor *step_idx;
  TfLiteTensor *logits;
};

struct AppContext
{
  uint8_t *enc_model_buf;
  uint8_t *dec_model_buf;
  uint8_t *enc_arena;
  uint8_t *dec_arena;
  size_t enc_model_bytes;
  size_t dec_model_bytes;
  size_t enc_arena_used;
  size_t dec_arena_used;
  tflite::MicroInterpreter *enc_interp;
  tflite::MicroInterpreter *dec_interp;
  EncoderTensors enc_tensors;
  DecoderTensors dec_tensors;
  BpeEncoder tokenizer_en;
  BpeDecoder tokenizer_pt;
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
  int64_t tokenize_us = 0;
  int64_t encoder_us = 0;
  int64_t decoder_us = 0;
  int64_t detokenize_us = 0;
  int64_t total_us = 0;
  size_t internal_after = 0;
  size_t psram_after = 0;
};

static AppContext app_ctx = {};
static tflite::MicroMutableOpResolver<13> op_resolver;
static bool op_resolver_ready = false;
static EventGroupHandle_t s_wifi_event_group;

alignas(tflite::MicroInterpreter) static uint8_t g_enc_interp_storage[sizeof(tflite::MicroInterpreter)];
alignas(tflite::MicroInterpreter) static uint8_t g_dec_interp_storage[sizeof(tflite::MicroInterpreter)];

static char g_req_buf[kMaxRequestBytes + 1];
static char g_escaped_text[kMaxTranslationBytes * 6 + 1];
static char g_resp_buf[kMaxTranslationBytes * 6 + 2048];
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

static void *allocate_psram(size_t size)
{
  void *ptr = heap_caps_malloc(size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!ptr)
  {
    ptr = malloc(size);
  }
  return ptr;
}

static void *allocate_arena(size_t size)
{
  void *ptr = heap_caps_aligned_alloc(16, size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!ptr)
  {
    ptr = heap_caps_aligned_alloc(16, size, MALLOC_CAP_8BIT);
  }
  return ptr;
}

static uint8_t *load_file_to_psram(const char *path, size_t *out_size)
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

  uint8_t *buf = static_cast<uint8_t *>(allocate_psram(static_cast<size_t>(sz)));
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
    printf("ERRO: Leitura incompleta de %s (%u/%ld)\n",
           path, static_cast<unsigned>(rd), sz);
    return nullptr;
  }

  *out_size = static_cast<size_t>(sz);
  return buf;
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

static bool init_op_resolver()
{
  if (op_resolver_ready)
  {
    return true;
  }
  if (op_resolver.AddAdd() != kTfLiteOk ||
      op_resolver.AddBatchMatMul() != kTfLiteOk ||
      op_resolver.AddDequantize() != kTfLiteOk ||
      op_resolver.AddFullyConnected() != kTfLiteOk ||
      op_resolver.AddGather() != kTfLiteOk ||
      op_resolver.AddMean() != kTfLiteOk ||
      op_resolver.AddMul() != kTfLiteOk ||
      op_resolver.AddQuantize() != kTfLiteOk ||
      op_resolver.AddReshape() != kTfLiteOk ||
      op_resolver.AddRsqrt() != kTfLiteOk ||
      op_resolver.AddSoftmax() != kTfLiteOk ||
      op_resolver.AddSub() != kTfLiteOk ||
      op_resolver.AddTranspose() != kTfLiteOk)
  {
    printf("ERRO: Falha ao registrar operadores TFLM\n");
    return false;
  }
  op_resolver_ready = true;
  return true;
}

static bool validate_encoder_tensors(tflite::MicroInterpreter &interpreter, EncoderTensors &tensors)
{
  if (interpreter.inputs_size() != 2 || interpreter.outputs_size() != 1)
  {
    printf("ERRO: Contagem de tensores do encoder invalida\n");
    return false;
  }

  TfLiteTensor *src = interpreter.input(0);
  TfLiteTensor *bias = interpreter.input(1);
  TfLiteTensor *out = interpreter.output(0);

  if (!src || !src->dims || src->type != kTfLiteInt32 ||
      src->dims->size != 2 || src->dims->data[0] != 1 || src->dims->data[1] != kSeqLen ||
      src->bytes != static_cast<size_t>(kSeqLen) * sizeof(int32_t))
  {
    printf("ERRO: Contrato source_ids do encoder invalido\n");
    return false;
  }

  if (!bias || !bias->dims || bias->type != kTfLiteFloat32 ||
      bias->dims->size != 4 || bias->dims->data[0] != 1 || bias->dims->data[1] != 1 ||
      bias->dims->data[2] != 1 || bias->dims->data[3] != kSeqLen ||
      bias->bytes != static_cast<size_t>(kSeqLen) * sizeof(float))
  {
    printf("ERRO: Contrato encoder_attn_bias invalido\n");
    return false;
  }

  if (!out || !out->dims || out->type != kTfLiteFloat32 ||
      out->dims->size != 3 || out->dims->data[0] != 1 ||
      out->dims->data[1] != kSeqLen || out->dims->data[2] != kDModel ||
      out->bytes != static_cast<size_t>(kSeqLen * kDModel) * sizeof(float))
  {
    printf("ERRO: Contrato de saida do encoder invalido\n");
    return false;
  }

  tensors.source_ids = src;
  tensors.attn_bias = bias;
  tensors.outputs = out;
  return true;
}

static bool validate_decoder_tensors(tflite::MicroInterpreter &interpreter, DecoderTensors &tensors)
{
  if (interpreter.inputs_size() != 4 || interpreter.outputs_size() != 1)
  {
    printf("ERRO: Contagem de tensores do decoder invalida\n");
    return false;
  }

  TfLiteTensor *dec_ids = interpreter.input(0);
  TfLiteTensor *cross_bias = interpreter.input(1);
  TfLiteTensor *enc_out = interpreter.input(2);
  TfLiteTensor *step_idx = interpreter.input(3);
  TfLiteTensor *logits = interpreter.output(0);

  if (!dec_ids || !dec_ids->dims || dec_ids->type != kTfLiteInt32 ||
      dec_ids->dims->size != 2 || dec_ids->dims->data[0] != 1 || dec_ids->dims->data[1] != kSeqLen ||
      dec_ids->bytes != static_cast<size_t>(kSeqLen) * sizeof(int32_t))
  {
    printf("ERRO: Contrato decoder_ids invalido\n");
    return false;
  }

  if (!cross_bias || !cross_bias->dims || cross_bias->type != kTfLiteFloat32 ||
      cross_bias->dims->size != 4 || cross_bias->dims->data[0] != 1 || cross_bias->dims->data[1] != 1 ||
      cross_bias->dims->data[2] != 1 || cross_bias->dims->data[3] != kSeqLen ||
      cross_bias->bytes != static_cast<size_t>(kSeqLen) * sizeof(float))
  {
    printf("ERRO: Contrato cross_attn_bias invalido\n");
    return false;
  }

  if (!enc_out || !enc_out->dims || enc_out->type != kTfLiteFloat32 ||
      enc_out->dims->size != 3 || enc_out->dims->data[0] != 1 ||
      enc_out->dims->data[1] != kSeqLen || enc_out->dims->data[2] != kDModel ||
      enc_out->bytes != static_cast<size_t>(kSeqLen * kDModel) * sizeof(float))
  {
    printf("ERRO: Contrato encoder_outputs do decoder invalido\n");
    return false;
  }

  if (!step_idx || !step_idx->dims || step_idx->type != kTfLiteInt32 ||
      step_idx->dims->size != 1 || step_idx->dims->data[0] != 1 ||
      step_idx->bytes != sizeof(int32_t))
  {
    printf("ERRO: Contrato step_idx do decoder invalido\n");
    return false;
  }

  if (!logits || !logits->dims || logits->type != kTfLiteFloat32 ||
      logits->dims->size != 2 || logits->dims->data[0] != 1 || logits->dims->data[1] != kVocabSize ||
      logits->bytes != static_cast<size_t>(kVocabSize) * sizeof(float))
  {
    printf("ERRO: Contrato logits do decoder invalido\n");
    return false;
  }

  tensors.decoder_ids = dec_ids;
  tensors.cross_attn_bias = cross_bias;
  tensors.encoder_outputs = enc_out;
  tensors.step_idx = step_idx;
  tensors.logits = logits;
  return true;
}

static bool init_encoder_model()
{
  app_ctx.enc_model_buf = load_file_to_psram(kEncoderModelPath, &app_ctx.enc_model_bytes);
  if (!app_ctx.enc_model_buf)
  {
    return false;
  }

  const tflite::Model *model = tflite::GetModel(app_ctx.enc_model_buf);
  if (!model || model->version() != TFLITE_SCHEMA_VERSION)
  {
    printf("ERRO: FlatBuffer do encoder invalido\n");
    return false;
  }

  app_ctx.enc_arena = static_cast<uint8_t *>(allocate_arena(kEncoderArenaSize));
  if (!app_ctx.enc_arena)
  {
    printf("ERRO: Falha ao alocar arena do encoder\n");
    return false;
  }

  app_ctx.enc_interp = new (g_enc_interp_storage) tflite::MicroInterpreter(
      model, op_resolver, app_ctx.enc_arena, kEncoderArenaSize);
  app_ctx.enc_interp->SetModelBuffer(app_ctx.enc_model_buf, app_ctx.enc_model_bytes);

  if (app_ctx.enc_interp->AllocateTensors() != kTfLiteOk)
  {
    printf("ERRO: AllocateTensors do encoder falhou (arena=%u B)\n",
           static_cast<unsigned>(kEncoderArenaSize));
    return false;
  }

  if (!validate_encoder_tensors(*app_ctx.enc_interp, app_ctx.enc_tensors))
  {
    return false;
  }

  app_ctx.enc_arena_used = app_ctx.enc_interp->arena_used_bytes();
  printf("Encoder pronto | modelo=%u B | arena=%u/%u B\n",
         static_cast<unsigned>(app_ctx.enc_model_bytes),
         static_cast<unsigned>(app_ctx.enc_arena_used),
         static_cast<unsigned>(kEncoderArenaSize));
  return true;
}

static bool init_decoder_model()
{
  app_ctx.dec_model_buf = load_file_to_psram(kDecoderModelPath, &app_ctx.dec_model_bytes);
  if (!app_ctx.dec_model_buf)
  {
    return false;
  }

  const tflite::Model *model = tflite::GetModel(app_ctx.dec_model_buf);
  if (!model || model->version() != TFLITE_SCHEMA_VERSION)
  {
    printf("ERRO: FlatBuffer do decoder invalido\n");
    return false;
  }

  app_ctx.dec_arena = static_cast<uint8_t *>(allocate_arena(kDecoderArenaSize));
  if (!app_ctx.dec_arena)
  {
    printf("ERRO: Falha ao alocar arena do decoder\n");
    return false;
  }

  app_ctx.dec_interp = new (g_dec_interp_storage) tflite::MicroInterpreter(
      model, op_resolver, app_ctx.dec_arena, kDecoderArenaSize);
  app_ctx.dec_interp->SetModelBuffer(app_ctx.dec_model_buf, app_ctx.dec_model_bytes);

  if (app_ctx.dec_interp->AllocateTensors() != kTfLiteOk)
  {
    printf("ERRO: AllocateTensors do decoder falhou (arena=%u B)\n",
           static_cast<unsigned>(kDecoderArenaSize));
    return false;
  }

  if (!validate_decoder_tensors(*app_ctx.dec_interp, app_ctx.dec_tensors))
  {
    return false;
  }

  app_ctx.dec_arena_used = app_ctx.dec_interp->arena_used_bytes();
  printf("Decoder pronto | modelo=%u B | arena=%u/%u B\n",
         static_cast<unsigned>(app_ctx.dec_model_bytes),
         static_cast<unsigned>(app_ctx.dec_arena_used),
         static_cast<unsigned>(kDecoderArenaSize));
  return true;
}

static bool initialize_app()
{
  printf("=== Inicializando %s ===\n", kAppName);

  if (!init_op_resolver())
  {
    return false;
  }
  if (!app_ctx.tokenizer_en.load_from_file(kTokenizerEnPath, kVocabSize))
  {
    return false;
  }
  if (!app_ctx.tokenizer_pt.load_from_file(kTokenizerPtPath, kVocabSize))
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

  app_ctx.initialized = true;
  printf("=== Inicializacao concluida ===\n");
  print_mem_telemetry();
  return true;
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

static void run_translation_from_ids(const int32_t *source_ids,
                                     size_t num_source_tokens,
                                     int max_new_tokens,
                                     float repetition_penalty,
                                     TranslationResult &result)
{
  const int64_t t_enc0 = esp_timer_get_time();

  int32_t *enc_src = app_ctx.enc_tensors.source_ids->data.i32;
  float *enc_bias = app_ctx.enc_tensors.attn_bias->data.f;
  float attn_bias[kSeqLen];

  for (int i = 0; i < kSeqLen; ++i)
  {
    const int32_t id = source_ids[i];
    result.source_ids[i] = id;
    enc_src[i] = id;
    const float bias = (id == kPadId) ? kMaskValue : 0.0f;
    enc_bias[i] = bias;
    attn_bias[i] = bias;
  }
  result.num_source_tokens = num_source_tokens;

  if (app_ctx.enc_interp->Invoke() != kTfLiteOk)
  {
    set_error(result, "Falha na inferencia do encoder");
    return;
  }
  result.encoder_us = esp_timer_get_time() - t_enc0;

  const TfLiteTensor *enc_out = app_ctx.enc_tensors.outputs;
  result.enc_output_hash = fnv1a_32(enc_out->data.raw, enc_out->bytes);

  for (int i = 0; i < kSeqLen; ++i)
  {
    result.target_ids[i] = kPadId;
  }
  result.target_ids[0] = kStartId;

  const int steps_limit = std::max(1, std::min(kSeqLen - 1, max_new_tokens));
  size_t gen_count = 0;
  bool printed_any = false;
  int64_t decoder_us = 0;

  printf("PT: ");
  fflush(stdout);

  for (int step = 0; step < steps_limit; ++step)
  {
    const int64_t t_step0 = esp_timer_get_time();
    memcpy(app_ctx.dec_tensors.decoder_ids->data.i32, result.target_ids, sizeof(result.target_ids));
    memcpy(app_ctx.dec_tensors.cross_attn_bias->data.f, attn_bias, sizeof(attn_bias));
    memcpy(app_ctx.dec_tensors.encoder_outputs->data.raw, enc_out->data.raw, enc_out->bytes);
    app_ctx.dec_tensors.step_idx->data.i32[0] = step;
    if (app_ctx.dec_interp->Invoke() != kTfLiteOk)
    {
      decoder_us += esp_timer_get_time() - t_step0;
      result.decoder_us = decoder_us;
      result.num_generated_tokens = gen_count;
      printf("\n");
      fflush(stdout);
      set_error(result, "Falha na inferencia do decoder");
      return;
    }

    float *logits = app_ctx.dec_tensors.logits->data.f;
    apply_repetition_penalty(logits, result.target_ids + 1, gen_count, repetition_penalty);
    const int32_t next_id = argmax_f32(logits, kVocabSize);
    decoder_us += esp_timer_get_time() - t_step0;

    if (next_id == kEndId)
    {
      result.stopped_by_eos = true;
      break;
    }
    result.target_ids[step + 1] = next_id;
    ++gen_count;

    const char *tok = app_ctx.tokenizer_pt.token_str(next_id);
    if (tok)
    {
      printf("%s%s", printed_any ? " " : "", tok);
      fflush(stdout);
      printed_any = true;
    }
  }

  printf("\n");
  fflush(stdout);

  result.decoder_us = decoder_us;
  result.num_generated_tokens = gen_count;

  const int64_t t_detok0 = esp_timer_get_time();
  app_ctx.tokenizer_pt.decode(result.target_ids, gen_count + 1,
                              result.translation, sizeof(result.translation));
  result.detokenize_us = esp_timer_get_time() - t_detok0;
  result.success = true;
}

static void run_translate_text(const char *text, int max_new_tokens,
                               float repetition_penalty, TranslationResult &result)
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
  const size_t src_count = app_ctx.tokenizer_en.encode(text, src_ids, kSeqLen);
  result.tokenize_us = esp_timer_get_time() - t_tok0;

  run_translation_from_ids(src_ids, src_count, max_new_tokens, repetition_penalty, result);
  result.total_us = esp_timer_get_time() - t_total0;
  result.internal_after = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
  result.psram_after = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
}

static void run_translate_ids(const int32_t *src_ids, size_t src_count,
                              int max_new_tokens, float repetition_penalty,
                              TranslationResult &result)
{
  result = TranslationResult{};
  if (!app_ctx.initialized)
  {
    set_error(result, "Modelos nao inicializados");
    return;
  }

  const int64_t t_total0 = esp_timer_get_time();
  run_translation_from_ids(src_ids, src_count, max_new_tokens, repetition_penalty, result);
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
  const int64_t dec_steps = static_cast<int64_t>(res.num_generated_tokens + (res.stopped_by_eos ? 1 : 0));
  const int64_t us_per_token = dec_steps > 0 ? (res.decoder_us / dec_steps) : 0;

  size_t pos = static_cast<size_t>(snprintf(
      g_resp_buf, sizeof(g_resp_buf),
      "{\"success\":true,\"translation\":\"%s\","
      "\"num_source_tokens\":%u,\"num_generated_tokens\":%u,"
      "\"stopped_by_eos\":%s,\"enc_output_fnv1a\":\"%08x\","
      "\"tokenize_us\":%lld,\"encoder_us\":%lld,\"decoder_us\":%lld,"
      "\"decoder_us_per_token\":%lld,\"detokenize_us\":%lld,\"total_us\":%lld,"
      "\"internal_free\":%u,\"psram_free\":%u,\"source_ids\":",
      g_escaped_text,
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
    pos += static_cast<size_t>(snprintf(g_resp_buf + pos, sizeof(g_resp_buf) - pos, ",\"target_ids\":"));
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
  char body[768];
  snprintf(body, sizeof(body),
           "{\"success\":%s,\"model_initialized\":%s,"
           "\"seq_len\":%d,\"d_model\":%d,\"vocab_size_en\":%d,\"vocab_size_pt\":%d,"
           "\"mask_value\":%.2f,\"quant_mode\":\"dynamic_int8\","
           "\"encoder_model_bytes\":%u,\"decoder_model_bytes\":%u,"
           "\"encoder_arena_used\":%u,\"encoder_arena_capacity\":%u,"
           "\"decoder_arena_used\":%u,\"decoder_arena_capacity\":%u,"
           "\"dual_core\":%s,\"heap_free\":%u,\"psram_free\":%u}",
           app_ctx.initialized ? "true" : "false",
           app_ctx.initialized ? "true" : "false",
           kSeqLen, kDModel,
           app_ctx.tokenizer_en.vocab_size(),
           app_ctx.tokenizer_pt.vocab_size(),
           static_cast<double>(kMaskValue),
           static_cast<unsigned>(app_ctx.enc_model_bytes),
           static_cast<unsigned>(app_ctx.dec_model_bytes),
           static_cast<unsigned>(app_ctx.enc_arena_used),
           static_cast<unsigned>(kEncoderArenaSize),
           static_cast<unsigned>(app_ctx.dec_arena_used),
           static_cast<unsigned>(kDecoderArenaSize),
           esp_nn_dual_core_active() ? "true" : "false",
           static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_8BIT)),
           static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)));
  httpd_resp_set_type(req, "application/json; charset=utf-8");
  return httpd_resp_sendstr(req, body);
}

static esp_err_t root_handler(httpd_req_t *req)
{
  char body[512];
  snprintf(body, sizeof(body),
           "<!DOCTYPE html><html><body><h1>%s API</h1>"
           "<p><b>GET /status</b></p>"
           "<p><b>POST /translate</b>: {\"text\":\"...\",\"max_new_tokens\":63}</p>"
           "<p><b>POST /translate_ids</b>: {\"source_ids\":[2,...,3],\"max_new_tokens\":63}</p>"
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

  run_translate_text(j_text->valuestring, max_new_tokens, repetition_penalty, g_result);
  cJSON_Delete(root);

  printf("Translate %s | src=%u | gen=%u | enc=%.1fms | dec=%.1fms | total=%.1fms | psram=%u\n",
         g_result.success ? "OK" : "ERRO",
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

  cJSON_Delete(root);
  run_translate_ids(src_ids, static_cast<size_t>(raw_len), max_new_tokens, repetition_penalty, g_result);

  printf("TranslateIDs %s | src=%u | gen=%u | enc=%.1fms | dec=%.1fms | total=%.1fms\n",
         g_result.success ? "OK" : "ERRO",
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
  httpd_uri_t uri_root = {
      .uri = "/",
      .method = HTTP_GET,
      .handler = root_handler,
      .user_ctx = NULL};

  httpd_register_uri_handler(server, &uri_translate);
  httpd_register_uri_handler(server, &uri_translate_ids);
  httpd_register_uri_handler(server, &uri_status);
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

  printf("\n=== %s TensorFlow Lite WiFi API (ESP-IDF) ===\n", kAppName);
  esp_nn_dual_core_enable();
  printf("ESP-NN dual-core: %s\n", esp_nn_dual_core_active() ? "ativo" : "inativo");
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
