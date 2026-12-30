idf_component_register(
    SRCS "main.cpp" "bpe_tokenizer.cpp"
    INCLUDE_DIRS "."
    REQUIRES esp_http_server esp_wifi esp_netif esp_event nvs_flash esp_littlefs json esp_timer esp_partition)
