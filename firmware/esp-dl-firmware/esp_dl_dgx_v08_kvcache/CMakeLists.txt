cmake_minimum_required(VERSION 3.16.0)

list(APPEND EXTRA_COMPONENT_DIRS
    "${CMAKE_CURRENT_LIST_DIR}/../../components/esp_littlefs")

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(tinystories_translator_esp32s3)
