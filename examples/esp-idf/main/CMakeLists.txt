get_filename_component(DD_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
# ESP-IDF embeds this as read-only Flash data. No model copy to PSRAM.
configure_file("${DD_ROOT}/models/gru64.zinn" "${CMAKE_CURRENT_LIST_DIR}/model.zinn" COPYONLY)
idf_component_register(
    SRCS "main.c" "${DD_ROOT}/examples/portable-c/dd_chat.c" "${DD_ROOT}/deps/zinn/portable-c/zinn_recurrent.c"
    INCLUDE_DIRS "${DD_ROOT}/examples/portable-c" "${DD_ROOT}/deps/zinn/portable-c"
    EMBED_FILES "model.zinn")
