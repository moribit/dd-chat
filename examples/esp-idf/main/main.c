#include "dd_chat.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
extern const unsigned char model_start[] asm("_binary_model_zinn_start");
extern const unsigned char model_end[] asm("_binary_model_zinn_end");
/* Static caller-owned workspace; no allocation during inference. */
static zinn_model_t model;
static dd_chat_t chat;
static int16_t workspace[512];
static int emit(char c,void *user) { (void)user;putchar(c);return 0; }
void app_main(void) {
    const char *prompt="HELLO";int64_t start=esp_timer_get_time(),loaded,initialized,done;
    size_t before=heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    if(zinn_model_open(&model,model_start,(size_t)(model_end-model_start))!=ZINN_OK) {puts("Invalid model");return;}
    loaded=esp_timer_get_time();
    if(dd_chat_init(&chat,&model,workspace,sizeof(workspace))!=DD_CHAT_OK) {puts("Init failed");return;}
    initialized=esp_timer_get_time();
    printf("Prompt: %s\n",prompt);
    dd_chat_status result=dd_chat_generate(&chat,prompt,strlen(prompt),64,emit,NULL);
    done=esp_timer_get_time();
    printf("\nstatus=%d load_us=%" PRId64 " init_bos_us=%" PRId64 " input_and_generation_us=%" PRId64 " free_internal_before=%u after=%u\n",
        result,loaded-start,initialized-loaded,done-initialized,(unsigned)before,(unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    /* No background inference. Return to the application's idle/sleep policy.
       This standalone example never changes the Mo-Bus firmware. */
}
