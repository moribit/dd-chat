#include "dd_chat.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static uint8_t bytes[512*1024];
static unsigned count;
static int emit(char c,void *p) { (void)c;(void)p;count++;return 0; }
static int cancel(char c,void *p) { (void)c;(void)p;count++;return 1; }
int main(int argc,char **argv) {
    FILE *f;size_t n;zinn_model_t m;dd_chat_t chat;int16_t ws[512];char long_input[129];dd_chat_status status;
    if(argc!=2)return 2;
    f=fopen(argv[1],"rb");assert(f);n=fread(bytes,1,sizeof(bytes),f);fclose(f);
    assert(zinn_model_open(&m,bytes,n)==ZINN_OK);assert(dd_chat_init(&chat,&m,ws,sizeof(ws))==DD_CHAT_OK);
    assert(dd_chat_generate(&chat," ",1,64,emit,NULL)==DD_CHAT_BAD_INPUT);
    memset(long_input,'A',sizeof(long_input));assert(dd_chat_generate(&chat,long_input,sizeof(long_input),64,emit,NULL)==DD_CHAT_BAD_INPUT);
    status=dd_chat_generate(&chat,"HELLO",5,1,emit,NULL);assert(count<=1);assert(status==DD_CHAT_OK||status==DD_CHAT_LENGTH_LIMIT);
    assert(dd_chat_reset(&chat)==DD_CHAT_OK);count=0;
    status=dd_chat_generate(&chat,"HELLO",5,64,cancel,NULL);assert(status==DD_CHAT_INTERRUPTED);assert(count==1);
    return 0;
}
