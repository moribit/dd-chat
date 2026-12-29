#include "dd_chat.h"
#include <stdio.h>
#include <string.h>
static unsigned char data[512*1024];
static int emit(char c,void *user) { (void)user;putchar(c);return 0; }
int main(int argc,char **argv) {
    FILE *f;size_t size;zinn_model_t model;dd_chat_t chat;int16_t workspace[512];dd_chat_status status;
    if(argc!=3) { fprintf(stderr,"usage: dd-chat-c MODEL PROMPT\n");return 2; }
    f=fopen(argv[1],"rb");if(!f) return 3;size=fread(data,1,sizeof(data),f);fclose(f);
    if(zinn_model_open(&model,data,size)!=ZINN_OK||dd_chat_init(&chat,&model,workspace,sizeof(workspace))!=DD_CHAT_OK) return 4;
    status=dd_chat_generate(&chat,argv[2],strlen(argv[2]),64,emit,NULL);putchar('\n');
    return status==DD_CHAT_OK||status==DD_CHAT_LENGTH_LIMIT?0:5;
}
