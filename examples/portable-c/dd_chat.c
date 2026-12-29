#include "dd_chat.h"
#include <string.h>
static const char letters[]="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,?!'";
static int step(dd_chat_t *chat,unsigned token) { return zinn_step(&chat->inference,token,chat->logits,DD_CHAT_VOCAB)==ZINN_OK; }
dd_chat_status dd_chat_reset(dd_chat_t *chat) {
    if(!chat) return DD_CHAT_MODEL_ERROR;
    zinn_context_reset(&chat->inference);chat->turns=0;return step(chat,1)?DD_CHAT_OK:DD_CHAT_MODEL_ERROR;
}
dd_chat_status dd_chat_init(dd_chat_t *chat,const zinn_model_t *model,int16_t *workspace,size_t size) {
    if(!chat||!model||model->vocab!=DD_CHAT_VOCAB||zinn_context_init(&chat->inference,model,workspace,size)!=ZINN_OK) return DD_CHAT_MODEL_ERROR;
    return dd_chat_reset(chat);
}
dd_chat_status dd_chat_generate(dd_chat_t *chat,const char *input,size_t size,size_t max_length,dd_chat_emit emit,void *user) {
    uint8_t ids[DD_CHAT_MAX_INPUT];size_t n=0,i,j;int pending=0;
    if(!chat||!input||!emit||!max_length||max_length>1024) return DD_CHAT_BAD_INPUT;
    for(i=0;i<size;i++) {
        unsigned char c=(unsigned char)input[i];const char *found;
        if(c==' '||c=='\t'||c=='\r'||c=='\n') { if(n) pending=1;continue; }
        if(pending) { if(n==DD_CHAT_MAX_INPUT) return DD_CHAT_BAD_INPUT;ids[n++]=43;pending=0; }
        if(n==DD_CHAT_MAX_INPUT) return DD_CHAT_BAD_INPUT;
        if(c>='a'&&c<='z') c=(unsigned char)(c-32);
        found=c?strchr(letters,(int)c):NULL;ids[n++]=(uint8_t)(found?7+(found-letters):3);
    }
    if(!n) return DD_CHAT_BAD_INPUT;
    if(chat->turns>=8 && dd_chat_reset(chat)!=DD_CHAT_OK) return DD_CHAT_MODEL_ERROR;
    if(!step(chat,4)) return DD_CHAT_MODEL_ERROR;
    for(i=0;i<n;i++) if(!step(chat,ids[i])) return DD_CHAT_MODEL_ERROR;
    if(!step(chat,6)||!step(chat,5)) return DD_CHAT_MODEL_ERROR;
    chat->turns++;
    for(i=0;i<max_length;i++) {
        size_t best=2;
        for(j=6;j<DD_CHAT_VOCAB;j++) if(chat->logits[j]>chat->logits[best]) best=j;
        if(best==2||best==6) return step(chat,6)?DD_CHAT_OK:DD_CHAT_MODEL_ERROR;
        if(!step(chat,(unsigned)best)) return DD_CHAT_MODEL_ERROR;
        if(emit(letters[best-7],user)) { (void)step(chat,6);return DD_CHAT_INTERRUPTED; }
    }
    return step(chat,6)?DD_CHAT_LENGTH_LIMIT:DD_CHAT_MODEL_ERROR;
}
