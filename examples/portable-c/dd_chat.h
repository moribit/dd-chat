/* dd-chat language-specific wrapper; MIT. Inference lives in Zinn. */
#ifndef DD_CHAT_H
#define DD_CHAT_H
#include "zinn_recurrent.h"
#define DD_CHAT_VOCAB 49
#define DD_CHAT_MAX_INPUT 128
typedef struct { zinn_context_t inference; int32_t logits[DD_CHAT_VOCAB]; unsigned turns; } dd_chat_t;
typedef enum { DD_CHAT_OK=0, DD_CHAT_BAD_INPUT, DD_CHAT_MODEL_ERROR, DD_CHAT_INTERRUPTED, DD_CHAT_LENGTH_LIMIT } dd_chat_status;
/* Callback returns nonzero to cancel; called after each displayed character. */
typedef int (*dd_chat_emit)(char character,void *user);
dd_chat_status dd_chat_init(dd_chat_t *,const zinn_model_t *,int16_t *,size_t);
dd_chat_status dd_chat_reset(dd_chat_t *);
/* Greedy generation, byte-oriented ASCII input; non-ASCII bytes map to UNK.
   Host Zig/Python tokenizer maps Unicode scalars instead. Use ASCII for parity. */
dd_chat_status dd_chat_generate(dd_chat_t *,const char *,size_t,size_t,dd_chat_emit,void *);
#endif
