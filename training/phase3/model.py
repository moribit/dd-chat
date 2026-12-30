"""FP32 conditional research models. ContextGRU is not a Zinn inference backend."""
import torch
from torch import nn
from training.tokenizer import VOCAB
from training.architectures.recurrent import LanguageModel


class ContextGRU(nn.Module):
    """Separate GRU encoder/decoder with a constant prompt vector per character."""
    def __init__(self, hidden):
        super().__init__()
        self.encoder=nn.GRU(VOCAB,hidden,batch_first=True)
        self.decoder=nn.GRU(VOCAB+hidden,hidden,batch_first=True)
        self.head=nn.Linear(hidden,VOCAB)
        self.hidden=hidden

    def encode(self,prefix,lengths):
        output,_=self.encoder(torch.nn.functional.one_hot(prefix,VOCAB).float())
        return output[torch.arange(len(prefix)),lengths-1]

    def decode(self,tokens,context,state=None):
        x=torch.nn.functional.one_hot(tokens,VOCAB).float()
        x=torch.cat([x,context[:,None,:].expand(-1,x.shape[1],-1)],dim=-1)
        output,state=self.decoder(x,context.unsqueeze(0) if state is None else state)
        return self.head(output),state


def create(config,pretrained=None):
    if config["architecture"] not in ("gru","context_gru"):
        raise ValueError("Phase3 supports only gru/context_gru")
    if config.get("embedding",0):
        raise ValueError("Phase3 warm starts require one-hot input")
    if config["architecture"]=="context_gru":
        model=ContextGRU(config["hidden"])
        if pretrained is not None:
            original=pretrained["state"]
            with torch.no_grad():
                for name in ("weight_ih_l0","weight_hh_l0","bias_ih_l0","bias_hh_l0"):
                    getattr(model.encoder,name).copy_(original["rnn."+name])
                    if name=="weight_ih_l0":
                        model.decoder.weight_ih_l0.zero_()
                        model.decoder.weight_ih_l0[:,:VOCAB].copy_(original["rnn."+name])
                    else:
                        getattr(model.decoder,name).copy_(original["rnn."+name])
                model.head.load_state_dict({k.removeprefix("head."):v for k,v in original.items() if k.startswith("head.")})
    else:
        model=LanguageModel(config["hidden"])
        if pretrained is not None:model.load_state_dict(pretrained["state"])
    return model


def encode(model,prefix,lengths):
    if isinstance(model,ContextGRU):return model.encode(prefix,lengths)
    output,_=model.rnn(torch.nn.functional.one_hot(prefix,VOCAB).float())
    return output[torch.arange(len(prefix)),lengths-1]


def decode(model,tokens,context,state=None):
    if isinstance(model,ContextGRU):return model.decode(tokens,context,state)
    output,state=model.rnn(torch.nn.functional.one_hot(tokens,VOCAB).float(),context.unsqueeze(0) if state is None else state)
    return model.head(output),state
