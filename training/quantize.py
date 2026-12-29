"""Host-only symmetric row INT8 PTQ to Q20 scales, Q12 biases."""
import numpy as np

def round_away(x): return np.sign(x)*np.floor(np.abs(x)+.5)
def quantize(weight,bias):
    w=weight.detach().cpu().numpy().astype(np.float64)
    b=bias.detach().cpu().numpy().astype(np.float64)
    scale=np.maximum(np.max(np.abs(w),axis=1)/127,1/(1<<20))
    s=round_away(scale*(1<<20)).astype(np.int64)
    if np.any(s<=0) or np.any(s>1<<20): raise ValueError("scale outside Zinn profile")
    q=np.clip(round_away(w/(s[:,None]/(1<<20))),-127,127).astype(np.int8)
    bi=round_away(b*4096).astype(np.int64)
    if np.any(np.abs(bi)>1<<24): raise ValueError("bias outside Zinn profile")
    return q,s,bi
