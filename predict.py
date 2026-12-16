from math import isfinite

def predict_time(input_len, output_len, pp_tps, tg_tps):
    """返回秒。数据不可用时返回 None，让调用方跳过该行。"""
    try:
        p,g,pp,tg = map(float,(input_len,output_len,pp_tps,tg_tps))
    except (ValueError,TypeError,OverflowError):
        return None
    if not all(map(isfinite,(p,g,pp,tg))):
        return None
    if p < 0 or g < 0 or p+g <= 0 or pp <= 0 or tg <= 0:
        return None
    total = p/pp + g/tg
    return total if isfinite(total) else None
