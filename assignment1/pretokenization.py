import regex as re

from collections import Counter


GPT2_PAT = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

def process_special_pattern(special_tokens):
    """构建切分对话结构和控制指令的特殊词元"""
    if not special_tokens:
        return None
    
    tok_set = set(special_tokens)
    tok_arr = sorted(tok_set, key=len, reverse=True)
    
    # e.g. <|endoftext|> │ <\\|endoftext\\|>
    escaped = [re.escape(t) for t in tok_arr]
    return re.compile("|".join(escaped))


def count_pretokens(text, special_tokens) -> Counter[bytes]:
    pat = process_special_pattern(special_tokens)
    segments = [text] if pat is None else pat.split(text)

    counter = Counter()
    for seg in segments:
        for tok in GPT2_PAT.finditer(seg):
            counter[tok.group().encode("utf-8")] += 1
    return counter


def count_pretokens_in_file(path, special_tokens) -> Counter[bytes]:
    with open(path, "rb") as f:
        text = f.read().decode("utf-8")
    return count_pretokens(text, special_tokens)