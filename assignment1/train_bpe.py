from .pretokenization import count_pretokens_in_file
from collections import Counter, defaultdict



def merge_word(word, a, b, new_id) -> list[int]:
    res = []
    i = 0
    n = len(word)
    while i < n:
        if i + 1 < n and word[i] == a and word[i + 1] == b:
            res.append(new_id)
            i += 2
        else:
            res.append(word[i])
            i += 1
    return res


def build_pair_index(words):
    map = defaultdict(set)
    for i, word in enumerate(words):
        for pair in zip(word, word[1:]):
            map[pair].add(i)
    return map


def train_bpe(file_path, vocab_size, special_tokens):
    """
    Return:
        vocab_dict
        merged_list
    """
    vocab = {i: bytes([i]) for i in range(256)}  # {token_id: bytes}
    for tok in special_tokens:
        vocab[len(vocab)] = tok.encode("utf-8")
    
    steps = vocab_size - len(vocab)

    counter = count_pretokens_in_file(file_path, special_tokens)
    words = [list(tok) for tok in counter]  # [[111, 122, 133], [151, 113, 129]]
    freqs = list(counter.values())

    merged_list = []

    # optimization_1: 建立pair索引表提供快速查询通道
    pair_index = build_pair_index(words)
    
    pair_counts = Counter()
    for w, f in zip(words, freqs):
        for pair in zip(w, w[1:]):
            pair_counts[pair] += f
    
    for _ in range(steps):
        if not pair_counts:  # left only one token
            break
        
        res = max(pair_counts, key=lambda x: (pair_counts[x], vocab[x[0]], vocab[x[1]]))
        a, b = res
        new_id = len(vocab)
        vocab[new_id] = vocab[a] + vocab[b]
        merged_list.append((vocab[a], vocab[b]))


        for i in list(pair_index[(a, b)]):
            word = words[i]
            new_word = merge_word(word, a, b, new_id)

            # 更新频率表，因为mege改变了pair
            words[i] = new_word
            f = freqs[i]
            for pair in zip(word, word[1:]):
                pair_counts[pair] -= f
                if pair_counts[pair] == 0:  
                    del pair_counts[pair]
            for pair in zip(new_word, new_word[1:]):
                pair_counts[pair] += f

            # 更新pair对同时删除旧的pair对
            old_pairs = set(zip(word, word[1:]))
            new_pairs = set(zip(new_word, new_word[1:]))
            for pair in old_pairs - new_pairs:      
                pair_index[pair].discard(i)
            for pair in new_pairs - old_pairs:      
                pair_index[pair].add(i)

    return vocab, merged_list            