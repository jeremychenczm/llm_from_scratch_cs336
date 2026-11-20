from .pretokenization import count_pretokens_in_file
from collections import Counter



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
    for _ in range(steps):
        pair_counts = Counter()
        for w, f in zip(words, freqs):
            for pair in zip(w, w[1:]):
                pair_counts[pair] += f
        if not pair_counts:  # left only one token
            break
        
        res = max(pair_counts, key=lambda x: (pair_counts[x], vocab[x[0]], vocab[x[1]]))
        a, b = res
        new_id = len(vocab)
        vocab[new_id] = vocab[a] + vocab[b]
        merged_list.append((vocab[a], vocab[b]))

        for i, word in enumerate(words):
            words[i] = merge_word(word, a, b, new_id)

    return vocab, merged_list            