import pickle
from collections.abc import Iterable, Iterator

from .pretokenization import GPT2_PAT, process_special_pattern
from .train_bpe import merge_word


class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None, cache_size=1 << 14):
        self.vocab = dict(vocab)
        self.id_of = {b: i for i, b in self.vocab.items()}

        self.special_tokens = list(special_tokens or [])
        for tok in self.special_tokens:
            tb = tok.encode("utf-8")
            if tb not in self.id_of:
                new_id = max(self.vocab, default=-1) + 1
                self.vocab[new_id] = tb
                self.id_of[tb] = new_id
        self.special_ids = {t: self.id_of[t.encode("utf-8")] for t in self.special_tokens}

        self.split_pat = process_special_pattern(self.special_tokens, capture=True)
        self.max_special = max((len(t) for t in self.special_tokens), default=0)

        self.byte_id = [self.id_of[bytes([i])] for i in range(256)]

        self.ranks = {}
        for rank, (a, b) in enumerate(merges):
            self.ranks[(self.id_of[a], self.id_of[b])] = (rank, self.id_of[a + b])

        self.cache = {}
        self.cache_size = cache_size

    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)
        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)
        return cls(vocab, merges, special_tokens)

    def _bpe(self, piece: bytes) -> list[int]:
        hit = self.cache.get(piece)
        if hit is not None:
            return hit

        ids = [self.byte_id[b] for b in piece]
        while len(ids) > 1:
            best = None
            for pair in zip(ids, ids[1:]):
                r = self.ranks.get(pair)
                if r is not None and (best is None or r[0] < best[0]):
                    best = (r[0], pair[0], pair[1], r[1])
            if best is None:
                break
            _, a, b, new_id = best
            ids = merge_word(ids, a, b, new_id)

        if len(self.cache) >= self.cache_size:
            self.cache.clear()
        self.cache[piece] = ids
        return ids

    def _encode_plain(self, text: str) -> Iterator[int]:
        for m in GPT2_PAT.finditer(text):
            yield from self._bpe(m.group().encode("utf-8"))

    def _encode_iter(self, text: str) -> Iterator[int]:
        if self.split_pat is None:
            yield from self._encode_plain(text)
            return
        for k, part in enumerate(self.split_pat.split(text)):
            if k % 2 == 1:
                yield self.special_ids[part]
            elif part:
                yield from self._encode_plain(part)

    def encode(self, text: str) -> list[int]:
        return list(self._encode_iter(text))

    LOOKAHEAD = 2

    def _encode_stable(self, buf: str) -> tuple[list[int], int]:
        n = len(buf)

        limit = n
        for p in range(max(0, n - self.max_special + 1), n):
            tail = buf[p:]
            if any(t.startswith(tail) and t != tail for t in self.special_tokens):
                limit = p
                break

        ids = []
        pos = 0
        if self.split_pat is not None:
            for m in self.split_pat.finditer(buf):
                if m.start() >= limit:
                    break
                ids.extend(self._encode_plain(buf[pos:m.start()]))
                if m.start() + self.max_special > n:
                    return ids, m.start()
                ids.append(self.special_ids[m.group()])
                pos = m.end()

        head = buf[:limit]
        safe_end = len(head) - self.LOOKAHEAD
        for m in GPT2_PAT.finditer(head, pos):
            if m.end() > safe_end:
                break
            ids.extend(self._bpe(m.group().encode("utf-8")))
            pos = m.end()
        return ids, pos

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        buf = ""
        for chunk in iterable:
            buf += chunk
            ids, cut = self._encode_stable(buf)
            yield from ids
            buf = buf[cut:]
        if buf:
            yield from self._encode_iter(buf)

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")


def save_vocab_merges(vocab, merges, vocab_path, merges_path):
    with open(vocab_path, "wb") as f:
        pickle.dump(vocab, f)
    with open(merges_path, "wb") as f:
        pickle.dump(merges, f)
