import regex as re

from collections import Counter

import os
from typing import BinaryIO
from multiprocessing import Pool


GPT2_PAT = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

def process_special_pattern(special_tokens, capture=False):
    """构建切分对话结构和控制指令的特殊词元"""
    if not special_tokens:
        return None
    
    tok_set = set(special_tokens)
    tok_arr = sorted(tok_set, key=len, reverse=True)
    
    # e.g. <|endoftext|> │ <\\|endoftext\\|>
    escaped = [re.escape(t) for t in tok_arr]
    body = "|".join(escaped)
    return re.compile("(" + body + ")" if capture else body)


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def count_pretokens(text, special_tokens) -> Counter[bytes]:
    pat = process_special_pattern(special_tokens)
    segments = [text] if pat is None else pat.split(text)

    counter = Counter()
    for seg in segments:
        for tok in GPT2_PAT.finditer(seg):
            counter[tok.group().encode("utf-8")] += 1
    return counter


def _count_chunk(args):
    """在子进程里运行：只读自己负责的那一段，统计完把 Counter 交回去"""
    path, start, end, special_tokens = args
    with open(path, "rb") as f:
        f.seek(start)
        text = f.read(end - start).decode("utf-8")
    return count_pretokens(text, special_tokens)


def count_pretokens_in_file(path, special_tokens, num_processes=None) -> Counter[bytes]:
    if num_processes is None:
        num_processes = os.cpu_count() or 1

    if not special_tokens or num_processes == 1:
        with open(path, "rb") as f:
            text = f.read().decode("utf-8")
        return count_pretokens(text, special_tokens)

    # 在特殊词元前面找切口
    with open(path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, special_tokens[0].encode("utf-8"))

    # 每一段打包成一份任务
    tasks = [(path, start, end, special_tokens)
             for start, end in zip(boundaries[:-1], boundaries[1:])]

    # 同时数：几个子进程各数一段
    with Pool(len(tasks)) as pool:
        parts = pool.map(_count_chunk, tasks)

    # 合：把各段的 Counter 加起来
    total = Counter()
    for part in parts:
        total += part
    return total