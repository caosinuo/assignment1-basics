from .pretokenization import pretokenization
from collections import Counter
from pathlib import Path
from .byte_pairs import byte_pairs_initialize, update_pair_counts, select_pair, merge_pair, merge_sequence
from .pretokenization_example import find_chunk_boundaries
from multiprocessing import Pool

def process_single(input_path:str, start:int, end:int, special_tokens_list:list[str]):      #multiprocessing的单次process
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")                    #打开文件后根据end和start切出一段文本
        Counters = pretokenization(chunk, special_tokens_list)                          #每段文本经过预分词后的Counter
        sub_counter:Counter[tuple[bytes, bytes]] = Counter()         #子Counter，该函数返回该Counter用于更新总Counter
        for key in Counters:                                                    #该循环用于把pre-token拆成单字节，确保了初次合并时两个token都在默认的0-255的词表中，不会将一串陌生的bytes作为token合并
            count = Counters[key]
            tmp:list[bytes, ...] = []
            for i in range(len(key)):                                           #对每个预分词后的pre-token，一次性切成一个个单字节，加入tmp的list后转换成tuple的格式，从而可以存入子Counter
                tmp.append(key[i:i+1])
            tuple_tmp:tuple[bytes, ...]=tuple(tmp)
            sub_counter[tuple_tmp] = sub_counter.get(tuple_tmp, 0) + count
    return sub_counter

def train_bpe(input_path:str,special_tokens_list:list[str], vocab_size):
    if vocab_size<(256+len(special_tokens_list)):                               #输入的vocab_size过小的处理
        print("词表边界过小，请调大vocab_size")
        raise ValueError
    complete_Counter:Counter[tuple[bytes, ...]] = Counter()      #预分词的返回结果是Counter[bytes]，但byte_pairs_initialize需要tuple的输入，因此要先把每段bytes拆成单字节token，并按顺序放入元组中
    vocab:dict[int,bytes] = {}
    for i in range(256):
        vocab[i] = bytes([i])
    merges:list[tuple[bytes, bytes]] = []   
    pair_counts:dict[tuple[bytes,bytes], int] = {}                           #相邻token频次表的初始化
    for special_tokens in special_tokens_list:
        i = 0
        while i in vocab:
            i += 1
        vocab[i] = special_tokens.encode("utf-8")                      #special tokens加入词表做初始化
    with open(input_path, "rb") as f:
        num_processes = 4                                                           #4份并行
        sub_Counter:Counter[tuple[bytes, ...]] = Counter()
        with Pool(num_processes) as p:                                                   #创建了一个有四个工作进程的进程池p
            boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")       #先找到边界，每组的四个参数作为一个元组传入list里，该list传入starmap的参数列表
            final_list = []
            for start, end in zip(boundaries[:-1], boundaries[1:]):     #找到每组的start和end，并在循环内append到final_list，准备作为参数传给starmap
                final_list.append((input_path, start, end, special_tokens_list))
            for sub_Counter in p.starmap(process_single, final_list):                    #用每一个进程得到的子Counter，遍历更新总Counter
                complete_Counter.update(sub_Counter)                                    #得到所有并行预分词合并后的Counter
    sequence2number:dict[tuple[bytes, ...], int] = {}
    num = 1
    for sq in complete_Counter:
        sequence2number[sq] = num
        num+=1
    index:dict[tuple[bytes, bytes], set[int, ...]] = {}
    number2sequence = {value:key for key, value in sequence2number.items()}
    pair_counts, index = byte_pairs_initialize(complete_Counter, sequence2number, index)                               #用预分词后的Counter做初始化，得到相邻token频次表  

    while(len(vocab) < vocab_size):
        max_pair = select_pair(pair_counts)
        selected_Counter:list[tuple[bytes, ...]] = []               #用来存包含max_pair的序列，只跑这些序列来优化merge
        if max_pair is None:                            #找不到下一对token，停止训练
            break
        for i in index[max_pair]:
            selected_Counter.append(number2sequence[i])
        vocab, merges = merge_pair(max_pair, vocab, merges)     #登记新的token
        for old_sequence in selected_Counter:                #接下来需要做pair_counts的更新，该循环遍历complete_Counter里的旧序列，得到新序列，两个序列会作为参数传入update_pair_counts
            count = complete_Counter[old_sequence]
            merged_sequence_tuple = merge_sequence(old_sequence, max_pair)      #把这一轮选出的一对token在旧序列上并成了一个更长的token
            pair_counts = update_pair_counts(pair_counts, old_sequence, merged_sequence_tuple, count, sequence2number, index)   #更新pair_counts
            number2sequence[sequence2number[merged_sequence_tuple]] = merged_sequence_tuple
            complete_Counter[merged_sequence_tuple] = complete_Counter[old_sequence]        #更新pre-token的频次表，准备进行下一轮的merge
            del complete_Counter[old_sequence]
    return vocab, merges

if __name__ == "__main__":
    print(train_bpe("tests/fixtures/tinystories_sample_5M.txt", ["<|endoftext|>"], 10000))