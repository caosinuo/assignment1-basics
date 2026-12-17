from collections import Counter

def byte_pairs_initialize(complete_counter:Counter[tuple[bytes, ...]], sequence2number:dict[tuple[bytes, ...], int], index:dict[tuple[bytes, bytes], set[int]]):     #统计相邻的token出现的频次
    pair_counts:Counter[tuple[bytes, bytes]] = Counter()     #新的元组的字典，每个元组对应一个token对
    for key in complete_counter:                                 #遍历每一个token序列
        count = complete_counter[key]
        for i in range(len(key)-1):                     #对每个相邻token对，依次进行统计，出现的组合就给对应组合的counter加一次count
            left = key[i]                       
            right = key[i+1]
            recent:tuple=(left,right)
            if recent not in index:
                index[recent] = set()
            index[recent].add(sequence2number[key])
            pair_counts[recent] = pair_counts.get(recent, 0) + count
    return pair_counts, index

def update_pair_counts(pair_counts:Counter[tuple[bytes, bytes]], old_sequence, merged_sequence_tuple, count, sequence2number, index):       #每次merge后通过比较增减量来更新pair_counts
    if old_sequence != merged_sequence_tuple:
        old, index = byte_pairs_initialize({old_sequence:count}, sequence2number, index)
        sequence2number[merged_sequence_tuple] = sequence2number[old_sequence]                  #合并后的序列应当覆盖原序列，先创建合并后序列的编号并赋值
        new, index = byte_pairs_initialize({merged_sequence_tuple:count}, sequence2number, index)       #更新了index，加入了merged的pair的键值对，编号
        for pair in old.keys()-new.keys():
            index[pair].discard(sequence2number[old_sequence])              #index里去除旧序列的pair
        del sequence2number[old_sequence]
        pair_counts.subtract(old)                                           #用旧的贡献去更新pair_counts
        pair_counts.update(new)                                             #用新的贡献去更新pair_counts
    return pair_counts

def select_pair(new:dict[tuple[bytes, bytes],int]):                          #从所有相邻的token组合中选出频率最高的一组
    if not new:
        return None
    max_pair, number= max(new.items(),key=lambda item:(item[1],item[0]))     #优先考虑数量，再考虑key
    if number<=0:
        return None
    return max_pair

def merge_pair(max_pair:tuple[bytes, bytes], vocab, merges):               #把频率最高的max_pair在词表中更新
    i=0
    while i in vocab:                               #找下一个未被使用的词表编号
        i = i+1                                     
    vocab[i] = max_pair[0]+max_pair[1]              #合并两个token并存入新的一位中
    merges.append(max_pair)                         #更新merges
    return vocab, merges

def merge_sequence(input:tuple[bytes, ...], max_pair:tuple[bytes, bytes]):      #输入旧的token序列，输出合并max_pair后的token序列
    output:list[bytes, ...]=[]
    if not input or not max_pair:                   #若没有maxpair或input则返回空序列
        return ()
    i=0
    while i < len(input):
        if i==len(input)-1:                     #最后一个token，直接并入结果
            output.append(input[i])
            break
        else:
            left = input[i]
            right = input[i+1]
            if (left, right)==max_pair:         #如果i和i+1组成了max_pair，则将组合后的token加入新的序列中，并跳过右侧token
                output.append(left+right)
                i = i+1
            else:                               #如果没有，就将left加入序列
                output.append(left)
            i=i+1
    return tuple(output)

# if __name__ == "__main__":
    # counter=train_bpe()
    # b=byte_pairs(counter)
    # print(b)
    # s=select_pair(b)
    # print(s)
    # # m=merge_pair(s, vocab, merges)
    # # print(m)
    # ms=merge_sequence((b'a', b'a', b'a'), (b'a', b'a'))
    # print(ms)