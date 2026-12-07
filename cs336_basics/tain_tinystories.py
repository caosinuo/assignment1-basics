from .bpe import train_bpe

if __name__ == "__main__":
    print(train_bpe("data/TinyStoriesV2-GPT4-train.txt", ["<|endoftext|>"], 10000))