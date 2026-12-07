from cs336_basics.tokenizer import Tokenizer

def test_encode_two_merges(vocab={97: b"a", 98: b"b", 99: b"c", 257: b"ab", 258: b"abc"}, merges=[(b"a", b"b"), (b"ab", b"c")]):
    tokenizer = Tokenizer(vocab, merges, special_tokens=[])
    assert tokenizer.encode("abc") == [258]