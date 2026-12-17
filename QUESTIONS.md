# CS336 Assignment 1 逐题核查 · 12 月 17 日

讲义版本为 Spring 2026 v26.0.3，38 题共 109 分。38 题均有对应的核查材料。第 38 题采用低算力实验方案，未参加 B200 限时排行榜。题面分值只用于清点。

可先读[报告](writeup.pdf)，需要修改正文时打开 [Markdown](writeup.md)。[交互曲线](records/学习曲线.html)可离线查看。第 3 章多为实现题，表内的横线表示直接核查实现。[测试接口](tests/adapters.py)与[复测说明](README.md)可在仓库中直接查看。

| 序号 | 题面名称 | 分值 | 英文讲义页 | 报告页 | 实现及证据 |
| ---: | --- | ---: | --- | --- | --- |
| 1 | `unicode1` | 1 | 3–4 | [2](writeup.pdf#page=2) | 正文短答 |
| 2 | `unicode2` | 3 | 4–5 | [2](writeup.pdf#page=2) | 正文短答 |
| 3 | `train_bpe` | 15 | 9 | [3](writeup.pdf#page=3) | [bpe.py](cs336_basics/bpe.py) · [byte_pairs.py](cs336_basics/byte_pairs.py) · [pretokenization.py](cs336_basics/pretokenization.py) |
| 4 | `train_bpe_tinystories` | 2 | 9–10 | [3](writeup.pdf#page=3) | [vocab/tinystories/](vocab/tinystories/) · [bpe-profile.json](records/bpe-profile.json) |
| 5 | `train_bpe_expts_owt` | 2 | 10 | [3](writeup.pdf#page=3) | [vocab/owt/](vocab/owt/) · [bpe-profile.json](records/bpe-profile.json) |
| 6 | `tokenizer` | 15 | 11–12 | [4](writeup.pdf#page=4) | [tokenizer.py](cs336_basics/tokenizer.py) · [export_bpe.py](export_bpe.py) |
| 7 | `tokenizer_experiments` | 4 | 12–13 | [4](writeup.pdf#page=4) | [encode_dataset.py](cs336_basics/encode_dataset.py) · [ten-docs.json](records/ten-docs.json) · [throughput.json](records/throughput.json) |
| 8 | `linear` | 1 | 18 | — | [linear.py](cs336_basics/linear.py) |
| 9 | `embedding` | 1 | 18 | — | [embedding.py](cs336_basics/embedding.py) |
| 10 | `rmsnorm` | 1 | 20 | — | [rmsnorm.py](cs336_basics/rmsnorm.py) |
| 11 | `positionwise_feedforward` | 2 | 22 | — | [feedforward.py](cs336_basics/feedforward.py) |
| 12 | `rope` | 2 | 23 | — | [rope.py](cs336_basics/rope.py) |
| 13 | `softmax` | 1 | 24 | — | [attention.py](cs336_basics/attention.py) |
| 14 | `scaled_dot_product_attention` | 5 | 24 | — | [attention.py](cs336_basics/attention.py) |
| 15 | `multihead_self_attention` | 5 | 25 | — | [attention.py](cs336_basics/attention.py) |
| 16 | `transformer_block` | 3 | 26 | — | [transformer.py](cs336_basics/transformer.py) |
| 17 | `transformer_lm` | 3 | 26–27 | — | [transformer.py](cs336_basics/transformer.py) |
| 18 | `transformer_accounting` | 5 | 27–28 | [5–6](writeup.pdf#page=5) | [transformer.csv](records/transformer.csv) |
| 19 | `cross_entropy` | 1 | 29 | [7](writeup.pdf#page=7) | [loss.py](cs336_basics/loss.py) |
| 20 | `learning_rate_tuning` | 1 | 31 | [7](writeup.pdf#page=7) | [sgd.csv](records/sgd.csv) · [check_records.py](check_records.py) |
| 21 | `adamw` | 2 | 32 | [9](writeup.pdf#page=9) | [optimizer.py](cs336_basics/optimizer.py) |
| 22 | `adamw_accounting` | 2 | 32–33 | [8–9](writeup.pdf#page=8) | [adamw.json](records/adamw.json) |
| 23 | `learning_rate_schedule` | 1 | 33 | [9](writeup.pdf#page=9) | [optimizer.py](cs336_basics/optimizer.py) |
| 24 | `gradient_clipping` | 1 | 34 | [9](writeup.pdf#page=9) | [optimizer.py](cs336_basics/optimizer.py) |
| 25 | `data_loading` | 2 | 34–35 | [10](writeup.pdf#page=10) | [data.py](cs336_basics/data.py) |
| 26 | `checkpointing` | 1 | 36 | [10](writeup.pdf#page=10) | [checkpoint.py](cs336_basics/checkpoint.py) |
| 27 | `training_together` | 4 | 36–37 | [10](writeup.pdf#page=10) | [train.py](cs336_basics/train.py) |
| 28 | `decoding` | 3 | 38 | [10](writeup.pdf#page=10) | [generate.py](cs336_basics/generate.py) |
| 29 | `experiment_log` | 3 | 38–39 | [11](writeup.pdf#page=11) | [experiments.py](cs336_basics/experiments.py) · [学习曲线.html](records/学习曲线.html) · [experiments.csv](records/experiments.csv) · [curves.csv](records/curves.csv) |
| 30 | `learning_rate` | 3 | 40–41 | [12–13](writeup.pdf#page=12) | [validation.csv](records/validation.csv) · [configs](records/configs/) |
| 31 | `batch_size_experiment` | 1 | 41 | [14](writeup.pdf#page=14) | [capacity.json](records/configs/capacity.json) · [validation.csv](records/validation.csv) |
| 32 | `generate` | 1 | 42 | [18](writeup.pdf#page=18) | [lr_003-sample.txt](records/examples/lr_003-sample.txt) · [lr_003-sample.json](records/examples/lr_003-sample.json) |
| 33 | `layer_norm_ablation` | 1 | 42 | [15](writeup.pdf#page=15) | [transformer.py](cs336_basics/transformer.py) · [no_norm_lower_1.json](records/configs/no_norm_lower_1.json) |
| 34 | `pre_norm_ablation` | 1 | 43 | [16](writeup.pdf#page=16) | [transformer.py](cs336_basics/transformer.py) · [post_norm_1.json](records/configs/post_norm_1.json) |
| 35 | `no_pos_emb` | 1 | 43 | [16](writeup.pdf#page=16) | [attention.py](cs336_basics/attention.py) · [nope_1.json](records/configs/nope_1.json) |
| 36 | `swiglu_ablation` | 1 | 43–44 | [16](writeup.pdf#page=16) | [feedforward.py](cs336_basics/feedforward.py) · [silu_1.json](records/configs/silu_1.json) |
| 37 | `main_experiment` | 2 | 45 | [17、19–20](writeup.pdf#page=17) | [owt_1.json](records/configs/owt_1.json) · [owt-sample.txt](records/examples/owt-sample.txt) · [owt-validation.json](records/examples/owt-validation.json) |
| 38 | `leaderboard` | 6 | 45–46 | [21–22](writeup.pdf#page=21) | **低算力实验** · [训练](tinystories_tying.py) · [复查](evaluate_tying.py) · [9 次结果](records/tinystories-tying/runs.csv) · [曲线](records/学习曲线.html#tying) · [pilot7.py](pilot7.py) · [pilot-repeats.csv](records/pilot-repeats.csv) · [train.py](cs336_basics/train.py) · [plot_run.py](plot_run.py) |

## 怎么核对结论

1. 第 3 和第 4 章对前馈宽度的约定不同。报告第 5–6 页取最接近的 64 倍数，第 8–9 页按 8D/3 推导。
2. 第 11 页列出的 18 组包括 1 组复用的基线、3 组短测和 2 组发生发散的实验。原始验证点见 [validation.csv](records/validation.csv)。
3. 第 21–22 页采用中文版讲义第 39 页的低算力建议。三个种子各训练三种配置，另在 256 个窗口上[复查](records/tinystories-tying/recheck.csv)。7.5 节中 6 分的排行榜条件仍是单张 B200、指定 OWT 数据和 45 分钟的时限，低算力实验的计分由实际课程决定。
4. AI 使用说明：分词器（BPE 训练与 Tokenizer）均由本人独立完成；AI 参与了 Transformer 架构部分的部分代码实现，数据分析与报告撰写由 AI 完成并经本人审核。请结合实际授课方要求核对。
