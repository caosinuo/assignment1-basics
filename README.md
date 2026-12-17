# CS336 Assignment 1 · 从字节到语言模型

[实验报告 PDF](writeup.pdf) · [Markdown 正文](writeup.md) · [38 题索引](QUESTIONS.md) · [英文讲义](cs336_assignment1_basics.pdf)

按 Spring 2026 v26.0.3 讲义实现字节级 BPE、Transformer 语言模型、AdamW 及训练与生成流程。[实验汇总](records/experiments.csv)覆盖 18 组运行。TinyStories 的最低验证损失为 **1.3368**，OpenWebText 对照组为 **4.0079**。第 7.5 节记录了 CPU 上的权重共享实验，未参加 B200 限时排行榜。

仓库包含两套分词器、实验配置、训练曲线和生成样本。下载 [交互式学习曲线](records/学习曲线.html) 后可用浏览器离线查看。原始语料和训练后的语言模型权重另存，`tests/fixtures/ts_tests/model.pt` 是讲义自带的测试样例。

## 代码变更清单

与课程原版 [`a158843`](https://github.com/stanford-cs336/assignment1-basics/commit/a158843b20107949f1a8d7df1b05cd33b9166712) 相比，新增 30 个 Python 文件，修改 2 个。下表中的路径均从仓库根目录开始。原有测试用例和测试数据保持不变。

| 变更 | 模块 | 代码文件 | 用途 |
| --- | --- | --- | --- |
| 新增 | BPE 训练与编码 | [`cs336_basics/bpe.py`](cs336_basics/bpe.py)<br>[`cs336_basics/byte_pairs.py`](cs336_basics/byte_pairs.py)<br>[`cs336_basics/pretokenization.py`](cs336_basics/pretokenization.py)<br>[`cs336_basics/tain_tinystories.py`](cs336_basics/tain_tinystories.py)<br>[`cs336_basics/tokenizer.py`](cs336_basics/tokenizer.py)<br>[`cs336_basics/encode_dataset.py`](cs336_basics/encode_dataset.py) | 切分语料、统计并合并字节对，训练词表，支持流式编解码和数据集编码。 |
| 新增 | Transformer | [`cs336_basics/linear.py`](cs336_basics/linear.py)<br>[`cs336_basics/embedding.py`](cs336_basics/embedding.py)<br>[`cs336_basics/rmsnorm.py`](cs336_basics/rmsnorm.py)<br>[`cs336_basics/feedforward.py`](cs336_basics/feedforward.py)<br>[`cs336_basics/rope.py`](cs336_basics/rope.py)<br>[`cs336_basics/attention.py`](cs336_basics/attention.py)<br>[`cs336_basics/transformer.py`](cs336_basics/transformer.py) | 实现线性层、嵌入、归一化、前馈网络、旋转位置编码、因果多头注意力和语言模型。 |
| 新增 | 优化与训练 | [`cs336_basics/loss.py`](cs336_basics/loss.py)<br>[`cs336_basics/optimizer.py`](cs336_basics/optimizer.py)<br>[`cs336_basics/data.py`](cs336_basics/data.py)<br>[`cs336_basics/checkpoint.py`](cs336_basics/checkpoint.py)<br>[`cs336_basics/train.py`](cs336_basics/train.py) | 实现交叉熵、AdamW、学习率调度、梯度裁剪、数据抽样、存档和断点续训。 |
| 新增 | 生成与实验 | [`cs336_basics/generate.py`](cs336_basics/generate.py)<br>[`cs336_basics/sample_owt.py`](cs336_basics/sample_owt.py)<br>[`cs336_basics/pack_owt.py`](cs336_basics/pack_owt.py)<br>[`cs336_basics/capacity.py`](cs336_basics/capacity.py)<br>[`cs336_basics/experiments.py`](cs336_basics/experiments.py) | 采样续写，预取 OpenWebText 窗口，探测批量上限，运行参数对照与消融实验。 |
| 新增 | 实验工具 | [`export_bpe.py`](export_bpe.py)<br>[`plot_run.py`](plot_run.py)<br>[`check_records.py`](check_records.py) | 导出分词器、绘制学习曲线并复核实验记录。 |
| 新增 | 权重共享探索 | [`tinystories_tying.py`](tinystories_tying.py)<br>[`evaluate_tying.py`](evaluate_tying.py)<br>[`pilot7.py`](pilot7.py) | 比较共享与独立权重，在额外验证窗口上复测，并在 OpenWebText 小模型上重复对照。 |
| 新增 | 附加测试 | [`tests/test_tokenizer_encode.py`](tests/test_tokenizer_encode.py) | 检查连续两次合并能否得到预期 token ID。 |
| 修改 | 预分词示例 | [`cs336_basics/pretokenization_example.py`](cs336_basics/pretokenization_example.py) | 将示例放在主程序入口下，导入分块函数时不会执行文件读取。 |
| 修改 | 测试接口 | [`tests/adapters.py`](tests/adapters.py) | 把原版的分词、模型、优化器、数据和存档接口接到对应实现。 |

## 不用 GPU 即可核查

在仓库根目录执行以下命令。已有项目虚拟环境时，可以直接用该环境的 Python 跳过环境安装。

```bash
uv sync --frozen
.venv/bin/python -B -m pytest -q -rs --tb=short -p no:cacheprovider -o log_cli=false --timeout 15 tests
.venv/bin/python -B check_records.py
```

首次运行部分 tiktoken 对照测试会用到缓存或网络。核查时使用 Python 3.13、PyTorch 2.11.0，macOS 上原仓库测试 46 项通过，2 项依赖 Linux 资源限制的内存测试跳过。额外的 `tests/test_tokenizer_encode.py` 是一项自测，单独计入总数。详细结果见 [test_results.xml](test_results.xml)。

`check_records.py` 从两种磁盘格式分别加载两套词表，检查词表、合并顺序和往返编码。随后复算第 3、4 章的关键数值与四组 SGD 轨迹，并逐组比对 18 份汇总与末次验证记录。最后核对两种语料的权重共享实验，包括 TinyStories 的 9 次训练和 180 个验证点。全部在 CPU 上执行，无需原始数据。

## 资料位置

| 内容 | 位置 |
| --- | --- |
| 两种 BPE 训练产物 | `tinystories-bpe.txt`、`owt-bpe.txt` 以及 `vocab/` 中的 JSON 和合并文件 |
| BPE 资源记录和独立性能分析 | `records/bpe-profile.json` |
| 压缩率、编码速度和四个二进制文件统计 | `records/ten-docs.json`、`records/throughput.json`、`records/*-verification.json` |
| 理论计算与 SGD 对照 | `records/transformer.csv`、`records/adamw.json`、`records/sgd.csv` |
| 第 7 章训练记录 | `records/configs/`、`records/experiments.csv`、`records/curves.csv` 和 `records/validation.csv` |
| 交互式图表与原文样本 | [学习曲线](records/学习曲线.html)、[采样文本、ID 及参数](records/examples/) |
| 模型存档哈希及大小 | `records/checkpoint-index.csv` |
| TinyStories 权重共享、额外验证和采样信息 | [9 次运行](records/tinystories-tying/runs.csv)、[指标](records/tinystories-tying/metrics.csv)、[复查](records/tinystories-tying/recheck.csv)、[采样](records/tinystories-tying/sampling.json) |
| OWT 权重共享与独立权重的验证记录 | `records/pilot-repeats.csv`，其中种子 42 复用原记录 |
| 第 7.4 节 4090 运行的前 45 分钟 | `records/owt-4090-under45.csv` 只用作参考 |

`elapsed_s` 为累计训练时长，包含阶段内前面的验证和保存耗时。`wall_s` 从这次进程进入 train() 起计。恢复训练时 wall_s 重新开始计时。`lr_001` 的早期基线跨设备续训，只记录了累计耗时。`peak_mib` 是运行日志中的峰值分配量。

## 使用已有模型推理

以下两条命令适用于另存的模型备份。请先用环境变量 `results` 指向包含 `lr_003/` 和 `owt/` 的实验目录。每个权重与训练时的 `config.json` 文件应放在一起。无需模型也可以直接阅读 `records/examples/` 下的完整生成文本和采样记录。

```bash
source .venv/bin/activate
python -B -m cs336_basics.generate \
  --checkpoint "$results/lr_003/part-1797305494946452870/step_020000.pt" \
  --bpe tinystories-bpe.txt --device cpu --seed 42 \
  --prompt "Once upon a time, there was a little girl named Lily" \
  --temperature 0.8 --top-p 0.9 --max-new-tokens 256

python -B -m cs336_basics.generate \
  --checkpoint "$results/owt/part-1797316176049917614/step_020000.pt" \
  --bpe owt-bpe.txt --device cpu --seed 42 \
  --prompt "In a new study, researchers found that" \
  --temperature 0.8 --top-p 0.9 --max-new-tokens 256
```

这两条命令对应第 18 和第 19 页。TinyStories 验证损失最低的存档在 `batch_128/part-1797336059155093983/step_010000.pt`。复核第 18 页时使用 `lr_003`。CPU 上已单独测试将连续 6 步和第 3 步中断后恢复两种结果逐项比较，模型、优化器、步数和随机状态完全相同。

## 重新生成数据与训练

仅核查现有结果可以跳过本节。以下命令从本目录运行，假定 Python 环境已经激活。把 `TinyStoriesV2-GPT4-train.txt`、`TinyStoriesV2-GPT4-valid.txt`、`owt_train.txt`、`owt_valid.txt` 放入 `data/`。如果已有编码数据，可直接使用相应目录。

```bash
python -B -m cs336_basics.encode_dataset --tinystories-bpe tinystories-bpe.txt --owt-bpe owt-bpe.txt
(cd data/encoded && shasum -a 256 -c ../../corpora.sha256)
```

如需重训 BPE，下列命令将结果写入新目录。OpenWebText 的历史训练使用约 65.71 GiB 内存，应选择足够大的 CPU 节点。

```bash
out=$(mktemp -d ./bpe-run.XXXXXX)
python -B -c 'from cs336_basics.bpe import train_bpe; print(train_bpe("data/TinyStoriesV2-GPT4-train.txt", ["<|endoftext|>"], 10000))' > "$out/tiny.txt"
python -B -c 'from cs336_basics.bpe import train_bpe; print(train_bpe("data/owt_train.txt", ["<|endoftext|>"], 32000))' > "$out/owt.txt"
python -B export_bpe.py "$out/tiny.txt" 10000 "$out/tiny"
python -B export_bpe.py "$out/owt.txt" 32000 "$out/owt"
```

重跑 TinyStories 的选定基线会使用 GPU，训练会新建目录。若需中途测试恢复，可在首次命令末尾添加 `--stop-at 1000`，再用 `python -m cs336_basics.train --resume 路径/step_001000.pt --device cuda` 继续。

```bash
python -B -u -m cs336_basics.train --device cuda \
  --train-data data/encoded/tinystories_train.bin --val-data data/encoded/tinystories_valid.bin \
  --batch-size 64 --micro-batch-size 64 --steps 20000 --max-lr 0.003 \
  --min-lr 0.0001 --warmup-steps 1000 --cosine-steps 20000 \
  --log-every 10 --eval-every 200 --save-every 6667 --seed 42
```

第 7.1–7.4 节的整组复测使用固定的 `baseline.csv`。第一条命令从已编码的 OWT 文件生成一次预取窗口，需保留同目录的编码日志。第二条命令会实际运行多组 GPU 训练，存档会占用数十 GB。现有 18 组的结果均已归档。

```bash
python -B -m cs336_basics.pack_owt
python -B -m cs336_basics.experiments run --data data/encoded --out results
```

## 7.5 在 TinyStories 上比较权重共享

依照中文版讲义第 39 页的建议，实验目标为比较结构修改后的验证损失。9 次训练都使用 CPU，每次固定 1,000 步，每步 512 个目标词元。训练期验证每 50 步进行一次，每次评估固定的 5,120 个目标词元。

| 组别 | 参数初始化 | 更新方式 |
| --- | --- | --- |
| original | 原模型的两套初始化规则 | 输入和输出分别更新 |
| matched | 复制同一份截断正态样本 | 两个独立参数分别更新 |
| tied | 使用与 matched 完全相同的初值 | 两处引用同一个参数，共同更新 |

复现时，先准备 `data/encoded/tinystories_train.bin` 和 `data/encoded/tinystories_valid.bin`。也可将以下命令中的 `data/encoded` 换成原编码目录。核查已保存的结果只需 `python -B check_records.py`。重新训练使用空闲的新输出路径。

```bash
python -B -u tinystories_tying.py --data data/encoded --dest tinystories-tying
python -B evaluate_tying.py --data data/encoded --runs tinystories-tying
```

第一条会对 42、43、44 三个初始种子轮换三个条件的先后次序。每个种子下主干张量相同，匹配组与共享组的全部初始张量具有相同的 SHA-256。固定训练和验证窗口的采样种子为 42 和 43，所有运行共用相同的抽样内容。

第二条核对 9 个最终存档的哈希与原验证损失，再从验证集用种子 2026 抽取 256 个不重叠的窗口，排除与原验证窗口重叠的片段。每个窗口读入 129 个 ID，构造 128 个预测目标。额外窗口不用于选取存档。原运行的指标已合并到 `records/tinystories-tying/metrics.csv`，原训练日志按每个运行单独写入 `metrics.jsonl`。

`runs.csv` 里的 `wall_s` 计到最后一次验证结束，`total_s` 包含最终写盘，均不包含预取窗口。结构比较使用成对差值，先用原始精度计算再舍入。`recheck.csv` 中的 `extra_loss` 是 32,768 个额外目标上的复查结果。输入数据相同，多个种子评估的是初值敏感性。

## 7.5 补充实验与范围

补充的 OpenWebText 小模型对照可以用下方命令复现。把两处 43 改为 42 或 44 可复现其他种子。输出目录须为新目录。

```bash
python -B pilot7.py --data data/encoded --init-seed 43 --dest pilot-43
```

两种 CPU 小模型对照均未参加排行榜。第 7.4 节的 RTX 4090 记录属于原版 OWT 实验。`train.py` 仍保留 `--variant tied`、`--time-limit` 等参数，`plot_run.py` 可从单次运行目录绘制验证曲线。

## 获取原始语料

仅在需要从文本重新编码时下载。请在仓库根目录执行，使用已有数据时跳过这一步。

``` sh
mkdir -p data
cd data

wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_valid.txt.gz

cd ..
```

## AI 使用说明

分词器（BPE 训练与 Tokenizer）均由本人独立完成；AI 参与了 Transformer 架构部分的部分代码实现，数据分析与报告撰写由 AI 完成并经本人审核。
