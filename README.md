# FinchAI-Rune4

> 4B 参数本地助手 · 256K 上下文 · Apache 2.0
> 底座 [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)，LoRA 微调后完整融合（含视觉塔）

**这个仓库只放脚本和数据。模型权重在下面两个地方下载。**

---

## 模型下载

| 平台 | 链接 | 说明 |
|---|---|---|
| **ModelScope**（国内快） | [`whcl412/FinchAI-Rune4`](https://modelscope.cn/models/whcl412/FinchAI-Rune4) | **推荐国内用户** |
| **HuggingFace**（海外） | [`whcl412/FinchAI-Rune4`](https://huggingface.co/whcl412/FinchAI-Rune4) | 需要代理 |

两个都是 **15 文件 / 8.48 GiB**，内容完全一致。

```bash
# ModelScope（推荐）
pip install modelscope
modelscope download --model whcl412/FinchAI-Rune4 --local_dir ./FinchAI-Rune4

# HuggingFace
pip install -U huggingface_hub
hf download whcl412/FinchAI-Rune4 --local-dir ./FinchAI-Rune4
```

---

## 快速开始

**16G 内存的 Mac 不要直接跑 bf16**——8.5G 权重会把机器拖进 swap，我实测过一次，只能强制重启。

先量化成 6bit（3.2G），再跑：

```bash
# 1. 转换
python -m mlx_lm convert --model ./FinchAI-Rune4 \
    --mlx-path ./FinchAI-Rune4-6bit --q-bits 6 -q

# 2. 对话（把 scripts/chat.py 里的 MODEL 指向 6bit 目录）
python scripts/chat.py
```

实测速度：**7~18 tok/s**，内存占用 3.2G。

如果内存 ≥ 32G，可以直接跑 bf16 原版。

---

## 三个必踩的坑

### 1. eos 有两个

```
<|endoftext|> = 248044      <|im_end|> = 248046
```

`config.json` 里只写了 248044。只读它会**生成永不停止**，一直吐到 `max_new_tokens`。

```python
model.generate(..., eos_token_id=[248046, 248044], pad_token_id=248044)
```

### 2. tokenizer 不能从完整模型目录加载

`Qwen3.5-4B` 的 `architectures` 是 `Qwen3_5ForConditionalGeneration`（多模态），
`AutoTokenizer.from_pretrained(完整模型目录)` 会走 processor 路径，**静默返回 0 个 token**——不报错，就是空。

五个文件单独放一个目录：

```
tokenizer.json / tokenizer_config.json / vocab.json / merges.txt / chat_template.jinja
```

### 3. 工具调用是 Qwen 风格

```xml
<tool_call><function=list_files><parameter=path>/data</parameter></function></tool_call>
```

不是 JSON，也不是 MiniCPM 的 `<function name="x">`。宿主用正则从 `content` 里捞。

---

## 目录

```
scripts/
  chat.py              交互式对话（流式，MLX 6bit）
  local_chat_mlx.py    批量测试（跑固定问题看输出质量）
  train_cloud.py       训练脚本（两阶段 LoRA）
  merge_rune4_full.py  融合脚本（含 key 前缀那个坑的修法）

data/
  rune41_stage1_short.jsonl   阶段1：1408 条短样本
  rune41_stage2_long.jsonl    阶段2：60 条长样本（11~84K）

adapter/
  adapter_model.safetensors   81M，LoRA 权重（r=16）
  adapter_config.json
```

---

## 训练方法

```
底座      Qwen3.5-4B（8.68 GiB）
LoRA      r=16 / alpha=32 / 7 个投影层
阶段 1    1408 条短样本，lr 2e-5，352 步，11.5 分钟
阶段 2     35 条长样本（11~24K），lr 1e-5，9 步，25.8 分钟
峰值显存  43.5 GiB（单卡 RTX PRO 6000）
loss      2.87 → 0.0052
```

**必须分两阶段。** 长文档样本只占 7.7% 的条数，但占 **93.8% 的 token**。混着训，模型 94% 的梯度都花在长文档上，短能力全被冲掉。

阶段 1 数据配比：

| 类别 | 条数 | 说明 |
|---|---|---|
| multiturn | 302 | 多轮对话，含指代消解 |
| notool | 275 | 跨领域知识（生物/医学/生活/历史/法律/心理） |
| code | 210 | 代码读写 |
| chat | 200 | 闲聊 |
| call | 150 | 工具调用 |
| refuse | 100 | 拒绝危险请求，含 12 条「看似敏感其实正常」的正例 |
| identity | 90 | 身份问答 |
| ask | 82 | 反问澄清 |

---

## 已知限制

- **4B 参数量**，数学、多步逻辑明显弱于 9B 以上
- **长上下文训练只到 24K**，推理能用 256K（基座原生）但没训过
- **视觉塔保留但没训练**，图片能过 encoder，输出质量无保证
- **训练数据以中文技术运维为主**，其他领域明显弱
- **loss 收到 0.0052**，存在过拟合风险

---

## 相关

- 底座：[Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)
- B 站：[whcl412](https://space.bilibili.com/3493128967293256)

## 许可

Apache 2.0（与底座一致）
