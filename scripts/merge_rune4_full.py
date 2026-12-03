# -*- coding: utf-8 -*-
"""融合 Qwen3.5-4B + ad-r4-s2，**保留视觉塔**。

上一次的错：用 AutoModelForCausalLM 只加载了文本部分，
merge 后丢了 312 个 model.visual.* 张量。
这次用 AutoModel 加载完整模型（含视觉编码器），视觉部分没有 LoRA，原样保留。
"""
import os, json, shutil, torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from peft import PeftModel

BASE = '/root/Qwen35-4B'
ADAPTER = '/root/ad-r4-s2'
TOKSRC = '/root/qwen_tok'
OUT = '/root/rune4_merged'          # 直接写 /root，避免 /dev/shm 丢

def size_of(p):
    if os.path.isfile(p): return os.path.getsize(p)
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs)

before = size_of(BASE)
print(f'基座 {before/2**30:.2f} GiB', flush=True)

print('加载完整模型（含视觉塔）...', flush=True)
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    BASE, dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True)
n_all = sum(1 for _ in model.state_dict())
print(f'  加载到 {n_all} 个张量', flush=True)

print('加载 adapter...', flush=True)
peft_model = PeftModel.from_pretrained(model, ADAPTER)
print('融合...', flush=True)
merged = peft_model.merge_and_unload()
n_after = sum(1 for _ in merged.state_dict())
print(f'  融合后 {n_after} 个张量（基座 {n_all}，丢 {n_all - n_after}）', flush=True)

if n_after < n_all * 0.98:
    print(f'⚠️ 张量数异常减少，可能又丢了视觉塔', flush=True)

print('保存...', flush=True)
os.makedirs(OUT, exist_ok=True)
merged.save_pretrained(OUT, max_shard_size='5GB', safe_serialization=True)

for f in ['tokenizer.json', 'tokenizer_config.json', 'merges.txt', 'vocab.json',
          'chat_template.jinja', 'special_tokens_map.json', 'preprocessor_config.json',
          'video_preprocessor_config.json', 'configuration.json']:
    for src_dir in (TOKSRC, BASE):
        src = os.path.join(src_dir, f)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(OUT, f))
            break

# 修 eos
cfg_path = os.path.join(OUT, 'config.json')
cfg = json.load(open(cfg_path))
if 'text_config' in cfg:
    cfg['text_config']['eos_token_id'] = [248046, 248044]
    cfg['text_config']['pad_token_id'] = 248044
cfg['eos_token_id'] = [248046, 248044]
json.dump(cfg, open(cfg_path, 'w'), indent=2, ensure_ascii=False)

json.dump({'eos_token_id': [248046, 248044], 'do_sample': True,
           'temperature': 0.6, 'top_k': 20, 'top_p': 0.95, 'pad_token_id': 248044},
          open(os.path.join(OUT, 'generation_config.json'), 'w'), indent=2, ensure_ascii=False)

after = size_of(OUT)
print(f'完成 {after/2**30:.2f} GiB（基座 {before/2**30:.2f} GiB）-> {OUT}', flush=True)
print('MERGE_OK' if after > before * 0.9 else 'MERGE_SIZE_SUSPICIOUS', flush=True)
