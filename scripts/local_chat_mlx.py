# -*- coding: utf-8 -*-
"""本地跑 FinchAI-Rune4 4bit（MLX，M4 16G 无压力）。"""
import os, time
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

MODEL = os.path.expanduser('~/LycheeAI/rune4_mlx_6bit')
SYS = ('你是 FinchAI-Rune4，一个跑在本地的助手。回答简洁直接，不要客套，不要复述问题。\n'
       '思考过程必须用中文写。')

print('加载 4bit 模型...', flush=True)
t0 = time.time()
model, tok = load(MODEL)
print(f'  完成 {time.time()-t0:.1f}s', flush=True)


def gen(q, mx=400):
    msgs = [{'role': 'system', 'content': SYS}, {'role': 'user', 'content': q}]
    prompt = tok.apply_chat_template(msgs, tokenize=False,
                                     add_generation_prompt=True,
                                     enable_thinking=True)
    t0 = time.time()
    out = generate(model, tok, prompt=prompt, max_tokens=mx, verbose=False,
                   sampler=make_sampler(temp=0.7, top_p=0.92))
    n = len(tok.encode(out))
    dt = time.time() - t0
    think, body = '', out
    if '</think>' in out:
        a, b = out.split('</think>', 1)
        think, body = a.replace('<think>', '').strip(), b
    return think, body.strip(), n / max(0.01, dt)


if __name__ == '__main__':
    for q, mx in [('你是谁', 200), ('不是偶发，是一直慢', 350),
                  ('为什么会有四季变化', 350)]:
        print(f'\n{"="*58}\n[问] {q}', flush=True)
        th, body, tps = gen(q, mx)
        if th:
            print(f'[思考] {th[:90]}', flush=True)
        print(f'[答] {body}', flush=True)
        print(f'[{tps:.1f} tok/s]', flush=True)
    print('\nOK', flush=True)
