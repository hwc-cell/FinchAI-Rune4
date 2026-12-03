# -*- coding: utf-8 -*-
"""FinchAI-Rune4 本地对话（MLX 6bit，流式，M4 16G）。

运行：
    /Users/hwc/.workbuddy/binaries/python/envs/mlx/bin/python \
        ~/LycheeAI/rune4/chat.py

命令：/clear 清空  /think 显示思考  /exit 退出
"""
import os
import time

from mlx_lm import load
from mlx_lm.generate import stream_generate
from mlx_lm.sample_utils import make_sampler

MODEL = os.path.expanduser('~/LycheeAI/rune4_mlx_6bit')
SYS = ('你是 FinchAI-Rune4，一个跑在本地的助手。回答简洁直接，不要客套，不要复述问题。\n'
       '思考过程必须用中文写。')

DIM, CYAN, GREEN, RESET = '\033[2m', '\033[36m', '\033[32m', '\033[0m'

print('加载模型...', flush=True)
model, tok = load(MODEL)
sampler = make_sampler(temp=0.7, top_p=0.92)
print(f'就绪。{DIM}/exit 退出 · /clear 清空 · /think 显示思考{RESET}\n', flush=True)


def chat(history, q, show_think=False, max_tokens=800):
    """流式生成。已打印的文本不会再打印第二次。"""
    msgs = history + [{'role': 'user', 'content': q}]
    prompt = tok.apply_chat_template(msgs, tokenize=False,
                                     add_generation_prompt=True,
                                     enable_thinking=True)

    t0 = time.time()
    n = 0
    body_buf = ''          # 已输出的正文（用于存历史）
    think_done = False     # 是否已越过 </think>

    for r in stream_generate(model, tok, prompt, max_tokens=max_tokens, sampler=sampler):
        piece = r.text
        n += 1

        if not think_done:
            body_buf += piece
            if '</think>' in body_buf:
                think, rest = body_buf.split('</think>', 1)
                think = think.replace('<think>', '').strip()
                if show_think and think:
                    print(f'\n{DIM}[思考] {think}{RESET}')
                print(f'\n{CYAN}它：{RESET}', end='', flush=True)
                if rest:
                    print(rest, end='', flush=True)
                body_buf = rest
                think_done = True
            # 思考期间不打印
        else:
            print(piece, end='', flush=True)
            body_buf += piece

    if not think_done:     # 没有思考段
        body_buf = body_buf.replace('<|im_end|>', '').strip()
        print(f'\n{CYAN}它：{RESET}{body_buf}', end='')

    dt = time.time() - t0
    print(f'\n{DIM}[{n} tok · {dt:.1f}s · {n/max(0.01,dt):.1f} tok/s]{RESET}\n', flush=True)

    clean = body_buf.replace('<|im_end|>', '').strip().lstrip('> ').strip()
    return history + [{'role': 'user', 'content': q},
                      {'role': 'assistant', 'content': clean}]


def main():
    history = [{'role': 'system', 'content': SYS}]
    show_think = False
    while True:
        try:
            q = input(f'{GREEN}你：{RESET}').strip()
        except (EOFError, KeyboardInterrupt):
            print('\n再见。')
            break
        if not q:
            continue
        if q in ('/exit', '/quit', '退出'):
            print('再见。')
            break
        if q == '/clear':
            history = [{'role': 'system', 'content': SYS}]
            print('（已清空）\n')
            continue
        if q == '/think':
            show_think = not show_think
            print(f'（思考显示：{"开" if show_think else "关"}）\n')
            continue
        try:
            history = chat(history, q, show_think)
        except KeyboardInterrupt:
            print('\n（已中断）\n')


if __name__ == '__main__':
    main()
