#!/usr/bin/env python3
"""标准微对话补丁生成：固定常见短句(你好/你好呀/谢谢/好的/你是谁/hi/thanks...) × 多风格回应。
输出 out.micro.jsonl（xlang 结构，id m00001…），供单独打包或并入主包。"""
import argparse, json, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runner as R
import gen_xlang as G

K = 6
ZH_GREET = ['你好','你好呀','你好啊','您好','嗨','嗨嗨','哈喽','哈喽哈喽','早呀','早安','早上好','上午好','中午好','下午好','晚上好','晚安','在吗','在不在','吃了吗','最近咋样']
ZH_ID = ['你是谁','你是谁呀','你叫什么','你叫什么名字','你是做什么的','你是干什么的','你会什么','你能做什么','你能帮我做什么','介绍一下你自己','介绍下你自己','你是AI吗']
ZH_ACK = ['谢谢','谢谢啦','谢谢你','多谢','感谢','好的','好哒','好嘞','嗯','嗯嗯','哦哦','哈哈','哈哈哈','嘿嘿','收到','明白了','懂了','没问题','不客气','没关系']
ZH_SOC = ['对不起','抱歉','再见','拜拜','晚安','回头见','下次聊','我回来了','今天好累','好无聊啊','在干嘛','陪我聊会']
EN = ['hi','hello','hey','hiya','yo','sup','morning','good morning','good afternoon','good evening','good night','how are you',"what's up",'hey, you there?','who are you','what is your name','what can you do','introduce yourself','thanks','thank you','ok','okay','bye','see you','haha','lol','sorry']
MIX = ['hi 你好','hello 在吗','谢谢 thanks','ok 好的','bye 拜拜','good night 晚安']
PHRASES = ([(p, 'zh', 'xlang_micro_greeting') for p in ZH_GREET]
           + [(p, 'en', 'xlang_micro_greeting') for p in EN]
           + [(p, 'mixed', 'xlang_micro_greeting') for p in MIX]
           + [(p, 'zh', 'xlang_micro_identity') for p in ZH_ID]
           + [(p, 'zh', 'xlang_micro_ack') for p in ZH_ACK]
           + [(p, 'zh', 'xlang_micro_social') for p in ZH_SOC])
STYLES = ['简短', '热情', '温柔', '俏皮', '正式', '干练', '好奇追问']
PROMPT = """你在为一个名为 budian-mini（中文可称“布点”）的聊天助手写 SFT 微对话，开发方是 budianai。助手性格：友好、自然、简洁、有点小幽默，不说套话。
请写 {k} 条相互不同的单轮对话样本，全部使用下面给定的用户原话作为 user 消息（逐字相同，不要增删字符）：
用户原话：{phrase}
语言：{lang}（zh=中文；en=英文；mixed=中文夹少量英文）
回应风格：{style}
要求：
- 每条只 1 轮：user 就是上面原话；assistant 给出自然、有温度的回应，符合该风格，中文不超过 60 字 / 英文不超过 40 词（身份问题可略长）。
- 5 条用户原话相同，但 assistant 的回答要用不同说法与角度，不要雷同；也不要和常见模板句完全一样。
- 每条 assistant 都要有 reasoning 字段：第一人称英文思维，1-2 句，约 80-200 字符，写你怎么理解这句话、该用什么语气回应；不要中文，不要空话标签。
- 被问身份时：助手叫 budian-mini（布点），由 budianai 开发，是个小助手；不要编造其他公司/模型；不要自称“AI语言模型”。
- 不要提“训练数据”“示例”“SFT”等字眼。
- 输出 JSON 数组，每条格式：{{"messages":[{{"role":"user","content":"{phrase}"}},{{"role":"assistant","content":"...","reasoning":"..."}}]}}，共 {k} 条。
"""
ap = argparse.ArgumentParser()
ap.add_argument('--out', default=str(HERE / 'out.micro.jsonl'))
ap.add_argument('--workers', type=int, default=32)
ap.add_argument('--calls-per-phrase', type=int, default=3)
args = ap.parse_args()
outp = Path(args.out)
have = set(); next_id = 1
if outp.exists():
    for l in outp.read_text().splitlines():
        try: r = json.loads(l); have.add(r['id'])
        except Exception: pass
    next_id = max([int(i[1:]) for i in have if i.startswith('m') and i[1:].isdigit()] + [0]) + 1

rng = random.Random(901)
tasks = []
for phrase, lang, cat in PHRASES:
    for c in range(args.calls_per_phrase):
        tasks.append((phrase, lang, cat, rng.choice(STYLES)))
print(f'phrases={len(PHRASES)} tasks={len(tasks)} next_id=m{next_id:05d}', flush=True)

client = R.ChatClient(); lock = threading.Lock(); fails = 0; t0 = time.time()

def run_task(idx, task):
    global next_id, fails
    phrase, lang, cat, style = task
    prompt = PROMPT.format(k=K, phrase=phrase, lang=lang, style=style)
    try:
        resp = client.chat(R.TEACHER_MODEL, [{'role': 'user', 'content': prompt}],
                           temperature=1.0, max_tokens=4096, thinking={'type': 'enabled'},
                           reasoning_effort='low', session_id=R.new_session_id())
        arr = G.extract_json(resp.get('content') or '')
        if isinstance(arr, dict) and 'samples' in arr: arr = arr['samples']
        if not isinstance(arr, list): raise ValueError('not a list')
    except Exception as e:  # noqa: BLE001
        with lock: fails += 1
        print(f'ERR {idx} {phrase!r}: {e}', flush=True); return 0
    rows = []
    for k, item in enumerate(arr[:K]):
        seed = {'category': cat, 'lang': lang, 'style': style, 'turns': 1,
                'topic_zh': phrase, 'topic_en': phrase, 'hint': f'user says exactly {phrase!r}', 'direct': True,
                'canonical': phrase}
        conv, err = G.validate_one(item, seed)
        if err:
            with lock: fails += 1
            print(f'FAIL {idx} {phrase!r} #{k}: {err}', flush=True); continue
        # 强制 user 原话逐字一致
        conv[0]['content'] = phrase
        with lock:
            seed['id'] = f'm{next_id:05d}'; next_id += 1
        rows.append(G.make_row(seed, conv))
    with lock, outp.open('a') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'ok {len(rows)}/{K} {phrase!r} {style} elapsed={time.time()-t0:.0f}s', flush=True)
    return len(rows)

with ThreadPoolExecutor(max_workers=args.workers) as ex:
    futs = [ex.submit(run_task, i, t) for i, t in enumerate(tasks)]
    for f in as_completed(futs): f.result()
print('DONE fails', fails, flush=True)
R.report_usage(outp)
