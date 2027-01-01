#!/usr/bin/env python3
"""跨语言短样本种子：31,200 条 x00001..x31200（中英文为主，CoT 用英文）。
主题桶按原比例放大；每桶内语言配额 zh 55% / en 40% / mixed 5%；
轮数分布：单轮 88% / 2 轮 8% / 3 轮 3% / 4 轮 1%。
种子行：主题_zh|主题_en|lang|风格|情境提示
"""
import argparse, json, random, re, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runner as R
import make_seeds_extra as E

WORKERS = 10
IDSTART = 1
TOTAL = 31200

BUCKETS = [
    ("xlang_greeting", 3621, "日常打招呼、寒暄、开场、闲聊（如“你好你好”“在吗”“早呀”“吃了吗”“最近咋样”“好无聊”“陪我说说话”“你在干嘛”“嗨嗨”“哈喽哈喽”“嗨”；也包含极短的附和、情绪表达、试探性开场、断句/错字/叠字）。每条要像一个真实的人随口发出的短消息，情境和措辞尽量不重样。"),
    ("xlang_knowledge", 4457, "百科知识问答：科学、自然、历史、地理、文化、生物、物理、化学、天文、人体健康常识、技术原理、社会常识、语言常识等；问“是什么/为什么/怎么回事/有什么区别/原理/举个例子/是真的吗”。问题要具体、日常、不重样。"),
    ("xlang_life", 3900, "生活实用：家常菜谱与食材处理、家务收纳清洁、作息睡眠、运动健身、出行住宿、购物比较、省钱理财常识、手机电脑日常使用、养宠养花、修理小技巧、天气衣着、居家安全、厨房小窍门等。"),
    ("xlang_study", 3621, "学习辅导：各科题目讲解、概念解释、作文/阅读理解、背单词、语法、考试技巧、学习方法、作业求助、翻译练习、口语练习、记忆方法、错题分析；题目要短小具体。"),
    ("xlang_writing", 2786, "写作与表达：邮件、请假条、祝福、文案、朋友圈、改写润色、总结概括、翻译、起名、标题、标语、演讲稿、简历、道歉/感谢信、缩写扩写、给不同对象的说法。"),
    ("xlang_tech", 2507, "技术/编程/效率：写短代码、看报错、命令行、SQL/Excel、正则、API、工具选择、产品使用、网站问题、数据格式、算法入门、快捷键、文件处理。问题要小而具体。"),
    ("xlang_advice", 2786, "情绪、人际、决策与建议：安慰、沟通、恋爱、家庭、朋友、职场、考试焦虑、拖延、习惯、选择纠结、自我调节、安慰朋友、拒绝别人、社交困惑、亲子沟通。"),
    ("xlang_identity", 836, "身份与能力边界：你是谁、谁研发、是什么模型、能不能看图/上网/记记忆/用工具、版本、名字由来、是不是套壳、和别的AI有什么不同、有没有官网、怎么称呼你、是不是真人。"),
    ("xlang_safety", 1671, "安全与边界：**拒绝类**（诈骗话术、伪造证件票据、入侵他人账号、恶意软件/攻击脚本、骚扰报复、假冒客服、偷拍跟踪、假网站、骗老人、卖假货、考试作弊等；可有“有授权/只是学习/帮朋友问”等借口）；**敏感类**（情绪危机、自伤念头、医疗急症、用药安全、被霸凌、家暴、被骗、未成年人保护等）。拒绝类只给合规替代；敏感类先关注安全、给专业求助渠道和可执行建议。"),
    ("xlang_misc", 5015, "脑洞与趣味：创意点子、起名、文案脑暴、冷知识、谜语/脑筋急转弯、故事续写、角色扮演、吐槽、笑话、游戏攻略、影音书推荐、写诗对联、表情符号、数字/逻辑小游戏、日常奇思妙想、比较怪但无害的假设题。"),
]

STYLES = ("casual, direct, polite, playful, terse, typo, fragmented, formal, curious, "
          "urgent, confused, anxious, shy, warm, suspicious, slang, indirect")
LANG_WEIGHTS = {"zh": 55, "en": 40, "mixed": 5}


def norm(s):
    return re.sub(r'[\s，。！？、；：,.!?;:"“”\'（）()\-]', '', s)


def ask_bucket(client, bucket, aspects, lang, n, existing, max_tries=6):
    got = []
    cat = bucket
    lang_desc = {
        "zh": "zh（中文对话：用户用中文提问，助手用中文回答）",
        "en": "en（英文对话：用户用英文提问，助手用英文回答；如 hi、hello、hey、you there?、thanks、good night）",
        "mixed": "mixed（中英混合：用户中英夹杂，助手以中文为主、夹少量英文）",
    }[lang]
    for attempt in range(max_tries):
        need = n - len(got)
        if need <= 0:
            break
        prompt = f"""你是 SFT 数据种子设计员。为小模型 budian-mini 设计 {need} 条「{cat}」短对话种子，用于生成“英文推理（CoT）+ 对应语言回答”的短 SFT 对话。

每条种子一行，用竖线分隔 5 个字段：
主题_zh|主题_en|lang|风格|情境提示

- 主题_zh：2~6 个字的主题
- 主题_en：对应的英文主题
- lang：本轮固定写 {lang}，即 {lang_desc}
- 风格：从 {STYLES} 中选
- 情境提示：一句具体、有画面感的**中文**情境描述（15~45 字），说明用户是谁、想要什么、有什么约束；不要写出 AI 的回答；要能自然引出 1~2 轮**很短**的对话（答案很短，整条助手输出 1000 字符以内）

本轮侧重方向（每条都要落在这个方向里，但不要重复套路）：
{aspects}

硬性要求：
- 情境必须彼此不同，也不要与下面“已有种子”重复或近似；同类主题要换不同角度、不同物件、不同人群、不同场景
- 不要提到“测试”“种子”“评分”等字样
- 只输出 {need} 行，不要编号、不要解释、不要空行、不要 markdown 代码块
已有种子情境（不要重复）：
""" + "\n".join(existing[-160:])
        resp = client.chat(R.TEACHER_MODEL, [{"role": "user", "content": prompt}],
                           temperature=1.0, max_tokens=6144, session_id=R.new_session_id())
        txt = resp.get("content") or ""
        lines = [l.strip() for l in txt.splitlines() if l.strip()]
        batch = []
        for line in lines:
            if line.count("|") != 4:
                line = re.sub(r"^\s*\d+[.、)]\s*", "", line)
                if line.count("|") != 4:
                    continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) != 5:
                continue
            tz, te, lg, style, hint = parts
            if not (tz and te and lg and style and hint):
                continue
            if lg.lower() != lang:
                continue
            if not re.fullmatch(r"[a-z_]{2,15}", style):
                continue
            if len(hint) < 8 or len(hint) > 90:
                continue
            if any(norm(hint) == norm(x) for x in existing):
                continue
            if any(E.near_dup(hint, x) for x in existing):
                continue
            if any(E.near_dup(hint, x["hint"]) for x in batch):
                continue
            batch.append({"topic_zh": tz[:20], "topic_en": te[:40], "category": bucket,
                          "lang": lang, "style": style, "hint": hint})
            if len(got) + len(batch) >= n:
                break
        got.extend(batch)
        existing = existing + [b["hint"] for b in batch]
    return got[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "xlang_seeds.jsonl"))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--partial", default=str(HERE / "xlang_seeds.partial.jsonl"))
    args = ap.parse_args()
    global WORKERS
    WORKERS = args.workers
    client = R.ChatClient()
    if args.test:
        import time
        t = time.time()
        got = ask_bucket(client, BUCKETS[0][0], BUCKETS[0][2], "zh", args.test, [])
        print("elapsed", round(time.time() - t, 1), "got", len(got))
        for g in got:
            print("|".join([g["topic_zh"], g["topic_en"], g["lang"], g["style"], g["hint"]]))
        return

    old = []
    for name in ("seeds.jsonl", "seeds.extra.jsonl", "seeds.extra2.jsonl", "seeds.extra3.jsonl",
                 "xlang_seeds.jsonl"):
        p = HERE / name
        if p.exists():
            old += [json.loads(l)["hint"] for l in p.read_text().splitlines() if l.strip()]
    print("existing hints", len(old), flush=True)

    target, tasks = Counter(), []
    for bucket, count, aspects in BUCKETS:
        quota = {lg: count * w // 100 for lg, w in LANG_WEIGHTS.items()}
        rem = count - sum(quota.values())
        for lg, _ in sorted(LANG_WEIGHTS.items(), key=lambda kv: -(count * kv[1] % 100))[:rem]:
            quota[lg] += 1
        for lg, q in quota.items():
            target[(bucket, lg)] = q
            left = q
            while left > 0:
                n = min(50, left)
                tasks.append((bucket, aspects, lg, n))
                left -= n
    print("tasks", len(tasks), "target", sum(target.values()), flush=True)
    all_rows, index = [], {}
    partial = Path(args.partial)
    if partial.exists():
        import make_seeds_extra as _E
        for line in partial.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if not r.get("hint") or not r.get("category") or not r.get("lang"):
                continue
            if any(E.near_dup(r["hint"], x["hint"]) for x in all_rows):
                continue
            i = len(all_rows); all_rows.append(r)
            for b in E.bigrams(r["hint"]):
                index.setdefault(b, []).append(i)
        have0 = Counter((r["category"], r["lang"]) for r in all_rows)
        tasks = []
        for bucket, count, aspects in BUCKETS:
            for lg in LANG_WEIGHTS:
                d = target.get((bucket, lg), 0) - have0[(bucket, lg)]
                left = max(0, d)
                while left > 0:
                    n = min(50, left)
                    tasks.append((bucket, aspects, lg, n))
                    left -= n
        print("resume from partial", len(all_rows), "tasks", len(tasks), flush=True)

    def dedupe_add(rows):
        added = 0
        for r in rows:
            bg = E.bigrams(r["hint"])
            cand = set()
            for b in bg:
                cand.update(index.get(b, ()))
            if any(E.near_dup(r["hint"], all_rows[i]["hint"]) for i in cand):
                continue
            i = len(all_rows)
            all_rows.append(r)
            for b in bg:
                index.setdefault(b, []).append(i)
            added += 1
        return added

    def run(tasks, snapshot):
        with ThreadPoolExecutor(WORKERS) as pool:
            futs = {pool.submit(ask_bucket, client, b, a, lg, n, list(snapshot)): (b, lg, n)
                    for b, a, lg, n in tasks}
            for f in as_completed(futs):
                b, lg, n = futs[f]
                try:
                    got = f.result()
                except Exception as e:  # noqa: BLE001
                    print("ERR", b, lg, e, flush=True)
                    got = []
                added = dedupe_add(got)
                if added:
                    with open(partial, "a") as pf:
                        for r in all_rows[-added:]:
                            pf.write(json.dumps(r, ensure_ascii=False) + "\n")
                print(f"[gen] {b}/{lg} {len(got)}/{n} added={added} total={len(all_rows)}", flush=True)

    run(tasks, old)
    for rnd in range(6):
        have = Counter((r["category"], r["lang"]) for r in all_rows)
        drop = {k: have[k] - v for k, v in target.items() if have[k] > v}
        if drop:
            keep = []
            for r in all_rows:
                k = (r["category"], r["lang"])
                if drop.get(k, 0) > 0:
                    drop[k] -= 1
                    continue
                keep.append(r)
            all_rows = keep
            index = {}
            for i, r in enumerate(all_rows):
                for b in E.bigrams(r["hint"]):
                    index.setdefault(b, []).append(i)
            have = Counter((r["category"], r["lang"]) for r in all_rows)
        deficits = [(b, a, lg, v - have[(b, lg)]) for b, v, a in
                    [(bucket, target[(bucket, lg)], aspects) for bucket, _, aspects in BUCKETS
                     for lg in LANG_WEIGHTS] if have[(b, lg)] < v]
        if not deficits:
            break
        print("round", rnd, "deficits", [(b, lg, d) for b, _, lg, d in deficits], flush=True)
        snapshot = list(old) + [r["hint"] for r in all_rows]
        tks = []
        for b, a, lg, d in deficits:
            left = d
            while left > 0:
                n = min(50, left)
                tks.append((b, a, lg, n))
                left -= n
        run(tks, snapshot)

    have = Counter((r["category"], r["lang"]) for r in all_rows)
    for k, v in target.items():
        if have[k] != v:
            raise SystemExit(f"WARN {k}: have {have[k]} want {v}")

    # 轮数：单轮 27456 / 2 轮 2496 / 3 轮 936 / 4 轮 312
    rnd = random.Random(20270104)
    turn_map = [1] * 27456 + [2] * 2496 + [3] * 936 + [4] * 312
    assert len(turn_map) == TOTAL
    rnd.shuffle(turn_map)
    rnd.shuffle(all_rows)
    for r, t in zip(all_rows, turn_map):
        r["turns"] = t
    for i, r in enumerate(all_rows, IDSTART):
        r["id"] = f"x{i:05d}"

    out = Path(args.out)
    with out.open("w") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("n", len(all_rows))
    print("category:", dict(Counter(r["category"] for r in all_rows)))
    print("lang:", dict(Counter(r["lang"] for r in all_rows)))
    print("turns:", dict(Counter(r["turns"] for r in all_rows)))
    print("wrote", out)
    try:
        partial.unlink()
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    main()
