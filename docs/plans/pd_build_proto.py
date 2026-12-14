"""Прототип механических RU-заданий из public-domain прозы (Wikisource, класс A).

НЕ включается в замороженный набор v3. Задача прототипа — проверить, что задания
не решаются «глупыми» решателями и что дореформенная орфография не протекает.

Пайплайн:
  1) поиск и загрузка текста произведения через API Викитеки;
  2) фильтр дореформенной орфографии (ѣ, ѳ, і, ѵ, ъ на конце слов) — такие тексты отбрасываются;
  3) нарезка на предложения, отбор 8–25 слов, без прямой речи и кавычек;
  4) пропуск одного знаменательного слова (детерминированный хеш), 3 дистрактора —
     слова из ДРУГИХ предложений того же произведения, близкой длины (±3 символа);
  5) «глупые» решатели: длина (макс/мин), частотность в тексте, позиция, утечка из подсказки.
Выход: pd_items_proto.json + отчёт.
"""
import json, re, sys, hashlib, urllib.parse, urllib.request, collections, random
import pymorphy3

MORPH = pymorphy3.MorphAnalyzer()


def gram(w):
    """POS + ключевые граммемы: дистрактор должен быть грамматически правдоподобным."""
    try:
        t = MORPH.parse(w)[0]
    except Exception:
        return (None, frozenset())
    g = t.tag
    keys = {g.POS}
    for k in ("case", "number", "gender", "tense", "person"):
        v = getattr(g, k, None)
        if v:
            keys.add(v)
    return (g.POS, frozenset(keys))

API = "https://ru.wikisource.org/w/api.php"
UA = {"User-Agent": "axiom-eval-prototype/0.1 (research; no bulk download)"}
PRE_REFORM = re.compile(r"[ѣѢѳѲіІѵѴ]|\b\w+ъ\b")


def _get(url, tries=4):
    """curl + пауза: Wikimedia отдаёт 429 при частых запросах (проверено)."""
    import subprocess, time
    for i in range(tries):
        time.sleep(4)                      # вежливая пауза между запросами
        p = subprocess.run(["curl", "-sS", "--max-time", "40", "-A", UA["User-Agent"], url],
                           capture_output=True)
        body = p.stdout.decode("utf-8", "replace")
        if p.returncode == 0 and body and "too many requests" not in body.lower():
            return body
        time.sleep(45 * (i + 1))           # 429 — ждём минуту
    raise RuntimeError("не удалось получить %s" % url[:120])


def api(params):
    params = dict(params, format="json")
    url = API + "?" + urllib.parse.urlencode(params)
    return json.loads(_get(url))


def find_page(query):
    r = api({"action": "query", "list": "search", "srsearch": query, "srlimit": 5, "srnamespace": 0})
    hits = r.get("query", {}).get("search", [])
    return [h["title"] for h in hits]


CACHE = "pd_cache"


def page_text(title):
    import os
    os.makedirs(CACHE, exist_ok=True)
    fn = os.path.join(CACHE, re.sub(r"[^A-Za-z0-9._-]", "_", title)[:120] + ".txt")
    if os.path.exists(fn) and os.path.getsize(fn) > 2000:
        return open(fn, encoding="utf-8").read()
    r = api({"action": "parse", "page": title, "prop": "text", "disableeditsection": 1,
             "disabletoc": 1, "redirects": 1})
    html = r.get("parse", {}).get("text", {}).get("*", "")
    html = re.sub(r"<(script|style|sup|ref)[^>]*>.*?</\1>", " ", html, flags=re.S | re.I)
    txt = re.sub(r"<br\s*/?>|</p>", "\n", html, flags=re.I)
    txt = re.sub(r"<[^>]+>", "", txt)
    txt = re.sub(r"&#(\d+);", lambda m: chr(int(m.group(1))), txt)
    txt = (txt.replace("&nbsp;", " ").replace("\xa0", " ").replace("&quot;", '"').replace("&amp;", "&")
              .replace("&mdash;", "—").replace("&laquo;", "«").replace("&raquo;", "»"))
    open(fn, "w", encoding="utf-8").write(txt)
    return txt


def sentences(txt):
    txt = re.sub(r"\[\d+\]", "", txt)
    parts = re.split(r"(?<=[.!?])\s+", txt)
    out = []
    for p in parts:
        p = " ".join(p.split())
        if not (8 <= len(p.split()) <= 25):
            continue
        if any(ch in p for ch in '«»"„“”'):        # прямая речь и цитаты — не берём
            continue
        if '»,' in p or ',—' in p or '..' in p or '  ' in p:
            continue                                # артефакты OCR и пунктуации
        if not (p and p[0].isupper() and p[-1] in ".!?"):
            continue
        out.append(p)
    return out


STOP = set("""и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только
ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или ни быть был него
до вас нибудь опять уж вам ведь там потом себя ничего ей может они тут где есть надо ней для мы тебя
их чем была сам чтоб без будто чего раз тоже себе под будет ж тогда кто этот того потому этого какой
совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда зачем всех никогда можно при наконец
два об другой хоть после над больше тот через эти нас про всего них какая много разве три эту моя впрочем
хорошо свою этой перед иногда лучше чуть том нельзя такой им более всегда конечно всю между""".split())


def content_words(pairs):
    """пары (слово, предложение) -> частотный словарь знаменательных слов"""
    cnt = collections.Counter()
    for w, _ in pairs:
        cnt[w.lower()] += 1
    return cnt


def build(items_src, per_work=60, seed=7):
    rnd = random.Random(seed)
    texts = {}
    for title, txt in items_src:
        texts[title] = sentences(txt)
    pool = []
    for title, sents in texts.items():
        if len(sents) < 20:
            continue
        words = []
        for s in sents:
            for w in re.findall(r"[А-Яа-яЁё\-]+", s):
                if len(w) >= 4 and w.lower() not in STOP:
                    words.append((w, s))
        freq = content_words(words)
        # корзины по частоте: дистрактор обязан быть в той же корзине, что и gold,
        # иначе «самое частое слово текста» решает задачу (замер: 0.575)
        buckets = collections.defaultdict(list)
        for w, c in freq.items():
            if 1 <= c <= 200:          # включая hapax: иначе gold-гапакс выдаёт «самое редкое»
                buckets[min(int(c ** 0.5), 8)].append(w)
        by_gram = collections.defaultdict(list)
        for w in freq:
            by_gram[gram(w)].append(w)
        all_words = [w for b in buckets.values() for w in b]
        for i, s in enumerate(sents):
            cand = [w for w in re.findall(r"[А-Яа-яЁё\-]+", s)
                    if len(w) >= 4 and w.lower() not in STOP and w[0].islower()]
            if not cand:
                continue
            h = int(hashlib.sha256(("%s|%d" % (title, i)).encode()).hexdigest()[:8], 16)
            gold = cand[h % len(cand)]
            gb = min(int(freq.get(gold.lower(), 1) ** 0.5), 8)
            ggold = gram(gold)
            local_vocab = [w for w in by_gram.get(ggold, []) if abs(freq.get(w, 1) - freq.get(gold.lower(), 1)) <= 30]
            if len(local_vocab) < 6:      # нет той же грамматики — берём ту же POS
                local_vocab = [w for w in by_gram.get((ggold[0], frozenset({ggold[0]})) if False else ggold, [])] or \
                              [w for (pp, _), ws in by_gram.items() if pp == ggold[0] for w in ws]
            if len(local_vocab) < 6:
                local_vocab = all_words
            dis = []
            tries = 0
            while len(dis) < 3 and tries < 400:
                tries += 1
                w = rnd.choice(local_vocab)
                if w == gold.lower() or w in dis:
                    continue
                if abs(len(w) - len(gold)) > 3:      # выравниваем длину: снимаем подсказку «длина»
                    continue
                if w[-2:] != gold[-2:] and rnd.random() < 0.7:   # предпочитаем то же окончание
                    continue
                if re.search(r"\b%s\b" % re.escape(w), s, re.I):   # не дистрактор из этого же предложения
                    continue
                dis.append(w)
            if len(dis) < 3:
                continue
            choices = [gold] + dis
            rnd.shuffle(choices)
            gmatch = any(gram(c)[1] == gram(gold)[1] and gram(c)[0] == gram(gold)[0]
                         for i, c in enumerate(choices) if i != choices.index(gold))
            allmatch = all(gram(c)[1] == gram(gold)[1] and gram(c)[0] == gram(gold)[0]
                           for i, c in enumerate(choices) if i != choices.index(gold))
            pool.append({"work": title, "prompt": s.replace(gold, "___", 1),
                         "choices": choices, "gold": choices.index(gold), "gold_word": gold,
                         "grammar_match_any": gmatch, "grammar_match_all": allmatch})
    by_work = collections.defaultdict(list)
    for x in pool:
        by_work[x["work"]].append(x)
    works = sorted(by_work)
    # cal/hold — по произведениям, с балансировкой объёма: произведение целиком уходит в одну половину
    cap = max(1, min(per_work, int(0.15 * 250)))
    chunks = []
    for w in works:
        xs = by_work[w]
        rnd.shuffle(xs)
        chunks.append((w, xs[:cap]))
    chunks.sort(key=lambda kv: -len(kv[1]))
    size = {"PD_CAL": 0, "PD_HOLD": 0}
    out, seen = [], set()
    for w, xs in chunks:
        half = "PD_CAL" if size["PD_CAL"] <= size["PD_HOLD"] else "PD_HOLD"
        for x in xs:
            if x["prompt"] in seen:
                continue
            seen.add(x["prompt"])
            x["half"] = half
            x["task"] = "RU_PD"
            out.append(x)
        size[half] += len(xs)
    rnd.shuffle(out)
    return out


def solvers(items, corpus_freq):
    n = len(items)
    res = {}
    res["первый вариант"] = sum(1 for x in items if x["gold"] == 0) / n
    res["последний вариант"] = sum(1 for x in items if x["gold"] == len(x["choices"]) - 1) / n
    res["самый длинный"] = sum(1 for x in items
                               if len(x["choices"][x["gold"]]) > max(len(c) for i, c in enumerate(x["choices"]) if i != x["gold"])) / n
    res["самый короткий"] = sum(1 for x in items
                                if len(x["choices"][x["gold"]]) < min(len(c) for i, c in enumerate(x["choices"]) if i != x["gold"])) / n
    def strict(x, most=True):
        g = corpus_freq[x["choices"][x["gold"]].lower()]
        others = [corpus_freq[c.lower()] for i, c in enumerate(x["choices"]) if i != x["gold"]]
        return g > max(others) if most else g < min(others)
    ties = sum(1 for x in items
               if len({corpus_freq[c.lower()] for c in x["choices"]}) < len(x["choices"]))
    res["частое слово (строго)"] = sum(1 for x in items if strict(x, True)) / n
    res["редкое слово (строго)"] = sum(1 for x in items if strict(x, False)) / n
    res["доля ничьих по частоте"] = ties / n
    res["утечка: gold есть в подсказке"] = sum(
        1 for x in items if re.search(r"\b%s\b" % re.escape(x["gold_word"]), x["prompt"], re.I)) / n
    res["то же окончание у >=1 дистрактора"] = sum(
        1 for x in items if any(c[-2:] == x["choices"][x["gold"]][-2:] for i, c in enumerate(x["choices"]) if i != x["gold"])) / n
    res["та же грамматика у >=1 дистрактора"] = sum(
        1 for x in items if any(gram(c) == gram(x["choices"][x["gold"]]) for i, c in enumerate(x["choices"]) if i != x["gold"])) / n
    return {k: round(v, 3) for k, v in res.items()}


def solve_subset(items, corpus_freq, name):
    if not items:
        return {}
    r = solvers(items, corpus_freq)
    r["n"] = len(items)
    return {name: r}


if __name__ == "__main__":
    queries = ["Метель (Пушкин)", "Смерть чиновника (Чехов)", "Леди Макбет Мценского уезда (Лесков)",
               "Гранатовый браслет (Куприн)", "Шинель (Гоголь)", "Хорь и Калиныч (Тургенев)",
               "Севастополь в декабре месяце (Толстой)", "Бедные люди (Достоевский)",
               "Детство (Горький)", "Крещение поворотом (Булгаков)"]
    src, report = [], {"sources": []}
    corpus = collections.Counter()
    for q in queries:
        titles = find_page(q)
        if not titles:
            report["sources"].append({"query": q, "status": "не найдено"}); continue
        title = titles[0]
        txt = page_text(title)
        pre = bool(PRE_REFORM.search(txt))
        n_sent = len(sentences(txt))
        report["sources"].append({"query": q, "title": title, "chars": len(txt),
                                  "sentences": n_sent, "pre_reform": pre,
                                  "url": "https://ru.wikisource.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))})
        if pre or n_sent < 50:
            continue                       # дореформенную орфографию и страницы-неоднозначности не берём
        src.append((title, txt))
        for s in sentences(txt):
            for w in re.findall(r"[А-Яа-яЁё\-]+", s):
                corpus[w.lower()] += 1
    items = build(src, per_work=40)
    gram_yes = [x for x in items if x["grammar_match_all"]]
    gram_no = [x for x in items if not x["grammar_match_all"]]
    rep = {"sources": report["sources"], "n_items": len(items),
           "works": collections.Counter(x["work"] for x in items),
           "halves": collections.Counter(x["half"] for x in items),
           "solvers_all": solvers(items, corpus) if items else {},
           "solvers_grammar_all_match": solve_subset(gram_yes, corpus, "все дистракторы совпали"),
           "solvers_grammar_partial": solve_subset(gram_no, corpus, "не все совпали"),
           "example": items[0] if items else None}
    json.dump({"items": items, "report": rep}, open("pd_items_proto.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: (v if k != "works" else dict(v)) for k, v in rep.items()}, ensure_ascii=False, indent=1))
