"""Внешний замер интеллекта (v2): задачи вне обучающих потоков.

Отличия от v1 (/tmp/ext_eval.py):
  * наборы сгенерированы детерминированно -> n=620 вместо 160;
  * варианты ответа перемешиваются фиксированным seed (снимаем позиционное смещение);
  * сохраняем per-item правильность -> парные дельты и McNemar между чекпоинтами.
Счёт: средний logprob токенов варианта (как в v1). Случайное угадывание = 1/4.
"""
import sys, json, math, random
sys.path.insert(0, "/home/roman/axiom-r4"); sys.path.insert(0, "/home/roman/axiom-r4/tools")
from pathlib import Path
import numpy as np, jax, jax.numpy as jnp
from net import model
from net.checkpoint import load_checkpoint
from tools import ab_val_eval as T
from tokenizers import Tokenizer

TOK = Tokenizer.from_file("/home/roman/gb10-shared/datasets/axiom-slice-v1/tokenizer/tokenizer.model")
BOS, PAD, L = 1, 0, 192
RNG = random.Random(20261213)

def uniq(xs):
    seen, out = set(), []
    for x in xs:
        s = str(x)
        if s not in seen:
            seen.add(s); out.append(s)
    return out

def distract_nums(c, n=4):
    cand = [c+1, c-1, c+10, c-10, c+2, c-2, c+9, c-9, -c, c*2]
    out = []
    for d in cand:
        if d != c and str(d) not in out:
            out.append(str(d))
        if len(out) == n-1: break
    return out

MATH = []
for _ in range(160):
    op = RNG.choice('+-*')
    if op == '*':
        a, b = RNG.randint(2, 16), RNG.randint(2, 16)
    else:
        a, b = RNG.randint(2, 99), RNG.randint(2, 99)
        if op == '-':
            a, b = max(a, b), min(a, b)
    c = a + b if op == '+' else (a - b if op == '-' else a * b)
    ch = uniq([str(c)] + distract_nums(c))
    MATH.append(("Сколько будет %d %s %d? Ответ: " % (a, op, b), ch, 0))

for _ in range(40):
    arr = RNG.sample(range(1, 100), 4)
    ch = [str(x) for x in arr]
    MATH.append(("Какое из чисел самое большое: %s? Ответ: " % ", ".join(ch), ch, ch.index(str(max(arr)))))

NAMES = ["Аня", "Боря", "Вера", "Гена", "Дима", "Ева", "Жора", "Зина", "Игорь", "Кира"]
for _ in range(40):
    h, m, lo = RNG.sample(NAMES, 3)
    ask_low = RNG.random() < 0.5
    q = ("Кто самый низкий, если %s выше %s, а %s выше %s? Ответ: " % (h, m, m, lo)) if ask_low else \
        ("Кто самый высокий, если %s выше %s, а %s выше %s? Ответ: " % (h, m, m, lo))
    gold = lo if ask_low else h
    others = [x for x in NAMES if x not in (h, m, lo)][:3]
    ch = uniq([gold, m, h] + others)
    MATH.append((q, ch, ch.index(gold)))

CODE = []
def add_code(expr, gold, wrong):
    ch = uniq([str(gold)] + [str(w) for w in wrong])
    CODE.append(("Python: %s → " % expr, ch, 0))

for _ in range(20):
    s = "".join(RNG.choice("abcdefgh") for _ in range(RNG.randint(3, 9)))
    add_code("len('%s')" % s, len(s), [len(s)-1, len(s)+1, 0])
for _ in range(20):
    s = "".join(RNG.choice("abcdefgh") for _ in range(RNG.randint(4, 8)))
    k = RNG.randrange(len(s))
    add_code("'%s'[%d]" % (s, k), s[k], [s[max(k-1, 0)], s[(k+1) % len(s)], s[::-1][0]])
for _ in range(20):
    s = "".join(RNG.choice("abcdefg") for _ in range(RNG.randint(3, 6)))
    add_code("'%s'[::-1]" % s, s[::-1], [s, s[1:]+s[:1], s[::-1][1:]+s[-1:]])
for _ in range(20):
    a, b = RNG.randint(2, 9), RNG.randint(2, 4)
    add_code("%d**%d" % (a, b), a**b, [a*b, a**(b+1), a**b+1])
for _ in range(20):
    b = RNG.randint(2, 9); a = RNG.randint(b+1, 60)
    add_code("%d//%d" % (a, b), a//b, [a % b, a/b, a//b+1])
for _ in range(20):
    b = RNG.randint(2, 9); a = RNG.randint(b+1, 60)
    add_code("%d%%%d" % (a, b), a % b, [a//b, a % b+1, a-b])
for _ in range(20):
    lst = RNG.sample(range(0, 9), RNG.randint(3, 4))
    add_code("max(%s)" % lst, max(lst), [min(lst), sum(lst), max(lst)+1])
for _ in range(20):
    lst = RNG.sample(range(0, 9), RNG.randint(3, 4))
    add_code("sorted(%s)[0]" % lst, sorted(lst)[0], [sorted(lst)[-1], lst[0], sum(lst)])
CODE = CODE[:160]

RU = [
 ("Он купил ___ книгу.", ["новую","новый","нового","новым"], 0),
 ("Мы говорили о ___.", ["погоде","погода","погоду","погодой"], 0),
 ("Она пришла из ___.", ["школы","школа","школу","школой"], 0),
 ("Я вижу ___ стол.", ["большой","большая","большое","большие"], 0),
 ("Мы живём в ___ доме.", ["новом","новый","нового","новым"], 0),
 ("Он подарил цветы ___.", ["маме","мама","маму","мамой"], 0),
 ("Книга лежит на ___.", ["столе","стол","стола","столы"], 0),
 ("Она гордится ___.", ["сыном","сын","сына","сыну"], 0),
 ("Мы встретились с ___.", ["другом","друг","друга","другу"], 0),
 ("Он рассказал ___ историю.", ["интересную","интересный","интересного","интересным"], 0),
 ("Вчера мы были в ___.", ["театре","театр","театра","театру"], 0),
 ("Она надела ___ платье.", ["красивое","красивый","красивого","красивым"], 0),
 ("Я думаю о ___.", ["работе","работа","работу","работой"], 0),
 ("Он вернулся без ___.", ["ответа","ответ","ответу","ответом"], 0),
 ("Мы подошли к ___.", ["дому","дом","дома","домом"], 0),
 ("Она любит ___ книги.", ["читать","читает","читала","читая"], 0),
 ("Если ___ дождь, мы останемся дома.", ["пойдёт","пойдёшь","пойдут","пойдём"], 0),
 ("Я хочу ___ чаю.", ["выпить","выпью","выпил","выпив"], 0),
 ("Он сказал, что ___ завтра.", ["придёт","приду","придёшь","придём"], 0),
 ("Мы рады, что вы ___.", ["пришли","пришёл","пришла","пришло"], 0),
 ("Она взяла ___ сумку.", ["свою","свой","своего","своим"], 0),
 ("Мы сидели на ___.", ["скамейке","скамейка","скамейку","скамейкой"], 0),
 ("Он приехал из ___.", ["Москвы","Москва","Москву","Москвой"], 0),
 ("Я не знаю ___.", ["ответа","ответ","ответу","ответом"], 0),
 ("Она посмотрела на ___.", ["небо","неба","небу","небом"], 0),
 ("Мы шли по ___.", ["улице","улица","улицу","улицей"], 0),
 ("Он мечтает о ___.", ["поездке","поездка","поездку","поездкой"], 0),
 ("Она сказала ___ слово.", ["доброе","добрый","доброго","добрым"], 0),
 ("Мы вернулись до ___.", ["заката","закат","закату","закатом"], 0),
 ("Я вижу ___ дом.", ["высокий","высокая","высокое","высокие"], 0),
 ("Он работает ___.", ["инженером","инженер","инженера","инженеру"], 0),
 ("Она стала ___.", ["врачом","врач","врача","врачу"], 0),
 ("Мы гордимся ___.", ["победой","победа","победу","победе"], 0),
 ("Он вышел из ___.", ["комнаты","комната","комнату","комнатой"], 0),
 ("Я подарил книгу ___.", ["брату","брат","брата","братом"], 0),
 ("Она живёт у ___.", ["бабушки","бабушка","бабушку","бабушкой"], 0),
 ("Мы говорили про ___.", ["фильм","фильма","фильму","фильмом"], 0),
 ("Он спросил ___.", ["меня","я","мне","мной"], 0),
 ("Она написала письмо ___.", ["подруге","подруга","подругу","подругой"], 0),
 ("Я люблю ___ музыку.", ["классическую","классический","классического","классическим"], 0),
]
NOUNS = {
 "дом": ("дома","дому","дом","домом","доме"),
 "стол": ("стола","столу","стол","столом","столе"),
 "город": ("города","городу","город","городом","городе"),
 "брат": ("брата","брату","брата","братом","брате"),
 "друг": ("друга","другу","друга","другом","друге"),
 "фильм": ("фильма","фильму","фильм","фильмом","фильме"),
 "ответ": ("ответа","ответу","ответ","ответом","ответе"),
 "театр": ("театра","театру","театр","театром","театре"),
 "врач": ("врача","врачу","врача","врачом","враче"),
 "учитель": ("учителя","учителю","учителя","учителем","учителе"),
 "школа": ("школы","школе","школу","школой","школе"),
 "книга": ("книги","книге","книгу","книгой","книге"),
 "работа": ("работы","работе","работу","работой","работе"),
 "улица": ("улицы","улице","улицу","улицей","улице"),
 "погода": ("погоды","погоде","погоду","погодой","погоде"),
 "сестра": ("сестры","сестре","сестру","сестрой","сестре"),
 "мама": ("мамы","маме","маму","мамой","маме"),
 "письмо": ("письма","письму","письмо","письмом","письме"),
 "окно": ("окна","окну","окно","окном","окне"),
 "море": ("моря","морю","море","морем","море"),
}
CASES = [(0, "Он вернулся из ___."), (1, "Он подошёл к ___."), (2, "Он увидел ___."),
         (3, "Он гордится ___."), (4, "Он думает о ___.")]
for noun, forms in NOUNS.items():
    for ci, text in CASES:
        gold = forms[ci]
        ch = uniq([gold] + [f for j, f in enumerate(forms) if j != ci])
        RU.append((text, ch, ch.index(gold)))

EN = [
 ("The cat sat on the ___.", ["mat","sky","car","idea"], 0),
 ("He drank a glass of ___.", ["water","stone","wood","paper"], 0),
 ("The sun rises in the ___.", ["east","west","north","south"], 0),
 ("She wrote with a ___.", ["pen","shoe","cup","chair"], 0),
 ("The baby slept in a ___.", ["crib","oven","garage","pool"], 0),
 ("We cook food in the ___.", ["kitchen","bedroom","garden","bathroom"], 0),
 ("A fish lives in the ___.", ["water","desert","tree","cloud"], 0),
 ("He drove the ___ to work.", ["car","table","plate","book"], 0),
 ("The opposite of hot is ___.", ["cold","warm","big","fast"], 0),
 ("The opposite of big is ___.", ["small","tall","wide","heavy"], 0),
 ("Birds usually ___.", ["fly","swim","dig","crawl"], 0),
 ("A doctor works in a ___.", ["hospital","bakery","garage","farm"], 0),
 ("We read a ___.", ["book","spoon","chair","rock"], 0),
 ("The sky is ___.", ["blue","green","heavy","loud"], 0),
 ("Ice is ___.", ["cold","hot","dry","loud"], 0),
 ("A week has ___ days.", ["seven","five","ten","three"], 0),
 ("The capital of France is ___.", ["Paris","London","Rome","Berlin"], 0),
 ("Water boils at ___ degrees Celsius.", ["100","50","200","0"], 0),
 ("A triangle has ___ sides.", ["three","four","five","six"], 0),
 ("The opposite of up is ___.", ["down","left","right","near"], 0),
 ("A dog is an ___.", ["animal","plant","mineral","machine"], 0),
 ("We sleep in a ___.", ["bed","bath","oven","sink"], 0),
 ("He cut the bread with a ___.", ["knife","spoon","cup","fork"], 0),
 ("The teacher works in a ___.", ["school","hospital","garage","farm"], 0),
 ("Rain falls from the ___.", ["clouds","ground","trees","rivers"], 0),
 ("A car has four ___.", ["wheels","wings","legs","tails"], 0),
 ("We breathe ___.", ["air","water","sand","stone"], 0),
 ("The opposite of light is ___.", ["dark","heavy","fast","tall"], 0),
 ("A library is full of ___.", ["books","food","cars","tools"], 0),
 ("The moon shines at ___.", ["night","noon","morning","lunch"], 0),
 ("A bee makes ___.", ["honey","milk","bread","oil"], 0),
 ("We wear shoes on our ___.", ["feet","hands","heads","ears"], 0),
 ("The opposite of old is ___.", ["new","tall","cold","slow"], 0),
 ("A year has ___ months.", ["twelve","ten","six","twenty"], 0),
 ("He opened the door with a ___.", ["key","spoon","book","shoe"], 0),
 ("The ocean is full of ___.", ["water","sand","clouds","stars"], 0),
 ("We write on ___.", ["paper","glass","air","water"], 0),
 ("A bird builds a ___.", ["nest","house","car","boat"], 0),
 ("The opposite of fast is ___.", ["slow","quick","big","hot"], 0),
 ("A clock tells the ___.", ["time","weather","price","name"], 0),
]
ANT = [("hot","cold"),("big","small"),("up","down"),("fast","slow"),("old","new"),("light","dark"),
       ("high","low"),("full","empty"),("open","closed"),("hard","soft"),("young","old"),
       ("long","short"),("wet","dry"),("rich","poor"),("clean","dirty"),("early","late"),
       ("strong","weak"),("near","far"),("loud","quiet"),("happy","sad"),("wide","narrow"),
       ("deep","shallow"),("thick","thin"),("true","false")]
for a, b in ANT:
    pool = [b] + [x for pair in ANT for x in pair if x not in (a, b)][:3]
    ch = uniq(pool)
    EN.append(("The opposite of %s is ___." % a, ch, ch.index(b)))

def ensure4(prompt, gold, cands):
    """Ровно 4 варианта, gold первым (перемешается позже) -> везде chance = 0.25."""
    gold = str(gold)
    out = [gold]
    for c in cands:
        s = str(c)
        if s not in out:
            out.append(s)
        if len(out) >= 4:
            break
    try:
        base = int(gold)
        d = 1
        while len(out) < 4:
            for v in (base + d, base - d):
                if str(v) not in out:
                    out.append(str(v))
                if len(out) >= 4:
                    break
            d += 1
    except ValueError:
        for s in ["a", "b", "c", "d", "e", "f", "g", "h", "1", "2", "3", "0"]:
            if s not in out:
                out.append(s)
            if len(out) >= 4:
                break
    return (prompt, out[:4], 0)

MATH = [ensure4(p, ch[g], ch[:g] + ch[g+1:]) for p, ch, g in MATH]
CODE = [ensure4(p, ch[g], ch[:g] + ch[g+1:]) for p, ch, g in CODE]
RU = [ensure4(p, ch[g], ch[:g] + ch[g+1:]) for p, ch, g in RU]
EN = [ensure4(p, ch[g], ch[:g] + ch[g+1:]) for p, ch, g in EN]

TASKS = {"MATH_LOGIC": MATH, "CODE": CODE, "RU": RU, "EN": EN}

def shuffled(tasks):
    out = {}
    for name, items in tasks.items():
        seed = sum(ord(c) * (i + 1) for i, c in enumerate(name))
        r = random.Random(seed)
        new = []
        for prompt, ch, gold in items:
            idx = list(range(len(ch))); r.shuffle(idx)
            new.append((prompt, [ch[i] for i in idx], idx.index(gold)))
        out[name] = new
    return out
TASKS = shuffled(TASKS)

cfg = T.build_config(Path("net/config-pretrain-199m-48k-cc.json"), "l3-full", 2048)
structure = model.init_params(jax.random.PRNGKey(0), cfg)

@jax.jit
def _mean_logp(params, ids):
    h = model.forward(params, cfg, ids[None, :], chunk_size=32, grad_ckpt_policy="none",
                      remat_policy="none", emit_logits=False, return_hidden=True)
    logits = h[0, :-1] @ params.embedding.T
    return jax.nn.log_softmax(logits, axis=-1)

def item_score(params, prompt, choices):
    p = TOK.encode(prompt).ids
    scores = []
    for c in choices:
        cids = TOK.encode(c).ids
        seq = [BOS] + p + cids
        ids = np.full((L,), PAD, dtype=np.int32); ids[:len(seq)] = seq[:L-1]
        logp = np.asarray(_mean_logp(params, jnp.asarray(ids)))
        start = len(p)
        lp = logp[start:start+len(cids), cids]
        scores.append(float(lp.mean()))
    return scores

CK = {"923": "/home/roman/gb10-shared/runs/pretrain-199m-domain-48k-j/checkpoints/step-00000923",
      "1000": "/home/roman/gb10-shared/runs/pretrain-199m-domain-48k-j2/checkpoints/step-00001000",
      "1080": "/home/roman/gb10-shared/runs/pretrain-199m-domain-48k-j2/checkpoints/step-00001080"}
res, per_item = {}, {}
for label, ck in CK.items():
    params = load_checkpoint(ck + "/params", target=structure)
    for task, items in TASKS.items():
        vec = []
        for prompt, ch, gold in items:
            vec.append(int(int(np.argmax(item_score(params, prompt, ch))) == gold))
        n = len(vec); acc = sum(vec)/n
        se = math.sqrt(max(acc*(1-acc), 1e-9)/n)
        res["%s:%s" % (label, task)] = {"acc": acc, "se": se, "n": n, "chance": 1/len(items[0][1])}
        per_item["%s:%s" % (label, task)] = vec
        print("%-5s %-10s acc=%.3f se=%.3f n=%3d chance=%.2f" % (label, task, acc, se, n, 1/len(items[0][1])), flush=True)

def mcnemar(a, b):
    from math import comb
    n01 = sum(1 for x, y in zip(a, b) if x and not y)
    n10 = sum(1 for x, y in zip(a, b) if y and not x)
    k = n01 + n10
    if k == 0: return 1.0, 0, 0
    p = 2 * sum(comb(k, i) for i in range(0, min(n01, n10)+1)) / 2**k
    return min(1.0, p), n01, n10

pairs = {}
for task in TASKS:
    a = per_item["923:%s" % task]; b = per_item["1080:%s" % task]
    d = (sum(b) - sum(a)) / len(a)
    diff = [y - x for x, y in zip(a, b)]
    sd = (sum((x - d)**2 for x in diff) / max(len(diff)-1, 1)) ** 0.5
    p, n01, n10 = mcnemar(a, b)
    se = sd / len(diff)**0.5
    pairs[task] = {"delta": d, "se": se, "mcnemar_p": p, "gain": n10, "loss": n01}
    print("PAIR 923->1080 %-10s delta=%+.3f se=%.3f p=%.3f (+%d/-%d)" % (task, d, se, p, n10, n01), flush=True)

json.dump({"summary": res, "pairs_923_1080": pairs, "per_item": per_item},
          open("/home/roman/gb10-shared/val-batches/ext_eval_v2.json", "w"))
print("ГОТОВО")
