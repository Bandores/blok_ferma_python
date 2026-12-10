"""Ойын симуляторы, синтетикалық деректер және ЖИ моделі."""
import random
import pandas as pd
from sklearn.linear_model import LogisticRegression

CROPS = {"wheat": ("🌾", 4), "carrot": ("🥕", 7), "pumpkin": ("🎃", 11)}
FEATURES = ["blocks", "loop", "condition", "error_rate", "harvest"]
BLOCKS = {  # id: (қазақша, по-русски)
    "right": ("Оңға", "Вправо"), "down": ("Төмен", "Вниз"),
    "wheat": ("Бидай егу", "Посадить пшеницу"), "carrot": ("Сәбіз егу", "Посадить морковь"),
    "pumpkin": ("Асқабақ егу", "Посадить тыкву"), "water": ("Суару", "Полить"),
    "harvest": ("Жинау", "Собрать"), "rep": ("Қайтала ×4", "Повторить ×4"),
    "ripe": ("Егер піссе", "Если созрело"), "empty": ("Егер бос болса", "Если пусто")}
CONTAINERS = ("rep", "ripe", "empty")

def block(kind):
    return {"k": kind, "body": []}

def flat(program):
    for b in program:
        yield b
        yield from flat(b["body"])

def simulate(program, limit=300):
    field, pos, steps, bad = [None] * 16, 0, 0, 0
    got = {k: 0 for k in CROPS}

    def ripe(c):
        return c is not None and c[1] >= CROPS[c[0]][1]

    def walk(items):
        for b in items:
            k = b["k"]
            if k == "rep":
                for _ in range(4):
                    yield from walk(b["body"])
            elif k == "ripe":
                if ripe(field[pos]):
                    yield from walk(b["body"])
            elif k == "empty":
                if field[pos] is None:
                    yield from walk(b["body"])
            else:
                yield k

    for k in walk(program):
        if steps >= limit:
            break
        steps += 1
        c = field[pos]
        if k == "right":
            pos = pos - pos % 4 + (pos + 1) % 4
        elif k == "down":
            pos = (pos + 4) % 16
        elif k in CROPS:
            if c is None:
                field[pos] = [k, 0]
            else:
                bad += 1
        elif k == "water":
            if c:
                c[1] += 3
            else:
                bad += 1
        elif ripe(c):
            got[c[0]] += 1
            field[pos] = None
        else:
            bad += 1
        for f in field:
            if f:
                f[1] += 1
    used = [b["k"] for b in flat(program)]
    row = {"blocks": len(used), "loop": int("rep" in used),
           "condition": int("ripe" in used or "empty" in used),
           "error_rate": round(bad / steps, 2) if steps else 1.0,
           "harvest": sum(got.values())}
    view = ["🚁" if i == pos else "⬛" if f is None else CROPS[f[0]][0] if ripe(f) else "🌱"
            for i, f in enumerate(field)]
    return row, view, got

def rubric(r):
    """0 алгоритм, 1 цикл, 2 шарт, 3 жақсы."""
    if r["error_rate"] > 0.3:
        return 0
    if not r["loop"]:
        return 1
    return 3 if r["condition"] else 2

def make_data(n, seed):
    rng, rows = random.Random(seed), []
    for _ in range(n):
        r = {"blocks": rng.randint(2, 20), "loop": int(rng.random() < .6),
             "condition": int(rng.random() < .55), "error_rate": round(rng.random() * .7, 2),
             "harvest": rng.randint(0, 10)}
        r["label"] = rng.randrange(4) if rng.random() < .08 else rubric(r)
        rows.append(r)
    return pd.DataFrame(rows)

def scale(df):
    return df[FEATURES] * [0.05, 1, 1, 5, 0.1]

def train_model(df):
    return LogisticRegression(C=100, max_iter=2000).fit(scale(df), df["label"])
