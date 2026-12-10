"""Ойын симуляторы, синтетикалық деректер, деңгейлер және ЖИ моделі."""
import random
import pandas as pd
from sklearn.linear_model import LogisticRegression

CROPS = {
    "wheat": ("🌾", 4, {"kk": "Бидай", "ru": "Пшеница"}, {"kk": "4 қадамда піседі (+3 суару)", "ru": "Созревает за 4 шага (+3 полив)"}),
    "carrot": ("🥕", 7, {"kk": "Сәбіз", "ru": "Морковь"}, {"kk": "7 қадамда піседі (+3 суару)", "ru": "Созревает за 7 шагов (+3 полив)"}),
    "pumpkin": ("🎃", 11, {"kk": "Асқабақ", "ru": "Тыква"}, {"kk": "11 қадамда піседі (+3 суару)", "ru": "Созревает за 11 шагов (+3 полив)"}),
}

FEATURES = ["blocks", "loop", "condition", "error_rate", "harvest"]

BLOCKS = {
    "right": ("Оңға", "Вправо"),
    "down": ("Төмен", "Вниз"),
    "wheat": ("Бидай егу", "Посадить пшеницу"),
    "carrot": ("Сәбіз егу", "Посадить морковь"),
    "pumpkin": ("Асқабақ егу", "Посадить тыкву"),
    "water": ("Суару", "Полить"),
    "harvest": ("Жинау", "Собрать"),
    "rep": ("Қайтала ×4", "Повторить ×4"),
    "ripe": ("Егер піссе", "Если созрело"),
    "empty": ("Егер бос болса", "Если пусто"),
}

CONTAINERS = ("rep", "ripe", "empty")

LEVELS = [
    {
        "id": "free",
        "title": {"kk": "Еркін режим (Негізгі мақсат)", "ru": "Свободный режим (Основная цель)"},
        "desc": {
            "kk": "Бір іске қосуда кемінде 3 бидай, 3 сәбіз және 2 асқабақ жинаңыз.",
            "ru": "Соберите за один запуск минимум 3 пшеницы, 3 моркови и 2 тыквы.",
        },
        "tip": {
            "kk": "Өсімдіктер әр қадам сайын 1 бірлікке өседі, ал «Суару» +3 қосады.",
            "ru": "Растения растут на +1 каждый шаг, а «Полить» добавляет +3 к росту.",
        },
        "target": {"wheat": 3, "carrot": 3, "pumpkin": 2},
        "example_prog": [
            {"k": "wheat", "body": []},
            {"k": "water", "body": []},
            {"k": "right", "body": []},
            {"k": "carrot", "body": []},
            {"k": "water", "body": []},
            {"k": "water", "body": []},
            {"k": "right", "body": []},
            {"k": "pumpkin", "body": []},
            {"k": "water", "body": []},
            {"k": "water", "body": []},
            {"k": "water", "body": []},
        ],
    },
    {
        "id": "tut1",
        "title": {"kk": "Оқу 1: Алғашқы егін және суару", "ru": "Обучение 1: Первый посев и полив"},
        "desc": {
            "kk": "0-ұяшыққа бидай егіңіз, суарыңыз (қадамдар өсуге көмектеседі) және піскен соң жинаңыз. Мақсат: 1 бидай.",
            "ru": "Посадите пшеницу в клетке 0, полейте (шаги тоже продвигают рост) и соберите после созревания. Цель: 1 пшеница.",
        },
        "tip": {
            "kk": "Бидайға 4 өсу бірлігі керек. Егер суарсаңыз (+3) және 1-2 қадам жасасаңыз, ол тез піседі.",
            "ru": "Пшенице нужно 4 единицы роста. Полейте (+3) и сделайте пару шагов или действий, чтобы собрать.",
        },
        "target": {"wheat": 1, "carrot": 0, "pumpkin": 0},
        "example_prog": [
            {"k": "wheat", "body": []},
            {"k": "water", "body": []},
            {"k": "right", "body": []},
            {"k": "down", "body": []},
            {"k": "harvest", "body": []},
        ],
    },
    {
        "id": "tut2",
        "title": {"kk": "Оқу 2: Цикл және «Егер бос болса»", "ru": "Обучение 2: Цикл и «Если пусто»"},
        "desc": {
            "kk": "«Қайтала ×4» ішінде «Егер бос болса» шартымен сәбіз егіп, оңға жылжыңыз. Мақсат: 2 сәбіз.",
            "ru": "Используйте «Повторить ×4» с условием «Если пусто» для посадки моркови и движения вправо. Цель: 2 моркови.",
        },
        "tip": {
            "kk": "Шарт бос ұяшыққа қайта егу қатесінен («error_rate») сақтайды.",
            "ru": "Проверка пустой клетки защищает от лишней посадки в занятую клетку и снижает число ошибок.",
        },
        "target": {"wheat": 0, "carrot": 2, "pumpkin": 0},
        "example_prog": [
            {
                "k": "rep",
                "body": [
                    {"k": "empty", "body": [{"k": "carrot", "body": []}]},
                    {"k": "water", "body": []},
                    {"k": "water", "body": []},
                    {"k": "right", "body": []},
                ],
            },
            {"k": "harvest", "body": []},
        ],
    },
    {
        "id": "lvl1",
        "title": {"kk": "Деңгей 1: Дәнді алқап (Бидай)", "ru": "Уровень 1: Зерновое поле (Пшеница)"},
        "desc": {
            "kk": "Тек қана 3 бидай жинаңыз (сәбіз бен асқабақ міндетті емес). Циклды қолданып көріңіз.",
            "ru": "Соберите минимум 3 пшеницы за один запуск. Попробуйте сократить действия через цикл.",
        },
        "tip": {
            "kk": "Піспеген дақылды жинауға тырысу қате («bad») ретінде есептеледі.",
            "ru": "Попытка собрать несозревшее растение считается ошибочным действием.",
        },
        "target": {"wheat": 3, "carrot": 0, "pumpkin": 0},
        "example_prog": None,
    },
    {
        "id": "lvl2",
        "title": {"kk": "Деңгей 2: Асқабақ бақшасы", "ru": "Уровень 2: Тыквенный участок"},
        "desc": {
            "kk": "Асқабақ ұзақ өседі (11 бірлік). Оны 2 дана жинап, «Егер піссе» шартын қолданыңыз.",
            "ru": "Тыква растёт дольше других культур (11 единиц). Соберите минимум 2 тыквы и примените «Если созрело».",
        },
        "tip": {
            "kk": "«Суару» өсуді +3 жылдамдатады, ал «Егер піссе» піспеген өсімдікті босқа жинаудан сақтайды.",
            "ru": "«Полить» ускоряет рост на +3, а «Если созрело» не даёт собрать раньше времени.",
        },
        "target": {"wheat": 0, "carrot": 0, "pumpkin": 2},
        "example_prog": None,
    },
]


def block(kind):
    return {"k": kind, "body": []}


def flat(program):
    for b in program:
        yield b
        yield from flat(b["body"])


def simulate(program, limit=300):
    field, pos, steps, bad = [None] * 16, 0, 0, 0
    got = {k: 0 for k in CROPS}
    frames = []

    def ripe(c):
        return c is not None and c[1] >= CROPS[c[0]][1]

    def snapshot(action_key, is_bad):
        cells = []
        for i, f in enumerate(field):
            if f is None:
                state = "empty"
                icon = "⬛"
                progress = 0
                needed = 0
                crop_key = None
            else:
                crop_key = f[0]
                progress = f[1]
                needed = CROPS[crop_key][1]
                if ripe(f):
                    state = "ripe"
                    icon = CROPS[crop_key][0]
                else:
                    state = "growing"
                    icon = "🌱"
            cells.append({
                "index": i,
                "has_drone": i == pos,
                "state": state,
                "icon": icon,
                "crop": crop_key,
                "progress": progress,
                "needed": needed,
            })
        frames.append({
            "step": steps,
            "pos": pos,
            "action": action_key,
            "bad": is_bad,
            "cells": cells,
            "got": dict(got),
        })

    def exec_step(k):
        nonlocal pos, steps, bad
        if steps >= limit:
            return False
        steps += 1
        is_bad = False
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
                is_bad = True
        elif k == "water":
            if c:
                c[1] += 3
            else:
                bad += 1
                is_bad = True
        elif k == "harvest":
            if ripe(c):
                got[c[0]] += 1
                field[pos] = None
            else:
                bad += 1
                is_bad = True
        else:
            bad += 1
            is_bad = True

        for f in field:
            if f:
                f[1] += 1

        snapshot(k, is_bad)
        return True

    def run_items(items):
        for b in items:
            if steps >= limit:
                break
            k = b["k"]
            if k == "rep":
                for _ in range(4):
                    if steps >= limit:
                        break
                    run_items(b["body"])
            elif k == "ripe":
                if ripe(field[pos]):
                    run_items(b["body"])
            elif k == "empty":
                if field[pos] is None:
                    run_items(b["body"])
            else:
                exec_step(k)

    run_items(program)

    used = [b["k"] for b in flat(program)]
    row = {
        "blocks": len(used),
        "loop": int("rep" in used),
        "condition": int("ripe" in used or "empty" in used),
        "error_rate": round(bad / steps, 2) if steps else 1.0,
        "harvest": sum(got.values()),
    }
    view = [
        "🚁" if i == pos else "⬛" if f is None else CROPS[f[0]][0] if ripe(f) else "🌱"
        for i, f in enumerate(field)
    ]
    return row, view, got, frames


def check_target(got, target):
    return all(got.get(k, 0) >= req for k, req in target.items())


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
        r = {
            "blocks": rng.randint(2, 20),
            "loop": int(rng.random() < 0.6),
            "condition": int(rng.random() < 0.55),
            "error_rate": round(rng.random() * 0.7, 2),
            "harvest": rng.randint(0, 10),
        }
        r["label"] = rng.randrange(4) if rng.random() < 0.08 else rubric(r)
        rows.append(r)
    return pd.DataFrame(rows)


def scale(df):
    return df[FEATURES] * [0.05, 1, 1, 5, 0.1]


def train_model(df):
    return LogisticRegression(C=100, max_iter=2000).fit(scale(df), df["label"])