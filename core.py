"""Ойын симуляторы (Python AST интерпретаторы), деңгейлер және ЖИ моделі."""
import ast
import random
import pandas as pd
from sklearn.linear_model import LogisticRegression

CROPS = {
    "wheat": ("🌾", 4, {"kk": "Бидай", "ru": "Пшеница"}, {"kk": "4 қадамда піседі (+3 суару)", "ru": "Созревает за 4 шага (+3 полив)"}),
    "carrot": ("🥕", 7, {"kk": "Сәбіз", "ru": "Морковь"}, {"kk": "7 қадамда піседі (+3 суару)", "ru": "Созревает за 7 шагов (+3 полив)"}),
    "pumpkin": ("🎃", 11, {"kk": "Асқабақ", "ru": "Тыква"}, {"kk": "11 қадамда піседі (+3 суару)", "ru": "Созревает за 11 шагов (+3 полив)"}),
}

FEATURES = ["blocks", "loop", "condition", "error_rate", "harvest"]

ACTION_NAMES = {
    "right": ("Оңға · right()", "Вправо · right()"),
    "down": ("Төмен · down()", "Вниз · down()"),
    "wheat": ("Бидай егу · wheat()", "Посадить пшеницу · wheat()"),
    "carrot": ("Сәбіз егу · carrot()", "Посадить морковь · carrot()"),
    "pumpkin": ("Асқабақ егу · pumpkin()", "Посадить тыкву · pumpkin()"),
    "water": ("Суару · water()", "Полить · water()"),
    "harvest": ("Жинау · harvest()", "Собрать · harvest()"),
}

LEVELS = [
    {
        "id": "free",
        "title": {"kk": "Еркін режим (Негізгі мақсат)", "ru": "Свободный режим (Основная цель)"},
        "desc": {
            "kk": "Бір іске қосуда кемінде 3 бидай, 3 сәбіз және 2 асқабақ жинаңыз.",
            "ru": "Соберите за один запуск минимум 3 пшеницы, 3 моркови и 2 тыквы.",
        },
        "tip": {
            "kk": "for циклі мен if is_ripe() / if is_empty() шарттарын қолданыңыз.",
            "ru": "Используйте цикл for и условия if is_ripe() / if is_empty() для автоматизации.",
        },
        "target": {"wheat": 3, "carrot": 3, "pumpkin": 2},
        "starter_code": (
            "# Бір жолдағы 4 ұяшыққа бидай егіп, суарып, жинау мысалы:\n"
            "for i in range(4):\n"
            "    if is_empty():\n"
            "        plant('wheat')\n"
            "    water()\n"
            "    right()\n\n"
            "for i in range(4):\n"
            "    if is_ripe():\n"
            "        harvest()\n"
            "    right()\n"
        ),
    },
    {
        "id": "tut1",
        "title": {"kk": "Оқу 1: Алғашқы егін және суару", "ru": "Обучение 1: Первый посев и полив"},
        "desc": {
            "kk": "Бидай егіңіз, суарыңыз және піскен соң жинаңыз. Мақсат: 1 бидай.",
            "ru": "Посадите пшеницу, полейте и соберите после созревания. Цель: 1 пшеница.",
        },
        "tip": {
            "kk": "Бидай 4 қадамда піседі, ал water() бірден +3 өсу береді.",
            "ru": "Пшеница созревает за 4 шага, а water() сразу добавляет +3 к росту.",
        },
        "target": {"wheat": 1, "carrot": 0, "pumpkin": 0},
        "starter_code": (
            "# 1-мысал: қарапайым тізбекті алгоритм\n"
            "plant('wheat')\n"
            "water()\n"
            "right()\n"
            "down()\n"
            "harvest()\n"
        ),
    },
    {
        "id": "tut2",
        "title": {"kk": "Оқу 2: for циклі және if шарты", "ru": "Обучение 2: Цикл for и условие if"},
        "desc": {
            "kk": "for циклі мен is_empty() / is_ripe() шарттары арқылы кемінде 2 сәбіз жинаңыз.",
            "ru": "Соберите минимум 2 моркови, используя цикл for и проверки is_empty() / is_ripe().",
        },
        "tip": {
            "kk": "Сәбізге 7 өсу бірлігі керек. Екі рет water() қолдансаңыз тезірек піседі.",
            "ru": "Моркови нужно 7 единиц роста. Два полива water() ускорят созревание.",
        },
        "target": {"wheat": 0, "carrot": 2, "pumpkin": 0},
        "starter_code": (
            "# 2-мысал: цикл және шартты тексеру\n"
            "for i in range(4):\n"
            "    if is_empty():\n"
            "        plant('carrot')\n"
            "        water()\n"
            "        water()\n"
            "    right()\n\n"
            "for i in range(4):\n"
            "    if is_ripe():\n"
            "        harvest()\n"
            "    right()\n"
        ),
    },
    {
        "id": "lvl1",
        "title": {"kk": "Деңгей 1: Дәнді алқап (3 бидай)", "ru": "Уровень 1: Зерновое поле (3 пшеницы)"},
        "desc": {
            "kk": "Кемінде 3 бидай жинайтын Python кодын жазыңыз.",
            "ru": "Напишите программу на Python, которая соберёт минимум 3 пшеницы.",
        },
        "tip": {
            "kk": "Қате әрекеттерді болдырмау үшін if is_empty(): және if is_ripe(): қолданыңыз.",
            "ru": "Используйте if is_empty(): и if is_ripe():, чтобы не совершать ошибочных действий.",
        },
        "target": {"wheat": 3, "carrot": 0, "pumpkin": 0},
        "starter_code": (
            "# Кемінде 3 бидай жинаңыз\n"
            "for i in range(4):\n"
            "    pass\n"
        ),
    },
    {
        "id": "lvl2",
        "title": {"kk": "Деңгей 2: Асқабақ бақшасы (2 асқабақ)", "ru": "Уровень 2: Тыквенный участок (2 тыквы)"},
        "desc": {
            "kk": "Асқабақ 11 қадамда піседі. Кемінде 2 асқабақ жинаңыз.",
            "ru": "Тыква созревает за 11 единиц роста. Соберите минимум 2 тыквы.",
        },
        "tip": {
            "kk": "Асқабақты 3 рет суарып (3×3 = +9), 2 қадам күтсеңіз 11-ге жетеді.",
            "ru": "Три полива water() дают +9 к росту, ещё 2 шага — и тыква готова к сбору.",
        },
        "target": {"wheat": 0, "carrot": 0, "pumpkin": 2},
        "starter_code": (
            "# Кемінде 2 асқабақ жинаңыз\n"
            "for i in range(2):\n"
            "    pass\n"
        ),
    },
]


class CodeSyntaxOrRuntimeError(Exception):
    """Оқушы кодындағы синтаксистік немесе орындалу қатесі."""


def _analyze_ast(tree):
    """Код құрылымын талдау: командалар саны, цикл және шарт бар-жоғы."""
    statements = 0
    has_loop = 0
    has_cond = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.While)):
            has_loop = 1
            statements += 1
        elif isinstance(node, ast.If):
            has_cond = 1
            statements += 1
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            statements += 1
    return max(1, statements), has_loop, has_cond


def simulate_python(code_text, limit=300):
    """Оқушының Python кодын қауіпсіз AST арқылы орындайды."""
    try:
        tree = ast.parse(code_text or "")
    except SyntaxError as exc:
        raise CodeSyntaxOrRuntimeError(
            f"Синтаксическая ошибка в строке {exc.lineno}: {exc.msg}"
        ) from exc

    blocks_cnt, has_loop, has_cond = _analyze_ast(tree)

    field, pos, steps, bad = [None] * 16, 0, 0, 0
    got = {k: 0 for k in CROPS}
    frames = []
    env = {}

    def ripe(c):
        return c is not None and c[1] >= CROPS[c[0]][1]

    def snapshot(action_key, is_bad):
        cells = []
        for i, f in enumerate(field):
            if f is None:
                state, icon, progress, needed, crop_key = "empty", "⬛", 0, 0, None
            else:
                crop_key = f[0]
                progress = f[1]
                needed = CROPS[crop_key][1]
                if ripe(f):
                    state, icon = "ripe", CROPS[crop_key][0]
                else:
                    state, icon = "growing", "🌱"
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

    def exec_action(k):
        nonlocal pos, steps, bad
        if steps >= limit:
            return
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

    def eval_expr(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id == "True":
                return True
            if node.id == "False":
                return False
            raise CodeSyntaxOrRuntimeError(f"Неизвестная переменная: '{node.id}'")
        if isinstance(node, ast.UnaryOp):
            val = eval_expr(node.operand)
            if isinstance(node.op, ast.Not):
                return not val
            if isinstance(node.op, ast.USub):
                return -val
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return all(eval_expr(v) for v in node.values)
            if isinstance(node.op, ast.Or):
                return any(eval_expr(v) for v in node.values)
        if isinstance(node, ast.Compare):
            left = eval_expr(node.left)
            for op, comp in zip(node.ops, node.comparators):
                right = eval_expr(comp)
                ok = (
                    (left == right) if isinstance(op, ast.Eq)
                    else (left != right) if isinstance(op, ast.NotEq)
                    else (left < right) if isinstance(op, ast.Lt)
                    else (left <= right) if isinstance(op, ast.LtE)
                    else (left > right) if isinstance(op, ast.Gt)
                    else (left >= right) if isinstance(op, ast.GtE)
                    else False
                )
                if not ok:
                    return False
                left = right
            return True
        if isinstance(node, ast.BinOp):
            lval, rval = eval_expr(node.left), eval_expr(node.right)
            if isinstance(node.op, ast.Add):
                return lval + rval
            if isinstance(node.op, ast.Sub):
                return lval - rval
            if isinstance(node.op, ast.Mult):
                return lval * rval
            if isinstance(node.op, ast.Mod):
                return lval % rval
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id
            args = [eval_expr(a) for a in node.args]
            if fname == "range":
                if len(args) == 1:
                    return range(min(int(args[0]), 64))
                if len(args) == 2:
                    return range(int(args[0]), min(int(args[1]), 64))
                raise CodeSyntaxOrRuntimeError("range() принимает 1 или 2 числа")
            if fname == "is_ripe":
                return ripe(field[pos])
            if fname == "is_empty":
                return field[pos] is None
            if fname == "right":
                exec_action("right")
                return None
            if fname == "down":
                exec_action("down")
                return None
            if fname == "water":
                exec_action("water")
                return None
            if fname == "harvest":
                exec_action("harvest")
                return None
            if fname in CROPS:
                exec_action(fname)
                return None
            if fname == "plant":
                if not args or args[0] not in CROPS:
                    raise CodeSyntaxOrRuntimeError(
                        "plant() принимает 'wheat', 'carrot' или 'pumpkin'"
                    )
                exec_action(args[0])
                return None
            raise CodeSyntaxOrRuntimeError(f"Неизвестная команда: {fname}()")
        raise CodeSyntaxOrRuntimeError(f"Неподдерживаемое выражение в строке {getattr(node, 'lineno', '?')}")

    def run_stmts(stmts):
        for stmt in stmts:
            if steps >= limit:
                break
            if isinstance(stmt, ast.Pass):
                continue
            elif isinstance(stmt, ast.Expr):
                eval_expr(stmt.value)
            elif isinstance(stmt, ast.Assign):
                if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    env[stmt.targets[0].id] = eval_expr(stmt.value)
                else:
                    raise CodeSyntaxOrRuntimeError("Поддерживается простое присваивание x = ...")
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                cur = env.get(stmt.target.id, 0)
                add_v = eval_expr(stmt.value)
                if isinstance(stmt.op, ast.Add):
                    env[stmt.target.id] = cur + add_v
                elif isinstance(stmt.op, ast.Sub):
                    env[stmt.target.id] = cur - add_v
            elif isinstance(stmt, ast.If):
                if eval_expr(stmt.test):
                    run_stmts(stmt.body)
                else:
                    run_stmts(stmt.orelse)
            elif isinstance(stmt, ast.For):
                if not isinstance(stmt.target, ast.Name):
                    raise CodeSyntaxOrRuntimeError("В цикле for используйте простую переменную (например, for i in range(4):)")
                iterable = eval_expr(stmt.iter)
                for item in iterable:
                    if steps >= limit:
                        break
                    env[stmt.target.id] = item
                    run_stmts(stmt.body)
            elif isinstance(stmt, ast.While):
                guard = 0
                while eval_expr(stmt.test) and steps < limit:
                    guard += 1
                    if guard > limit:
                        raise CodeSyntaxOrRuntimeError("Слишком много итераций в цикле while")
                    run_stmts(stmt.body)
            else:
                raise CodeSyntaxOrRuntimeError(f"Неподдерживаемая конструкция в строке {getattr(stmt, 'lineno', '?')}")

    run_stmts(tree.body)

    row = {
        "blocks": blocks_cnt,
        "loop": has_loop,
        "condition": has_cond,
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