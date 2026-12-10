import time
import pandas as pd
import streamlit as st
from core import (
    BLOCKS,
    CROPS,
    CONTAINERS,
    FEATURES,
    LEVELS,
    block,
    check_target,
    flat,
    rubric,
    scale,
    simulate,
    train_model,
)

st.set_page_config(page_title="Блок-ферма", page_icon="🌾", layout="wide")

S = st.session_state
S.setdefault("lang", "ru")
S.setdefault("prog", [])
S.setdefault("log", [])
S.setdefault("level_id", LEVELS[0]["id"])
S.setdefault("anim_idx", 0)
S.setdefault("playing", False)

is_ru = S["lang"] == "ru"


def T(kk, rus):
    return rus if is_ru else kk


def bname(k):
    return BLOCKS[k][1 if is_ru else 0]


@st.cache_resource
def load():
    train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    return train_model(train), test


model, test = load()
predict = lambda df: model.predict(scale(df))

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 2rem;
    }
    [data-testid="stSidebar"] {
        display: none;
    }
    .lang-pill-note {
        font-size: 0.82rem;
        color: #5a6772;
        margin-bottom: 0.25rem;
    }
    .rules-card {
        background: linear-gradient(135deg, #f4fbf6 0%, #eef7ff 100%);
        border: 1px solid #cce3d4;
        border-radius: 14px;
        padding: 14px 18px;
        margin-bottom: 12px;
    }
    .crop-badge {
        display: inline-block;
        background: #ffffff;
        border: 1px solid #dbe6df;
        border-radius: 10px;
        padding: 6px 10px;
        margin: 4px 6px 4px 0;
        font-size: 0.9rem;
    }
    .farm-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(84px, 128px));
        gap: 10px;
        justify-content: start;
        margin: 8px 0 14px 0;
    }
    .farm-cell {
        position: relative;
        height: 104px;
        border-radius: 16px;
        border: 2px solid #c8d8cc;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        box-shadow: 0 3px 8px rgba(24, 52, 34, 0.08);
        transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
        user-select: none;
    }
    .farm-cell:hover {
        transform: translateY(-2px);
    }
    .farm-cell.empty {
        background: linear-gradient(160deg, #6e5239 0%, #573f2a 100%);
        border-color: #463220;
        color: #f3e8dc;
    }
    .farm-cell.growing {
        background: linear-gradient(160deg, #e7f6e9 0%, #cdebd2 100%);
        border-color: #6ab07a;
        color: #1d4427;
    }
    .farm-cell.ripe {
        background: linear-gradient(160deg, #fff5cc 0%, #ffe082 100%);
        border-color: #e09f1f;
        color: #4a3000;
        animation: pulseRipe 1.6s ease-in-out infinite;
    }
    .farm-cell.has-drone {
        border-color: #1f78ff;
        box-shadow: 0 0 0 3px rgba(31, 120, 255, 0.28), 0 6px 14px rgba(31, 120, 255, 0.18);
        transform: scale(1.03);
    }
    .farm-cell.bad-flash {
        border-color: #d93829 !important;
        box-shadow: 0 0 0 3px rgba(217, 56, 41, 0.35) !important;
    }
    @keyframes pulseRipe {
        0%, 100% { box-shadow: 0 0 0 0 rgba(224, 159, 31, 0.25); }
        50% { box-shadow: 0 0 0 6px rgba(224, 159, 31, 0.0); }
    }
    .cell-idx {
        position: absolute;
        top: 6px;
        left: 9px;
        font-size: 0.72rem;
        opacity: 0.72;
        font-weight: 600;
    }
    .cell-drone {
        position: absolute;
        top: 5px;
        right: 8px;
        font-size: 1.15rem;
    }
    .cell-icon {
        font-size: 2.25rem;
        line-height: 1.1;
        margin-top: 4px;
    }
    .cell-bar {
        font-size: 0.76rem;
        font-weight: 700;
        margin-top: 4px;
        padding: 1px 7px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.72);
        color: #233329;
    }
    .farm-cell.empty .cell-bar {
        background: rgba(255, 255, 255, 0.14);
        color: #f5ece2;
    }
    .basket-row {
        display: flex;
        gap: 12px;
        flex-wrap: wrap;
        margin: 8px 0 12px 0;
    }
    .basket-pill {
        background: #fff9eb;
        border: 1.5px solid #ecc66a;
        border-radius: 12px;
        padding: 8px 14px;
        font-size: 1.05rem;
        font-weight: 700;
        color: #36290e;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Компактный переключатель языка в правом верхнем углу
hdr_left, hdr_right = st.columns([6.5, 1.5], vertical_alignment="center")
with hdr_left:
    st.markdown(f"## 🌾 {T('Блок-ферма', 'Блок-ферма')}")
with hdr_right:
    choice = st.segmented_control(
        label=T("Тіл", "Язык"),
        options=["kk", "ru"],
        default=S["lang"],
        format_func=lambda code: "ҚАЗ" if code == "kk" else "РУС",
        label_visibility="collapsed",
    )
    if choice and choice != S["lang"]:
        S["lang"] = choice
        S["playing"] = False
        st.rerun()

CLASSES = T(
    ["Алгоритм қиын", "Цикл қажет", "Шарт қажет", "Жақсы меңгерген"],
    ["Трудности с алгоритмом", "Нужны циклы", "Нужны условия", "Хорошо освоил"],
)
ADVICE = T(
    [
        "Бағдарламаны қадамдап талдатып, қысқа алгоритм тапсырмасын беру.",
        "Қайталанатын командаларды циклмен қысқартуды тапсыру.",
        "Пісуді тексеретін шартты тапсырма беру.",
        "Күрделірек мақсат қою: аз блокпен көп өнім.",
    ],
    [
        "Разобрать программу по шагам и дать короткое задание на алгоритм.",
        "Предложить сократить повторы циклом.",
        "Дать задание с проверкой созревания.",
        "Усложнить цель: больше урожая меньшим числом блоков.",
    ],
)

game_tab, batch_tab, check_tab = st.tabs(
    [
        T("🎮 Ойын және деңгейлер", "🎮 Игра и уровни"),
        T("📂 Файл жүктеу", "📂 Загрузка файла"),
        T("🤖 Модельді тексеру", "🤖 Проверка модели"),
    ]
)

level_map = {lvl["id"]: lvl for lvl in LEVELS}

with game_tab:
    # Выбор уровня / обучающих примеров
    lvl_col, ex_col = st.columns([3, 2], vertical_alignment="bottom")
    with lvl_col:
        selected_id = st.selectbox(
            T("Деңгей немесе оқу мысалы", "Уровень или обучающий пример"),
            options=[lvl["id"] for lvl in LEVELS],
            index=[lvl["id"] for lvl in LEVELS].index(S["level_id"]) if S["level_id"] in level_map else 0,
            format_func=lambda lid: level_map[lid]["title"]["ru" if is_ru else "kk"],
        )
        S["level_id"] = selected_id

    cur_lvl = level_map[S["level_id"]]
    with ex_col:
        if cur_lvl["example_prog"] is not None:
            if st.button(
                T("✨ Мысал бағдарламаны жүктеу", "✨ Загрузить пример программы"),
                use_container_width=True,
            ):
                S["prog"] = [
                    {
                        "k": item["k"],
                        "body": [
                            {
                                "k": sub["k"],
                                "body": [{"k": s2["k"], "body": []} for s2 in sub.get("body", [])],
                            }
                            for sub in item.get("body", [])
                        ],
                    }
                    for item in cur_lvl["example_prog"]
                ]
                S["playing"] = False
                S["anim_idx"] = 0
                S.pop("last", None)
                st.rerun()

    st.info(
        f"**{cur_lvl['title']['ru' if is_ru else 'kk']}** — {cur_lvl['desc']['ru' if is_ru else 'kk']}

"
        f"💡 *{cur_lvl['tip']['ru' if is_ru else 'kk']}*"
    )

    # ИГРА ОТОБРАЖАЕТСЯ ПЕРВОЙ И КРУПНО В ОСНОВНОЙ ОБЛАСТИ
    board_col, ctrl_col = st.columns([1.35, 1.0], gap="large")

    with board_col:
        st.markdown(f"### 🗺️ {T('Ферма алаңы (4×4)', 'Поле фермы (4×4)')}")

        if "last" in S:
            row, view, got, frames = S["last"]
            max_idx = max(0, len(frames) - 1)
            S["anim_idx"] = min(max(0, S["anim_idx"]), max_idx)

            step_ctrl1, step_ctrl2, step_ctrl3 = st.columns([1, 1, 2])
            if step_ctrl1.button(T("⏮ Басы", "⏮ Начало"), use_container_width=True):
                S["anim_idx"] = 0
                S["playing"] = False
                st.rerun()
            if step_ctrl2.button(
                T("⏸ Тоқтату", "⏸ Пауза") if S["playing"] else T("🎞 Анимация", "🎞 Анимация"),
                use_container_width=True,
            ):
                S["playing"] = not S["playing"]
                st.rerun()
            with step_ctrl3:
                S["anim_idx"] = st.slider(
                    T("Қадам", "Шаг"),
                    min_value=0,
                    max_value=max_idx,
                    value=S["anim_idx"],
                    label_visibility="collapsed",
                )

            cur_frame = frames[S["anim_idx"]] if frames else None
            if cur_frame:
                act_label = bname(cur_frame["action"]) if cur_frame["action"] in BLOCKS else str(cur_frame["action"])
                bad_tag = T(" · ⚠️ Қате әрекет", " · ⚠️ Ошибочное действие") if cur_frame["bad"] else ""
                st.caption(
                    f"{T('Қадам', 'Шаг')}: **{cur_frame['step']} / {len(frames)}** · "
                    f"{T('Команда', 'Команда')}: **{act_label}**{bad_tag}"
                )
                cells_html = ['<div class="farm-grid">']
                for cell in cur_frame["cells"]:
                    cls = ["farm-cell", cell["state"]]
                    if cell["has_drone"]:
                        cls.append("has-drone")
                    if cell["has_drone"] and cur_frame["bad"]:
                        cls.append("bad-flash")
                    prog_txt = (
                        f"{min(cell['progress'], cell['needed'])}/{cell['needed']}"
                        if cell["state"] in ("growing", "ripe")
                        else T("Бос", "Пусто")
                    )
                    drone_html = '<span class="cell-drone">🚁</span>' if cell["has_drone"] else ""
                    cells_html.append(
                        f'<div class="{" ".join(cls)}">'
                        f'<span class="cell-idx">#{cell["index"]}</span>'
                        f"{drone_html}"
                        f'<div class="cell-icon">{cell["icon"]}</div>'
                        f'<div class="cell-bar">{prog_txt}</div>'
                        f"</div>"
                    )
                cells_html.append("</div>")
                st.markdown("".join(cells_html), unsafe_allow_html=True)

                cur_got = cur_frame["got"]
            else:
                cur_got = got
        else:
            # Стартовое крупное поле до запуска
            init_html = ['<div class="farm-grid">']
            for idx in range(16):
                drone_cls = " has-drone" if idx == 0 else ""
                drone_icon = '<span class="cell-drone">🚁</span>' if idx == 0 else ""
                init_html.append(
                    f'<div class="farm-cell empty{drone_cls}">'
                    f'<span class="cell-idx">#{idx}</span>'
                    f"{drone_icon}"
                    f'<div class="cell-icon">⬛</div>'
                    f'<div class="cell-bar">{T("Бос", "Пусто")}</div>'
                    f"</div>"
                )
            init_html.append("</div>")
            st.markdown("".join(init_html), unsafe_allow_html=True)
            cur_got = {"wheat": 0, "carrot": 0, "pumpkin": 0}

        # Корзина урожая
        target = cur_lvl["target"]
        st.markdown(f"####🧺 {T('Жиналған өнім (мақсатпен салыстыру)', 'Собранный урожай (сравнение с целью)')}")
        basket_html = ['<div class="basket-row">']
        for k, meta in CROPS.items():
            emoji = meta[0]
            cname = meta[2]["ru" if is_ru else "kk"]
            have_val = cur_got.get(k, 0)
            req_val = target.get(k, 0)
            req_str = f" / {T('мақсат', 'цель')} ≥ {req_val}" if req_val > 0 else ""
            basket_html.append(f'<div class="basket-pill">{emoji} {cname}: {have_val}{req_str}</div>')
        basket_html.append("</div>")
        st.markdown("".join(basket_html), unsafe_allow_html=True)

        if "last" in S:
            row, view, got, frames = S["last"]
            if check_target(got, target):
                st.success(T("🎉 Деңгей мақсаты орындалды!", "🎉 Цель уровня достигнута!"))
            else:
                st.warning(
                    T(
                        "Мақсат әлі толық орындалған жоқ. Командаларды толықтырып, қайта іске қосыңыз.",
                        "Цель уровня ещё не достигнута. Доработайте программу и запустите снова.",
                    )
                )

            df_row = pd.DataFrame([row])
            c = int(predict(df_row)[0])
            conf = float(model.predict_proba(scale(df_row)).max())
            st.info(
                f"{T('ЖИ бағасы', 'Оценка ИИ')}: **{CLASSES[c]}** ({conf:.0%})

"
                f"{T('Мұғалімге кеңес', 'Рекомендация учителю')}: {ADVICE[c]}"
            )

    with ctrl_col:
        st.markdown(f"### 🧩 {T('Алгоритм құрастырушы', 'Конструктор алгоритма')}")
        boxes = [b for b in flat(S["prog"]) if b["k"] in CONTAINERS]
        where = st.selectbox(
            T("Қайда қосу", "Куда добавить блок"),
            range(len(boxes) + 1),
            format_func=lambda i: T("Негізгі бағдарлама", "Основная программа")
            if i == 0
            else f"{i}. {bname(boxes[i - 1]['k'])}",
        )

        btn_cols = st.columns(2)
        for i, k in enumerate(BLOCKS):
            if btn_cols[i % 2].button(bname(k), key=f"blk_{k}", use_container_width=True):
                target_list = S["prog"] if where == 0 else boxes[where - 1]["body"]
                target_list.append(block(k))
                S["playing"] = False
                st.rerun()

        def render_prog(items, depth=0):
            lines = []
            for b in items:
                lines.append("    " * depth + bname(b["k"]))
                if b["body"]:
                    lines.append(render_prog(b["body"], depth + 1))
            return "
".join(lines)

        st.code(render_prog(S["prog"]) or T("(бағдарлама бос)", "(программа пуста)"), language=None)

        act1, act2 = st.columns(2)
        if act1.button(T("🗑️ Тазалау", "🗑️ Очистить"), use_container_width=True):
            S["prog"] = []
            S["playing"] = False
            S["anim_idx"] = 0
            S.pop("last", None)
            st.rerun()

        if act2.button(
            T("▶ Іске қосу", "▶ Запустить"),
            type="primary",
            disabled=not S["prog"],
            use_container_width=True,
        ):
            row, view, got, frames = simulate(S["prog"])
            S["last"] = (row, view, got, frames)
            S["log"].append(row)
            S["anim_idx"] = 0
            S["playing"] = len(frames) > 1
            st.rerun()

    st.divider()

    # Правила игры и условия по каждой культуре
    st.markdown(f"### 📖 {T('Ойын ережелері және дақылдар шарттары', 'Правила игры и условия для каждой культуры')}")
    st.markdown(
        f"""
        <div class="rules-card">
            <p><b>{T('Қалай ойнайды:', 'Как играть:')}</b>
            {T(
                'Дрон 4×4 өрісіндегі (0–15 ұяшық) блоктық бағдарлама бойынша қозғалады. Әрбір орындалған қадамда барлық өсіп тұрған өсімдіктің өсу мәні +1-ге артады. Мақсат — қажетті өнімді жинап, қате әрекеттерді (бос жерді суару/жинау, бос емес жерге қайта егу, піспеген өнімді жинау) азайту.',
                'Дрон перемещается по полю 4×4 (клетки 0–15) согласно составленному алгоритму. На каждом шаге рост всех посаженных культур увеличивается на +1. Цель — собрать нужный урожай и избегать ошибочных действий (полив или сбор пустой клетки, посадка в занятую клетку, сбор несозревшего растения).'
            )}</p>
            <p><b>{T('Логикалық блоктар:', 'Циклы и условия:')}</b>
            {T(
                '«Қайтала ×4» ішкі блоктарды 4 рет орындайды. «Егер піссе» ағымдағы ұяшықтағы өсімдік піскенде ғана іске қосылады. «Егер бос болса» ұяшық бос болғанда ғана орындалады.',
                '«Повторить ×4» выполняет вложенные блоки 4 раза. «Если созрело» срабатывает только тогда, когда культура в текущей клетке готова к сбору. «Если пусто» выполняется только в пустой клетке.'
            )}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    crop_cols = st.columns(3)
    for idx, (ckey, cmeta) in enumerate(CROPS.items()):
        emoji, req_growth, names, cond_txt = cmeta
        with crop_cols[idx]:
            st.markdown(
                f"**{emoji} {names['ru' if is_ru else 'kk']}**

"
                f"- {T('Пісу шегі', 'Порог созревания')}: **{req_growth}** {T('өсу бірлігі', 'ед. роста')}
"
                f"- {T('Суару әсері', 'Эффект полива')}: **+3** {T('өсу бірлігі', 'ед. роста')}
"
                f"- {T('Шарт', 'Условие')}: {cond_txt['ru' if is_ru else 'kk']}"
            )

    if S["log"]:
        st.markdown(f"### 📊 {T('Іске қосу журналы', 'Журнал запусков')}")
        log_df = pd.DataFrame(S["log"])
        st.dataframe(log_df, use_container_width=True)
        st.download_button(
            T("CSV жүктеу", "Скачать CSV"),
            log_df.to_csv(index=False),
            "log.csv",
            use_container_width=False,
        )

with batch_tab:
    st.write(T("Бағандар: ", "Колонки: ") + ", ".join(FEATURES))
    up = st.file_uploader("CSV", type="csv")
    df = pd.read_csv(up if up else "data/examples.csv")
    if set(FEATURES) <= set(df.columns) and len(df) and df[FEATURES].notna().all().all():
        pred = predict(df)
        out = df.assign(
            AI=[CLASSES[i] for i in pred],
            rubric=[CLASSES[rubric(r)] for r in df.to_dict("records")],
        )
        st.dataframe(out, use_container_width=True)
        st.bar_chart(out["AI"].value_counts())
    else:
        st.error(T("Бағандар жетіспейді немесе бос мәндер бар.", "Не хватает колонок или есть пустые значения."))

with check_tab:
    pred = predict(test)
    st.metric(
        T("Тест дәлдігі (150 мысал)", "Точность на тесте (150 примеров)"),
        f"{(pred == test.label).mean():.0%}",
    )
    st.write(T("Қателер матрицасы (жол: эталон, баған: ЖИ)", "Матрица ошибок (строка: эталон, столбец: ИИ)"))
    st.dataframe(
        pd.crosstab(
            test.label.map(dict(enumerate(CLASSES))),
            pd.Series(pred, index=test.index).map(dict(enumerate(CLASSES))),
        ),
        use_container_width=True,
    )
    st.write(T("Қате болжамдар", "Ошибочные прогнозы"))
    st.dataframe(test.assign(AI=pred)[pred != test.label], use_container_width=True)
    st.caption(
        T(
            "Деректер синтетикалық (8% шу). Нақты оқушыларда тексерілмеген, қорытындыны мұғалім растауы керек.",
            "Данные синтетические (8% шума). На реальных учениках не проверено, вывод подтверждает учитель.",
        )
    )

# Шаговая анимация при включённом автовоспроизведении
if S.get("playing") and "last" in S:
    _, _, _, frames = S["last"]
    if S["anim_idx"] < len(frames) - 1:
        time.sleep(0.35)
        S["anim_idx"] += 1
        st.rerun()
    else:
        S["playing"] = False
        st.rerun()
