import pandas as pd
import streamlit as st
from core import *

st.set_page_config(page_title="Блок-ферма", page_icon="🌾")
ru = st.sidebar.toggle("Русский")
def T(kk, rus): return rus if ru else kk

CLASSES = T(["Алгоритм қиын", "Цикл қажет", "Шарт қажет", "Жақсы меңгерген"],
            ["Трудности с алгоритмом", "Нужны циклы", "Нужны условия", "Хорошо освоил"])
ADVICE = T(["Бағдарламаны қадамдап талдатып, қысқа алгоритм тапсырмасын беру.",
            "Қайталанатын командаларды циклмен қысқартуды тапсыру.",
            "Пісуді тексеретін шартты тапсырма беру.",
            "Күрделірек мақсат қою: аз блокпен көп өнім."],
           ["Разобрать программу по шагам и дать короткое задание на алгоритм.",
            "Предложить сократить повторы циклом.",
            "Дать задание с проверкой созревания.",
            "Усложнить цель: больше урожая меньшим числом блоков."])

@st.cache_resource
def load():
    train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    return train_model(train), test

model, test = load()
S = st.session_state
S.setdefault("prog", [])
S.setdefault("log", [])
name = lambda k: BLOCKS[k][int(ru)]
predict = lambda df: model.predict(scale(df))

st.title("🌾 Блок-ферма")
game, batch, check = st.tabs([T("Ойын", "Игра"), T("Файл жүктеу", "Загрузка файла"), T("Модельді тексеру", "Проверка модели")])

with game:
    st.write(T("Мақсат (бір іске қосуда): 3 бидай, 3 сәбіз, 2 асқабақ.", "Цель (за один запуск): 3 пшеницы, 3 моркови, 2 тыквы."))
    boxes = [b for b in flat(S.prog) if b["k"] in CONTAINERS]
    where = st.selectbox(T("Қайда қосу", "Куда добавить"), range(len(boxes) + 1),
        format_func=lambda i: T("Негізгі бағдарлама", "Основная программа") if i == 0 else f"{i}. {name(boxes[i-1]['k'])}")
    cols = st.columns(2)
    for i, k in enumerate(BLOCKS):
        if cols[i % 2].button(name(k), key=k, use_container_width=True):
            (S.prog if where == 0 else boxes[where-1]["body"]).append(block(k))
            st.rerun()

    def text(items, depth=0):
        return "".join("    " * depth + name(b["k"]) + "\n" + text(b["body"], depth+1) for b in items)
    st.code(text(S.prog) or T("(бос)", "(пусто)"), language=None)
    a, b = st.columns(2)
    if a.button(T("Тазалау", "Очистить")):
        S.prog = []
        S.pop("last", None)
        st.rerun()
    if b.button(T("▶ Іске қосу", "▶ Запустить"), type="primary", disabled=not S.prog):
        row, view, got = simulate(S.prog)
        S.last = (row, view, got)
        S.log.append(row)
    if "last" in S:
        row, view, got = S.last
        st.text("\n".join(" ".join(view[i:i+4]) for i in range(0, 16, 4)))
        st.write("  ".join(f"{CROPS[k][0]} {v}" for k, v in got.items()))
        if got["wheat"] >= 3 and got["carrot"] >= 3 and got["pumpkin"] >= 2:
            st.success(T("Мақсат орындалды!", "Цель достигнута!"))
        df = pd.DataFrame([row])
        c = int(predict(df)[0])
        conf = model.predict_proba(scale(df)).max()
        st.info(f"{T('ЖИ', 'ИИ')}: **{CLASSES[c]}** ({conf:.0%})\n\n{T('Мұғалімге', 'Учителю')}: {ADVICE[c]}")
    if S.log:
        log = pd.DataFrame(S.log)
        st.dataframe(log)
        st.download_button("CSV", log.to_csv(index=False), "log.csv")

with batch:
    st.write(T("Бағандар: ", "Колонки: ") + ", ".join(FEATURES))
    up = st.file_uploader("CSV", type="csv")
    df = pd.read_csv(up if up else "data/examples.csv")
    if set(FEATURES) <= set(df.columns) and len(df) and df[FEATURES].notna().all().all():
        pred = predict(df)
        out = df.assign(AI=[CLASSES[i] for i in pred],
                        rubric=[CLASSES[rubric(r)] for r in df.to_dict("records")])
        st.dataframe(out)
        st.bar_chart(out["AI"].value_counts())
    else:
        st.error(T("Бағандар жетіспейді немесе бос мәндер бар.", "Не хватает колонок или есть пустые значения."))

with check:
    pred = predict(test)
    st.metric(T("Тест дәлдігі (150 мысал)", "Точность на тесте (150 примеров)"), f"{(pred == test.label).mean():.0%}")
    st.write(T("Қателер матрицасы (жол: эталон, баған: ЖИ)", "Матрица ошибок (строка: эталон, столбец: ИИ)"))
    st.dataframe(pd.crosstab(test.label.map(dict(enumerate(CLASSES))), pd.Series(pred, index=test.index).map(dict(enumerate(CLASSES)))))
    st.write(T("Қате болжамдар", "Ошибочные прогнозы"))
    st.dataframe(test.assign(AI=pred)[pred != test.label])
    st.caption(T("Деректер синтетикалық (8% шу). Нақты оқушыларда тексерілмеген, қорытындыны мұғалім растауы керек.",
                 "Данные синтетические (8% шума). На реальных учениках не проверено, вывод подтверждает учитель."))
