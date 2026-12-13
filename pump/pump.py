"""Диагностика насоса по данным UCI 447. Нумерация циклов в отчёте с единицы."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score

URL = "https://archive.ics.uci.edu/static/public/447/condition%2Bmonitoring%2Bof%2Bhydraulic%2Bsystems.zip"
SAMPLES = {"FS1": 600, "PS1": 6000, "EPS1": 6000}
NAMES = ["Нет утечки", "Слабая", "Сильная"]
ROOT = Path(__file__).resolve().parent


def read_data(path):
    if not path.exists():
        temp = path.with_suffix(".part")
        urlretrieve(URL, temp)
        with ZipFile(temp) as archive:
            if archive.testzip() is not None:
                raise ValueError("Повреждён архив UCI")
        temp.replace(path)
    signals = {}
    with ZipFile(path) as archive:
        with archive.open("profile.txt") as stream:
            profile = np.loadtxt(stream)
        if profile.shape != (2205, 5) or not np.isin(profile[:, 2], [0, 1, 2]).all():
            raise ValueError("Проверьте размер profile.txt и метки насоса")
        for key, size in SAMPLES.items():
            with archive.open(key + ".txt") as stream:
                data = np.loadtxt(stream)
            if data.shape != (len(profile), size) or not np.isfinite(data).all():
                raise ValueError(f"{key} содержит пропуски или неверное число значений")
            signals[key] = data
    # Совпадение меток допустимо. Сравниваем записи всех выбранных каналов.
    hashes = [hashlib.sha256(b"".join(a[i].tobytes() for a in signals.values())).digest()
              for i in range(len(profile))]
    duplicates = len(hashes) - len(set(hashes))
    print("Повторов сигналов:", duplicates)
    if duplicates:
        raise ValueError("Перед разбиением проверьте повторные записи")
    return signals, profile[:, 2].astype(int)


def features(signals):
    columns = []
    for key, size in SAMPLES.items():
        if key not in signals:
            raise ValueError(f"Отсутствует канал {key}")
        data = np.asarray(signals[key], dtype=float)
        if data.ndim != 2 or data.shape[1] != size:
            raise ValueError(f"Для {key} требуется {size} отсчётов за цикл")
        if not np.isfinite(data).all():
            raise ValueError(f"В {key} есть некорректные значения")
        columns.extend([data.mean(axis=1), data.std(axis=1),
                        *np.percentile(data, [10, 50, 90], axis=1)])
    return np.column_stack(columns)


def predict_cycle(model, cycle):
    batch = {key: np.asarray(row)[None, :] for key, row in cycle.items()}
    return NAMES[model.predict(features(batch))[0]]


def graphs(y, flow, scores):
    colors = ["#245575", "#148174", "#C35332"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    groups = [flow[y == i] for i in range(3)]
    panels = [(NAMES, np.bincount(y), "Циклы, шт.", "Внутренняя утечка"),
              (NAMES, [g.mean() for g in groups], "Средний расход FS1, л/мин", "Внутренняя утечка"),
              (["Частый класс", "Случайный лес"], scores, "Macro-F1", "Метод")]
    for ax, (names, values, unit, category) in zip(axes, panels):
        bars = ax.bar(names, values, color=colors[:len(names)], width=0.63)
        ax.bar_label(bars, fmt="%d" if ax == axes[0] else "%.3f", padding=4)
        ax.set(xlabel=category, ylabel=unit, ylim=(0, max(values)*1.18))
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(ROOT / "results.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=ROOT / "hydraulic-uci.zip")
    signals, y = read_data(parser.parse_args().archive)
    train, test = slice(0, 1797), slice(1807, None)
    x = features(signals)
    print("Классы всего, в обучении и тесте:", np.bincount(y),
          np.bincount(y[train]), np.bincount(y[test]))
    for i in range(3):
        flow = x[train, 0][y[train] == i]
        print(NAMES[i], "FS1, среднее, минимум и максимум средних за цикл:", flow.mean(), flow.min(), flow.max())
    scores = []
    forest = RandomForestClassifier(n_estimators=200, random_state=42)
    for model in [DummyClassifier(strategy="most_frequent"), forest]:
        model.fit(x[train], y[train])
        pred = model.predict(x[test])
        scores.append(f1_score(y[test], pred, average="macro"))
        print(type(model).__name__, scores[-1])
        print(classification_report(y[test], pred, target_names=NAMES, digits=4, zero_division=0))
        print(confusion_matrix(y[test], pred))
        for i in (1807, 1848):
            print("Цикл", i + 1, "факт", NAMES[y[i]], "прогноз", NAMES[pred[i - test.start]])
    graphs(y[train], x[train, 0], scores)
    for actual in range(3):
        for guess in range(3):
            errors = np.flatnonzero((y[test] == actual) & (pred == guess))
            if actual != guess and errors.size:
                i = test.start + errors[0]
                print("Ошибка, цикл", i+1, NAMES[actual], "=>", NAMES[guess], "FS1", x[i, 0])
    i = test.start
    cycle = {key: data[i] for key, data in signals.items()}
    print("Цикл", i+1, "средние FS1, PS1, EPS1", x[i, ::5])
    print("Прогноз", predict_cycle(forest, cycle), "Факт", NAMES[y[i]])
    try:
        predict_cycle(forest, {**cycle, "FS1": cycle["FS1"][:-1]})
    except ValueError as error:
        print("Проверка входа:", error)
    else:
        raise AssertionError("Принят укороченный сигнал")


if __name__ == "__main__":
    main()
