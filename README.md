# Машинное обучение · st117162

**Задание 1. Прогноз мощности парогазовой установки** · вариант 6

[Открыть отчёт (PDF)](assignment-01/report.pdf) · [Результаты всех моделей (CSV)](assignment-01/results/metrics.csv)

## Воспроизведение

Из корня репозитория в виртуальном окружении Python 3.14:

```sh
cd assignment-01
python -m pip install -r requirements.txt
python run.py
```

Скрипт обучает модели, проверяет прогнозы, строит графики и собирает PDF из шаблона Typst. Коэффициенты регуляризации выбираются по обучающим данным. Верхние 10% наблюдений по температуре отложены для проверки переноса.

Исходные данные — [UCI Combined Cycle Power Plant](https://doi.org/10.24432/C5002N), Pınar Tüfekci и Heysem Kaya, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Файл `data/ccpp.csv` содержит первый лист книги `Folds5x2_pp.xlsx` из официального архива UCI.

## Остальные работы

- [Задание 2. Идентификация нейтрино](assignment-02/report.pdf) · [Запуск](assignment-02/README.md)
- [Задание 3. Дескрипторы сверхпроводников](assignment-03/report.pdf) · [Запуск](assignment-03/README.md)
- [Задание 4. Диагностика клапана](assignment-04/report.pdf) · [Запуск](assignment-04/README.md)
