# Задание 1. Прогноз мощности парогазовой установки

[Вариант 6](https://ckpeiika.github.io/pages/ml-assignments.html#variant-6) · [Отчёт (PDF)](report.pdf) · [Метрики всех моделей (CSV)](results/metrics.csv)

По температуре, давлению, влажности и вакууму на выходе турбины оценивается электрическая мощность установки. Отдельная проверка показывает, как меняется ошибка в самые жаркие часы.

У квадратичной модели Lasso средняя абсолютная ошибка составила 3,38 МВт на обычном тесте и 4,17 МВт при температуре от 29,25 °C.

[Взвешенное обучение (CSV)](results/weights.csv) снижает MAE Lasso в жару до 3,95 МВт. Схемы весов и внутренняя проверка реализованы в [weighting.py](weighting.py).

## Данные

[Combined Cycle Power Plant, UCI](https://doi.org/10.24432/C5002N) · Pınar Tüfekci и Heysem Kaya. [Лицензия CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

[data/ccpp.csv](data/ccpp.csv) получен из первого листа `Folds5x2_pp.xlsx`. Остальные листы содержат те же измерения в другом порядке.

## Воспроизведение

Для сборки PDF нужен шрифт Times New Roman.

Проверено на Python 3.14.3, CPU. Версии NumPy, SciPy, scikit-learn, Matplotlib, cloudpickle и Typst закреплены в [requirements.txt](requirements.txt).

Выполните из корня репозитория в PowerShell. Окружение `.venv` достаточно создать один раз для всех заданий.

```powershell
python -m venv .venv
Set-Location assignment-01
$env:OMP_NUM_THREADS = "3"
$env:OPENBLAS_NUM_THREADS = "1"
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\.venv\Scripts\python.exe run.py
```

Скрипт повторяет расчёты и перезаписывает `report.pdf`.

## Файлы

- [run.py](run.py) разделяет данные, подбирает регуляризацию, оценивает чувствительность к температуре и собирает отчёт.
- [report.typ](report.typ) задаёт текст отчёта. Вёрстка использует [общий шаблон](../layout.typ) и [модуль сборки](../reporting.py).
- `results/` содержит таблицу метрик, а после запуска также графики и численные данные для отчёта.
