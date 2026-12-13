# Задание 3. Независимость дескрипторов сверхпроводников

[Вариант 6](https://ckpeiika.github.io/pages/ml-assignments.html#problem3-variant-6) · [Отчёт (PDF)](report.pdf) · [Спектр и ошибка восстановления, с. 6](report.pdf#page=6) · [Кластеры, с. 11](report.pdf#page=11)

Анализ главных компонент (PCA) и факторный анализ показывают, какие характеристики состава дублируют друг друга. KMeans, метод Уорда и DBSCAN используются для проверки устойчивости групп материалов.

Для сохранения 90% дисперсии 81 стандартизованного признака хватило 12 компонент. Корреляция первой компоненты с критической температурой на контрольной выборке составила 0,669.

## Данные

[Superconductivty Data, UCI](https://archive.ics.uci.edu/dataset/464/superconductivty+data) · K. Hamidieh. [Лицензия CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Скрипт читает `train.csv` из [data/uci.zip](data/uci.zip). Критическая температура используется для интерпретации уже построенных компонент.

## Воспроизведение

Для сборки PDF нужен шрифт Times New Roman.

Проверено на Python 3.14.3, CPU. Версии NumPy, SciPy, scikit-learn, Matplotlib, cloudpickle и Typst закреплены в [requirements.txt](requirements.txt).

Выполните из корня репозитория в PowerShell. Окружение `.venv` достаточно создать один раз для всех заданий.

```powershell
python -m venv .venv
Set-Location assignment-03
$env:OMP_NUM_THREADS = "3"
$env:OPENBLAS_NUM_THREADS = "1"
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\.venv\Scripts\python.exe run.py
```

Скрипт повторяет расчёты и перезаписывает `report.pdf`.

## Файлы

- [run.py](run.py) формирует выборки, выполняет PCA, факторный анализ и кластеризацию, затем собирает PDF.
- [report.typ](report.typ) задаёт текст и таблицы отчёта.
- В `build/` создаются графики и `values.json` с результатами экспериментов.
- [Общий модуль сборки](../reporting.py) и [макет](../layout.typ) используются из корня репозитория.
