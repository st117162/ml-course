# Задание 4. Диагностика переключающего клапана гидростенда

[Вариант 14](https://ckpeiika.github.io/pages/ml-assignments.html#problem4-variant-14) · [Отчёт (PDF)](report.pdf) · [Матрица ошибок и метрики, с. 9](report.pdf#page=9) · [Повторные запуски, с. 13](report.pdf#page=13)

По статистикам давления, расхода и мощности за минутный цикл определяются четыре состояния клапана. Многослойный перцептрон сравнивается с логистической регрессией и градиентным бустингом.

На 441 тестовом цикле макро-F1 бустинга составила 0,9838. У сети средняя макро-F1 за пять инициализаций составила 0,9656.

## Данные

[Condition Monitoring of Hydraulic Systems, UCI](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems). [Лицензия CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

В [data/signals.zip](data/signals.zip) собраны исходные файлы каналов `PS1`, `PS2`, `FS1`, `FS2`, `EPS1`, разметка `profile.txt` и описание. Циклы делятся между выборками целиком.

## Воспроизведение

Для сборки PDF нужен шрифт Times New Roman.

Проверено на Python 3.14.3, CPU. Версии NumPy, SciPy, scikit-learn, Matplotlib, cloudpickle и Typst закреплены в [requirements.txt](requirements.txt).

Выполните из корня репозитория в PowerShell. Окружение `.venv` достаточно создать один раз для всех заданий.

```powershell
python -m venv .venv
Set-Location assignment-04
$env:OMP_NUM_THREADS = "3"
$env:OPENBLAS_NUM_THREADS = "1"
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\.venv\Scripts\python.exe run.py
```

Скрипт повторяет расчёты и перезаписывает `report.pdf`. Для повторной вёрстки после полного запуска выполните `..\.venv\Scripts\python.exe run.py --render`. Время обучения зависит от процессора.

## Файлы

- [experiment.py](experiment.py) извлекает признаки, проверяет 18 настроек сети и проводит контрольные опыты.
- [run.py](run.py) строит графики и собирает PDF по шаблону [report.typ](report.typ).
- `build/runs.csv` содержит результаты подбора, `build/runs.npz` — прогнозы и историю обучения.
- [Общий модуль сборки](../reporting.py) и [макет](../layout.typ) используются из корня репозитория.
