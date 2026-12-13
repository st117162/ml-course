# Задание 5. Оператор Пуассона для семейства нагрузок

[Вариант 14](https://ckpeiika.github.io/pages/ml-assignments.html#problem5-variant-14) · [Отчёт](report.pdf) · [Сравнение моделей, с. 7](report.pdf#page=7)

DeepONet восстанавливает решение по 32 измерениям нагрузки.
Проверяется влияние веса физической невязки и числа обучающих функций
на перенос к нагрузкам с усиленными высокими частотами.

## Данные

[Постановка DeepXDE](https://deepxde.readthedocs.io/en/latest/demos/operator/poisson.1d.pideeponet.html) · [Wang et al., 2021](https://doi.org/10.1126/sciadv.abi8605)

Нагрузки генерируются при запуске из шести гармоник с начальным состоянием 162.
Решатель конечных разностей строит обучающие ответы на 64 узлах.
Для контроля используется точное решение.

## Воспроизведение

Для сборки PDF нужен шрифт Times New Roman.

Python 3.14, CPU, один поток. Версии библиотек указаны в [requirements.txt](requirements.txt).
Из корня проекта в PowerShell выполните

```powershell
python -m venv .venv
Set-Location assignment-05
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\.venv\Scripts\python.exe run.py
```

Для повторной вёрстки после расчёта добавьте к последней команде `--render`.

## Файлы

- [experiment.py](experiment.py) создаёт данные и обучает восемь конфигураций.
- [run.py](run.py) формирует рисунки и таблицы по `build/results.npz`.
- [report.typ](report.typ) содержит текст отчёта. Общие [макет](../layout.typ) и [сборка](../reporting.py) находятся в корне.
