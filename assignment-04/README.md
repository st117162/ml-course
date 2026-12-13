# Диагностика переключающего клапана

Из папки задания в отдельном окружении Python 3.14 выполните `python -m pip install -r requirements.txt`, затем `python run.py`. Повторная вёрстка с сохранёнными вычислениями — `python run.py --render`. Используются общие reporting.py и layout.typ. В контрольном опыте OMP_NUM_THREADS=3 и OPENBLAS_NUM_THREADS=1.

[UCI, Condition Monitoring of Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems), CC BY 4.0. В data/signals.zip перепакованы исходные PS1, PS2, FS1, FS2, EPS1, profile и description. Результаты и кривые воспроизводятся в build. В отчёте указано время вычислений без вёрстки.
