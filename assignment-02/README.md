# Задание 2. Идентификация нейтрино в эксперименте MiniBooNE

[Вариант 11](https://ckpeiika.github.io/pages/ml-assignments.html#problem2-variant-11) · [Отчёт (PDF)](report.pdf) · [Сравнение моделей и матрицы ошибок, с. 12](report.pdf#page=12)

Семь классификаторов отделяют события электронных нейтрино от фоновых событий мюонных нейтрино. Для SVM, леса и бустинга дополнительно сравниваются время обучения и чувствительность к размеру выборки.

На 26 000 тестовых событиях градиентный бустинг получил ROC-AUC 0,9808 и F1 0,8890. Порог выбрали по F1 на проверочной выборке.

## Данные

[MiniBooNE Particle Identification, UCI](https://archive.ics.uci.edu/dataset/199/miniboone+particle+identification). [Лицензия CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

[data/mini.zip](data/mini.zip) — исходный архив UCI. В `MiniBooNE_PID.txt` сначала идут сигнальные события, затем фоновые. Численность классов читается из первой строки до перемешивания.

## Воспроизведение

Для сборки PDF нужен шрифт Times New Roman.

Проверено на Python 3.14.3, CPU. Версии NumPy, SciPy, scikit-learn, Matplotlib, cloudpickle и Typst закреплены в [requirements.txt](requirements.txt).

Выполните из корня репозитория в PowerShell. Окружение `.venv` достаточно создать один раз для всех заданий.

```powershell
python -m venv .venv
Set-Location assignment-02
$env:OMP_NUM_THREADS = "3"
$env:OPENBLAS_NUM_THREADS = "1"
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\.venv\Scripts\python.exe run.py
```

Скрипт повторяет расчёты и перезаписывает `report.pdf`. Для повторной вёрстки после полного запуска выполните `..\.venv\Scripts\python.exe run.py --render`. Время обучения зависит от процессора.

## Файлы

- [experiment.py](experiment.py) обучает модели и сохраняет оценки, порог и кривые в `results.npz`.
- [run.py](run.py) рассчитывает метрики, строит графики и собирает PDF.
- [report.typ](report.typ) задаёт содержание отчёта. В `build/` создаются рисунки и `values.json`.
- [Общий модуль сборки](../reporting.py) и [макет](../layout.typ) используются из корня репозитория.
