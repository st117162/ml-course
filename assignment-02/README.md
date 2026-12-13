# MiniBooNE · вариант 11

Из этой папки в отдельном окружении Python 3.14 выполните:

```sh
python -m pip install -r requirements.txt
python run.py
```

Для повторной вёрстки после расчёта доступно `python run.py --render`.
Общие файлы reporting.py и layout.typ лежат в корне проекта. Поиск идёт на трёх блоках, время зависит от CPU. В контрольном запуске OMP_NUM_THREADS=3, OPENBLAS_NUM_THREADS=1.

[Оригинал MiniBooNE, UCI](https://archive.ics.uci.edu/dataset/199/miniboone+particle+identification), CC BY 4.0. Архив data/mini.zip сохранён без преобразований. SHA-256 AF4573CA81797CA1C5BFC623F0FDF26ED07E626E2717C322224F96E8795F8752.

