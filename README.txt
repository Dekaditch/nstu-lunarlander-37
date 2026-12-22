Вариант 37. Python 3.11 x64, Windows.
Распакуйте архив. Откройте report.html в браузере. Для печати используйте Ctrl+P.
Команды PowerShell из папки с train.py

py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py 2x64_22 18

Первый аргумент — имя модели из results без расширения, второй — номер проверки от 1 до 20.
Повтор экспериментов (train.py перезаписывает модели и журналы, запускайте в копии)
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe lake.py
.\.venv\Scripts\python.exe report.py

report.py обновляет таблицу, график и кадры. Анализ и текстовые числа относятся к исходным запускам и при изменении результатов требуют пересмотра.
В CSV записаны этап, номер эпизода, сумма наград и число шагов. NPZ содержит веса и смещения по слоям.
