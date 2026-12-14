# Лабораторная работа № 4 • Классификация CIFAR-100 • Вариант 1

В Lab4.docx приведены постановка, графики и выводы. В results_Comparison.xlsx собраны итоговые метрики, параметры поиска, история обучения и матрицы ошибок. Готовые результаты можно изучать без установки Python.

## Запуск в PowerShell
Из каталога Lab4 с установленным Python 3.12 выполните

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verify.py
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe verify.py
```

Первый вызов verify.py проверяет готовые результаты, второй — повторный расчёт. Закройте книгу Excel перед запуском. Проверено на Linux CPU, версии библиотек указаны в requirements.txt. Результаты на других платформах могут немного отличаться.

Датасет [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) (Alex Krizhevsky, Vinod Nair, Geoffrey Hinton) скачивается при первом обучении с сервера Университета Торонто. Архив Python (169 001 437 байт) можно также самостоятельно сохранить как cifar.tar.gz рядом с main.py. dataset.py проверяет опубликованную контрольную сумму до распаковки. Архив не включён в Git.

## Предсказание без метки
Для работы с собственным изображением замените photo.png путём к файлу. Датасет для этого не нужен.

```powershell
.\.venv\Scripts\python.exe predict.py photo.png --task category --cnn 1
```

Параметр --cnn принимает 1, 2 или 3. Многоклассовые модели всегда выбирают один из допустимых классов, даже если на фото другой объект.
- binary — aquatic mammals против остальных.
- category и onehot — beaver, dolphin, seal в порядке 0, 1, 2.
- multi — chimpanzee, man, beaver и соответственно large omnivores and herbivores, people, aquatic mammals. Оба выхода предсказываются отдельно.

## Файлы результатов
- results/*.npz — массивы actual, pred и scores. В scores записаны оценки классификатора до выбора класса, их шкала зависит от алгоритма.
- results/*.pt — веса 12 нейросетей, средние и стандартные отклонения каналов, порог для бинарной задачи.
- charts.py повторно строит PNG и книгу из CSV и NPZ. В матрицах строки соответствуют истинным меткам, столбцы — ответам. В cm_coarse «крупные» означает крупных всеядных и травоядных.
- В Metrics параметр Parameters подсчитан для CNN, у других моделей 0 означает отсутствие подсчёта. В multi Precision, Recall и F1 рассчитаны по точным классам с макроусреднением. Accuracy требует совпадения обеих меток. В binary положительная метка равна 1. В Search и Learning критерием val_score служит F1 для binary и Accuracy для остальных задач.
- Вариант определяется именами в метаданных CIFAR-100. Тестовые метки применяются для выделения предусмотренных заданием подмножеств и проверки ответов. Модель получает только пиксели.
