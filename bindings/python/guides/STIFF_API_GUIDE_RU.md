# Stiff API

Фасад сохраняет особенности вывода каждого метода. Для BDF и native LSODE2
можно передать `sample_count` или `sample_times`; native значения Nordsieck
хранятся отдельно от траектории принятых шагов. LSODE2 отклоняет этот режим
для bridge/probe маршрутов. Radau использует `output="sampled"` и один из
аргументов `sample_count`/`sample_times`, вычисляя значения по коллокационной
dense output. Backward Euler предоставляет явный post-solve ресэмплинг
кусочно-линейной интерполяцией по сохранённой траектории. Настройки вывода не
меняют шаги интегрирования и не вызывают дополнительные RHS/Jacobian.

Подстановки именованных выражений до подготовки всех четырёх IVP маршрутов
описаны в [отдельном руководстве](SYMBOLIC_SUBSTITUTIONS_GUIDE_RU.md).

`StiffSolverRequest` — Python-фасад над Rust StiffAPI. Он централизует выбор
общих маршрутов и native-диспетчеризацию, но не превращает четыре семейства
солверов в урезанный общий интерфейс. Запрос создаётся с настройками
конкретного солвера, затем подготавливается и выполняется в Rust. Результат
сохраняет обычный Python-тип выбранного солвера.

## Общие настройки и пресеты

`SolverOptions` задаёт общие оси: символьный frontend, Lambdify/AOT,
представление матрицы, политику callbacks, телеметрию и логгирование.
Переиспользуемый профиль можно задать через `StiffPreset`: он изменяет только
явно перечисленные общие настройки. Сочетаемость пресетов проверяет Rust core;
неподдерживаемая комбинация вызывает typed exception, а не молча
переписывается.

Каталог встроенных профилей доступен через `StiffPreset.catalog()`, а точные
изменения и применимость составленного профиля — через `preset.describe()`.
Список `fields_changed` показывает, какие оси профиль действительно меняет;
неуказанные настройки остаются native defaults выбранного солвера. Составление
двух профилей, задающих одну ось, отклоняется, а не использует скрытое правило
«последний победил».

```python
from rustedscithe import Expr, SolverOptions, StiffPreset, StiffSolverRequest

request = StiffSolverRequest.bdf(
    [Expr.parse("-rate*y")],
    ["y"],
    "t",
    [1.0],
    0.0,
    1.0,
    max_step=0.05,
    parameters=["rate"],
    parameter_values=[0.7],
    options=SolverOptions(telemetry="detailed"),
)
prepared = request.prepare(StiffPreset.solve_1d())
solution = prepared.solve()
print(solution.states()[-1])
print(solution.telemetry_report())
```

`prepare()` потребляет запрос ровно один раз. Возвращённый объект хранит
подготовленный native solver; `solve()` выполняет native-диспетчеризацию и
возвращает detached-результат выбранного solver-класса. В приложении с
конфигурацией выбирайте фабрику нужного солвера при создании расчёта, а затем
скрывайте prepared object за границей приложения. Python не реализует заново
численные шаги или планирование callbacks.

## Жёсткие границы состояния

`prepare(lower_bounds=..., upper_bounds=...)` включает общие покомпонентные
границы для BDF, Radau, Backward Euler и LSODE2. В каждом списке указывается
по одному значению на переменную; `None` означает отсутствие ограничения с
этой стороны. Начальное состояние проверяется до первого численного callback.
Выход за границу возвращает типизированную ошибку, состояние не проецируется
и не обрезается. Если оба аргумента опущены, поведение маршрута остаётся
прежним.
Если все элементы обоих списков равны `None`, фасад отключает bounds-путь и
не добавляет бесполезные проверки состояния.

```python
request = StiffSolverRequest.bdf(
    [Expr.parse("-y")], ["y"], "t", [1.0], 0.0, 0.1, 0.01
)
prepared = request.prepare(lower_bounds=[0.0], upper_bounds=[1.0])
solution = prepared.solve()
```

`telemetry_snapshot()` возвращает структуру с явной меткой solver: поля
`solver` и `mode` находятся сверху, а native-счётчики, тайминги, отчёт и
данные AOT вложены под ключом выбранного солвера. Имена метрик не объединяются
между семействами. Для Radau телеметрия берётся из `RadauSolution`, который
возвращает `solve()`.

`solve_with_report()` — явный диагностический вариант `solve()`. Он возвращает
словарь с `solve_id`, статусом, telemetry с указанием scope и одним из двух
результатов: обычным объектом решения либо сводкой typed error (`category`,
`native_kind`, сообщение и source chain). Доступная частичная траектория
возвращается отдельно как `partial_trajectory` с флагом `diagnostic_only=True`
и никогда не выдаётся как успешное решение. `solve_id` также включён в
telemetry и partial-trajectory. `event_occurrences` содержит события только
этой попытки (`None`, если у маршрута нет event monitor). Исключение Python
callback при наличии сохраняется в `python_callback_error`. Передайте
`CancellationToken`, чтобы запросить кооперативную отмену из другого Python-
потока: на время native solve GIL освобождается, а Python callbacks при
необходимости захватывают его повторно. Поле `cancellation` различает запрос,
замеченный солвером, и запрос, пришедший после завершения. Это не жёсткий
timeout: внешний supervisor по-прежнему должен ограничивать время процесса.

`restart(t0, y0, t_end)` запускает новый сегмент на том же подготовленном
солвере и возвращает обычный solver-specific result. Символьная подготовка,
AOT-артефакты и общая политика остаются привязаны к native-экземпляру.

После решения `PreparedStiffSolver.status` возвращает native-статус выбранного
солвера, если такой статус предусмотрен его API. `trajectory_arrays()` явно
копирует сохранённую траекторию BDF, Backward Euler или LSODE2 в собственные
NumPy-массивы формы `(число_точек,)` и `(число_точек, число_переменных)`.
Результаты Radau остаются в `RadauSolution` и запрашиваются через его методы
выборки. Если траектория ещё не создана, метод выдаёт типизированную ошибку.

Если меняется только начальное состояние на настроенном интервале, используйте
`solve_with_initial_state(y0)`. Чтобы одновременно изменить интервал,
используйте `solve_with_initial_state_in_interval(t0, y0, t_end)`. Оба метода
сохраняют текущие параметры и подготовленные callbacks, но сбрасывают историю
интегратора. Это новые solve, а не continuation по параметру или времени.

## Настройки семейств

- `StiffSolverRequest.bdf(...)` сохраняет настройки порядка BDF, первого и
  максимального шага, а также лимита работы. Результат — `BdfSolution`.
- `StiffSolverRequest.radau(...)` принимает начальное состояние как часть
  запроса, поддерживает optional analytic Jacobian, `output="dense"` для
  произвольной интерполяции и `output="sampled", sample_times=[...]` для
  сохранения только заданных узлов. При sampled output обращаться можно только
  к этим временам. Результат — `RadauSolution`; логгирование Radau пока не
  поддерживает, поэтому запрос ненулевого logging level будет отклонён.
- `StiffSolverRequest.backward_euler(...)` сохраняет фиксированный шаг `h` и
  настройки Newton. Если `h` не задан, остаётся native эвристика солвера.
  Результат — `BackwardEulerSolution`.
- `StiffSolverRequest.lsode2(...)` не смешивает выбор метода
  (`"bdf"`, `"adams"`, `"auto"`) с выбором исполнения
  (`"native"`, `"bridge"`, `"probe_before_bridge"`). Результат —
  `Lsode2Solution`. Фабрика принимает либо символьную систему, либо пару
  `residual_callback(time, state)` и `jacobian_callback(time, state)`. Python
  callbacks работают только с Lambdify: AOT не может встроить Python-функции,
  а автоопределение ширины полосы требует символьных уравнений. Для banded
  callback-маршрута задайте оба параметра `band_lower` и `band_upper` в
  `SolverOptions`. Исключение из callback возвращается как `CallbackError`, а
  исходное Python-исключение сохраняется в `__cause__`.

Символьные фабрики проверяют имена state/time/parameter до native подготовки.
Если solver требует начальные значения параметров, число конечных значений
должно соответствовать объявленным именам. AOT toolchain, политика артефакта и
каталог сборки задаются явно в `SolverOptions`; подготовка AOT может запустить
внешний компилятор.

## Телеметрия и ошибки

`prepared.telemetry_mode` показывает эффективный native-режим сбора.
Detached-результат предоставляет счётчики, времена, AOT provenance и
диагностику через API своего солвера. Эти данные намеренно не сведены к
искусственной общей схеме: счётчики и иерархия временных scopes различаются
между реализациями. Typed native errors переводятся в существующую иерархию
Python exceptions с контекстом solver/route.

`StiffPostprocessPlan` — тонкий Python builder над Rust-планом экспорта:
CSV/текст, краткий отчёт, Plotters/Gnuplot или график в терминале.
`prepared.postprocess(plan, axis_name, variable_names)` применяет его к
сохранённой траектории BDF, Backward Euler или LSODE2. Для Radau используйте
`RadauSolution.postprocess(plan, sample_times, axis_name, variable_names)`:
времена выборки задаёт вызывающий код, поскольку Radau хранит результат
отдельно. Возвращаемая структура содержит статус каждого действия, путь и
необязательное сообщение; отсутствие Gnuplot отражается как `skipped`.

`solve_with_parameter_values(y0, values)` и
`solve_with_parameter_values_in_interval(t0, y0, t_end, values)` запускают
новую задачу, сохраняя подготовленные символьные/AOT ресурсы. Первый метод
оставляет настроенный интервал, второй принимает новый. `restart()` меняет
интервал и начальное состояние без переназначения параметров.

Продолжение интегрирования во времени остаётся solver-specific:

- `continue_bdf_with_parameters(values, t_end)` продолжает BDF от последней
  принятой точки и сбрасывает численную историю multistep-метода.
- `continue_backward_euler(t_end, parameter_values=None)` продлевает текущую
  траекторию и при необходимости обновляет параметры.
- `continue_lsode2_with_parameters(values, t_end)` начинает LSODE2-сегмент с
  последней успешной точки, обновляет параметры и использует native restart.

Эти методы возвращают обычный тип результата своего солвера. Вызов метода
продолжения на несовместимом prepared solver выдаёт typed unsupported-route
ошибку. Для Radau используется общий fresh-solve API.

Примеры `examples/stiff_api_solver_selection.py` и
`examples/stiff_api_restart.py` показывают выбор семейства решателя, общий
план вывода и повторное использование подготовленного BDF.
`examples/stiff_api_solver_lifecycle.py` показывает продолжение во времени для
BDF/BE/LSODE2 и новый parameterized solve для Radau, а
`examples/stiff_api_reaction_chain.py` — выбор solver для двухкомпонентной
реакционной цепочки. `examples/stiff_api_parameter_rebind.py` также показывает
fresh solve с новым начальным состоянием для всех четырёх маршрутов. Примеры
не являются бенчмарками.

## Локализованные события (пилот)

Подготовленный StiffAPI предоставляет нативную локализацию скалярных событий
для Radau, Backward Euler и маршрута LSODE2 `native_solve`. Настройте
`IvpEvent(id, expression,
direction, terminal=False)` и `IvpEventOptions(time_tolerance, ...)`, затем
передайте их в `prepared.try_set_events(...)`. После решения
`prepared.event_occurrences` возвращает ограниченный список событий текущей
попытки; `prepared.clear_events()` отключает монитор. Выражения событий
вычисляются нативным Expr evaluator и не зависят от RHS AOT/Lambdify маршрута.
BDF локализует события на принятой Nordsieck-интерполяции; после terminal root
внутренняя история опережает опубликованный корень, поэтому продолжать нужно
только с нового solve. У LSODE2 bridge/probe-маршрутов `event_capability`
равно `unsupported`, а настройка завершается явной ошибкой.
Terminal event в LSODE2 обрезает опубликованную траекторию и задаёт статус
`finished_native_terminal_event`. Внутренняя многшаговая история остаётся на
конце полного принятого шага, поэтому такой результат нельзя продолжать; для
следующего сегмента нужен явный fresh restart. Пример:
`examples/stiff_api_events.py`. Сейчас поиск локализует смену знака между
концами принятого шага; касательные корни и несколько корней внутри одного
принятого шага не гарантируется обнаружить.
Те же Expr-объекты доступны прямым символьным обёрткам `RadauSolver` и
`BackwardEulerSolver`. Callback-only Radau их не принимает: у этого маршрута
нет объявленного символьного пространства имён события.

## Транзакционные сегменты

Если ошибка или отмена следующего сегмента не должна заменять последний
успешный результат, подготовьте `StiffSegmentSession` через
`request.prepare_segment_session(initial_time, initial_state,
parameter_values, ...)`. Запрос передаётся сессии и больше не используется
отдельно. При необходимости добавьте `IvpEvent` через `try_set_events`.

`try_advance(t_end, parameter_values, cancellation=None)` начинает кандидатный
сегмент от последней опубликованной точки с полным новым вектором параметров.
Метод возвращает attempt-report словарь с полем `termination` (`time_bound_reached`
или `terminal_event` при успешном завершении); при ошибке или отмене поле равно
`None`. Успех заменяет опубликованные массивы, параметры и события, а ошибка
или отмена сохраняет прежнюю публикацию и возвращает typed error, telemetry и
diagnostic-only partial trajectory.
`last_committed_arrays()` возвращает `None` до первого успешного сегмента, а
затем независимые NumPy-копии опубликованной сетки и матрицы решения.
`retry_committed(t_end)` начинает новую попытку с сохранённой точки и
параметрами; события доступны через
`committed_event_occurrences`.

Заранее отменённый `CancellationToken` останавливает попытку до применения
кандидатного состояния или параметров. Гарантируется транзакционность
опубликованного состояния, но не побитовое восстановление скрытой истории или
контроллера BDF/LSODE2: следующий сегмент после отказа строится как fresh
restart. Существующие mutating-методы `PreparedStiffSolver` не изменены.
