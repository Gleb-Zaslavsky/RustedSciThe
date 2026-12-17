# StiffAPI: единый фасад для stiff IVP

Подстановки именованных `Expr` до подготовки описаны в
[отдельном руководстве](SYMBOLIC_SUBSTITUTIONS_GUIDE_RU.md).

StiffAPI позволяет приложению выбрать production-солвер и его настройки один
раз, а затем подготовить и запустить его без собственного `match` между BDF,
Radau, Backward Euler и LSODE2. Численный алгоритм, символьная подготовка,
AOT, логирование, телеметрия и владение результатом остаются у native-солвера.

## Выборка решения

Контракт вывода зависит от метода и не сводится к искусственно единому
типу результата. BDF и native LSODE2 используют `SampleGrid` с Nordsieck
интерполяцией; Radau возвращает выборку по своему collocation dense output;
Backward Euler явно интерполирует сохранённую траекторию кусочно-линейным
методом. При досрочной остановке возвращаются только достигнутые запрошенные
точки, без дополнения и экстраполяции. Настройка выборки не меняет внутренние
шаги и не добавляет вычислений RHS/Jacobian.

## Отчёт попытки solve и отмена

Обычный `try_solve()` не создаёт диагностические копии. Если вызывающей
стороне нужен корреляционный ID и partial report, используйте
`try_solve_with_report(token)`, `try_solve_with_parameter_values_report(...)`
или `try_solve_with_initial_state_report(...)`. Отчёт связывает `solve_id`,
typed outcome/error, telemetry и при ошибке — `StiffDiagnosticTrajectory`.
Последняя явно диагностическая и никогда не является опубликованным решением.

Cancellation token фиксирует время первого запроса при `cancel()`; solver
проверяет его только в собственных безопасных точках. Отчёт различает
`ObservedBySolver`, `RequestedButNotObserved`, `CompletedBeforeRequest` и
`NotRequested`. В частности, нормальное завершение до запроса остаётся
успешным solve. Snapshot и частичная траектория копируются только в явном
report API или при обработке ошибки, а не на каждом шаге интегрирования.
Для Radau и Backward Euler с включёнными событиями cancellation проверяется на
безопасной границе после принятого шага, до поиска событий на этом шаге. Если
запрос уже наблюдён, попытка завершается typed cancellation и сохраняет принятый
endpoint только как диагностику; событие внутри шага не публикуется. Terminal
event возвращается, если отмена на этой контрольной точке не была запрошена.

Для независимых запусков с новыми `t0`, `y0`, `t_bound` и полным вектором
параметров используйте
`try_solve_with_parameter_values_in_interval_and_events_and_cancellation_report`.
Метод сохраняет prepared callbacks/AOT, настройки bounds и definitions events,
но сбрасывает численное состояние интегратора и историю событий для каждой
попытки. Он не продолжает от предыдущей конечной точки. Результат несёт свой
`solve_id`, typed outcome/error, telemetry, cancellation disposition,
occurrences/termination и diagnostic-only partial trajectory. Для LSODE2
вложенный native snapshot кумулятивный; `lsode2_delta` предназначен для метрик
конкретной попытки. Уже отменённый token возвращает `CancelledBeforeStart` до
применения candidate `y0` и параметров.

Для детерминированных cancellation gates downstream Debug-тесты могут
использовать скрытый hook
`CancellationToken::debug_test_cancel_after_accepted_steps(n)`. Он запросит
отмену на checkpoint после принятого шага основного solve; предварительные
controller probes LSODE2 не учитываются. Hook, его состояние и точки вызова
полностью компилируются вне сборки, если `debug_assertions` выключен:

```rust,ignore
let token = CancellationToken::new();
token.debug_test_cancel_after_accepted_steps(1);
let attempt = prepared.try_solve_with_report(Some(token.clone()));
assert!(matches!(attempt.result, Err(StiffAttemptError::Cancelled(_))));
assert_eq!(token.debug_test_accepted_steps_observed(), 1);
assert!(attempt.partial_trajectory.as_ref().is_some_and(|p|
    p.accepted_steps.unwrap_or_default() >= 1));
```

`PreparedStiffSolver::lifecycle_snapshot()` сообщает подготовку отдельно от
telemetry конкретной попытки. `stiff_context_preparations` — структурное число
StiffAPI-контекстов в этом snapshot; `backend` сохраняет native-названия и
области счётчиков выбранного маршрута. `StiffLifecycleMetric` различает
`Measured(value)`, `NotRequested`, `Unsupported` и `NotCollectedYet`.
Последнее, например, означает, что Radau telemetry запрошена, но solve ещё не
создал отчёт. `reprepare_reasons` пока имеет статус `Unsupported`: native
маршруты не сохраняют типизированную причину в каждой точке пересоздания
backend-а, поэтому StiffAPI не выводит её из счётчиков. Lifecycle snapshot
относится к контексту/жизненному циклу; метрики конкретной попытки остаются в
attempt report. При telemetry `Off` native counters и timings помечаются
`NotRequested`.

## Выбор маршрута и запуск

`StiffSolverRequest` хранит типизированную конфигурацию выбранного солвера.
Общее приложение может хранить этот request в своей конфигурации, подготовить
его один раз, а выполнение делегировать `PreparedStiffSolver::try_solve()`:

```rust,ignore
use RustedSciThe::numerical::StiffAPI::{
    StiffSolveOutcome, StiffSolverRequest, StiffPreset,
};
use RustedSciThe::numerical::Radau::api::{RadauConfig, RadauProblem};
use RustedSciThe::symbolic::symbolic_engine::Expr;

let request = StiffSolverRequest::Radau {
    problem: RadauProblem::new(
        vec![Expr::parse_expression("-rate*y")],
        vec!["y".into()],
        "t",
    )
    .with_parameter_names(vec!["rate".into()]),
    config: RadauConfig::default(),
    initial_state: vec![1.0],
    parameters: vec![0.7],
};

let mut solver = request.prepare(Some(&StiffPreset::expr_dense()))?;
let outcome = solver.try_solve()?;
if let StiffSolveOutcome::Radau(solution) = outcome {
    println!("final state: {:?}", solution.y);
}
# Ok::<(), Box<dyn std::error::Error>>(())
```

`try_solve()` выполняет dispatch внутри фасада. Приложению не нужно отдельно
вызывать `as_bdf_mut().try_solve()`, `as_radau_mut().solve(...)` и так далее.
`StiffSolverRequest` намеренно использует enum с native option types, а не
непрозрачный набор строковых ключей или общий плоский список `Option`.
Например, `BdfSolverOptions`, `RadauProblem`/`RadauConfig`, `BeSolverOptions` и
`Lsode2ProblemConfig` сохраняют свои специфичные настройки.

## Hybrid-адаптер настроек солвера

Приложение вроде KiThe может самостоятельно разбирать физические данные и
строить численную модель, а RST при этом читает из того же документа только
выбор солвера и его настройки. Для этого используется
`command_interpreter::task_parser_ivp_hybrid::parse_hybrid_stiff_settings_from_document`.
Он возвращает `HybridStiffSettings`; затем host-приложение строит native-задачу
и передаёт типизированный `StiffSolverRequest` в
`HybridStiffSettings::prepare`. Адаптер проверяет соответствие семейства и
делегирует проверку capabilities и подготовку в StiffAPI.

Адаптер не интерпретирует и не присваивает себе domain-секции, уравнения или
начальные условия. Дополнительный сериализатор solver-фрагмента возвращает
только выбор солвера и его опции; сохранение и объединение физического
документа остаётся ответственностью host-приложения. Полнотекстовый IVP parser
по-прежнему существует как отдельный end-to-end путь RST для документов, где
уравнения и начальные условия также принадлежат RST. Ошибки разбора сохраняют
тип `IvpTaskError`, а подготовка запроса возвращает typed `StiffApiError` и
исходные ошибки native-солвера.

## Новые расчёты после rebind

После подготовки маршрута `try_solve_with_parameter_values(y0, values)` запускает
новое решение с начальными условиями и параметрами, сохраняя настроенные `t0`
и `t_bound`. Метод `try_solve_with_parameter_values_in_interval(t0, y0,
t_bound, values)` также принимает новый временной интервал. Оба метода повторно
используют подготовленный symbolic/AOT маршрут, но сбрасывают численное состояние
интегратора. Это не continuation с предыдущим решением как начальным
приближением и не продолжение интегрирования по времени.

```rust,ignore
let outcome = prepared.try_solve_with_parameter_values(
    nalgebra::DVector::from_vec(vec![1.0]),
    nalgebra::DVector::from_vec(vec![1.2]),
)?;
let outcome = prepared.try_solve_with_parameter_values_in_interval(
    0.0,
    nalgebra::DVector::from_vec(vec![0.8]),
    2.0,
    nalgebra::DVector::from_vec(vec![0.9]),
)?;
```

Начальные данные Radau находятся в request (`initial_state` и `parameters`),
потому что native Radau принимает их при каждом `solve`; другие три маршрута
хранят начальное состояние в native-конфигурации. Число параметров Radau должно
совпадать с декларацией `RadauProblem::with_parameter_names`.

Полный runnable пример независимых попыток с параметрами, hard bounds,
terminal event, cancellation-aware report и повторным запуском на том же
prepared solver: `examples/stiff_api_independent_attempts.rs`. Для сегментов,
которые стартуют от последней принятой точки и публикуют кандидат транзакционно,
см. `examples/stiff_api_transactional_segments.rs`; это отдельная семантика,
не независимый rebind запуск.

## Native sampling и нормализация траектории

BDF и LSODE2 могут вычислять вывод на заданной `SampleGrid` средствами своей
native dense output; этот режим нужно настроить до подготовки solver-а. Это
предпочтительно, когда требуется равномерная сетка с точностью native
интерполятора. Дополнительно готовую траекторию можно явно нормализовать
общей утилитой: она прореживает точки выбранной политикой либо добавляет точки
линейной интерполяцией. Второй шаг уже не обращается к solver-у и не повышает
точность исходного решения. Пример обоих уровней: `examples/stiff_api_resampling.rs`.

Если меняется только начальное состояние на текущем интервале, используйте
`try_solve_with_initial_state(y0)`. Вариант
`try_solve_with_initial_state_in_interval(t0, y0, t_bound)` также задаёт новый
интервал. Оба метода сохраняют текущую привязку параметров и подготовленные
symbolic/AOT callbacks, сбрасывая численную историю интегратора. Это новые
solve, а не continuation по параметру или времени.

## Результаты и ошибки

`StiffSolveOutcome` не маскирует различия владения результатом:

- Radau возвращает native `RadauSolution`, включая dense-output sampling и
  telemetry report.
- LSODE2 возвращает native `Lsode2SolveSummary`; полная траектория остаётся
  доступна у подготовленного solver.
- BDF и Backward Euler сохраняют результат у solver и возвращают маркер
  успешного выполнения в outcome.

После ошибки `PreparedStiffSolver` остаётся у вызывающей стороны. Ошибка
`StiffSolveError` содержит исходный тип ошибки выбранного solver-а и реализует
`Error::source()`. Можно проверить `solver_kind()`, затем inspect native status,
частичный результат и применить native restart/recovery через соответствующий
типизированный accessor. Частичный `RadauSolution` не обещается: native Radau
возвращает его только при успешном solve.

Общий API намеренно не выдумывает одинаковый restart. BDF, BE и LSODE2 имеют
разные правила продолжения/перезапуска, а Radau принимает новые начальные
значения при повторном solve. Используйте native методы через `as_bdf_mut()`,
`as_backward_euler_mut()`, `as_lsode2_mut()` или `as_radau_mut()`; это escape
hatch для lifecycle, не место для повторного solver dispatch.

## Пресеты и observability

`StiffPreset` задаёт только явно перечисленные общие оси. Например,
`expr_dense()` выбирает ExprLegacy и Dense, не меняя tolerance, шаги или
controller. Неподдерживаемая комбинация возвращает `StiffApiError`, а не
молча преобразуется в другой backend. Для полного списка применимости и
ограничений см. [матрицу контрактов](CONTRACT_AUDIT.md).

Телеметрия остаётся native и solver-specific. `telemetry_mode()` сообщает
выбранный режим, `telemetry_snapshot()` доступен там, где solver хранит snapshot;
у Radau он извлекается из `RadauSolution`. StiffAPI не объединяет счётчики и не
складывает вложенные времена. Logging настраивается пресетом, если выбранный
native solver поддерживает его.

## Postprocessing и lifecycle

Для BDF/BE/LSODE2 `trajectory_view()` возвращает borrowed view с формой
`(time_points, state_variables)`. Его можно явно преобразовать в общий
`PostprocessDataset` и выполнить `PostprocessPlan`; преобразование копирует
массивы. Для Radau передайте `RadauSolution` в `radau_postprocess_dataset()` и
задайте времена выборки явно. Dense output должен быть запрошен в Radau config.

Export, plotting, restart, continuation и пере-bind параметров не запускаются
неявно и не сведены к искусственно одинаковому API. Используйте native
accessor для функций, контракт которых различается между solver-ами. Подробные
route/default/error различия перечислены в [contract audit](CONTRACT_AUDIT.md).
# Логирование Radau

Для Radau, как и для остальных stiff-маршрутов, используется общий
`SolverLogLevel`. По умолчанию уровень `Off`; логирование не включает и не
меняет телеметрию. Уровень можно задать через preset StiffAPI либо напрямую в
`RadauConfig::logging_level` / `RadauConfig::with_logging_level(...)`.
Сообщения проходят через общий scoped file logger библиотеки. Общий тип уровня
доступен как `numerical::StiffAPI::SolverLogLevel`.

## Локализуемые события (пилот)

Rust-фасад сейчас передаёт подготовленные скалярные события для Radau и
Backward Euler. Настройте их через `PreparedStiffSolver::try_set_events`
и отключите через `clear_events()`. Срабатывания доступны через
`event_occurrences()` после solve. Для attempt snapshot с bounded-списком
событий, привязанным к тому же `solve_id`, используйте
`try_solve_with_events_report(cancellation)`. Выражение события может использовать
объявленные имена времени, состояний и параметров. Для него применяется
отдельный backend `ExprLambdify`, не зависящий от frontend/AOT основного RHS.
События обнаруживаются по смене знака на принятом шаге: Radau использует
плотную интерполяцию, Backward Euler — линейный сегмент между принятыми
узлами, native LSODE2 — полином Nordsieck принятого шага. Обнаружение касаний
без смены знака и нескольких корней внутри одного
шага не гарантируется. Срабатывания возвращаются в порядке интегрирования.
Если с самым ранним terminal-корнем совпадают другие корни в пределах заданного
`time_tolerance`, в отчёт попадают все такие события; при точном совпадении
сохраняется порядок их объявления. Возвращаемое terminal-состояние относится
к самому раннему terminal-корню по направлению интегрирования.

BDF локализует события на интерполяции принятого Nordsieck-сегмента. При
terminal event опубликованная траектория заканчивается в корне, но внутренняя
многошаговая история уже дошла до конца принятого шага; продолжение этой
скрытой истории отклоняется, нужен новый сегмент от времени и состояния
события. Подготовленный символьный маршрут можно использовать повторно через
`try_solve_with_parameter_values_in_interval_and_events_report(...)`, передав
время/состояние события и новый вектор параметров; численная история
интегратора сбрасывается без повторной подготовки callbacks. Этот сценарий
проверен через StiffAPI для всех четырёх маршрутов. Для LSODE2
события доступны только через native-solve; bridge/probe-маршруты отклоняют настройку.
При terminal event LSODE2 возвращает обрезанный результат со статусом
`finished_native_terminal_event`. Внутренняя многшаговая история уже дошла до
конца полного принятого шага, поэтому такой результат нельзя продолжать как
состояние интегратора; для нового сегмента нужен явный fresh restart.
Подготовленный монитор учитывается в обычном Radau solve, повторном solve с
новыми параметрами и cancellation-aware отчёте; Backward Euler использует
собственный монитор. Для Radau метод
`try_solve_with_parameter_values_in_interval_and_events_report(...)` связывает
bounded-копию срабатываний с `solve_id`; интервал и facade bindings сохраняются
только при успешном завершении сегмента. Python передаёт события через StiffAPI
для BDF, Radau, Backward Euler и native LSODE2, а также через прямые символьные
Radau/Backward Euler wrappers. Общий атомарный multi-route lifecycle доступен
через `StiffSegmentSession`:
см. следующий раздел.

## Транзакционные сегменты

Для сценариев, где нужно сохранить последний принятый результат при ошибке
следующего сегмента, используйте `StiffSegmentSession`. Она владеет
подготовленным solver-ом и не позволяет обойти границу публикации:

```rust,ignore
let mut session = StiffSegmentSession::new(prepared, t0, y0, initial_parameters)?;
session.try_set_events(event_definitions, event_options)?;
let first = session.try_advance(t_bound, parameters, Some(cancellation));
if first.result.is_ok() {
    let published = session.last_committed_solution().unwrap();
}
let retry = session.retry_committed(next_bound, None);
```

Каждый `try_advance` начинается с последней committed точки и принимает полный
вектор параметров. Успех атомарно заменяет committed trajectory, binding и
event occurrences. Ошибка/отмена оставляет их без изменений; её typed error,
telemetry и `partial_trajectory` остаются в отчёте попытки и diagnostic-only.
Поле `termination` для успешного отчёта типизировано как достижение `t_bound`
или остановка по terminal event; при ошибке/отмене оно отсутствует.
Заранее отменённый token останавливает попытку до применения candidate.
`retry_committed` повторяет с последней committed точки и параметрами.

Это rollback опубликованного состояния, но не точное восстановление
внутреннего multistep/controller history BDF или LSODE2. История численного
метода после отказа отбрасывается и строится заново на следующем сегменте.
Обычные mutating методы `PreparedStiffSolver` не изменены.
