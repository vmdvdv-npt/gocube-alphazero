# Orchestrator V2. Архитектурный аудит и изменения

**База** — `origin/main` на `e9c080476151dba1586811abebbd0426ff566f1b`, включая #309.
Рабочая ветка `codex/v2-audit`. Дата проверки 14 декабря 2026 года.
Предварительная ревизия 01b7e4a устарела. На базе уже есть Golden-2,
`referee_default`, GNS, общие `arenas[]` и выбор через `previous_winner`.
Старая секция `arena_series` уже отклонялась. Правила, MCTS, веса, алгоритм
обучения и исходный код Arena engine остались прежними.

* [Граф до изменений](dependencies-before.md) и [граф после](dependencies-after.md)
  показывают прямых потребителей и зависимости. Анализ AST охватил 531 и 498
  отслеживаемых Python-файлов соответственно. В таблицах показаны связанные
  узлы gocube_golden и tools. Дополнительно проверены строковые ссылки,
  локальные импорты, вызовы через `-m`, конфигурации и CI.
* [Удаления](retired.md) содержат имена модулей, функций, классов, сценариев и тестов.
  Методика учитывает и переносы. Например, разбор supervision переехал в supervisor.
* [Руководство](ORCHESTRATOR_V2_LAUNCH_GUIDE.md) задаёт интерфейс этой ревизии.
  Для реального запуска нужно руководство из исполняемой ревизии.

## Что существовало и почему меняем именно эти границы

В одном пакете сосуществовали supervisor V1 с командами из run-spec, исполняемые
классы strict/production, staged harness, компилятор V2, отключённые subparsers
и функции, способные самостоятельно получить authority. Даже импорт пакета
устанавливал патч StrictProductionTrainingOrchestrator. Запрет команд в argparse
не устранял Python-путь. Старый driver содержал отдельные варианты restore,
heartbeat, generation publication и Arena. Производственный путь 5CH уже шёл
через `torus9_production._default_driver` в `torus9_five_channel_training`.

Порядок работ определили потребители. Сначала отделили чтение lineage, общие
атомарные операции и разбор политики supervisor. Затем убрали командные
диспетчеры и одноразовые сценарии, разделили новую и сохранённую конфигурации,
добавили проверку запросов на границах действующих runners. Последними проверили
специализированные контракты досок и управляющие команды.

| Механизм до изменений | Достижимость и решение |
|---|---|
| orchestrator, production_orchestrator, run_spec, code_update_policy, operator_policy | V1, старый CLI и патч при импорте. Удалены вместе с training_orchestrator и core. `run_lifecycle` сам находит единственную active lineage, он и backfill используют тот же process_supervision. Удалён неиспользуемый hook EventSink. V2 dispatcher и formatter сохранены. |
| torus9_run_driver, staged_sims_driver, harness и impl | Реализации V1, ссылки в старых JSON, тестах и других удалённых модулях. Удалены включая отдельную ветвь run_generation_v2. Проверки общего resolver, защиты ссылок, каталога и telemetry оставлены. |
| run, continuous, performance-tuning, experiment, komi-calibration, прямой workflow | Удалены публичные парсеры, run_spec, RunSpecV2 и диспетчер performance tuning. Внутренняя форма workflow --controller требуется для связи со старыми pin. Нужны permit и READY. Для обычного CLI она не регистрируется. |
| M137, два фиксированных коми и handoff | Новый job не создавал такой action. Удалены оба координатора, прокси и экспорт состояний. Сохранены расчёты статистики для исторических результатов, общий calibration handler и стандартные матчи с произвольным допустимым коми. Скалярный override поверх готового effective config отклоняется. |
| policy_target_mix, D270, B64 | Первая реализация допускала только D270, 640 обновлений, смесь 56/8 и фиксированные checkpoints. Удалена вместе с action и шаблоном. CLI D270 был ограничен проверкой, B64 отдельно создавал subprocess. Оба убраны из production. Вне V2 остались модули диагностики, анализа старых материалов и используемые тестами функции. |
| learning_curve, scratch_audit, scratch_benchmark, operator_pause_audit | Сохранены. Первая — supervised job с независимыми snapshots и проверкой источников. Остальные — явные диагностики датасета, синтетики и ограниченной проверки pause. Они не являются способом зарегистрировать произвольный план обучения. |
| replay_budget и adaptation_phase | Первая заблокирована execution_policy для несовместимых старых targets. Чтение сведений о снимках сохранено. Вторая имеет собственные review gates и историческую публикацию графа. У standalone adaptation оставлен только status. Новые operator jobs не порождают такую фазу. |
| LegacyConcurrencyAdapter, performance_tuning | Сохранены нормализация и состояние sweep в continuous, измерения и выбор режима, baseline recovery, scientific fingerprint и проверка execution overrides. Удаление адаптера изменило бы восстановление старого sweep. Нет публичного диспетчера tuning. |
| rollover, recover-runtime, allow_code_rollover | Разные операции. Первая переводит согласованную остановленную границу по журналу и меняет pin. Вторая восстанавливает тот же Git runtime при узкой подтверждённой ошибке. Последняя разрешает смену кода только в явном внутреннем контракте. Автоматического переноса нет. |

## Исполнение и владение состоянием

`production_entrypoint job` → `operator_job.new_parameters` или зарегистрированные
параметры → `compile_job` или проверенный сохранённый план → `WorkflowSpec` →
immutable checkout → подписанный workflow-controller → `WorkflowRunner`.
Контроллер сообщает READY после получения блокировок. Допустимы только
скомпилированные действия. `select` читает JSON-результаты, не загружает модели.
Порядок и зависимости задают шаги. Повторение по поколениям остаётся в runner.

| Задача | Реальный путь и граница |
|---|---|
| Online, конечное и непрерывное, восстановление | continuous_training → _continuous_training_core → ProductionTrainOne → SupervisorV2 → generation_child → GenerationRunner → topology_binding → torus9_production → 5CH driver. Одна транзакция на self-play, replay и learner. Повтор сверяет marker, граф и владение child. |
| Из scratch в online | Компилятор проверяет исходный S или best-validation и перенос Adam, дальше тот же generation path. S0 допускается только совместимым контрактом. |
| Offline scratch и продолжение | continuous_training → scratch_run → SupervisorV2 → generation_child → scratch_worker → scratch_training. scratch_job описывает split, scratch_data проверяет источники, scratch_metrics отвечает за метрики. Отдельные интервалы save, validation и Arena требуют собственного курсора. Продолжение принимает ссылку и SHA, сохраняет исходную директорию и отчёт. |
| A/B, offline multi-arm и single-arm | experiment_plan → scenarios/experiment/runner → ProductionTrainOne для каждой ветки. offline_replay разрешает исторические окна. replay_preparation через SupervisorV2 готовит проверяемый cache. У каждой ветки своя lineage. Входной parent общий. Сохраняется и промежуточный checkpoint online-ветки. |
| Одиночная Arena, серия, выбор, коми | _arena_step → run_arena_from_config → ArenaRunnerV2 → _arena_runner_core → SupervisorV2 → arena_child → tools.arena_engine. Один контракт результата, проверка identity, технической валидности и reuse. Серия использует тот же шаг. Для автоматического выбора родителя нужна строгая победа, у ladder при равенстве остаётся reference. |
| Периодическая, финальная, промежуточная Arena | Continuous и experiment передают запрос тому же ArenaRunnerV2. Scratch формирует обычный _arena_step. final_arena использует ссылку на выход training. Встроенный матч публикует результат до проверки следующей операции. |
| Внешний Daoqi | Тип игрока и проверка ссылок существуют, но legacy GOLDEN rescore явно блокируется execution_policy. Выбор судьи Daoqi не означает разрешения внешнего игрока. |
| Многодосочная сеть | board_mix распределяет партии и однородные minibatches по весам. Проверка модели на CPU, цели по каждой доске и общий Adam остаются у действующего driver. Cube-реализации cube_production и cube_production_recovery внутренние. |
| Только датасет | Публичного режима self-play без learner нет. dataset-audit читает готовый набор. Нулевое число iterations не создаёт датасет. |
| Диагностики и отчёты | learning_curve.run_supervised → SupervisorV2 → learning_curve worker. diagnostic_checkpoint регистрирует только evaluation-only ссылки. experiment_summary публикует вывод из готовых доказательств. guide, telegram-test и notifications-drain сервисные, последние две требуют отдельной команды оператора. |

### Контракты, файлы и восстановление

* `version`, `version_constants`, `execution_permit` и `immutable_runtime` отделяют
  маркер процесса от authority. У дочерней попытки проверяются подпись, срок,
  родительский PID и назначение. Контроллер стартует отдельной группой с pipe
  READY, таймаутом и уборкой неудачного старта. Для вычислительного процесса
  действуют SupervisorV2, execution-intent, active-child, liveness/progress,
  ограниченные попытки и supervisor-stop. Это разные уровни владения.
* `runs/<topology>/orchestration/jobs/<id>/` содержит parameters, resolved,
  operator-guide и execution-commit. Регистрация сериализована .registration.lock.
  Pin записывается последним. Он связывает параметры и план через SHA-256.
  Это проверка согласованности файлов, не подпись против владельца хранилища.
* `orchestration/workflows/<id>/` хранит spec.json, state.json, workflow.lock,
  controller.log и runtime/controller.json. Вложенные каталоги .lineage-locks
  рядом с каталогами workflow защищают совпадающие выходы разных задач.
  Блокировки advisory, их должны соблюдать все писатели. Старые checkout
  автоматически не получают новый протокол.
* `operator_pause` маршрутизирует по зарегистрированным шагам. У одиночного
  training `pause.py` проверяет запрос, snapshot, SHA и подтверждение resume.
  В остальных случаях runtime/control.json содержит id, действие и fingerprint.
  Admission и потребление запроса сериализованы с Arena через общий flock.
  Квитанция записывается в том же state, что и PAUSED или SOFT_STOPPED.
  Старый stop-after-arena.json привязан к конкретному матчу. Финальная
  неделимая операция может закончить workflow без дополнительной паузы.
* `production_lineage` и `artifact_resolver` — совместимые импорты единственных
  владельцев в torus9_production и gocube_golden.artifact_resolver. `contracts`
  включает ссылки, идентичность evaluation и типы старых состояний.
  `generation_recovery` проверяет владельца незавершённой публикации.
  По валидному generation-N.complete.json ProductionTrainOne переиспользует
  checkpoint и вызывает reconcile_completed_execution. В SupervisorV2 нет
  логики разбора формата поколения.
* `active/<lineage-id>/manifest.json` содержит lineage_id, topology, status,
  parent_checkpoint, git_commit, config_fingerprint, created_at, checkpoint_hashes.
  Модели, граф, replay, метрики и собственные сравнения принадлежат lineage.
  Независимые сравнения размещает run_storage в evaluations. Эксперимент
  хранит сводное состояние отдельно в experiments. Ссылки сохраняют владельца,
  идентификатор, путь и SHA. Жизненный цикл ACTIVE, ARCHIVED, DISCARDED и
  защита зависимых ссылок остаются отдельной обязанностью run_lifecycle.
* `operator_messages` и structured notifications получают resolved self-play,
  training, replay, execution и Arena. Начало, commit и завершение публикуются
  через существующий dispatcher и outbox. Сетевой сбой не отменяет commit.
  До снятия lease нельзя считать запрос подтверждением безопасного выключения.
  Доставка с неопределённым исходом требует отдельного разбора.

## Подтверждённые дефекты и воспроизведение

| Риск, потребитель | Причина и воспроизведение на базе | Изменение и совместимость |
|---|---|---|
| Высокий, Python API | Вызов run_workflow_from_config из файла с произвольным обработчиком создавал собственную authority. Аналогично для continuous, experiment, calibration | Контроллер получает authority после permit, внутренние обработчики её требуют. Отрицательные тесты в test_orchestrator_v2_only и test_adaptation_v2_migration |
| Высокий, новая регистрация | Только parent и iterations подставляли 384 игры, 200 simulations, LR 5e-5, 160 updates и старую cadence. Повторно меняем TRAINING_DEFAULTS.batch_size после первого запуска | Явные бюджеты или профиль parent / historical-v1. Для A/B проверяются реально исполняемые поля в каждой ветке. Новый pin сохраняет уже разрешённую конфигурацию. Для старой регистрации без digest допускается только совпадающая компиляция |
| Высокий, _base_config и _effective | Передать PCR, reuse=true и sampling в родителе, опустить соответствующие поля. Раньше выбирался fixed, удалялись sampling и cap | PCR и reuse наследуются. Явный fixed удаляет PCR. Неподдерживаемый cap отклоняет driver. Переход с policy_surprise на uniform задаёт оператор. Старые cache не становятся доказательством для нового окна |
| Высокий, V4/V5 | У родителя коми 3.5, в A/B либо winner continuation профиль строился из секции без коми | Профили учитывают рабочее коми. Несовпадающие варианты continuation отклоняются. Для 5CH старого типа остаётся исходный контракт |
| Высокий, конкурентная запись | Два разных workflow_id с одним lineage_id могли одновременно пройти разные workflow.lock | Блокируются также выходные lineage, включая arms и scratch continuation. Проверка до READY, освобождение при выходе |
| Высокий, остановка | Запрос между train и arena не имел active_arena. Восстановление с active_phase=generation и soft-stop могло потерять владение child | Общая квитанция на безопасной границе. При восстановлении сначала обработка уже принятого поколения. Инъекция OSError непосредственно перед записью квитанции не теряет запрос |
| Высокий, scratch | stop в промежуточной Arena мог разрешить следующий worker. STOPPED не позволял продолжение | Проверка перед продолжением, SOFT_STOPPED сохраняет индекс. После остановки worker читается следующий запрос, при ожидающей Arena используется готовая квитанция. Старые терминальные STOPPED остаются терминальными |
| Высокий, workflow | Вернуть FAILED из training или TECHNICAL из одиночной Arena. Без select шаг мог стать COMPLETED | Отказ до следующего шага, проверка незавершённых записей при загрузке. Низкий игровой результат валидной Arena не считается техническим сбоем |
| Средний, сохранение A/B | dataclasses.asdict выполнял deepcopy mappingproxy из замороженного контракта и мог упасть после вычисления | Обход полей в _jsonable без deepcopy. Сохраняется уже преобразованный результат |
| Средний, Arena и supervision | evaluation с неизвестным полем либо смешение flat и default могло частично игнорироваться | Общие поля поиска, проверка конфликтующих источников и разбор SupervisorPolicy в одном месте |
| Средний, стоимость | _artifact_identity при отсутствии declared SHA хешировал файл дважды | Одно чтение с обязательным сравнением при заданном SHA. Ранний вызов validate_config сохранён перед driver, отдельный тест проверяет отказ на 6CH до входа в worker |

## Ограничения и следующие инженерные задачи

1. V5 ограничивает обучение через `multi_value.check_condition` размерами 9, 13 и 19.
   Разрешать 16 для обучения V5 можно после проверки модели, targets, replay и
   optimizer в driver. Для V2–V4 снят фильтр 16 у BoardMix и topology binding.
   Для V5 отдельная и scratch Arena используют inference_only. Для периодической
   Arena внутри поколения сохраняются проверки training driver. Комбинации
   размеров и архитектур не исчерпываются проверенными CPU-сценариями.
2. Коми матча, фактическое коми replay и пересчитанные value labels различны.
   Поддержка признака коми у V4/V5 сохраняется. 4.5 — пример для сравнения.
   Для нескольких источников с разными контрактами, коми по партиям,
   внешней генерации и отдельного dataset-only commit нужны контракты driver.
   Произвольный DAG и автоматический подбор пропорций не добавлялись.
3. У learning_curve остаётся собственный проверяемый внешний каталог снимков.
   Это исследовательский формат, а не lineage. Перевод его исторических файлов
   в новый layout потребовал бы отдельной миграции. Аналогично старым
   adaptation, replay_budget и policy-target материалам. Неподдерживаемые
   старые задания можно инспектировать, универсального разрешения запуска нет.
4. Сохранены границы pause движка. Для многосоставной задачи запрос может ждать
   полного поколения, для learning_curve — окончания диагностики. Авария между
   физической записью и подтверждением fsync, перебои доставки, PID reuse и
   неопределённый исход системного вызова проверялись только в пределах
   синтетических тестов. Реальное отключение питания, production Telegram,
   CUDA parity, долгие GPU-прогоны и все исторические runtime не проверялись.
5. Показатели производительности, ухудшение loss и различия с Golden не
   добавляют блокирующих условий. Валидация научной совместимости, конечности
   значений и Adam остаётся в driver. Явные исторические acceptance-протоколы
   сохраняют свои критерии. Сигнал процессу не заменяет команду оператору.

## Как поставить задачу

Из чистой исполняемой ревизии сначала прочитать руководство. В примерах ниже
нужно заменить селекторы и выбрать новый run_id для независимой работы.

```bash
V2=gocube_golden.orchestrator_v2.production_entrypoint
JOB=configs/operator/parent-profile-example.json
.venv/bin/python -m "$V2" job "$JOB" --runs-root /absolute/path/runs --check
# После проверки параметров и разрешения на запуск
.venv/bin/python -m "$V2" job "$JOB" --runs-root /absolute/path/runs
.venv/bin/python -m "$V2" status "$JOB" --runs-root /absolute/path/runs
```

| Цель | Пример в configs/operator или действие |
|---|---|
| Online и периодическая Arena | torus9-five-iterations.json. Для непрерывного режима iterations равен null |
| Изменить LR с явным наследованием | parent-profile-example.json. Это отдельный job с родителем. Возобновление того же job использует resume без правки параметров |
| С нуля и продолжение | torus9-offline-scratch-16x128.json и torus9-offline-scratch-16x128-continue.json |
| Offline arms | torus9-offline-batch-m255-g256-260-20261007-v1.json. Одна ветка задаётся по разделу offline single-arm руководства с reference |
| A/B online | К конечному training добавить `"ab_tests":[{"id":"lr","iterations":2,"A":{"learning_rate":0.0001},"B":{"learning_rate":0.0002}}]` |
| Одиночная, серия, калибровка | komi-series-example.json. Для одного матча оставить один элемент. Несколько размеров — arena-torus-13-16-19-v1.json |
| Выбор родителя и обучение | torus9-arena-winner-continuation.json |
| Совместное обучение | torus9-v4-16x128-board-mix-v1.json. Веса задаются вручную |
| Исследование | [Frozen replay learning curve](ORCHESTRATOR_V2_LAUNCH_GUIDE.md#frozen-replay-learning-curve-opt-in-diagnostic) |

Для паузы или остановки замените status на pause либо stop. Дождитесь освобождения
контроллера, проверьте план и примените resume. При потере контроллера повторите
проверенный job на том же корне. Не удаляйте supervisor-stop и не исправляйте
pin вручную.

## Объём и проверка

Физические строки Python с пустыми строками и комментариями, только отслеживаемые
файлы. Строка V2 входит в gocube_golden. Документация и JSON не учитываются.

| Область | Файлы до | После | Строки до | После |
|---|---:|---:|---:|---:|
| orchestrator_v2 | 56 | 52 | 17 612 | 16 567 |
| gocube_golden | 168 | 157 | 55 217 | 49 010 |
| tools | 48 | 42 | 23 054 | 18 260 |
| tests | 167 | 151 | 41 659 | 37 051 |
| Всего по трём каталогам | 383 | 350 | 119 930 | 104 321 |

Метаданные 83 регистраций прочитаны без записи. Сохранено 73 COMPLETED,
4 FAILED, 3 RUNNING и 1 STOPPED, ещё у двух нет workflow state. Во время
проверки status не обнаружил занятого workflow.lock. Эти сведения не доказывают
отсутствия потомков. 71 план без referee_default и 12 с daoqi. В выборке
нет M137 handoff. Для 52 файлов параметров прошла нормализация с повторным
разбором, профиль parent проверен с синтетическим родителем. Это проверка схем,
не допуск реальных checkpoint к вычислениям.

Использован проектный Python 3.9.25, pytest 8.4.2, CPU и изолированные тестовые
данные. Собран закреплённый GNS. Не запускались реальные jobs и не менялись
зарегистрированные задачи, игровые данные, ревизии запусков и доставка.

| Локальная проверка | Результат |
|---|---|
| `python -m pytest -q -m "not katago_reference"` в пяти непересекающихся группах файлов, CUDA_VISIBLE_DEVICES пуст, OMP_NUM_THREADS=1 | 1 403 passed, 43 skipped, 0 failed |
| После уточнения блокировки admission повторно workflow, controller handshake, only, production boundary, operator, pause, scratch и adaptation migration | 212 passed, 0 failed. Это повторное покрытие |
| Daoqi oracle, `-m katago_reference` для test_daoqi_rules, test_daoqi_arena_referee, test_torus9_rule_training и test_operator_pause_selfplay | 37 passed, 15 deselected |
| Закреплённый KataGo, test_gocube_katago_reference_random, test_gocube_katago_reference_rect, test_gocube_topology_reference_bridge и test_gocube_topology_symmetry_rules | 102 passed |
| Сборка Python-модулей, проверка fingerprint и git diff --check | Успешно |

В промежуточных прогонах обнаружены и исправлены оставшийся импорт удалённого
координатора, потерянная константа полей поиска, неверная обработка явного
uniform и нарушение порядка ранней проверки 6CH. В общем процессе с доступной
CUDA тест GNS также встретил уже инициализированную CUDA. Финальная CPU-проверка
не удостоверяет совместное исполнение GPU-тестов в одном процессе. Тесты,
которым требуются недоступные локальные артефакты или CUDA, не засчитаны как
успешные. Состояние CI привязано к commit в PR.
