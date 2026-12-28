Полное руководство по режимам и запуску: [ORCHESTRATOR_V2_LAUNCH_GUIDE.md](ORCHESTRATOR_V2_LAUNCH_GUIDE.md). Перед запуском прочитайте его для используемого code pin.

Для запуска и управления используйте только `production_entrypoint job FILE`. Опции управления, расписание `sequence`, выбор победителя и сбор `self_play.generate_only` с весами `self_play.komi_mix` описаны в [руководстве](ORCHESTRATOR_V2_LAUNCH_GUIDE.md).

# Запуск только из файла параметров

Операторский вход V2 — `production_entrypoint job job.json`. Он проверяет простой
JSON и передаёт исполнение существующим continuous/experiment runners V2.
Отдельного оркестратора, ручного управления итерациями или отправки Telegram нет.
Внутренний контроллер требует подписанный permit.

Базовый пример находится в `configs/operator/torus9-five-iterations.json`.

Для Arena двух моделей 5CH на 13×13, 16×16 и 19×19 используйте
[`arenas[].board_size`](ORCHESTRATOR_V2_LAUNCH_GUIDE.md#arena-на-больших-досках).
[Пример трёх матчей](../../configs/operator/arena-torus-13-16-19-v1.json)
оставляет обе исходные модели в Torus9. Размер периодической Arena задаёт
`arena.board_size`. На больших досках по умолчанию используется Golden-2, коми 1,5.

Старый Golden запрещён. GNS v1 и Golden-2 применяются по умолчанию. Для старого Python MCTS нужны явный выбор, `allow_legacy_mcts: true` и `override_reason`.
Примеры для [Daoqi](../../configs/operator/daoqi-collection-v2.json) и [нескольких источников V5](../../configs/operator/v5-replay-sources.json) требуют подстановки путей, селекторов и SHA.
Для другого поддерживаемого судьи согласуйте изменение и задайте `override_reason`.
Все сравнения задаются через [arenas](ORCHESTRATOR_V2_LAUNCH_GUIDE.md#выбор-соперника-в-arenas).
Для явного указания [Golden-2](ORCHESTRATOR_V2_LAUNCH_GUIDE.md#golden-2-в-self-play-replay-и-arena)
задайте `"referee": "golden-2"` в `self_play` обычного online job Torus9 5CH
или в элементе `arenas` отдельного матча. Выбор в `self_play` распространяется
на replay, периодическую и финальную Arena, включая режим `board_mix`.

Для [V4 с коми](ORCHESTRATOR_V2_LAUNCH_GUIDE.md#v4-с-признаками-размера-и-коми)
укажите `offline_scratch.architecture_id` равным `GoldenGraphNetV4-Torus-5CH`.
В новой линии с Golden-2 задайте `self_play.komi` числом, например 3,5.
Параметр применяется ко всем размерам. Смена коми требует свежего replay.
Отдельный матч Golden-2 принимает `arenas[].komi` с умолчанием 1,5.

Для V5 Torus9 с одним коми на поколение задайте
`"komi_schedule": {"1.5": 1, "5.5": 5}` в `self_play`.
[Пример задания](../../configs/operator/v5-torus9-komi-schedule.json)
требует подстановки родителя V5. [Правила расписания и выборки](ORCHESTRATOR_V2_LAUNCH_GUIDE.md#одно-коми-на-поколение-v5-torus9).

Для нескольких коми внутри поколения V5 задайте `"komi_mix": {"1.5": 1, "2.5": 2, "5.5": 5}` в `self_play`.
На каждые 80 партий получится 10, 20 и 50 соответственно. При
`self_play.generate_only: true` веса остаются замороженными, при `false`
после генерации идёт обучение. Сбор создаёт обычную линию с каталогом артефактов.
Для одного размера партии хранятся в `ROOT/torusN/active/RUN_ID/replay/`,
для нескольких размеров в `ROOT/torus9/active/RUN_ID/replay/`.
[Пример и правила распределения](ORCHESTRATOR_V2_LAUNCH_GUIDE.md#общая-генерация-self-play-для-v5).

Для адаптации коми V4/V5 выберите `training.parameter_mode` из `full`
(по умолчанию), `komi_only` и `komi_and_heads`. Для фиксированного MCTS
по партиям задайте, например, `"mcts_mix": {"64": 3, "256": 1}` в `self_play`.
Доли рассчитываются для каждого коми отдельно. PCR со смесью несовместим.
[Пример, проверка и разморозка](ORCHESTRATOR_V2_LAUNCH_GUIDE.md#адаптация-коми-и-фиксированные-бюджеты-по-партиям).

Для обучения одной сети на нескольких размерах тора возьмите
[задание S118000 с приоритетом 19×19](../../configs/operator/torus9-s118-board-mix-v1.json).
Параметр `self_play.board_mix` задаёт относительные веса размеров.
Для обучения только на 16×16 задайте `"board_mix": {"16": 1}` в `self_play`.
Размер периодической Arena задайте отдельно через `arena.board_size=16`.
[Условия запуска и проверки](ORCHESTRATOR_V2_LAUNCH_GUIDE.md#обучение-s118000-на-нескольких-размерах-тора).

Для ветви от S118 доступен [пример с двумя системами подсчёта](../../configs/operator/torus9-s118-mixed-rules-v1.json).
Поле `self_play.rules` принимает `chinese`, `japanese` или `mixed`. Правила
становятся частью входа модели, replay и протокола Arena.
В mixed выборка позиций сбалансирована между профилями.
Для отдельной Arena с `arenas[].referee` из того же списка можно задать
`arenas[].utility` равным `wdl`, чтобы сравнить игроков без бонуса за счёт.
Перед сменой схемы прочитайте [условия перехода и проверки](../TORUS9_RULE_TRAINING.md).

```sh
python -m gocube_golden.orchestrator_v2.production_entrypoint job job.json --check
python -m gocube_golden.orchestrator_v2.production_entrypoint job job.json
```

`--check` проверяет параметры и входные ссылки выбранного режима,
показывает полный план и наличие настройки Telegram. Не создаёт запуск,
не отправляет сообщения и не выполняет обучение. Для нестандартного расположения
артефактов обе команды принимают `--runs-root /absolute/path/to/runs`.

Единственный пользовательский вход для запуска обучения и Arena — `job` с этим
файлом параметров. Standalone `run`, `continuous`, `experiment`, `calibration`,
`performance-tuning` и обычный `workflow` отключены. Внутренний workflow controller
запускается только самим `job` с подписанным одноразовым V2 child-permit; ручной
`workflow --controller` также отклоняется. Поэтому lifecycle-уведомления принадлежат
одному операторскому запуску и проходят через стандартный durable outbox.

Для нового обучения укажите полный набор бюджетов, как в примере ниже,
либо выберите `profile` из [руководства](ORCHESTRATOR_V2_LAUNCH_GUIDE.md#параметры-и-наследование).
Для `parent` задайте iterations и изменения. Профиль `historical-v1` выбирает
старые значения для пропусков. После регистрации используйте исходный JSON
или сохранённые параметры. [Управление всеми задачами](ORCHESTRATOR_V2_LAUNCH_GUIDE.md#возобновление-мониторинг-и-остановка)
включает status, pause, stop и resume.

```json
{
  "schema": "gocube-operator-job-v1",
  "run_id": "my-five-iterations",
  "parent": "source-lineage/checkpoint-id",
  "training": {
    "iterations": 5,
    "learning_rate": 0.00005,
    "games_per_iteration": 384,
    "mcts_simulations": 200,
    "updates_per_iteration": 160,
    "batch_size": 64,
    "gradient_clip": 1.0,
    "replay_generations": 6
  },
  "arena": {"every_iterations": 5, "games": 192, "mcts_simulations": 128},
  "ab_tests": []
}
```

Числа в примере соответствуют historical-v1. `iterations` задаёт остановку после
числа итераций от родителя. Арена запускается на каждом кратном
`every_iterations` шаге и сравнивает с чекпойнтом на этот интервал раньше.
Для continuous training `arena.compare_to_parent: true` сравнивает каждое
плановое поколение с исходным parent job, сохраняя его как фиксированного
чемпиона. Арена диагностическая и не меняет parent обучения.
Если число итераций не кратно интервалу, дополнительной арены в конце нет.
Для пяти итераций и арены в конце укажите оба значения равными пяти.
Арена диагностическая: не выбирает автоматически новый режим обучения.

Для непрерывного продолжения до штатного operator stop задайте
`"iterations": null`. Job остаётся detached, а runner продолжает training и
Arena по указанному cadence; `0` по-прежнему означает отсутствие training.
Значение `null` нельзя использовать вместе с A/B тестами в том же job: такой
training не завершится, чтобы передать им управление.

`parent` — точное имя в графе артефактов, не путь к произвольному файлу.
Поддерживаются обычные Torus9 5CH чекпойнты и завершённая адаптация update-2400
с коми 1.5. Шестиканальные модели отклоняются. Коми, архитектура, состояние Adam,
валидация и исходный replay наследуются проверяемым способом; Adam не сбрасывается.
`training.batch_size` — положительное целое число позиций на optimizer step
(64 в historical-v1). Self-play использует CUDA. Для новых заданий онлайн-обучения V5 только на Torus9
с 16 процессами без параллельного `komi_mix` каждый процесс ведёт до 8 партий.
В остальных случаях сохраняется лимит 4 партии на процесс.
Replay — последние N поколений без ограничения числа позиций.
`training.gradient_clip` — положительное конечное число; значение передаётся в
global gradient norm clipping learner-а. В historical-v1 используется 1.0.
Неизвестные поля и неподдерживаемые значения — ошибка до старта, включая A/B.
Полей для скриптов, команд, отключения уведомлений или смены кода нет.

## Переиспользование MCTS-дерева

Self-play наследует `tree_reuse` родителя.
Для явного включения добавьте `"tree_reuse": true` в `self_play` и/или `arena`:

```json
"self_play": {"tree_reuse": true},
"arena": {"every_iterations": 5, "games": 192, "mcts_simulations": 128, "tree_reuse": true}
```

Поле принимает только JSON boolean. Его можно задавать также в отдельных
`arenas[]`, `winner_selection` и `ab_tests[].arena`; они наследуют значение
из `arena`, если собственного значения нет. Для отключения задайте `"tree_reuse": false`.

После каждого фактически сыгранного действия сохраняется соответствующее
поддерево с visits/Q, priors и expanded nodes. Проверяется полный state key,
включая superko history; отсутствие child или несовпадение состояния приводит
к новому дереву. В self-play используется фактически sampled action. В Arena
каждая партия хранит отдельные деревья кандидата и reference; оба продвигаются
после каждого хода, включая ход противника. Между партиями деревья не передаются.
Dirichlet noise обновляется на каждом self-play root из исходного neural policy,
без повторного смешивания уже зашумлённых priors.

Simulation cap остаётся числом **новых** симуляций за ход. При ON root visits
и policy target учитывают также накопленные симуляции поддерева, поэтому сумма
root visits может превышать cap текущего хода (включая PCR). Режим входит в
search fingerprint, effective config, self-play contract identity и telemetry;
исторические OFF search fingerprints сохраняются.

Для внутренних V2 effective configs используются `self_play.tree_reuse` и
`arena.tree_reuse`; Arena profile ID при ON содержит `|tree_reuse=true`.
Это относится также к Cube V2, использующему общий Golden PUCT.
Для отдельного synchronous search используйте `SearchSettings(tree_reuse=True)`
и вызывайте `advance_root(action, resulting_state)` после каждого реального хода;
при новой партии вызывайте `reset_tree()` или создавайте новый searcher.
Cooperative sessions одной партии получают один `SearchTree`, отдельный для
каждой модели. Изменение режима оформляется новым job; работающий запуск не меняется.

## Playout Cap Randomization (PCR)

### Seed self-play

В объекте `self_play` можно задать `"master_seed": 2026100501` — целое
неотрицательное число (включая 0; boolean, дроби и `null` отклоняются).
Поле работает и с fixed, и с PCR, например:

```json
"self_play": {
  "master_seed": 2026100501,
  "search_mode": "pcr",
  "pcr": {
    "cheap_simulations": 100,
    "full_simulations": 500,
    "full_probability": 0.25
  }
}
```

Операторский seed записывается как `execution.selfplay_master_seed` в effective
config и передаётся существующему self-play adapter. Он определяет seed партий,
root noise и PCR full/cheap sampling. Если поле отсутствует, наследуется seed
self-play родителя. Seed learner-а и состояние Adam сохраняются; seed арены
этим полем не меняется. Поле применяется к основному обучению, A/B arms и обоим
вариантам `winner_selection`. Seed входит в fingerprint и shard identity;
изменение seed требует нового `run_id`, а не правки уже работающего запуска.

Готовый пример без запуска: `configs/operator/torus9-pcr-100-500.json`.
В простом операторском JSON добавьте отдельный объект:

```json
"self_play": {
  "search_mode": "pcr",
  "pcr": {
    "cheap_simulations": 100,
    "full_simulations": 500,
    "full_probability": 0.25
  }
}
```

Перед каждым root search Torus9 выбирает full/cheap по seed партии, ply и
отдельному versioned PCR namespace, независимо от порядка workers. Cheap:
100 sims, full: 500 sims. Корневой шум включён в обоих случаях. Номинальное
среднее — 200 sims/ход. Temperature schedule остаётся одинаковым. Caps должны
быть положительными целыми, full больше cheap, probability строго между 0 и 1.
Значения 100/500/0.25 — пример, а не ограничение.

Без изменения режима сохраняется PCR родителя. При `"search_mode": "fixed"` без `mcts_mix` используется
`training.mcts_simulations`. В PCR это поле не определяет caps; caps задаются
только объектом `pcr`. PCR применяется и к A/B arms данного job. Арена остаётся
с собственным фиксированным бюджетом.

Raw `.games.jsonl.gz` хранит все ходы с `search_mode`, `search_simulations` и
`training_eligible`. Learner `.pt` содержит только full-позиции: targets policy,
WDL, ownership и score для cheap не строятся. Полностью cheap партии остаются
только в raw storage. Terminal targets вычисляются по всей trajectory.
Исторический fixed replay читается как прежде и не переписывается.

PCR параметры входят в effective config, fingerprint, manifest и shard resume
identity. Изменение параметров требует нового `run_id`. Новый lineage ссылается
на родительский checkpoint по существующей identity/path/SHA без его копирования.
Raw и новый replay сохраняются в существующем lineage-owned storage. Сведения
о PCR показываются при старте и в block report; `.telemetry.json` каждого shard
и generation summary содержат full/cheap counts/fractions, caps, nominal mean,
`raw_positions` и `training_positions` (число новых learner позиций).
Доля full в маленьком shard может отличаться от заданной вероятности.

## A/B

### Автоматическое продолжение от победителя двух готовых чекпойнтов

Вместо `parent` задайте `winner_selection`. Например:

```json
"winner_selection": {
  "candidate": "source-lineage/M249",
  "reference": "source-lineage/M246",
  "games": 192,
  "mcts_simulations": 200
}
```

Сначала штатный workflow V2 проводит эту арену, сохраняет выбор победителя,
затем запускает обычный continuous runner в новой линии с именем `run_id`.
Остальные `training`, `self_play` и `arena` задают параметры продолжения.
Бюджет `winner_selection.mcts_simulations` относится только к первой арене:
например, `arena.mcts_simulations: 64` оставляет последующие арены по 64 sims.
При победе M246 новые поколения начинаются с M247; при победе M249 — с M250.
Старая линия и её чекпойнты сохраняются. Adam и исходный replay наследуются
от выбранного родителя; обе возможные конфигурации проверяются до старта арены.

Выбирается сторона с большим числом побед. Ничья, невалидный результат,
технические партии, неполный набор игр или несовпадение identity останавливают
workflow в `STOPPED`, без запуска обучения. Дальнейшее решение принимает
оператор новым job. Выбор и SHA чекпойнта сохраняются в состоянии шага `winner`;
возобновление прерванного обучения не повторяет завершённую арену и выбор.

`training.iterations` должен быть положительным числом или `null` для работы
до мягкой остановки. `parent` и `ab_tests` вместе с `winner_selection` запрещены.
Обычные A/B-тесты параметров ниже сохраняют прежнее поведение.
Готовый пример: `configs/operator/torus9-arena-winner-continuation.json`.

Добавьте, например:

```json
"ab_tests": [
  {
    "id": "learning-rate",
    "iterations": 5,
    "A": {"learning_rate": 0.00005},
    "B": {"learning_rate": 0.00003},
    "arena": {"games": 192, "mcts_simulations": 128}
  }
]
```

После основного блока V2 последовательно выполняет тесты. В каждом тесте обе
ветки начинают с одного итогового чекпойнта основного блока, обучаются указанное
число итераций, затем играют друг против друга. Общие параметры наследуются,
в A/B перечисляются только изменения. Арена A/B выполняется в конце теста;
`every_iterations` внутри A/B не допускается. Победитель отражается в отчёте,
автоматического продолжения его ветки нет. Несколько тестов независимы и используют
одного родителя. Для одних A/B установите `training.iterations` в 0.

## Что делает V2 автоматически

Сохраняет исходные параметры, развёрнутый план и commit в
`runs/torus9/orchestration/jobs/<run_id>/`. Контроллер работает из неизменяемой
копии кода этого commit. Обычная смена HEAD разработчиком не меняет его код.
Состояния шагов, артефакты и outbox обслуживаются стандартным V2.
Повтор той же команды использует сохранённое состояние; завершённые шаги
не выполняются повторно. Одновременное исполнение защищает штатная lease V2.
Изменение параметров требует нового `run_id`. Это не команда перезапуска уже
работающего контроллера. После запуска detached controller сначала валидирует
подписанный PID-bound child-permit в pinned runtime и посылает оператору короткий
versioned `READY` через anonymous pipe. `job` сообщает `STARTED` только после
этого handshake; bounded timeout и остановка process group не оставляют
неподтверждённый controller при ошибке запуска. После `READY` controller
продолжает работу независимо от завершения launcher-процесса.

Telegram берётся из стандартного `~/.config/gocube-alphazero/telegram.env`
или переменных `GOCUBE_TELEGRAM_BOT_TOKEN` / `GOCUBE_TELEGRAM_CHAT_ID`.
Пустые/пробельные переменные не выключают настройку из файла.
Без настроенного транспорта новый job не стартует. Сетевые сбои обслуживает
существующий durable outbox; факт наличия настройки не гарантирует доставку.
Событие начала сохраняет параметры обучения, replay, арены и остановки,
поэтому сообщение после чтения из outbox содержит те же настройки.

## Запрет самостоятельных правок

Корневой `AGENTS.md` требует отдельного разрешения пользователя на изменение
реализации, уведомлений, launcher, сервисов, среды запуска и самих правил.
Разрешение запускать/настраивать обучение относится только к JSON и штатным
командам. Нельзя обходить правило скриптом вне репозитория.

`AGENTS.md` — инструкция агенту, не разграничение прав ОС. Правило запрещает
агенту менять реализацию без отдельного разрешения, но не блокирует запись в
файлы технически. Защита GitHub и CODEOWNERS по просьбе пользователя не добавляются.

## Offline A/B и A/B/C на существующем replay

Только в `ab_tests` доступно поле `offline_replay`: список зарегистрированных
checkpoint selectors, чьи fresh/rolling replay-манифесты являются входами каждой
iteration. Checkpoints должны образовывать последовательную цепочку от `parent`.
`training.iterations` должен быть 0; обычное обучение эту опцию не принимает.
Новые self-play игры не генерируются. SHA манифестов и shards проверяются до
старта и при чтении. Исторические окна replay используются целиком, включая
предшествующие поколения, а не только fresh data.

Для offline теста можно указать `arms` с двумя или более именованными ветками
вместо `A`/`B`. Все ветки стартуют от одного parent с Adam state, после обучения
выполняется полный round-robin с одинаковыми arena settings, seed, paired starts
и color swap. Арены диагностические; победитель не продолжает production.

```json
"training": {"iterations": 0, "learning_rate": 0.000025,
             "gradient_clip": 8.0, "replay_generations": 5},
"ab_tests": [{
  "id": "batch", "iterations": 5,
  "offline_replay": ["source/M256", "source/M257", "source/M258", "source/M259", "source/M260"],
  "arms": {
    "B64": {"batch_size": 64, "updates_per_iteration": 2560},
    "B128": {"batch_size": 128, "updates_per_iteration": 1280},
    "B256": {"batch_size": 256, "updates_per_iteration": 640}
  },
  "arena": {"games": 192, "mcts_simulations": 64, "tree_reuse": true}
}]
```

Используйте реальные selectors: поколения могут относиться к разным lineage.
В `runs/torus9/experiments/<experiment_id>/state.json` сохраняются результаты
всех пар и ссылки на независимые output lineages. Production parent и replay
не копируются и не изменяются. Метрики каждой iteration содержат losses,
validation, wall time/минуты, optimizer updates/sec, samples/sec и CUDA allocator
peak VRAM. Время измеряет optimizer loop с синхронизацией CUDA, включая
публикацию progress, без replay loading, validation и checkpoint I/O.

Sampler сохранён: `random.Random(training_seed + ordinary_update)` на каждый
update. При разных batch/числе updates одинаковый seed не означает одинаковый
поток sample IDs. Распределение остаётся uniform-over-positions с replacement.


### Offline variants against one registered reference

Use `ab_tests[].arms` for two or more offline variants, and set
`ab_tests[].arena.reference` to a registered `lineage/checkpoint_id` to evaluate
**each final against that reference**. The default without reference remains
round-robin. Reference is resolved and SHA-pinned at `job --check`; it is rejected
for online A/B. All comparisons use the same games, simulations, seed, paired
starts, color swaps and optional tree reuse. The reference is never trained.

The complete four-LR job is
`configs/operator/az18-offline-lr-abcd-20261008-v3.json`: five historical replay
iterations per arm from M255, then four 512-game, 64-simulation Arenas against
S50-2/M260. Run it with the normal `production_entrypoint job FILE --check`, then
`production_entrypoint job FILE`, specifying the actual `--runs-root` for both.
No separate arm launches or manual Arena jobs are needed. Repeat the same command
with the same JSON to resume. Completed generations and Arenas are reused.
Training, replay-cache inference and Arena games run in supervised workers;
Telegram events describe the actual offline execution rather than inherited
self-play settings. See the launch guide for the full configuration and paths.

## offline_scratch

[Готовый job M250–M313](../../configs/operator/torus9-offline-scratch-8x128.json)
использует тот же `gocube-operator-job-v1` и один шаг continuous_training.
Допустимы schema, run_id, topology=torus9 и объект offline_scratch.
Для [офлайн-обучения V5 на 9×9 и 16×16](../../configs/operator/v5-offline-9-16.json)
вместо `offline_scratch.dataset` добавьте на верхнем уровне `replay_sources` с
`online: 0` и `datasets`. Описание весов, загрузки и валидации есть в
[руководстве](ORCHESTRATOR_V2_LAUNCH_GUIDE.md#несколько-источников-replay-для-v5).
Не указывайте parent, self_play, training, ab_tests или внешние arenas.

| Поля offline_scratch | Контракт |
| --- | --- |
| architecture_id | Необязательно. По умолчанию `GoldenGraphNetV2-Torus9-5CH`. Для признаков размера выберите `GoldenGraphNetV3-Torus-5CH`, для размера и коми — `GoldenGraphNetV4-Torus-5CH`, для [распределения счёта](../MULTI_LABELLED_VALUE.md) — `GoldenGraphNetV5-Torus-5CH-MLV`. |
| blocks, hidden | Положительные целые. Глубина и ширина графовой сети 5CH. |
| initialization_seed, training_seed | Независимые целые от 0 до 2⁶³−1. Инициализация на CPU, свежий Adam с нулевыми часами. |
| initial_checkpoint | Опционально `lineage/S0` для той же архитектуры и initialization_seed. Закрепляется SHA, читаются только веса для инициализации. Вторая копия S0 не создаётся. |
| preserve_adam | Optional boolean, only with parameter_mode full_finetune and trained initial_checkpoint of the same MLV architecture (V5 or NBT5). Inherits both Adam moments and per-parameter clocks. Adam betas, eps and weight decay must match the parent; LR is newly scheduled. Without this opt-in the previous fresh-Adam behavior remains. |
| exclude_duplicate_historical_trajectories | Optional boolean; true requires only independent historical Torus9 5CH komi 1.5 replay_sources. Before splitting, retain the first pinned source/shard/row for an identical observation trajectory of at most three saved rows and exclude later distinct IDs. Longer trajectory collisions and repeated IDs remain errors. Report excluded game/position counts by source; bind policy to the dataset fingerprint. |
| dataset | first, last включительно и массив sources. Каждая запись задаёт lineage, first и last внутри диапазона. Выбирайте исходных владельцев партий. |
| split | seed ≥0, положительные доли train, validation, test с суммой 1. Минимум три уникальные партии. |
| sampling, batch_size, gradient_clip | uniform с возвращением по train-позициям, положительные размер batch и порог нормы градиента. |
| adam | Опциональные beta1=0.9, beta2=0.999 в [0,1), eps=1e-8 >0, weight_decay=0 ≥0. |
| max_steps, max_passes | Хотя бы один положительный лимит. Первый целый. Используется меньший бюджет, число полных batches по лимиту проходов округляется вниз. |
| validate_every, save_every | Положительные интервалы в optimizer steps. Дополнительные checkpoints на новом минимуме, смене LR, паузе, остановке, перед Arena и при завершении. |
| schedule | Обязательный rates и опциональные warmup, stage_steps, patience, min_steps, min_delta, stop_on_plateau. |
| arena | Опциональная финальная Arena. reference обязателен. games (по умолчанию 192, чётное ≥192), mcts_simulations (128), master_seed, tree_reuse, board_size и referee как у отдельной Arena. На больших досках используется Golden-2. Для V5 с Golden-2 можно указать komi матча от 1,5 до 6,5 с шагом 1. every_steps добавляет промежуточные сравнения текущих весов. |

В V3 для площади A берутся признаки `(sqrt(A) - 9) / 10` и
`1 - 81.5 / (A + 0.5)`. Три линейные проекции без смещения добавляют
поправки ко всем вершинам до первого блока, логитам WDL и PASS и нормированному
Score. Веса проекций получают независимую инициализацию N(0, 0.01²).
При ширине 128 добавляется 266 параметров. Веса общие для всех размеров,
признаки заново вычисляются для каждого графа и сохраняют симметрии тора.
На 9×9 обе компоненты равны нулю. Для обучения поправок используйте
`self_play.board_mix` с зарегистрированным `S0` V3 или обученным scratch-снимком
в отдельном задании. Для старта с `S0` требуется нулевой weight_decay.

Один элемент rates задаёт постоянный LR. Несколько положительных значений
должны строго убывать. Первые warmup шагов (по умолчанию 0) линейно повышают
LR до rates[0]. Для переходов по шагам задайте stage_steps с длительностями
первых N−1 этапов после warmup, например `[5000, 3000, 2000]` при четырёх LR.
Для переходов по plateau опустите stage_steps и задайте patience в проверках
validation. min_steps (1) ограничивает минимальную длительность этапа,
min_delta (0) задаёт порог улучшения относительно лучшего значимого значения
этапа. Счётчики сбрасываются при переходе, Adam сохраняется. stop_on_plateau
(true требует patience) завершает последний этап по этому критерию, по
умолчанию действует только бюджет. Минимум для выбора модели отслеживается
отдельно по всем validation, без порога min_delta.

Для режима исторических диапазонов preflight разрешает графы, JSON provenance, fresh manifests и размеры файлов.
Отсутствующий явно запрошенный источник блокирует запуск, пробелы между
диапазонами выводятся в missing_generations. Подмена поколений отсутствует.
Внутри supervised worker проверяются SHA и контракты Golden graph-area при
коми 1.5, targets и actor каждой партии. Используются только learner rows,
уже прошедшие отбор eligible при создании артефакта. Технические партии
исключаются, противоречивые дубликаты и повреждённые данные блокируют работу.

`active/<run_id>/dataset.json` связывает game ID с SHA шарда и индексом.
`split.json` сохраняет seed, membership и fingerprint. Сортировка по SHA-256
от `seed:game_id`, округление числа train и validation, остаток для test,
минимум одна партия каждой части. Для повторения используйте те же источники
и split, сверьте оба fingerprint в manifest. Sampler восстанавливается из
training_seed и номера следующего update. CUDA побитовая идентичность между
разными устройствами не гарантируется.

Checkpoint `S<step>` содержит параметры сети и Adam, RNG, историю и состояние
расписания. Номер поколения в графе — порядковый номер сохранения. После
паузы используйте resume исходного job, без изменения параметров или pin.
Каждая запись `metrics/validation.json` соответствует одному шагу валидации.
`metrics/heads.svg` показывает две кривые по каждой голове в зависимости от
номера обновления. История и статистика незавершённого интервала сохраняются
в checkpoint, включая паузу между валидациями.

| Поля | Что измеряется |
| --- | --- |
| `training.{policy,wdl,ownership,score,total}` | Средние потери по всем обновлениям с прошлой валидации или начала обучения. Размер batch постоянен. |
| `policy`, `wdl`, `ownership`, `score`, `total` | Средние по всем позициям validation. Выбор модели и расписание используют сумму потерь по версии архитектуры. |
| `area_nll`, `mlv_nll` | Только V5. Потери распределения площади и средняя потеря на шести порогах входят в `total` для training, validation и test. |
| `policy_kl`, `policy_entropy` | KL(MCTS ‖ сеть) и энтропия политики сети в натах по всему пространству действий. |
| `brier`, `ownership_accuracy`, `score_mae_points` | Сумма квадратов ошибок вероятностей WDL на позицию, доля верно классифицированных точек с учётом нейтральных, средняя абсолютная ошибка в очках. |
| `interval_steps`, `grad_norm_before_clip`, `gradient_clipping_rate` | Число обновлений, средняя норма до ограничения и доля обновлений с нормой выше порога. |
| `positions_per_second` | Обработанные позиции за секунду шагов обучения, включая выборку и синхронизацию GPU. Валидация, паузы и запись checkpoint исключены. |
| `gpu_memory_peak_bytes` | Пик выделенной тензорам памяти CUDA по PyTorch за интервал вместе с валидацией. На CPU значение null. |

`report.json` сохраняет
итоги, test, позиции, время шагов по CUDA events (без подготовки и Arena),
ссылку на победителя и сравнения. Независимые оценки остаются в
`torus9/evaluations`, веса и исходные партии не копируются.
Применяется существующий run_lifecycle. Архивируйте завершённую ACTIVE
lineage целиком через rename в archive (ARCHIVED). Перед возможным удалением
обязательны проверка внешних зависимостей и запись DISCARDED с датой,
причиной, полезными результатами и PR/commit в `docs/experiments/discarded/`.

### Продолжение scratch через parent

Для V3 16×128 есть [два последовательных задания с проверками](ORCHESTRATOR_V2_LAUNCH_GUIDE.md#v3-16128-от-исторических-партий-до-трёх-досок).
В заданиях с `self_play.board_mix` селектор `parent: "<lineage>/best-validation"`
закрепляет зарегистрированную модель с минимальной потерей validation из
исходного завершённого `offline_scratch`. Результат продолжения в этом
выборе не участвует. В `final_arena.reference` допустим тот же селектор родителя.

Для обычного online job укажите `parent` в формате `lineage/S<step>`.
Используйте положительный шаг и отдельный run_id. Выбирайте модель по
`report.json → best_checkpoint`. Перед запуском выполните
`production_entrypoint job FILE --check`. Родитель остаётся неизменным.
Новый job наследует `training_seed`, betas, eps, оба момента и локальные
шаги каждой именованной группы Adam. Поддерживается `weight_decay=0`.
Например, после `S2000` первый online update равен 1, шаг Adam равен 2001.
Шаги продолжения хранятся как `clock_origin[name] + ordinary_update`.
Веса, порядок параметров и формат четырёх выходов задаёт checkpoint.
Self-play собирает свежие train и validation, без чтения offline split.

### Перенос на другую доску

`gocube_golden.board_spec.BoardSpec` задаёт ширину, высоту, топологию torus,
пять каналов без komi, числовое komi и версию нормализации
`points-plus-half-v1`. Для N точек вход имеет форму [5,N], индекс PASS равен N,
policy имеет N+1 логитов, WDL — три, ownership — [N,3] с классами свой,
чужой, нейтральный. Replay хранит индексы классов [N]. Цель score равна
разнице очков с позиции игрока, делённой на N+0.5. Обратное преобразование
применяется к MAE. Для исторического Torus9 сохраняются 81.5, хеши моделей,
контракт replay и правило преобразования M137.

`model_factory.load_model` строго восстанавливает исходную архитектуру.
Для явного переноса весов используйте `transfer_model(source, board)`.
Для переноса вместе с Adam у `OrdinaryTrainer` предусмотрен `transfer_to=board`.
Новая сеть получает все обучаемые параметры, таблицы соседей строятся по
целевому графу. При обучении через `self_play.board_mix` линия и чекпойнт сохраняют
топологию Torus9, а граф для каждого размера создаётся в памяти. Все размеры
используют одни параметры сети и один Adam. Если нужна отдельная линия
для единственного нового размера, начните с исходного чекпойнта
на целевой доске и пустых `replay_buckets` и `validation_buckets`.
Не связывайте узлы разных топологий отношением parent в графе.

На уровне V2 `GenerationRunner` поддерживает `torus13`, `torus16` и `torus19` для
одиночной генерации Golden с уже подготовленным родителем на той же доске.
В `EffectiveConfig.compatibility` передаются `board_spec=asdict(board)`,
`input_channels=5`, `target_fingerprint=board.target_fingerprint()`.
Топология должна совпадать с `board.name`, а `self_play.komi` с `board.komi`.
Смена размера через обычный селектор parent, публикация исходного узла
новой топологии и публичный continuous job с отдельной линией большого
размера пока не поддержаны. Для V2 Arena на уже зарегистрированных снимках
одной большой топологии доступен профиль этой доски с суффиксом `|5ch`. Тестовые значения komi не являются рекомендациями для обучения.
См. [синтетическую проверку переноса и генерации](../../tests/test_five_channel_boards.py).

## Learning curve on frozen historical replay

The exclusive opt-in `learning_curve` section routes through the same `job`
command and durable workflow. It accepts parent/source checkpoint selectors,
external output, two LR arms and update snapshots; no Arena/self-play/MCTS runs.
See [learning-curve.md](learning-curve.md) and the tracked launch guide for the
strict schema, inherited Adam, position-weighted objective, immutable snapshots,
resume and whole-game exclusion interface. Example:
`configs/diagnostics/h269-m270-learning-curve-20261011.json`.

## Одна сеть 16×128 для переноса между торами

[Задание Torus9 16×128](../../configs/operator/torus9-offline-scratch-16x128.json)
инициализирует 848 393 параметра с нуля и использует только replay M250–M313.
При [проверенном разбиении](../diagnostics/torus9-m250-m313/README.md)
на 2 439 756 тренировочных позиций и batch 128 бюджет составляет до 95 302
обновлений с возможной досрочной остановкой. Лучший по validation снимок
проходит Arena с M313 по Golden-2 (768 партий, 64 симуляции).

Для переноса возьмите один и тот же `best_checkpoint` из `report.json` как
исходный снимок для 13×13, 16×16 и 19×19. Для каждого размера используйте свой
`BoardSpec` с отдельно выбранным komi. При переносе сохраняются все обученные
параметры и Adam, а таблицы соседей строятся заново. Размер Policy с PASS
меняется с 82 на 170, 257 и 362. Данные self-play и validation собираются отдельно
на каждой доске. Дообучение каждой копии создаёт отдельную линию весов.

Этот пример выполняет обучение на 9×9. Для совместного обучения на нескольких
размерах предусмотрен отдельный job с `self_play.board_mix`.

### PCR replay positions

For a continuous Torus9 generate-only job using PCR and the native search,
set `self_play.collection_queue.replay_positions` to `"all"` to retain one
training row per move in every valid game. The default `"full"` keeps the
existing full-search-only replay. The `"all"` mode stores per-row integer
`new_simulations` and `inherited_visits`; policy still uses total root visits.
The normal offline reader trains on both groups without a special reader.
Use a fresh run ID to change the replay mode; resume keeps the original mode.
This does not change PCR budget selection, tree reuse, seeds or the game rules.
