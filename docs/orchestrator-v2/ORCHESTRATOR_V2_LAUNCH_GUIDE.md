# Orchestrator V2: руководство по режимам и запуску

Это обязательная инструкция для агента и оператора. Перед запуском, возобновлением
или изменением параметров прочитайте **версию из того commit, который будет исполнять
job**, проверьте реальные артефакты и выполните `job --check`. Не переносите настройки
из примеров в production без проверки фактической lineage.

Файл хранится в Git вместе с реализацией. `AGENTS.md` требует его прочитать;
публичная точка запуска выводит путь и ссылку на GitHub. Команда `guide` показывает
текст. CI и `job` сверяют fingerprint проверенных интерфейсов с маркером в конце
файла: изменения поддерживаемых режимов требуют пересмотра инструкции. При
регистрации нового job сохраняется `operator-guide.json` с SHA256 инструкции.
Автоматическая проверка подтверждает согласованность версий; прочитать и правильно
применить инструкцию обязан запускающий агент.

## Единственная публичная граница запуска

Работайте из отдельного worktree, если требуется разрешённое изменение кода.
Не меняйте рабочее дерево, HEAD или immutable runtime действующего процесса.
Код и это руководство для настоящего запуска должны быть закоммичены;
локальная правка инструкции блокирует запуск до commit. Используйте Python окружения
проекта; ниже `.venv/bin/python` означает фактический доступный интерпретатор.

```bash
.venv/bin/python -m gocube_golden.orchestrator_v2.production_entrypoint guide
.venv/bin/python -m gocube_golden.orchestrator_v2.production_entrypoint job configs/operator/my-job.json --runs-root /absolute/path/runs --check
.venv/bin/python -m gocube_golden.orchestrator_v2.production_entrypoint job configs/operator/my-job.json --runs-root /absolute/path/runs
```

`--check` разрешает зарегистрированные checkpoint и replay, нормализует параметры
и показывает compiled plan. Не создаёт job, не обучает, не играет и не отправляет
уведомления. Проверяйте не только успешное завершение, но и полученные настройки.
Настоящий запуск регистрирует параметры, закрепляет commit, создаёт стандартный
контроллер с READY handshake и использует стандартные lease/supervision/outbox.
Нельзя заменять его самодельным launcher, вызовами training/selfplay engine или
ручным workflow. Для запуска нового job нужен стандартный Telegram config.
Восстановление зарегистрированного job после запроса паузы доступно при
недоступности Telegram.
Не отправляйте тестовое сообщение без запроса.

Публичный JSON имеет `schema: "gocube-operator-job-v1"`. Сейчас поддерживается
**Torus9 5CH, komi 1.5**, включая обучение на нескольких размерах тора
через `self_play.board_mix`, и отдельный режим Torus9 с признаками правил (12 каналов). Для продолжения нужна совместимая обученная модель с Adam state, включая
завершённую адаптацию M137 или обученный `offline_scratch` с нулевым weight_decay.
Для старта `board_mix` с нуля подходит также зарегистрированный `S0` новой сети V3, V4 или V5.
Старые 6CH и незавершённые adaptation checkpoints не являются
допустимым родителем ordinary training. Checkpoint задаётся селектором
`lineage/checkpoint_id`, а не путём, скриптом или командой. Resolver ищет единственный
зарегистрированный checkpoint в `torus9/active` или `torus9/archive` и проверяет
целостность/совместимость. Optimizer state продолжается, не сбрасывается.

## Какие публичные режимы поддерживаются

| Режим | Как выбрать | Self-play | Результат |
| --- | --- | --- | --- |
| Конечное ordinary training | `parent`, `training.iterations: N > 0` | Да | Новая отдельная lineage; периодические арены |
| Непрерывное training | `training.iterations: null` | Да | Durable run без заданного последнего поколения |
| Training, затем A/B | Конечное training и `ab_tests` | Да | Все тесты стартуют от общего результата основной части job |
| Только обычный A/B | `training.iterations: 0`, `ab_tests` с `A`/`B` | Да, в каждой ветке | Две независимые ветки и итоговая арена |
| Offline с нуля | `offline_scratch`, без `parent` | **Нет** | Одна новая lineage, фиксированный датасет, выбор по validation, опциональная Arena |
| Offline A/B | `training.iterations: 0`, `offline_replay`, `A`/`B` | **Нет** | Обучение на историческом replay, арена финалов либо каждого финала против reference |
| Offline A/B/C и больше | То же, `arms` с ≥2 именами | **Нет** | Все ветки и round-robin каждой пары либо арены против reference |
| Policy-target mixture diagnostic | `training.iterations: 0`, `policy_target_mix` | **Нет** | Фиксированная смесь 56/8, два paired arms, test только на endpoint; без Arena |
| Диагностическая learning curve | Отдельная секция `learning_curve`, без training/A/B/arena | **Нет** | Две непрерывные траектории, snapshots и оценка loss; без игр и поиска |
| Только арены | `arenas`; training и ab_tests отсутствуют либо iterations=0 | **Нет** | Сравнение уже зарегистрированных checkpoint |
| Выбор победителя → training | `winner_selection`, без `parent`/A/B; iterations>0 либо null | После выбора — да | Арена выбирает родителя новой lineage |
| Явные дополнительные арены | `arenas` вместе с конечным training/A/B | По основному режиму | Дополнительные арены известных checkpoint после основных действий |

`iterations: null` нельзя сочетать с A/B: бесконечная часть не завершится.
Арены после неё также не выполнятся, пока основной шаг не завершён. Несколько
`ab_tests` независимы: каждый стартует от одного общего родителя, а не от победителя
предыдущего теста. Победитель A/B автоматически не продолжает production.

## Параметры и наследование

Верхний уровень: `schema`, `run_id`, `topology`, `parent`, `training`, `arena`,
`execution`, `ab_tests`, `arenas`, `self_play`, `winner_selection`, `offline_scratch`, `replay_budget`, `final_arena`, `policy_target_mix`, `learning_curve`, `arena_series`. Неизвестные поля
отвергаются. `run_id`, id теста/арены и имена arms: буквы, цифры, `_`, `-`, `.`,
первый символ — буква или цифра. Один run_id нельзя перепрофилировать изменением JSON.
`topology` по умолчанию `torus9`; остальные значения этим публичным job не поддерживаются.

**Значения ниже — defaults интерфейса, а не настройки текущей production lineage.**
Обычные параметры обучения задайте явно после изучения родителя и истории.
Модель, оптимизатор, совместимость, training seed и остальные поддерживаемые
унаследованные настройки берутся из effective config родителя.

| `training` | Default | Ограничение / смысл |
| --- | --- | --- |
| `iterations` | 5 | Целое ≥0 либо null; 0 отключает основную часть training |
| `games_per_iteration` | 384 | Положительное целое; свежие self-play игры ordinary режима |
| `mcts_simulations` | 200 | Положительное целое; fixed self-play budget |
| `learning_rate` | 0.00005 | Конечное положительное число; не предполагает LR scaling при смене batch |
| `updates_per_iteration` | 160 | Положительное целое; число optimizer updates |
| `batch_size` | 64 | Любое положительное целое |
| `gradient_clip` | 1.0 | Конечное положительное число |
| `replay_generations` | 6 | Положительное целое; rolling replay ordinary режима |

Samples = batch_size × updates_per_iteration, с выборкой позиций с возвращением.
Изменение batch при фиксированных updates меняет объём обучения. Для честного
сравнения фиксируйте samples и явно меняйте updates.

`execution` сейчас фиксирован: `device: "cuda"`, `workers: 16`. Другие значения
отвергаются. Используются стандартные active games 4/worker и inference batch cap
64 / wait 1 ms; публичных переключателей этих лимитов нет.

В `arena` по умолчанию действуют `every_iterations`=5, `games`=192,
`mcts_simulations`=128, [`board_size`](#arena-на-больших-досках)=9.
Доступны необязательные boolean `tree_reuse` и `compare_to_parent`. Games — чётное число ≥64; budgets положительные.
Arena использует paired starts/color swap, noise off, temperature 0,
cpuct 1.25, FPU 0, watchdog 1000 на 9×9, komi 1.5. Resignation и fast search отключены.
`compare_to_parent: true` доступен для ordinary continuous training: каждая
плановая арена сравнивает новое поколение с исходным parent job. Так можно
сравнивать все поколения с фиксированным чемпионом. Арена остаётся диагностической:
она не останавливает обучение и не выбирает нового parent. Без этого поля
сохраняется сравнение с checkpoint на `every_iterations` поколений раньше.
`tree_reuse` включайте явно и одинаково для сравниваемых сетей. Для A/B arena
доступны games, mcts_simulations, board_size, tree_reuse и общий master_seed. Offline
дополнительно принимает reference для сравнений всех финалов с одной
зарегистрированной моделью. Публичного arm-specific arena seed нет.

`self_play` доступен ordinary training и обычным A/B веткам:

```json
{
  "search_mode": "pcr",
  "pcr": {"cheap_simulations": 100, "full_simulations": 400, "full_probability": 0.33},
  "master_seed": 2026100501,
  "tree_reuse": true
}
```

`search_mode` — `fixed` или `pcr`. Без PCR используется fixed budget из training;
объект `pcr` допустим только при явном `search_mode: "pcr"`. Cheap/full —
положительные целые, full>cheap; full_probability строго между 0 и 1.
Full-позиции имеют обычный root noise и learner targets; cheap-позиции не попадают
в learner replay и используют noise off. Raw артефакт сохраняет все ходы.
Master seed — целое ≥0, изменяет только self-play seed, не training seed.
Tree reuse выключен при отсутствии явного включения; у арены и self-play отдельные
переключатели. Offline режим не вызывает self-play независимо от этих полей.

## Примеры ordinary training и обычного A/B

Все селекторы в примерах — placeholders: замените их проверенными артефактами.
Каждый пример — отдельный JSON. Ни один пример сам по себе не разрешает запуск.

```json
{
  "schema": "gocube-operator-job-v1",
  "run_id": "training-example",
  "parent": "source/M255",
  "training": {"iterations": 5, "learning_rate": 0.000025, "batch_size": 128,
    "updates_per_iteration": 1280, "gradient_clip": 8, "replay_generations": 5},
  "arena": {"every_iterations": 5, "games": 192, "mcts_simulations": 64}
}
```

Для непрерывного обучения замените iterations на null и не добавляйте ab_tests.
Чтобы **после** конечного обучения сравнить два LR, добавьте:

```json
{
  "schema": "gocube-operator-job-v1",
  "run_id": "online-ab-example",
  "parent": "source/M255",
  "training": {"iterations": 0, "learning_rate": 0.000025, "batch_size": 128,
    "updates_per_iteration": 1280, "gradient_clip": 8, "replay_generations": 5},
  "ab_tests": [{"id": "learning-rate", "iterations": 5,
    "A": {"learning_rate": 0.000025}, "B": {"learning_rate": 0.000015},
    "arena": {"games": 192, "mcts_simulations": 64}}]
}
```

Здесь iterations=0 означает A/B сразу от source/M255. Для training → A/B поставьте
положительное число. A/B `iterations` обязательно положительное целое; overrides
A/B принимают поля training **кроме iterations**, наследуя общие параметры job.
Каждая обычная ветка генерирует свои игры; этот режим нельзя использовать при
запрете нового self-play. Именованные `arms` доступны только offline.

## Offline training from scratch

Пример [torus9-offline-scratch-8x128.json](../../configs/operator/torus9-offline-scratch-8x128.json)
задаёт одну новую сеть 8×128 и фиксированный набор M250–M313. Это шаблон
эксперимента. Бюджет, LR и выбор судьи требуют научного решения до запуска.
Проверка доступна отдельно.

```bash
REPO=/home/codex/projects/gocube-alphazero
PY="$REPO/.venv/bin/python"
V2=gocube_golden.orchestrator_v2.production_entrypoint
JOB=configs/operator/torus9-offline-scratch-8x128.json
"$PY" -m "$V2" job "$JOB" --runs-root "$REPO/runs" --check
```

Две независимые диагностики для offline_scratch выводят JSON в stdout.
После проверки job сохраните отчёты за пределами runs.

```bash
OMP_NUM_THREADS=1 "$PY" -m "$V2" dataset-audit "$JOB" --runs-root "$REPO/runs" > dataset.json
OMP_NUM_THREADS=1 "$PY" -m "$V2" synthetic-benchmark "$JOB" > benchmark.json
```

dataset-audit читает каждый уникальный SHA learner-шарда, проверяет все
примеры без оптимизатора и считает партии по game_id как при подготовке
обучения. Повтор ID с другими данными является ошибкой. Технические записи,
дубликаты и повреждения исключены из статистики. Ошибки примеров дают код 1
и список в errors, нарушение целостности источника прерывает аудит.
Статистика охватывает train, validation и test вместе, включая позиции с
одинаковыми входами. repeat_observations считает повторы всех пяти плоскостей
без учёта целей и без преобразований симметрии. excluded_before_replay
показывает разницу между зарегистрированным числом исходных партий и
записями learner. При отсутствии исходного счётчика это поле и excluded_total
равны null. Победы считаются по партиям, сумма visits, Score в
очках со стороны хода и энтропия Policy в натах по позициям. Ключ k в
entropy_nats_tenths соответствует интервалу [k/10, (k+1)/10).

synthetic-benchmark использует только синтетические данные и CUDA, создаёт
временные сети и Adam в памяти. Запускайте на свободной GPU. Для 8×80,
8×128 и 16×128 используется B128, для 12×128 B64, B128 и B256. После 10 прогревочных
вызовов замеряются 100 шагов ScratchTrainer и отдельно 200 вызовов
policy/value на GPU с тем же batch. Пики памяти относятся к аллокатору
PyTorch при обучении. Прогноз на 100 000 шагов исключает подготовку,
валидацию, сохранение и Arena. Обе команды не создают lineage.

Проверьте `missing_generations`, список исходных lineage, бюджеты и reference.
Только по разрешению на эксперимент повторите ту же команду без `--check`.
Используйте `status`, `pause`, `resume` с теми же JOB и runs root. Отдельная
команда `stop` для работающего `offline_scratch` запрашивает окончание на
границе шага без дальнейшего обучения. Дождитесь STOPPED через status.
Для временной остановки используйте pause и дождитесь подтверждения готовности
к выключению. Загрузка данных, validation и начатая Arena могут увеличить ожидание.
При resume данные заново проверяются, продолжается сохранённый шаг той же lineage.

Вместе с `offline_scratch` разрешены только schema, run_id, topology. Внутри
задаются архитектура, оба seed, источники, split, параметры Adam, schedule,
бюджеты, интервалы и необязательная arena. Подробная
[спецификация параметров и восстановления](operator-job.md#offline_scratch).
Источник должен владеть fresh self-play. Для Offline A/B найдите исходную
lineage по provenance. Self-play выключен, вход 5×81, выборка uniform. V4 и V5 получают коми отдельно.
Подготовка читает все выбранные learner shards и держит их в оперативной
памяти. Учитывайте объём RAM и место для checkpoints. Production использует CUDA.
Валидация охватывает всю выборку validation. Побеждает checkpoint с минимальной
суммой потерь по его версии модели (четыре слагаемых в V2–V4, шесть в V5). Test оценивается только для выбранной модели по окончании.
В примере единственная Arena сравнивает её с M313, 768 партий, 64 simulations,
paired starts и color swap, судья Golden, коми 1.5, шум выключен, promotion нет.

После каждой валидации, включая последнюю на границе бюджета, откройте
`metrics/heads.svg` в каталоге lineage. Графики показывают средние
потери обучения за интервал и потери полной validation по Policy, WDL,
Ownership и Score. V5 дополнительно показывает `area_nll` и `mlv_nll`. Числа, включая KL, Brier,
точность Ownership, MAE в очках, статистику градиентов, скорость и пик
памяти CUDA, доступны в `metrics/validation.json` и в итоговом `report.json`.
[Описание полей](operator-job.md#offline_scratch). Параметры job не меняются.

### GoldenGraphNetV3 с признаками размера доски

В новом задании `offline_scratch` укажите `"architecture_id": "GoldenGraphNetV3-Torus-5CH"`
рядом с `blocks` и `hidden`. Например, для 16×128 можно взять
[шаблон V2](../../configs/operator/torus9-offline-scratch-16x128.json), задать новый
`run_id` и добавить это поле. Проверьте выбор архитектуры в плане `job --check`.
При отсутствии поля сохраняется V2. Веса и Adam V3 создаются с нуля.
Для повторной инициализации подходит только `S0` той же архитектуры, ширины,
глубины и seed. Конвертации V2 в V3 нет.

Сеть получает размер из `BoardSpec` на входе и в головах WDL, PASS и Score.
Число каналов наблюдения, правила и нормировка Score сохраняются.
На 9×9 оба признака равны нулю. При обучении только на данных Torus9
веса этих признаков не получают градиента от задач сети.

Чтобы обучать сеть на нескольких размерах с первого шага Adam, в **отдельном**
задании укажите `parent` вида `torus9-v3-scratch/S0` и, например,
`"self_play": {"board_mix": {"9": 1, "13": 1, "19": 1}}`.
Замените имя линии зарегистрированным идентификатором. `S0` публикуется
в начале `offline_scratch` после подготовки данных, до первого обновления.
Проверка сверяет веса с инициализацией по seed и проверяет нулевые моменты
и шаги Adam. Offline replay в новую линию не переходит. Для старта с обученной
V3 укажите её `S<step>`. В Arena можно сравнивать V3 с V2 на 9×9, 13×13, 16×16 и 19×19.
Режим обучения с 12 каналами и `self_play.rules` для V3 недоступен.

### V4 с признаками размера и коми

Для новой сети укажите `"architecture_id": "GoldenGraphNetV4-Torus-5CH"` в
`offline_scratch`. V4 сохраняет признаки размера V3. Перед первым блоком сеть
получает дополнительное число из `BoardSpec.komi`, делённое на квадратный
корень из площади. Для белых оно положительно при положительном коми,
для чёрных знак меняется. Обучаемая линейная проекция добавляется ко всем
точкам. Пять плоскостей observation и форматы целей сохранены. Веса V2/V3
не конвертируются в V4.

1. Проверьте [офлайн-задание V4](../../configs/operator/torus9-v4-16x128-m250-m313-v1.json)
   через `production_entrypoint job <файл> --runs-root <runs> --check`.
   В плане должны быть V4 и 64 поколения M250–M313. На этом этапе сохранены
   исходные Golden и коми 1,5. При одном коми сеть не может отделить его эффект
   от цвета хода на 9×9. Запускайте проверенное задание без `--check` по запросу оператора.
2. После COMPLETED проверьте [новую линию с Golden-2](../../configs/operator/torus9-v4-16x128-board-mix-v1.json)
   тем же способом. Сверьте `best-validation`, коми 3,5 в self-play и Arena,
   три отдельных контракта replay и размеры 9, 13, 19. При старте с нулевого
   шага допустим зарегистрированный V4 S0 с `board_mix`, как у V3.
   Для одной доски 9×9 уберите `board_mix`, укажите конкретный обученный
   `S<step>` и размер Arena 9.

```json
{"self_play": {"referee": "golden-2", "komi": 3.5, "board_mix": {"9": 2, "13": 3, "19": 5}}}
```

`self_play.komi` задаёт одно число для всех досок задания, периодической и
финальной Arena. Применяются правила проверки `validate_komi`, включая запрет
7,5. Без поля используется коми родителя (1,5 у offline_scratch).
Для изменения коми создайте новую линию V4 с родителем Golden-2 и прежним
набором размеров. Веса и Adam продолжаются, replay и validation собираются
заново. При продолжении повторяйте выбор судьи и досок. Старые записи
не пересчитываются. Сила соперника не меняет коми автоматически.

В отдельном матче задайте `"referee": "golden-2", "komi": 3.5` в
`arenas[]` (без поля коми 1,5). V4 получает коми этого матча независимо от
коми при обучении. Для V2/V3 параметр влияет только на правила и судью.
Значение 3,5 в примере требует отдельной калибровки для каждой доски.

### V5 с распределением счёта

В новом `offline_scratch` задайте `"architecture_id": "GoldenGraphNetV5-Torus-5CH-MLV"`
и новый `run_id`. Выберите проверенные источники Golden Torus9 5CH с коми 1,5.
Коми подтверждают конфигурация источника и контракты replay. Поля Policy, WDL,
Ownership и Score обязательны. Шесть исходов одной последовательности ходов
рассчитываются в памяти. Сохраняются одни и те же позиции и разбиение по партиям.
Снимки V2–V4 не совместимы с загрузкой в V5. Можно указать зарегистрированный
`initial_checkpoint` V5 той же инициализации.

Проверьте файл через `production_entrypoint job FILE --check`. Убедитесь, что
выбрана V5, а идентификаторы и диапазоны поколений относятся к владельцам replay.
В отчёте V5 сумма `total` включает `area_nll` и `mlv_nll`. Сравнивайте её только
в рамках одного контракта потерь. Отдельно проверяйте исходные четыре метрики.

Для self-play используйте новую линию от обученного V5 и Golden-2 как в V4.
Допустимы только размеры 9, 13, 19 и коми 1,5 / 2,5 / 3,5 / 4,5 / 5,5 / 6,5.
Одно `self_play.komi` действует на все размеры задания и матчи при обучении.
При смене коми создайте дочернюю линию с теми же размерами и свежими партиями.
Для независимой Arena выберите `arenas[].referee = "golden-2"` и задайте
`arenas[].komi`. В `offline_scratch.arena` V5 также доступны `referee = "golden-2"`
и `komi` для оценки модели без смены условий исторических партий. В V5 при 1,5 поиск берёт основной WDL, при других значениях
вычисляет его из распределения площади для выбранного коми. Автоматической
смены коми нет. [Семантика и ограничения V5](../MULTI_LABELLED_VALUE.md).

### V3 16×128 от исторических партий до трёх досок

Это два отдельных задания. [Первый этап](../../configs/operator/torus9-v3-16x128-m250-m313-v1.json)
обучает сеть на сохранённых партиях.
V3 начинает со случайных весов и нулевого Adam. Источники M250–M313 дают
только старые партии 9×9 с разметкой Golden. Разбиение по партиям составляет
90/5/5. Лимиты составляют 100 000 обновлений и пять проходов по train,
возможна более ранняя остановка по плато. Финальной Arena на этом этапе нет.
Убедитесь, что в плане 64 источника без пропусков и выбрана архитектура V3.

```bash
REPO=/home/codex/projects/gocube-alphazero
PY="$REPO/.venv/bin/python"
V2=gocube_golden.orchestrator_v2.production_entrypoint
OFFLINE=configs/operator/torus9-v3-16x128-m250-m313-v1.json
MIX=configs/operator/torus9-v3-16x128-board-mix-v1.json
"$PY" -m "$V2" job "$OFFLINE" --runs-root "$REPO/runs" --check
```

После разрешения на запуск повторите проверенную команду без `--check`.
Дождитесь `COMPLETED`. Для [второго задания](../../configs/operator/torus9-v3-16x128-board-mix-v1.json)
в том же окружении выполните отдельную проверку.

```bash
"$PY" -m "$V2" job "$MIX" --runs-root "$REPO/runs" --check
```

В `parent` для `board_mix` можно задать `<lineage>/best-validation`.
Оператор выбирает первый минимум общей потери validation из исходного
`report.json`, сверяет шаг, ссылку с SHA и завершение offline_scratch.
В плане `parent_checkpoint` содержит конкретный `S<step>`. Сверьте его с
`best_checkpoint`. При отсутствии результата или расхождении проверка завершится
ошибкой. Если у исходной линии есть продолжение, селектор по-прежнему указывает
на результат первого этапа до продолжения. Для иного шага укажите его явно.
В `final_arena.reference` можно повторить тот же селектор родителя.

В пробном поколении 32, 48 и 80 партий и столько же обновлений Adam на
9×9, 13×13 и 19×19 соответственно. Батч содержит 64 позиции одного размера.
Веса и Adam продолжаются с победителя, replay и валидация набираются заново.
Оба признака размера получают обучающий сигнал на больших досках. Проверьте
метрики `boards` каждого размера и диагностическую Arena против родителя
на 19×19 (64 партии). Arena показывает идентификатор родителя `S<step>`,
а стартовый отчёт содержит его `training_seed`. 16×16 оставлен для отдельной
проверки переноса. Второй этап не запускается автоматически.

В этом примере self-play и Arena используют исторический Golden. На позициях
с мёртвыми камнями он может дать другого победителя, чем Golden-2.

При формировании новых обучающих примеров 9×9 валидатор воспроизводит партию
из начального состояния. Перед каждым ходом он сверяет номер хода, выбранное
действие и полное состояние доски, включая историю суперко. При расхождении
он отклоняет партию целиком, даже если ошибка найдена на ходе с дешёвым поиском.
Проверка готовых тензоров replay не подтверждает совпадение старых записей
с исходной историей ходов.

### Однократное продолжение завершённого offline_scratch

Пример [16×128 от S92000](../../configs/operator/torus9-offline-scratch-16x128-continue.json).
Для завершённой активной lineage укажите run_id вида `<lineage>-continue`,
`offline_scratch.continue_sha256` с префиксом sha256: и `arena.reference`
равным исходному победителю `<lineage>/S<step>`. Повторите исходные параметры
и бюджет, оставьте хвост адаптивного расписания от текущего LR и warmup 0.
Поддерживается одна финальная Arena. Проверьте job с --check и запустите
тем же способом, для status/pause/resume используйте файл продолжения.
Новая регистрация V2 сохраняет прежний каталог, SHA родителя, Adam, RNG,
счётчики плато и минимум validation. Шаги абсолютные, интервалы и бюджет
отсчитываются от родителя. Для шагов в пределах прежнего бюджета используется
суффикс -continue. Manifest сохраняет исходный git_commit и фиксирует
execution_code_commit продолжения. Старые report.json и metrics остаются
на месте, новые находятся в continuation/. Загрузка replay выполняется
штатным worker с проверкой прежних dataset.json и split.json.

### Из offline_scratch в обычный self-play

Создайте новый обычный job с другим `run_id`. В `parent` укажите
`<offline_run_id>/S<step>` из `report.json → best_checkpoint` или другой
зарегистрированный обученный снимок этой линии. Например, для сохранённого
шага 2000 из шаблона выше подойдёт
`"parent": "torus9-offline-scratch-8x128-m250-m313-v1/S2000"`.
Уберите секцию `offline_scratch`. Сеть 12×128 задаётся при обучении с нуля
полями `blocks=12`, `hidden=128`. Продолжение автоматически читает их из весов и
метаданных чекпоинта. Не задавайте их повторно в `training`.

Проверьте новый файл через `production_entrypoint job FILE --check`.
Проверка читает родительский снимок на CPU, сверяет архитектуру, граф, хеш,
имена параметров, моменты и шаги Adam. Для перехода нужны `weight_decay=0`
и хотя бы две пригодные партии в первом шарде. Требуется `step > 0`,
кроме старта `board_mix` с `S0` V3, V4 или V5. Все четыре версии поддерживают повторную
инициализацию offline из собственного `S0`.
Счётчики Adam продолжаются с `step`. Online-счётчик начинается с нуля.
Learning rate, batch и clipping задаёт новый job. Offline-расписание, replay
и разбиение датасета остаются в исходной линии. Валидация формируется из
нового self-play. Номер следующего M определяется поколением в графе плюс один.

Для 13×13 и 19×19 доступен [контракт переноса и одиночной генерации](operator-job.md#перенос-на-другую-доску).
Для сравнения двух сетей на 13×13, 16×16 или 19×19 укажите
[размер доски Arena](#arena-на-больших-досках).

### Обучение S118000 на нескольких размерах тора

[Готовый пример для одного поколения](../../configs/operator/torus9-s118-board-mix-v1.json)
продолжает веса и Adam S118000 (16 блоков, ширина 128). Перед запуском выполните

```bash
.venv/bin/python -m gocube_golden.orchestrator_v2.production_entrypoint job configs/operator/torus9-s118-board-mix-v1.json --runs-root /absolute/path/runs --check
```

Помимо проверки родителя, эта команда проверяет на CPU формы и конечность
выходов всех голов на каждом выбранном графе. Проверьте в плане
`self_play.board_mix`, `replay.board_targets`, бюджет и профиль Arena.
Для запуска после проверки используйте ту же команду без `--check`.

В примере `"board_mix": {"19": 8, "13": 1, "9": 1}` задаёт веса отдельно
для распределения числа партий и числа обновлений Adam в каждом поколении.

| Тор | Партий | Обновлений | Позиций при batch 64 | Лимит ходов |
| --- | ---: | ---: | ---: | ---: |
| 19×19 | 128 | 128 | 8192 | 2229 |
| 13×13 | 16 | 16 | 1024 | 1044 |
| 9×9 | 16 | 16 | 1024 | 500 |

Это стартовые настройки. Доля времени на каждой доске зависит от длины
партий и стоимости поиска. Для двух размеров допустимо, например,
`"board_mix": {"19": 4, "13": 1}`. Выберите хотя бы два размера из
`9`, `13`, `19` и целые положительные веса. При округлении по наибольшим
остаткам каждая доска должна получить минимум две партии и одно обновление.
При равенстве остатков приоритет у большей доски. Размеры чередуются между
обновлениями. Каждый батч содержит позиции одного размера, выбранные
равномерно по позициям его окна replay. Поле `board_size` каждой записи
в `training/iter-*.json` показывает фактический порядок.

Режим использует тор с замыканием по обеим осям, пятиканальную сеть,
по умолчанию судью Golden (площадь, позиционное суперко, два паса) и коми 1,5 на всех
размерах. Коми для больших досок не калибровали. Выбор `board_mix`
без поля `self_play.referee` заменяет обычного для Torus9 судью Daoqi на Golden в self-play,
периодической и финальной Arena. Веса и моменты Adam общие. Размер графа,
индекс паса, нормализация счёта и формы целей соответствуют реальной доске.
Лимит ходов равен 500 × площадь / 81 с округлением вверх. Партии,
достигшие лимита без результата, исключаются из обучения и валидации.
На 13×13 и 19×19 поле `trace_prefix` указывает длину префикса
`final_action_trace` для восстановления состояния из `start_state`.

Начинайте с обученного `offline_scratch` Torus9 5CH или с `S0` V3. Задайте новый
`run_id`. Поддержаны конечное и непрерывное обучение, fixed и PCR, tree reuse
и штатная пауза. Отдельный CUDA-аудит паузы рассчитан на одну доску.
Для новой ветви от смешанного чекпойнта снова укажите те же размеры,
веса можно изменить. Для смены набора размеров вернитесь к scratch-родителю.
Режим несовместим с `self_play.rules`, A/B, offline, `replay_budget`
и выбором победителя.

Идентификатор линии и сохраняемый чекпойнт остаются `torus9`.
В первом шарде каждого размера нужны хотя бы две пригодные партии.
От 1 до 8 целых партий (одна восьмая с округлением вниз в этих пределах)
выделяются в постоянную валидацию. Перед обновлениями проверяется наличие
свежих обучающих партий каждого размера. Смотрите раздел `boards` в
`iter-*-summary.json` для сравнения `baseline_validation` и `validation`
каждого размера, числа партий, отсечек и позиций. Общие метрики взвешены
по числу обновлений. По умолчанию Arena играет на 9×9. Размер оценки
можно задать отдельно через `arena.board_size`.

## Offline A/B/C: готовый replay без единой self-play игры

`offline_replay` — опция **только эксперимента**, не обычного обучения. Основная часть
обязана иметь `training.iterations: 0`. `offline_replay` содержит ровно один
зарегистрированный source checkpoint на iteration. Цепочка должна последовательно
продолжать parent; разные поколения могут принадлежать разным lineage.

```json
{
  "schema": "gocube-operator-job-v1",
  "run_id": "offline-batch-example",
  "parent": "source-a/M255",
  "training": {"iterations": 0, "learning_rate": 0.000025,
    "gradient_clip": 8, "replay_generations": 5},
  "ab_tests": [{"id": "batch", "iterations": 5,
    "offline_replay": ["source-a/M256", "source-b/M257", "source-b/M258",
      "source-b/M259", "source-b/M260"],
    "arms": {
      "B64": {"batch_size": 64, "updates_per_iteration": 2560},
      "B128": {"batch_size": 128, "updates_per_iteration": 1280},
      "B256": {"batch_size": 256, "updates_per_iteration": 640}
    },
    "arena": {"games": 192, "mcts_simulations": 64, "tree_reuse": true}
  }]
}
```

Рабочий конкретный пример: `configs/operator/torus9-offline-batch-m255-g256-260-20261007-v1.json`.
Для двух веток можно заменить arms на A/B; нельзя одновременно задавать обе формы.
Все arms получают одну и ту же историческую replay schedule и iteration budget.
Source checkpoint — **описание входных данных итерации**, а не новые веса ветки.
Веса каждой ветки стартуют от одного parent с optimizer и затем продолжают именно
свой предыдущий candidate. Replay берётся из source fresh/rolling manifests:
точные исторические buckets, а не только свежие данные выбранного поколения.
Проверяются совместимость, SHA256 каждого shard, manifest и зарегистрированной
цепочки. Источники используются по ссылкам, не переписываются. Изменение
исторического manifest между итерациями останавливает эксперимент.

Например, историческое rolling окно 5 для поколения 256 — данные 252–256;
следующее — 253–257. Значение replay_generations в experiment JSON не заменяет
исторический manifest самодельным окном. Все дополнительные исторические shards
должны оставаться доступными.

Самплер training engine сохранён: uniform positions с возвращением,
`random.Random(training_seed + ordinary_update)` на каждом update. Общий seed
**не означает одинаковую последовательность sample IDs** при разных batch:
отличаются границы и число updates, меняется optimizer clock. В отчёте указывайте
это ограничение; опции точного общего списка sample IDs пока нет. Не внедряйте
её молча. LR, модель, loss weights, clip и optimizer одинаковы, если они явно
одинаково заданы/унаследованы; автоматического изменения LR из-за batch нет.

Каждая итерация сохраняет checkpoint с optimizer, обычные losses/telemetry,
optimizer-loop wall time (секунды и минуты), updates/sec, samples/sec,
CUDA peak allocated/reserved bytes. Измеренное training time включает progress
publishing и синхронизацию, исключает загрузку replay, validation и сохранение
checkpoint. Mean total loss — сумма policy + WDL/value + ownership + score;
последние два — отдельные aux losses. Для полного job elapsed используйте timestamps
и указывайте отличие от training time. Не подменяйте allocated bytes показанием
всей видеокарты из nvidia-smi.

Без `ab_tests[].arena.reference` после всех итераций запускается round-robin **финалов**: каждая неупорядоченная
пара один раз, общий budget/seed, paired starts/color swap, noise off. При N arms
число пар N×(N−1)/2. Игры арены являются оценкой, а не self-play и не добавляются
в replay. Итог `experiments/<run_id>-ab-<test_id>/report.json`: поколения, losses,
minutes, среднее/общее время, ускорение относительно наименьшего batch, все арены.
Ветки имеют отдельные lineage и не выбираются автоматически для production.
Поле `arms.<arm>.optimizer_steps` в отчёте — число обновлений **на итерацию**
(`training.updates_per_iteration` в operator JSON), а не сумма по всем поколениям.

### Offline A/B/C/D с общей reference: четыре прогона и четыре арены

В `ab_tests[].arena` можно добавить `reference: "lineage/checkpoint_id"`.
Это доступно только offline: зарегистрированный Torus9 5CH checkpoint разрешается
и проверяется до запуска, его SHA закрепляется в experiment config. После обучения
каждый финал выступает candidate против этой общей reference. При четырёх arms
будет ровно четыре арены; round-robin дополнительно не запускается. Budget, seed,
paired starts/color swap и search settings одинаковы для всех сравнений.
Без reference сохраняется прежний round-robin (шесть арен для четырёх arms).

Готовый AZ-18: `configs/operator/az18-offline-lr-abcd-20261008-v3.json`.
A/B/C/D стартуют от M255 с его Adam state, проходят исторические M256–M260,
LR соответственно 2.5e-5 / 5e-5 / 1e-4 / 2e-4. Все используют batch=64,
2560 updates/iteration, clip=8, Policy Surprise weight=0.5, общий унаследованный
training seed. Self-play не запускается. Затем четыре финала сравниваются с
зарегистрированным S50-2/M260: **512 игр, 64 sims**, tree reuse включён,
arena seed=2026100702. Этот job выполняет четыре новых независимых обучения,
не переиспользует частичные lineage предыдущих AZ-18 jobs.

```bash
.venv/bin/python -m gocube_golden.orchestrator_v2.production_entrypoint job configs/operator/az18-offline-lr-abcd-20261008-v3.json --runs-root /absolute/path/runs --check
.venv/bin/python -m gocube_golden.orchestrator_v2.production_entrypoint job configs/operator/az18-offline-lr-abcd-20261008-v3.json --runs-root /absolute/path/runs
```

Повторяется та же команда с неизменным JSON для resume. Controller использует
штатные lease, immutable runtime, child permits, supervisor и notification outbox.
Он сохраняет checkpoint каждой завершённой итерации; после прерывания controller продолжает с неё,
а уже закоммиченный child и законченные арены проверяются и переиспользуются.
Offline experiment использует штатную workflow policy: до двух повторов технической
ошибки. Ошибки параметров/целостности и durable supervisor stop не обходятся
повторами; terminal FAILED/STOPPED не сбрасываются повторным `job`.
Сами Adam updates, replay sampling, Policy Surprise inference и игры выполняют
training adapter / Arena engine в supervised workers. Controller управляет
зависимостями и проверяет артефакты; в нём нет model inference или training loop.

Telegram сообщает фактический offline-режим, 0 self-play игр, отключённые
периодические арены, параметры каждой ветки, поколения и результаты настоящих
арен. Финальные сравнения публикует штатный Arena lifecycle. Исторические
effective self-play настройки не представляются как исполняемый план.
`experiments/<run_id>-ab-lr/report.json` содержит все четыре финала, training
telemetry и четыре Arena результата; `state.json` хранит прогресс восстановления.
Арены experiment сохраняются в `<runs-root>/torus9/evaluations/`, а не в
каталоге `runs` immutable runtime. Транспорт и правила повторной доставки
уведомлений остаются стандартными.

### Opt-in historical Policy Surprise frequency sampling

Only offline arms accept `replay_sampling`: `{"mode":"uniform"}` (the default)
or `{"mode":"policy_surprise","weight":0.5}`. All other learner budgets and
semantics inherit normally. No setting changes the existing uniform RNG path;
weight zero also uses that exact path. Validation stays on its fixed sampler.
There is no importance correction or per-sample loss scaling.

### Fixed-mixture policy-target transfer diagnostic

`policy_target_mix` is a bounded, no-Arena diagnostic for transferring an
already saved set of changed policy targets. It is a standalone
`gocube-operator-job-v1` action; do not combine it with ordinary training,
`ab_tests`, `arenas`, or winner selection. A concrete job uses
`training.iterations: 0`, `learning_rate: 0.000025`, `batch_size: 64`,
`updates_per_iteration: 640`, `gradient_clip: 8`, and `replay_generations: 5`.
The parent is an ordinary compatible 5CH checkpoint with full Adam state. The
registered D270 selector describes replay inputs only and may come from a
different lineage than the parent.

The input object contains only `offline_replay` (one registered D270 selector),
`pilot_root` (the existing immutable pilot artifact directory), and
`pilot_manifest_sha256`. The preflight verifies the pilot manifest and all
target files, the exact D266–D270 rolling manifests and shard hashes, panel
identity and original target alignment, and that every r2 validation/test game
is absent from the filtered training replay. It removes the 512 selected r2
train rows from the main replay. The training sampler draws 56 positions
uniformly from the remaining replay and 8 uniformly from the 512-row panel in
each batch. Both arms use the same game/row order hash; A uses original policy
targets and B uses the saved new policy targets. All other targets and the
inherited Adam/loss setup match.

Snapshots are fixed at 0, 128, 256, and 640 updates. Train, validation, and a
fixed 512-row filtered-replay panel are evaluated at those snapshots. The
replay panel is training data, not an independent holdout. Test positions are
evaluated only for the parent and both arms after update 640; test outcomes
cannot select a snapshot. Reports include row metrics and paired 5,000-repeat
game-cluster intervals. A confidence interval that crosses zero does not show
non-inferiority or absence of harm. The output and diagnostic snapshots live
under `torus9/diagnostics/<run_id>` and are not registered or promoted as
production checkpoints. No self-play, search, or Arena runs in this mode.

Before launch, run the normal operator preflight and inspect its resolved split,
source hashes, mixture, and budgets:

```sh
.venv/bin/python -m gocube_golden.orchestrator_v2.production_entrypoint job \
  configs/operator/az23-r2-policy-target-mixture-20261012-v1.json \
  --runs-root /absolute/path/runs --check
```

The compiler resolves each training row's actor model hash and exact actor
checkpoint SHA through the canonical historical parent graph. Missing or
ambiguous actors fail closed. The experiment launches a supervised training-adapter worker to build one derived, content-addressed
cache before training; batches use it without model inference. Cache provenance
includes source shards/checkpoint references, PyTorch/CUDA version, inference
device/batch size, implementation SHA, algorithm and
weight. Experiment state seals its SHA and each arm's effective config references
that SHA. Resume verifies the same cache; it never overwrites immutable evidence.
Historical shards and checkpoints remain references only. Row identity is shard
SHA + game ID + learner row index (historical learner shards do not retain ply).

KL uses historical raw logits, legal-mask log-softmax and float64 arithmetic;
target probabilities are renormalized only for float32 rounding. Per-game
frequency is `(1-weight) + weight*N*KL/sum(KL)`, or 1 if total KL is zero.
Only learner-eligible rows participate. Both arms record replay and sampled
surprise, top-decile share (exact ceil(10%*N), replay-order tie break), unique rows,
source-generation counts, actual draws, frequency stats and cache identity.
S50 should be listed before U64 so it is the Arena candidate.

Concrete controlled job:
`configs/operator/torus9-offline-policy-surprise-m255-g256-260-20261007-v1.json`.
It performs five offline generations per arm followed by one 192-game Arena,
then stops. Its seed is inherited identically from M255; no self-play runs.

For an independent offline replicate, `ab_tests[].training_seed` may set one
integer seed (≥0) shared by every arm in that test. It is written to each arm's
`effective_config.execution.training_master_seed`; it controls learner sampling
RNG and does not reset or replace the parent checkpoint's Adam state. At the
first candidate generation, this explicit override may differ from the seed
saved in the parent checkpoint; the new checkpoint records the selected seed,
which must match for later generations and resumes. It is accepted only when
that A/B test has `offline_replay`. If omitted, every arm continues to inherit
the parent's learner seed. Per-arm training seeds are not supported.

`ab_tests[].arena.master_seed` optionally selects the embedded final Arena
startset seed (integer ≥0). It does not change paired starts, color swap, or
search settings. Omitting it preserves the existing `2026092902` default.

Example independent second replicate, using the same parent and historical replay
schedule as the first Policy Surprise comparison:

```json
{
  "schema": "gocube-operator-job-v1",
  "run_id": "torus9-offline-policy-surprise-seed2-example",
  "parent": "torus9-m252-g1536-pcr100-500-p033-u1280-b128-r5-20261006-v1/M255",
  "training": {
    "iterations": 0,
    "learning_rate": 0.000025,
    "gradient_clip": 8,
    "replay_generations": 5
  },
  "ab_tests": [
    {
      "id": "sampling-seed2",
      "iterations": 5,
      "training_seed": 2026092702,
      "offline_replay": [
        "torus9-m252-g1536-pcr100-500-p033-u1280-b128-r5-20261006-v1/M256",
        "torus9-m256-g1536-pcr100-400-p033-u1920-b128-r5-tree-reuse-20261006-v1/M257",
        "torus9-m256-g1536-pcr100-400-p033-u1920-b128-r5-tree-reuse-20261006-v1/M258",
        "torus9-m256-g1536-pcr100-400-p033-u1920-b128-r5-tree-reuse-20261006-v1/M259",
        "torus9-m256-g1536-pcr100-400-p033-u1920-b128-r5-tree-reuse-20261006-v1/M260"
      ],
      "arms": {
        "S50-2": {
          "batch_size": 64,
          "updates_per_iteration": 2560,
          "replay_sampling": {"mode": "policy_surprise", "weight": 0.5}
        },
        "U64-2": {"batch_size": 64, "updates_per_iteration": 2560}
      },
      "arena": {
        "games": 192,
        "mcts_simulations": 64,
        "tree_reuse": true,
        "master_seed": 2026100703
      }
    }
  ]
}
```

## Отдельные арены и выбор победителя

```json
{
  "schema": "gocube-operator-job-v1",
  "run_id": "arena-only-example",
  "arenas": [{"id": "compare", "candidate": "branch-a/M260",
    "reference": "branch-b/M260", "games": 192, "mcts_simulations": 64,
    "master_seed": 2026092902, "tree_reuse": true}]
}
```

В arena-only parent не нужен. Если training/ab_tests отсутствуют, iterations
автоматически 0; если training указан — поставьте 0 явно. Несколько arenas задают
порядок независимых сравнений. Допустимы только уже зарегистрированные checkpoint,
разрешаемые до запуска; нельзя ссылаться этим списком на ещё не созданный candidate.
Для будущих финалов используйте встроенные training/A/B арены.

Для небольшого диагностического матча явно задайте в `arenas[]`
`"small_diagnostic": true` и чётное число партий от 2. Такой job допускает
только Arena без training, A/B и winner_selection. Используются те же GPU,
16 workers и правила, но `strict_production` выключен: результат не является
production Arena; малая выборка даёт лишь ограниченный игровой сигнал.

Экспериментальный model-only Torus9 GraphNet 8×120 можно зарегистрировать только
для Arena отдельным новым lineage, не изменяя исходный checkpoint:

```bash
.venv/bin/python -m tools.import_weightspace_arena --checkpoint /absolute/checkpoint.pt \
  --runs-root /absolute/path/runs --lineage experiment-eval
```

Команда проверяет sidecar, SHA, тензоры и топологию; селектор для `arenas` —
`experiment-eval/v001`. Для другого имени задайте `--checkpoint-id` явно. Это genesis без replay и optimizer, его нельзя использовать
как training parent или в winner_selection. Для Arena обязателен обычный `job --check`.


```json
{
  "schema": "gocube-operator-job-v1",
  "run_id": "winner-training-example",
  "winner_selection": {"candidate": "branch-a/M260", "reference": "branch-b/M260",
    "games": 192, "mcts_simulations": 64, "tree_reuse": true},
  "training": {"iterations": 5, "learning_rate": 0.000025}
}
```

winner_selection заменяет parent, запрещает A/B и требует iterations>0/null.
Ничья или невалидная арена останавливают workflow без скрытого выбора.
`arenas` принимает id, candidate, reference, games, mcts_simulations, master_seed,
tree_reuse и board_size. Для winner_selection доступны те же поля без id. Default master_seed=2026092902.

### Arena на больших досках

[Пример S118000 против S114000](../../configs/operator/arena-torus-13-16-19-v1.json)
задаёт три последовательных матча по 192 партии с 64 симуляциями на ход.
Для проверки укажите каталог, в котором зарегистрированы обе модели.

```bash
.venv/bin/python -m gocube_golden.orchestrator_v2.production_entrypoint job configs/operator/arena-torus-13-16-19-v1.json --runs-root /absolute/path/runs --check
```

Проверьте в плане три разных `profile` с префиксами `torus13|`, `torus16|`
и `torus19|`. После проверки та же команда без `--check` запускает задание.
Для одного матча оставьте один элемент `arenas` и задайте новый `run_id`.

* `board_size` принимает целое число 9, 13, 16 или 19. Без поля сохраняется
  прежний режим 9×9. В `arena` значение задаёт размер периодических матчей
  и общий размер по умолчанию. Его можно переопределить в `arenas[]`,
  `final_arena`, `winner_selection` и `ab_tests[].arena`. Для последовательной
  серии задайте `arena_series.board_size`, для offline scratch — `offline_scratch.arena.board_size`.
* Оставьте `topology` равной `torus9` для задания с двумя зарегистрированными
  моделями Torus9 5CH (scratch, включая board_mix, или производные M137).
  Для каждой сети Arena проверяет исходный снимок, переносит параметры
  в памяти и строит таблицу соседей выбранного тора. Размер оценки
  не меняет self-play, replay, веса и Adam.
* На больших досках по умолчанию используется Golden с коми 1,5. Коми для этих
  размеров не калибровали. Поддерживается `tree_reuse`. Для каждой пары
  генерируется уникальная стартовая позиция по `master_seed`, с 2, 4, …, 16
  легальными ходами без паса по очереди. Обе партии восстанавливают полную
  историю и меняют цвета игроков. Лимит ходов после старта равен
  1000 × площадь / 81 с округлением вверх. При достижении лимита без
  результата партия получает техническое завершение.
* Отдельные матчи записываются в `runs/torus<N>/evaluations/<evaluation-id>/`.
  В `summary.json` указаны `board_size`, `topology_fingerprint` и W/L/D.
  Периодические матчи внутри одной линии сохраняют её каталог `arena/`.
  Размер входит в идентификаторы профиля и стартовой выборки.
* Эти матчи требуют двух моделей. Внешний соперник Daoqi на 16×16
  по-прежнему использует отдельный протокол с `external_player.board_size`.
  Не задавайте для него общий `board_size`. Режимы 12CH с признаками
  правил доступны только на 9×9.

### Golden-2 в self-play, replay и Arena

В обычном online job Torus9 5CH добавьте `"referee": "golden-2"` в `self_play`.
Периодическая и финальная Arena наследуют выбор. Для отдельного матча задайте
`"referee": "golden-2"` в элементе `arenas` для 9×9, 13×13, 16×16 или 19×19.
Для обучения на нескольких размерах используйте такой фрагмент задания.

```text
"self_play": {"referee": "golden-2", "board_mix": {"9": 1, "13": 1, "19": 8}}
```

Golden-2 оценивает терминальные узлы MCTS и итог партии без внешнего движка.
Перед записью целей replay проверяются старт, каждый ход и позиция, включая
дешёвые ходы PCR, итоговая карта владения и победитель. WDL, счёт и владение
вычисляются для стороны хода. Контракт replay учитывает судью и размер доски.
Результаты Arena исключены из исторического Golden Elo.

Для перехода с исторического Golden 9×9 создайте новую линию. Обучение и
валидация используют только свежие партии. Для `board_mix` выберите исходный
scratch-снимок. При продолжении Golden-2 повторите выбор судьи и размеров.
Не совмещайте этот режим с `self_play.rules`, A/B или `replay_budget`.
Существующие задания без нового параметра сохраняют прежние значения по умолчанию.

### Проверка Golden-2 без запуска обучения

[Golden-2](../GOLDEN_2.md) — отдельный судья для подсчёта площади после
двух пасов. Он определяет безусловно живые группы по Бенсону. Команда ниже
показывает синтетический пример со сменой победителя на торе 16×16.

```bash
.venv/bin/python -m gocube_golden.golden2_verify --example 16
```

После `tools/daoqi/install.sh --source-only` добавьте `--verify` для сверки с
закреплённым Daoqi или замените `--example 16` на `--suite 256` для проверки
всех четырёх размеров. Проверка работает отдельно от V2 и не изменяет существующие replay.

### Судья Дао-ци (Daoqi) в Torus9

Новые operator jobs Torus9 5CH без `board_mix` используют Дао-ци по умолчанию в self-play,
периодической Arena, online A/B и выборе победителя. Отдельная Arena тоже
использует Дао-ци по умолчанию. Для отдельного исторического сравнения можно
явно указать `"referee": "golden"` внутри элемента `arenas`. Offline A/B по
историческому Golden replay сохраняет Golden, как и ранее зарегистрированные
Golden jobs. Cube сохраняет правила Golden GoCube. Бот использует ту же команду
`job`. Строка «Судья» входит в существующее сообщение TRAINING STARTED.

```json
{
  "schema": "gocube-operator-job-v1",
  "run_id": "torus9-daoqi-referee-example",
  "arenas": [{
    "id": "paired",
    "candidate": "branch-a/M260",
    "reference": "branch-b/M260",
    "games": 64,
    "mcts_simulations": 64,
    "referee": "daoqi"
  }]
}
```

Workflow и effective config фиксируют протокол, правила и исходный commit
Daoqi `38e31dd05177a3fc6668c006eca74a4c9e983811`. Код исполнения готовит
model-free oracle в `external/daoqi/` своего checkout. Нужны Git, `flock`,
G++ и доступ к исходникам. Отсутствующий, зависший или несовместимый scorer
останавливает вычисление либо даёт технический исход Arena. Лимит ходов
остаётся техническим завершением.

GoCube проверяет каждый ход и superko. Для терминальных узлов поиска
переиспользуется один JSONL oracle на процесс, с ограниченным кешем по доске
и коми. После двух пасов он сверяет доску с полной историей ходов и фиксирует тот же
результат и карту владения для WDL, score, ownership и Arena. Серия Daoqi
имеет отдельную идентичность и исключена из исторического Golden Elo.

При продолжении старого job используйте его исходный JSON, run_id и execution
pin. Для перехода с Golden создайте новый run_id и выберите исходный checkpoint
как parent. Веса, Adam и его счётчики продолжаются, новый replay набирается под
Дао-ци. Первые подходящие игры первого шарда выделяются целиком в фиксированную
валидацию и хранятся по ссылке в checkpoint. Совместимые checkpoints Daoqi
могут продолжать свой replay и валидацию. Offline replay с родителем Daoqi
пока не поддерживается.

### Torus9 с японским и китайским подсчётом для S118

Для отдельной линии от обученного Torus9 scratch V2 5CH или его ordinary-потомка
задайте `self_play.rules`. Допустимы `chinese` (площадь и позиционное суперко),
`japanese` (территория, простое ко, сэки, две фазы доигрывания) и `mixed`
(чередование китайской и японской партий с номера 0). Без этого поля
старые 5CH jobs сохраняют прежнее поведение. Для продолжения модели
с 12 каналами выбор правил обязателен. Поддержано ordinary online training
с явным parent, включая PCR и tree reuse. Не совмещайте с A/B, offline,
replay_budget или winner_selection. Требуются минимум четыре игры для mixed,
две для одного профиля. В первом шарде нужно хотя бы две пригодные игры
каждого профиля, чтобы разделить обучение и валидацию.

Проверочный пример на одно поколение находится в
[torus9-s118-mixed-rules-v1.json](../../configs/operator/torus9-s118-mixed-rules-v1.json).
Укажите реальный корень runs. Команда ниже только проверяет план.

```bash
.venv/bin/python -m gocube_golden.orchestrator_v2.production_entrypoint job configs/operator/torus9-s118-mixed-rules-v1.json --runs-root /absolute/path/runs --check
```

При переходе на новую схему в памяти расширяется входная проекция и её
моменты Adam, предыдущие веса и счётчики сохраняются. Коми 1,5 остаётся
параметром судьи. Смена схемы или режима требует новой линии со свежими
играми и валидацией. При совпадении контракта продолжается свой replay.
Используется тот же закреплённый Daoqi, новый протокол
`daoqi-torus9-rule-state-v1` проверяет полную историю, включая фазы,
ко и поправку к счёту. Лимит ходов и NO_RESULT исключаются из целей.

В mixed половина позиций каждого чётного батча берётся из каждой системы.
При нечётном размере лишняя позиция чередуется между обновлениями. При
создании валидации из первого шарда берётся четверть пригодных партий каждого
профиля (от одной до 16). Если в поколении нет свежих обучающих партий
хотя бы одного выбранного профиля, обновление весов не начинается.
В `iter-*-summary.json` проверяйте для каждого профиля `rules` поля
`fresh`, `baseline_validation` и `validation`. Следите за лимитами, циклами,
пасами и длиной обеих фаз доигрывания.

Периодическая и финальная Arena наследуют правила обучения. Для отдельной
Arena укажите `arenas[].referee` со значением `chinese`, `japanese` или `mixed`.
Можно сравнить новый checkpoint с 5CH. В mixed правила закреплены за парой,
а отчёт `by_rules` разделяет результаты. Для внешнего игрока Daoqi остаётся
прежний `referee=daoqi`. [Механизм судейства и проверка целей](../TORUS9_RULE_TRAINING.md).

Для контрольного сравнения добавьте `"utility": "wdl"` в элемент `arenas[]`
с одним из трёх новых профилей. Оба игрока используют только W−L в поиске,
включая терминальные узлы. По умолчанию сохраняется добавка за прогноз
счёта с весом 0,1. Для сопоставимости оставляйте одинаковыми seed,
игроков, правила и бюджет поиска. Флаг не меняет self-play. Поле
`arena_contract_fingerprint` учитывает параметры сравнения.

### Отдельная Arena GoCube против оригинального Daoqi

В Arena-only job задайте `arenas[].external_player` с `engine: "daoqi"` и
абсолютным путём `installation` к каталогу `external/daoqi` установленного
билда из [этапа 2](../daoqi/stage2.md). Укажите `candidate` как
`lineage/checkpoint_id` и `referee: "daoqi"`. Бюджеты задаются независимо
через `mcts_simulations` GoCube и `external_player.visits` Daoqi.
Параметры Daoqi включают `precision` (`fp32` или `fp16`), `capacity`,
`analysis_workers` и `timeout_seconds`. В `arenas[].execution` можно
указать `workers`, `games_per_worker`, `inference_batch_rows` и
`inference_batch_wait_ms`. По умолчанию 8 × 8 контекстов, batch cap 64,
ожидание 4 мс. `games` должно быть положительным чётным числом.
Внешний игрок занимает место поля `reference`.

По умолчанию `master_seed` и число пар определяют фиксированный набор
стартов. Для заданного набора используйте `arenas[].startset` с
абсолютным `path` к файлу `torus9-frozen-startset-v1` и, при необходимости,
массивом `pair_indices`. У файла должны совпасть seed и fingerprint.
В Arena входят ровно две партии на выбранный старт со сменой цветов.
Файл `startset.json` в завершённой внешней оценке сохраняет использованные
старты для повторного запуска.

Сначала проверьте параметры диагностики. Повторите проверку перед основным
сравнением после оценки диагностики. Из worktree этого изменения на Legion:

```sh
REPO=/home/codex/projects/gocube-alphazero
PY="$REPO/.venv/bin/python"
V2=gocube_golden.orchestrator_v2.production_entrypoint
JOB=configs/operator/torus9-m313-vs-daoqi-diagnostic.json
"$PY" -m "$V2" job "$JOB" --runs-root "$REPO/runs" --check
"$PY" -m "$V2" job "$JOB" --runs-root "$REPO/runs"
```

Для основного сравнения используйте `configs/operator/torus9-m313-vs-daoqi-main.json`.
При смене места установки укажите свой абсолютный путь. Новый `run_id`
регистрирует новое сравнение. Результаты доступны в
`runs/torus9/evaluations/<evaluation-id>/` и исключены из исторического
Golden Elo. В `summary.json` есть официальный результат, статистика
парных стартов, производительность и дополнительный пересчёт Golden.
GoCube сохраняет подсчёт территории Golden внутри поиска. Номинально
одинаковые бюджеты не гарантируют одинаковой вычислительной стоимости.

Адаптер берёт ход с `order=0` из финального ответа JSON Analysis после
проверки фактического числа visits. При точном равенстве оценок вывода
Analysis и GTP `genmove` возможны разные способы разрешения ничьей.
Seed фиксирует старты и используется GoCube. Оригинальный Daoqi сам
управляет внутренними RNG своего Analysis-процесса.

## Возобновление, мониторинг и остановка

Для одиночного ordinary training job (конечного или непрерывного), созданного на
ревизии с протоколом паузы, используйте исходный файл параметров и тот же runs root:

```bash
V2=gocube_golden.orchestrator_v2.production_entrypoint
.venv/bin/python -m "$V2" pause  "$PARAMETERS" --runs-root "$RUNS_ROOT"
.venv/bin/python -m "$V2" status "$PARAMETERS" --runs-root "$RUNS_ROOT"
.venv/bin/python -m "$V2" resume "$PARAMETERS" --runs-root "$RUNS_ROOT"
```

`pause` печатает прогресс в stderr и ждёт безопасной остановки. Supervisor
дожидается выхода вычислительных процессов. Затем контроллер фиксирует
`PAUSED` в workflow и lineage, завершает lease и освобождает workflow lock.
После этого записывается `shutdown_ready_at` и ставится событие **Safe to shut
down** в стандартный Telegram outbox. Этот timestamp вместе с `state: PAUSED`
и `controller_active: false` подтверждает готовность к выключению через `status`.
`PAUSING` означает, что безопасная остановка ещё не подтверждена.
`target_exceeded` отмечает превышение 15 минут, а `deadline_exceeded` —
30 минут. Команда продолжает ждать, и позднее подтверждение включает задержку.

При потере контроллера повторите `pause` с тем же JSON. Если workflow и lineage
успели сохранить `PAUSED`, команда подтвердит остановку и восстановит то же
событие outbox по ID запроса. Если `PAUSING` сохраняется при
`controller_active: false`, выполните `job --check`, затем тот же `job`.
Supervisor восстановит границу остановки с сохранённым запросом. При `FAILED`
проверьте журнал ошибки и результат supervisor.

Состояние доставки хранится в `notifications/delivery/` внутри lineage.
`notifications-drain <lineage-root>` повторяет разрешённые попытки доставки
по стандартной политике. Pending-подтверждение с уже авторизованным resume
получит `SUPERSEDED` при попытке отправки. Безопасность остановки и доступность
resume определяются сохранённым состоянием workflow и lineage.
После выключения или перезагрузки используйте `resume`: команда выполняет
проверку job, восстанавливает сохранённый шаг workflow и запускает тот же code pin.
Повторные команды используют существующий запрос. В фазе `RESUMING` контроллер
загружает исходные артефакты. Хранилище lineage всегда остаётся ACTIVE.

Файл запроса читает управляющий процесс при старте и далее с интервалом 60 секунд.
Один таймер действует во всех поколениях и стадиях. Владелец self-play и тренер
получают сигнал через общую память. В штатном режиме они не сериализуют
промежуточное состояние для паузы.

- **Self-play.** Контроллер прекращает выдачу новых партий при обнаружении запроса.
  До восьмой минуты от запроса уже выданные партии могут доиграть. Если они
  завершились раньше, ожидание заканчивается сразу. После восьмой минуты
  работники завершают текущий поиск и сохраняют игру на границе хода, включая
  superko, RNG, targets и переиспользуемое дерево. Завершённые партии активного
  шарда возвращаются при восстановлении в исходном порядке ID. Коммит шарда и
  преобразование PCR targets остаются штатными.
- **Training.** Граница — завершённый optimizer update. Сохраняются веса, Adam,
  счётчик и накопленные метрики. Загрузка/проверка replay, подготовка targets,
  финальная validation и публикация поколения завершаются на существующей границе.
- **Плановая Arena.** Ожидается штатная фиксация результата активной арены.
  До следующего поколения запрос обрабатывается повторно. Длительность арены,
  единичного поиска, файлового ввода-вывода и финализации не ограничена жёстко;
  целевое время от запроса до подтверждения составляет 10–15 минут. При долгом
  сохранении или Arena допустимы 20–30 минут. После успешного выхода ведущего
  процесса supervisor ждёт завершения его группы. Превышение 30 минут
  не прерывает вычисления или запись.

Данные оперативного восстановления находятся в `active/<lineage>/runtime/pause/`.
Manifest снимка указывает SHA-256 полностью записанного payload и связывает его с
родителем и конфигурацией. Используйте только приватное постоянное хранилище этой
lineage. Предыдущий payload остаётся доступным до записи нового payload и
фиксации manifest с fsync. После проверенного долговременного коммита поколения
supervisor завершает дочерние процессы, а контроллер удаляет оперативные
снимки этого поколения. Checkpoints, replay, raw games и результаты Arena
остаются долговременными артефактами. CUDA bitwise parity после изменения
состава inference batch отдельно не проверялась.

**Старые pin, включая текущий AZ33.** `status` показывает `pause_supported: false`
для прежнего continuous runner. Новый протокол не может сохранить дерево уже
запущенного старого процесса. Для перехода оператор сначала отдельно запрашивает
его штатный soft stop на исходной ревизии; проверяются завершение Arena/поколения,
checkpoint SHA, состояние workflow и отсутствие активных процессов. Переход на
новый pin требует отдельного разрешения. Для legacy workflow, записавшего
`COMPLETED` с результатом training `SOFT_STOPPED`, выполните из чистого worktree
целевого коммита:

```bash
.venv/bin/python -m "$V2" job "$PARAMETERS" --runs-root "$RUNS_ROOT" --check
.venv/bin/python -m "$V2" rollover "$PARAMETERS" --runs-root "$RUNS_ROOT" --from-commit "$OLD_SHA" --check
.venv/bin/python -m "$V2" rollover "$PARAMETERS" --runs-root "$RUNS_ROOT" --from-commit "$OLD_SHA"
.venv/bin/python -m "$V2" job "$PARAMETERS" --runs-root "$RUNS_ROOT"
```

Проверяются зарегистрированный план, завершённый checkpoint и его Adam clocks,
rolling replay и согласованный soft stop. Rollover меняет execution pin job и
lineage и переоткрывает существующий training step с сохранением истории.
При прерывании повторите rollover с теми же параметрами и из того же коммита.
Запись транзакции блокирует запуск до завершения обновления pin. После rollover
задачу продолжает обычный `job` с первого незавершённого поколения. Для
восстановления старого job на исходном pin действует его собственная инструкция.

### Ограниченная проверка CUDA Pause / Resume

`pause-audit "$PARAMETERS" --runs-root "$RUNS_ROOT" --output "$OUTPUT"` берёт
эффективные настройки и текущий checkpoint остановленного зарегистрированного
Torus9 job с tree reuse. Допускается запуск только на свободной GPU. Новый каталог
OUTPUT должен находиться вне runs root на диске, сопоставимом с production.
Три набора по 128 новых игр используют одинаковые ID, seed, модель и настройки
пула. Первый выполняется без сигнала паузы, второй с обычным наблюдателем,
третий прерывается после заполнения пула и восстанавливается отдельным процессом
после выхода всех потомков. Оптимизатор и Arena не запускаются.

`report.json` содержит скорость между 16-й и 64-й готовыми играми, время
фиксации шардов через штатный writer с fsync, время остановки, размер снимка
и пиковую RSS процесса-владельца. Проверяются ID всех партий, сохранённые ходы,
деревья MCTS и learner targets после восстановления. SHA траекторий и targets
сравнивается отдельным признаком побитового совпадения. Одна пара запусков
служит ограниченной проверкой, статистическую границу накладных расходов
она не устанавливает. Source checkpoint и job используются только для чтения.

Если все активные партии успели доиграть, выполните `pause-audit` с новым
`--output` и `--repeat-capture <предыдущий OUTPUT>`. Команда повторит только
остановку и восстановление, используя сохранённую пару замеров скорости.
В этой диагностике запрос сразу задаёт истёкшее окно доигрывания. Время в
отчёте отсчитывается от записи запроса и включает ожидание опроса, запись и
выход группы. Обычный восьмиминутный интервал production сохраняется.

Для других поддерживаемых job при восстановлении используйте ту же команду `job`, тот же run_id и неизменный JSON.
Durable state/lease защищают от дублирования; existing execution-commit сохраняется.
Это не команда принудительного restart: живой контроллер не заменяется.
Для новых параметров нужен новый run_id. Не меняйте зарегистрированные parameters,
resolved, checkpoint или replay вручную и не обходите immutable code pin.

### Восстановление Git runtime после перезапуска хоста

Если временный runtime worktree исчез, а Git сохранил его регистрацию,
контроллер может завершиться с `RuntimeIntegrityError` и сообщением
`is a missing but already registered worktree`. Для одиночного ordinary job
на прерванном поколении проверьте, что прежние процессы завершились, затем
запустите из чистого worktree ревизии с поддержкой восстановления:

```bash
.venv/bin/python -m "$V2" job "$PARAMETERS" --runs-root "$RUNS_ROOT" --check
.venv/bin/python -m "$V2" job "$PARAMETERS" --runs-root "$RUNS_ROOT" --recover-runtime
```

Команда проверяет workflow и supervisor, восстанавливает worktree контроллера
и дочернего процесса для исходного pin и при указанной ошибке переоткрывает
существующий шаг с записью в историю. Supervisor сохраняет свою историю
попыток, обычный runner продолжает с долговременного checkpoint и повторно
использует зафиксированные self-play шарды. Для остальных ошибок действует
обычная диагностика workflow и supervisor.

Параметры находятся в `torus9/orchestration/jobs/<run_id>/`; workflow state и
controller.log — в `torus9/orchestration/workflows/<run_id>/`. Branch checkpoints,
training metrics, heartbeat и manifests — в соответствующей `active/<lineage>/`;
experiment state/report/arenas — в `experiments/<run_id>-ab-<test_id>/`.
Читайте эти файлы пассивно. Сравнивайте liveness, phase, done/total и durable state,
а не только отсутствие stdout. Для внешних GPU/process измерений используйте
[training efficiency monitor](../diagnostics/training-efficiency-monitor.md);
outputs пишите вне live run. Не профилируйте конкурентной GPU нагрузкой измеряемый job.

Для обычного training нет команд `stop`, `restart`, `migrate`, `set-code-pin` или
`resume --force`. Не придумывайте их. Остановку/миграцию выполняйте только по
явному запросу пользователя и существующей документированной процедуре конкретного
runner. Изменение кода действующего run требует отдельного разрешения и worktree.

Для обычного continuous runner SIGINT/SIGTERM контроллеру преобразуются в durable
soft stop: активное поколение или арена завершается, затем lineage становится
SOFT_STOPPED. Workflow сохраняет шаг обучения в состоянии SOFT_STOPPED. При возобновлении тем же job этот шаг выполняется повторно и запрос потребляется. Обработчики
восстанавливаются после выхода. Эта процедура относится к continuous runner;
не переносите её автоматически на offline experiment или отдельный arena worker.
Подробности: [continuous-training.md](continuous-training.md). Сигнал посылается
только после явного запроса пользователя на остановку и проверки нужного PID.

## Внутренние режимы V2 и служебные команды

RunMode перечисляет continuous, performance_tuning, arena, evaluation, experiment,
calibration, workflow, scenario. Workflow actions: continuous_training, experiment,
arena, calibration, adaptation_phase, learning_curve, policy_target_mixture, select, stop. Эти runner/action interfaces
существуют в движке, но **не являются альтернативной публичной границей запуска**.

| Внутренний режим / интерфейс | Доступность оператору |
| --- | --- |
| continuous | Через training operator job |
| experiment | Через ab_tests; online A/B либо offline multi-arm |
| arena / evaluation | Через arenas, training/A/B arena, winner_selection в пределах их настроек |
| performance_tuning | Нет публичной секции operator job; не заменять A/B этим runner |
| calibration / komi-calibration | Нет публичной секции operator job |
| adaptation_phase | Нет публичной секции operator job для новой адаптации |
| workflow / scenario, select / stop | Компилируются/исполняются внутренне; произвольный DAG оператором не принимается |
| experiment stage2/control-C | Внутренняя возможность; не поддерживается простым ab_tests JSON |

Legacy CLI `run`, `continuous`, `performance-tuning`, `experiment`,
`komi-calibration`, прямой `workflow` блокируются с указанием использовать job.
`workflow --controller` — внутренний подписанный путь с startup handshake, не
обходной способ запуска. При необходимости неподдерживаемого параметра/режима
назовите точное ограничение и запросите разрешение на соответствующее изменение
кода. Не разрешайте это путём низкоуровневого плана или monkey patch.

Служебные публичные команды:

- `guide`: только чтение этой инструкции, без игр/обучения/уведомлений.
- `notifications-drain <saved-root> --timeout 7`: штатная повторная доставка
  сохранённого outbox; сохраняет политику и транспорт. Это не запуск обучения.
  `DELIVERY_UNCERTAIN` не повторяется даже этой командой: сетевой сбой/потеря
  ответа не доказывает, что сообщение не было принято. Только явный HTTP 429
  допускает автоматический retry; ошибки конфигурации requeue разрешает штатная
  команда. Проверяйте сохранённые events/delivery и сообщайте пользователю
  статус и last_error_code. Не редактируйте receipt/outbox и не отправляйте
  пропущенное сообщение вручную для обхода политики. Изменение политики
  повторов требует отдельного разрешения пользователя.
- `telegram-test`: отправляет одно настоящее тестовое сообщение; только если
  пользователь прямо запросил тест транспорта. Не использовать при --check.

### Итоговый отчёт нескольких jobs (AZ-20)

`production_entrypoint experiment-summary CONFIG --runs-root ROOT --check`
проверяет сохранённый, подготовленный оператором вывод без записи и доставки.
Затем та же команда без `--check` публикует один `EXPERIMENT_COMPLETED` через
штатный durable outbox. Это отдельная разрешённая граница итогового lifecycle,
не ручная отправка текста и не новый training launcher. Она не выбирает parent,
не запускает игры/обучение и не меняет production или code pin действующих jobs.
Реальное выполнение требует закоммиченных implementation и guide.

CONFIG имеет ровно поля `schema: "gocube-experiment-summary-v1"`, `summary_id`
(буквы, цифры, `_`, `-`, `.`, до 128 символов, первый — буква/цифра) и `report`.
Каждая ссылка `report`/`evidence` содержит ровно абсолютный `path` и `sha256`
с префиксом `sha256:`. SHA проверяются до публикации.

Сохранённый report имеет ровно поля:

- `schema: "gocube-experiment-conclusion-v1"`, `status: "COMPLETED"`;
- `combinations`: четыре объекта с уникальным `id` (до 40 символов),
  `learning_rate` (0 < LR < 1), положительным целым `updates_per_generation`,
  `seed_results` — объект из двух learner seeds (ключи — десятичные строки),
  результаты — непустой текст до 160 символов на seed. Одинаковые seeds
  обязательны для всех четырёх комбинаций;
- `confirmation_results`: те же два seed, текст до 240 символов на seed;
- `decision`: один из четырёх id либо `INCONCLUSIVE`;
- `rationale`: непустой текст до 600 символов;
- `evidence`: непустой список SHA-ссылок на сохранённые результаты/анализ.

Оператор отвечает за полноту научного анализа и правомерность решения:
проверка SHA подтверждает неизменность evidence, а не статистическую значимость
или завершение всех запрошенных экспериментов. В AZ-20 указывайте оба learner
seed отдельно, W/L/D и интервалы, budget confirmation 1024 × 200 sims на seed,
а в evidence включайте единый анализ и результаты всех десяти арен.

`ROOT/torus9/orchestration/summaries/<summary_id>/report.json` атомарно
закрепляет отчёт и исходный SHA; `notifications/` хранит штатные event/delivery.
Повтор с тем же id/отчётом переиспользует одно событие без повторной доставки
уже доставленного. Другое содержимое под тем же id отвергается. Отсутствие
Telegram config сохраняется как стандартный `BLOCKED_CONFIGURATION`; команда
возвращает delivery state и last_error_code. Применяются прежние правила
`DELIVERY_UNCERTAIN` и `notifications-drain`, без обхода политики повторов.

## Online startup provenance

Ordinary training reports `ONLINE TRAINING STARTED`, the full parent selector
and SHA256, inherited parent training seed, next generation, self-play tree reuse,
learner budget, replay window/sampling, Arena cadence and stop condition.
The durable startup event retains the parent's sampling mode and experiment arm.
When continuing an offline Policy Surprise arm, both the startup report and
Telegram explicitly distinguish uniform online replay from the parent's offline
Policy Surprise weight. This provenance does not change either sampler or Adam.

## Как обновлять руководство

Изменяя поддерживаемые параметры, ограничения, defaults, маршрутизацию или режимы,
сначала приведите текст и примеры в соответствие конечному коду. После обзора
обновите маркер fingerprint (это подтверждение обзора, не автоматическая генерация
документации) и выполните contract/операторские тесты:

```bash
.venv/bin/python -c 'from gocube_golden.orchestrator_v2.operator_guide import interface_fingerprint; print(interface_fingerprint())'
.venv/bin/python -m pytest tests/test_orchestrator_operator_guide.py tests/test_orchestrator_operator_job.py tests/test_orchestrator_operator_arena_job.py tests/test_orchestrator_operator_winner_selection.py
```

Замените значение в маркере ниже напечатанным SHA256; закоммитьте код, инструкцию
и тесты одним reviewable изменением. Новые изменения интерфейса без обновления
маркера ломают contract test и блокируют новый запуск. Старые job продолжают
исполняться на своём прежнем commit; новую инструкцию читайте вместе с этим pin.

<!-- reviewed-interface-sha256: 80d8cb617f6846c42f5a58c1177b4cbf98a53e59b3a2f5cf0ab1942e525c8d40 -->

## B64 bounded performance audit

The explicit diagnostic exception is `production_entrypoint b64-perf-audit CONFIG`.
It accepts `gocube-b64-perf-audit-v1` with `runs_root`, `resolved_experiment`
(the saved offline B64/B128/B256 experiment spec), an exclusive `output` outside
`runs_root`, `warmup` (32–64), and `updates` (128–256). See
`configs/diagnostics/b64-perf-audit-20261007.json`. Run through the existing V2
entrypoint; it owns the execution authority. It verifies and reads M255 and
M256–M260 source references in place, measures the first historical B64 generation
in memory, and creates no production checkpoint, lineage, self-play or Arena.
Diagnostics run with the production Adam, sampler, FP32 losses and checks.
The shared ordinary heartbeat uses durable writes and its 10-second pulse.
Place output on the same filesystem as production heartbeat files; `/tmp` may
be tmpfs and would invalidate the I/O comparison. The existing external efficiency
monitor observes isolated diagnostic heartbeat files, with results outside its
diagnostic run root. No lifecycle notifications are synthesized for this audit;
production notification settings and delivery remain unchanged.

For Nsight Systems on hosts where PyTorch CUPTI emits runtime calls without
device activity, set optional `nsys_trace_only: true` in a second audit config
with an exclusive output directory. It performs the same parity check and
32-update warm-up, then 16 measured updates with NVTX spans and CUDA profiler
capture-range markers. Use `nsys profile --trace=cuda,nvtx --sample=none
--cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop` around
the V2 command. The entrypoint mints a signed training child permit; the measured
`require_engine_execution` uses the same child authorization branch as production.

Generate the paired Markdown/JSON analysis with:

```sh
.venv/bin/python -m gocube_golden.b64_perf_report /absolute/diagnostic/output \
  --nsys-root /absolute/nsys-audit/output \
  --nsys-sqlite /absolute/nsys-export.sqlite
```

Export SQLite using `nsys export --type=sqlite --output=FILE TRACE.nsys-rep`.
Omit the Nsight arguments for a preliminary report; unavailable CUDA kernel
activity is reported explicitly. The checked-in measured report is
`docs/diagnostics/b64-performance-audit-20261007/REPORT.md` with `report.json`.

### B64 speedup comparison

The audit config may additionally specify `reference_trainer_source` and
`reference_trainer_sha256`: an existing, read-only trainer module from the audit
revision and its `sha256:` identity. The diagnostic imports that module under a
separate name; it does not patch either trainer or copy a training loop. This
selects a paired reference/optimized/optimized/reference comparison, with the
same historical window, CUDA device, signed child permit, default external
monitor, durable heartbeat and real Adam updates. It verifies eight sampled
updates and full warmed/measured model, Adam, counter and telemetry byte hashes.
There is no checkpoint publication. The ordinary loader now returns a read-only
replay window that caches cumulative lengths; its target tensors stay referenced
in their original order. Mutable sequences passed directly to `batch()` retain
the uncached sampler. Every pre/post Adam validation and weight finite check is
retained, using packed boolean checks and the original detailed failure path.

Example paired configuration:
`configs/diagnostics/b64-speedup-comparison-20261007.json`. Generate its Markdown
and JSON summary with `python -m gocube_golden.b64_speedup_report OUTPUT`; optional
`--nsys-root OUTPUT --nsys-sqlite FILE` adds the independent optimized CUDA trace.
The measured comparison is checked in at
`docs/diagnostics/b64-speedup-20261007/REPORT.md` and `report.json`. A separate
`configs/diagnostics/b64-speedup-nsys-20261007.json` selects the short trace pass.

The next B64 comparison uses
`configs/diagnostics/b64-next-speedup-comparison-20261007.json`, with the current
optimized trainer from `cfed84a` as its SHA-pinned reference. Reference modules
with a cached replay-window class use their own window type; older modules use
the uncached list. The eight-update gate checks model and complete Adam byte
hashes after each update, in addition to sample identity and telemetry.
Ordinary CUDA FP32 Adam batches compatible execution lists through the same
PyTorch functional Adam path. Named singleton groups, order, options, unequal
CPU clocks and serialized state remain intact. Unsupported execution options,
heterogeneous groups and aliased parameters retain ordinary Adam dispatch.
`configs/diagnostics/b64-next-speedup-nsys-20261007.json` selects its short trace.

## One fresh self-play package: replay-budget snapshots

Replay-budget jobs keep Golden rules for training and both snapshot Arenas. They require a Golden parent with historical validation data. Ordinary new online jobs use Daoqi by default.

`job.replay_budget` is an opt-in one-generation experiment with exactly these fields:

```json
{"snapshots": [2560, 5120], "holdout_fraction": 0.1,
 "split_seed": 2026101211, "arena_seed": 2026101212}
```

Use `training.iterations: 1`, `updates_per_iteration: 5120` and explicit ordinary
self-play parameters. Exactly two positive increasing snapshots are required;
the last must equal updates_per_iteration. No ab_tests, arenas or winner_selection
may be supplied. Set `arena.every_iterations > 1` to disable the ordinary
periodic arena for this one-generation job. `arena.games`, simulations and tree
reuse apply to both snapshot arenas. The compiler appends two standard Arena
actions referencing the saved training outputs and the original registered parent.
Both use the explicit arena_seed, paired starts/color swap and standard outbox.
No winner is automatically promoted. The job ends after the second Arena.

Before generating games the adapter freezes ceil(fraction * games) whole game IDs
using split_seed. Those games are saved with split=validation in the newly created
shards; they are excluded from training in this generation AND from inherited
training replay. No existing shard is edited. The holdout is a selection/diagnostic
panel, not a fresh independent test after model selection. Actual eligible game and
position counts are recorded (games with no eligible targets cannot enter a panel).

One Adam trajectory trains on the same rolling window throughout. Each snapshot
has full optimizer/counter state, metadata, hashes, accumulated step metrics and
fixed evaluation panels (32 batches each: fresh holdout, old validation, training
window). The metadata records actual processed updates; snapshot effective config
retains the full planned generation budget. Snapshot labels are M<generation>-u<N>.
They are sibling candidates sharing the actual parent and new generation replay;
they are not additional self-play generations. Normal later training drops the
one-shot replay_budget extension when inheriting a parent.

Completed snapshots are atomically published and immutable. An interrupted
unfinished generation can reuse completed self-play shards and continue from its
last sealed snapshot; a completed generation is reused by the standard generation
runner. Snapshot reload verifies model and full Adam tensors. Registration of
snapshot graph nodes completes before the generation commit fence. Runtime remains
under the standard generation worker permits, heartbeat, supervisor and controller.
The standard terminal FAILED/STOPPED policy is unchanged; this is not a force-restart
interface. For this mode training wall time includes snapshot evaluation/save and,
after interruption, covers only the current attempt; see replay_budget timing note.

Concrete job: `configs/operator/az29-fresh-replay-budget-20261012-v1.json`.
Predeclared interpretation: compare both candidates against the original parent,
apply Holm correction to the two paired sign-tests, require complete valid arenas
and >50% candidate score for a positive claim. A larger numerical win rate alone
does not establish superiority of 5120 over 2560. Analysis is performed from saved
Arena evidence after completion; the job never changes its plan based on results.


## Final ordinary-training Arena against an explicit reference

Optional top-level `final_arena` accepts `reference` (registered selector), `games`,
`mcts_simulations`, `master_seed`, and `tree_reuse`. It requires positive finite
ordinary training, no A/B, winner_selection or replay_budget. The compiler pins the
reference before launch and appends one standard Arena action using the actual
final checkpoint from training outputs. Normal paired starts, notifications and
supervision apply. It does not select/promote a model or extend training.
Periodic Arena settings remain independent: set `arena.every_iterations` above the
number of training iterations when only this final comparison is wanted.
Concrete two-generation continuation: configs/operator/az30-online-two-generations-20261013-v1.json.


## Diagnostic checkpoints for Arena

Permanent public registration interface (Torus9 5CH):

```bash
.venv/bin/python -m gocube_golden.orchestrator_v2.production_entrypoint register-diagnostic-checkpoint CONFIG --runs-root ROOT --check
.venv/bin/python -m gocube_golden.orchestrator_v2.production_entrypoint register-diagnostic-checkpoint CONFIG --runs-root ROOT
```

CONFIG has exactly `schema: "gocube-diagnostic-checkpoint-registration-v1"`,
`lineage_id`, `parent` (registered selector), `report` (`path` absolute and
`sha256` prefixed digest), `arm` and nonnegative integer `updates`.
The completed report must contain its exact registered `parent` reference and
`snapshots[arm][str(updates)]` with `path`, `sha256`, `model_hash`. The snapshot
must reside inside the report directory, contain `diagnostic_only: true`,
matching `parent`, `arm`, `updates_from_parent`, `model_hash`, and
`model_state_dict` compatible with the parent's current 5CH adaptation model.
This contract supports future diagnostic producers using the same report/payload
fields; arbitrary checkpoint formats are rejected. CPU tensor loading, shape,
finiteness and model hash checks run before publication; there is no inference.

Registration copies checkpoint bytes unchanged into a new archived evaluation-only
owner. It generates minimal Arena metadata from the verified parent architecture,
records source report/snapshot SHA and actual source parent in provenance, and
publishes the prepared directory atomically. No source artifact is edited.
Its graph node is an evaluation root, without invented fresh replay. Repeating
identical registration is idempotent; conflicting lineage IDs are rejected.
`--check` writes nothing. Registration is not a training/game lifecycle event.

Use the returned `lineage_id/arm-uUPDATE` selector in ordinary `job.arenas`
(candidate or reference), then run `job --check` and `job` as usual. Arena retains
standard notifications, pinned runtime, integrity checks, paired starts and
supervision. Registration does not promote a model: ordinary training, A/B parent
and winner-selection continuation reject these evaluation-only checkpoints.
A future training promotion requires an explicit replay/optimizer continuation
contract. Existing production checkpoint handling is unchanged.

## D270 policy-target transfer pilot

The reanalysis/transfer diagnostic is available only through
`production_entrypoint d270-policy-target-pilot CONFIG`. Read this section and
run the same command with `--check` before execution. The check verifies the
AZ23 B/M269 checkpoint and complete Adam state, confirms D270 is absent from
the parent's replay, verifies D270 shard/raw-game SHA identities and actor
hashes, freezes the split and selected positions, and validates the selected
raw full states against saved observations, legal masks, and original targets.
It does not write output or run search/training. The configured output must be a new directory outside
`runs_root`.

The pilot splits whole D270 games into train/validation/test at 70/15/15 with
seed `2026101207`, then selects 512/128/128 eligible positions, at most one per
game and balanced across four ply phases (plies 1–8, 9–24, 25–64, 65+) and both
colors. It records the full selection before search. A 16-train-position,
1,600-simulation timing pilot is included in the frozen train sample. Compute
is uncapped; the timing estimate does not reduce or otherwise change the
sample.

Each selected position is reconstructed from its saved full state, including
positional-superko history, and checked against the saved observation and legal
mask. Search uses fixed AZ23 B/M269, a fresh tree, root noise off, and 1,600
simulations. It saves prior, visits, Q, final policy, actual visit budget, and
the original policy/WDL/ownership/score targets. No new complete games are
played.

Both learner branches start from the same M269 model and full Adam state, use
the same seed and sample order, and run exactly 128 updates at LR `2.5e-5`,
batch 64, clip 8. A trains on the stored policy; B trains on the reanalyzed
policy. WDL, ownership, and score targets remain the original D270 values.
Test metrics are read only after both branches finish their fixed 128 updates.
Diagnostic checkpoints and targets are written outside the production
lineage. There is no Arena, self-play, or automatic promotion.

The report compares parent/A/B policy CE and KL to original and new targets on
the same positions, plus WDL CE/Brier, ownership CE, score MSE/MAE, and policy
change from the parent. Its primary B−A test KL to new targets uses 5,000
paired game-cluster bootstrap draws with a fixed seed. This measures target
transfer, not target quality or playing strength. The teacher model, search
budget, root noise, and tree state all differ from historical targets; D270
has prior investigative exposure and is not fully independent. Other-head
deltas are reported as paired B−A game-cluster intervals; only a clear test
deterioration in those heads blocks the separate-usefulness candidate rule.

The command does not resume an existing output directory. If interrupted,
preserve that partial directory and use a new empty output path for a fresh
run. Example configuration:
`configs/diagnostics/d270-policy-target-pilot-20261012.json`.

```bash
.venv/bin/python -m gocube_golden.orchestrator_v2.production_entrypoint \
  d270-policy-target-pilot configs/diagnostics/d270-policy-target-pilot-20261012.json --check
.venv/bin/python -m gocube_golden.orchestrator_v2.production_entrypoint \
  d270-policy-target-pilot configs/diagnostics/d270-policy-target-pilot-20261012.json
```

## Frozen replay learning curve (opt-in diagnostic)

`gocube-operator-job-v1` accepts an exclusive `learning_curve` section, with
`parent`, `run_id` and optional `topology: torus9`. Do not combine it with
training, execution, self_play, arena, arenas, ab_tests or winner_selection.
It runs through `production_entrypoint job CONFIG --runs-root ROOT --check`
and then the same command without `--check`, using the normal immutable runtime,
durable workflow controller/lease and standard lifecycle outbox. No self-play,
Arena or MCTS occurs. No production checkpoint/lineage/winner is registered.
The controller launches a signed training worker through the existing SupervisorV2
with its default policy; model inference and optimizer steps stay in that worker.
The internal worker command is not a public launch interface. Its runtime HEAD,
training permit, run ID and code identity must match the sealed request.

See `configs/diagnostics/h269-m270-learning-curve-20261011.json` and
[learning-curve.md](learning-curve.md). `source` is the consecutive registered
checkpoint describing the historical full rolling replay after `parent`.
Resolver verifies the source/parent graph, manifests, every shard SHA, compatible
5CH targets and the complete inherited Adam/model/clocks. The historical **train
split** is used, exactly as the ordinary learner; historical validation rows do
not become training rows. No replay window is synthesized.

Required diagnostic fields: `source` (lineage/checkpoint selector), `output`
(absolute exclusive directory outside and not containing runs_root).
Defaults: `batch_size:64` (only 64 supported), `gradient_clip:8`,
`arms:{A:0.0001,B:0.000025}`, `snapshots:[0,64,256,640,1280,2560]`,
`evaluation_seed:2026101101`, `full_positions:16384`, `fresh_positions:8192`,
`old_positions:4096`. Exactly A/B with finite positive LR below 1; clip finite
positive; snapshots unique increasing integers starting at zero, at least two,
ending at at most 2560. Panel counts integers 1–65536; seed nonnegative integer.
Each branch loads the same parent Adam once and continues its own trajectory.
There is no warmup and no automatic optimizer reset. Ordered sampled game/row
hashes are collected on actual ordinary steps and must match between branches.

All evaluations use fixed uniform position samples without replacement and
**equal position weights**. The full panel estimates the learner distribution;
separate fresh/old panels are never averaged to replace it. Persisted panels
identify shard SHA/game/row, generation sizes and seed. Raw training logits and
original targets/reductions define policy CE/KL, WDL CE, ownership CE, normalized
score MSE, original total loss, Brier and score MAE in points. Row metrics and
paired game-cluster bootstrap intervals are saved; these training-data curves
are not holdout or strength measurements.

Each update records parameter step norm, relative norm, clip factor and gradient
norms. Before steps 1 and each interior snapshot+1, plus the final step, the
full fixed-panel gradient is compared to the actual Adam parameter displacement;
`fixed_gradient_at_update` identifies the pre-step location. A negative dot
means a locally descending direction. The last comparison uses theta at
max_updates-1 and the last step, with no extra update. Diagnostics preserve
model mode, gradients and RNG; Adam moments/clocks are untouched. Snapshots
record parameter change from parent by trunk/head and retain the complete Adam.

Snapshots use sealed exclusive directories and atomic publication. Re-entry
with the exact same config/code pin verifies every saved snapshot and panel,
then continues from the last complete snapshot. Interrupted, unpublished work
may be recomputed; sealed evidence is never overwritten. Completed re-entry
performs no updates. Do not edit registered parameters, sources or snapshots.
Outputs include config.json, panels.json, A/B/update-NNNN/{checkpoint.pt,
metrics.json,row-metrics.pt,steps.json,seal.json}, report.json, runtime heartbeats
and standard notifications. Passive throughput/GPU measurement uses the external
training efficiency monitor, with its output outside this diagnostic directory.

For a **separate** confirmation job only, `exclude_games:{path:ABSOLUTE,
sha256:"sha256:..."}` selects a frozen manifest containing exactly
`schema:"gocube-learning-curve-exclusions-v1"` and nonempty unique `game_ids`.
All excluded games must be fresh training games of the source generation.
Their whole games are removed from every training bucket and training evaluation
panel; a separate `heldout-fresh` panel evaluates them. Both control/candidate
must share this exclusion set and start from the pre-fresh parent. Never label
existing models that trained on these games as holdout models. Freeze the
confirmation split and short budget before running that second job.

### Zero-shot M313 и S118000 на Torus16

Для S118000 (ScratchGraphNet 16×128) используйте сначала
`configs/operator/torus16-s118000-vs-daoqi-diagnostic.json` (16 партий),
затем `configs/operator/torus16-s118000-vs-daoqi-main.json` (64 партии).
Допускаются только два исходных SHA256. При переносе меняется геометрия
доски, все обученные параметры сохраняются. Средняя разница очков
со стороны кандидата записана в `mean_margin_candidate`. Для M313
также сохраняется `mean_margin_m313`.

Для отдельной Arena с исходным M313 используйте последовательно
`configs/operator/torus16-m313-vs-daoqi-diagnostic.json` и
`configs/operator/torus16-m313-vs-daoqi-main.json`. Как в примере Daoqi,
сначала выполните `job --check` для каждого запуска. После диагностики
проверьте отсутствие технических результатов, бюджеты и FP32.
Поле `external_player.board_size` по умолчанию равно 9. Значение 16
выбирает только исследовательскую Arena M313 или S118000, без обучения, tree reuse
и внешнего startset. Контракт фиксирует 64/64, коми 1,5, предел 3160
ходов с префиксом, судью Daoqi и пересчёт Golden. Селектор и разрешение
на чтение checkpoint относятся к Torus9. Партии и результаты находятся
в `runs/torus16/evaluations/<evaluation-id>/`. Страты стартов содержат
2, 4, …, 16 случайных легальных ходов без пасов, цвета меняются в паре.

## CUDA Graphs для арены Torus9

Для модели `ScratchGraphNet` 5CH с 16 блоками и шириной 128 центральный
процесс автоматически использует CUDA Graphs при размере батча ровно 64.
У каждой модели свой граф. Первый такой батч вычисляется обычным способом.
Контроллер инференса сравнивает логиты обоих выходов после воспроизведения
графа с исходными. Если они расходятся или подготовка завершается устранимой
ошибкой CUDA, для этой модели сохраняется обычный режим. Остальные размеры
обрабатываются без дополнения батча. Параметры задания и точность вычислений
остаются прежними.

В `summary.json` поля `telemetry.inference.cuda_graph_replays` и
`telemetry.inference.cuda_graph_rows` показывают число использованных повторов
графа и обработанных ими позиций. Проверочный повтор при подготовке исключён.
Для сравнения скорости учитывайте полное время арены и `inference_rows_per_sec`.
При асинхронном запуске графа часть времени GPU попадает в ожидание копирования
на CPU, поэтому отдельный показатель `forward_ms` не отражает весь расчёт.

## Sequential Arena selection

The exclusive `arena_series` operator section runs registered checkpoints in order without training or self-play. Example:

```json
{"schema":"gocube-operator-job-v1", "run_id":"arena-series-example",
 "arena_series":{"leader":"lineage/S122000", "challengers":["lineage/S118000","lineage/S114000","lineage/S104000"],
 "games":768, "mcts_simulations":64, "master_seed":2026092902,
 "tree_reuse":false, "execution":{"workers":16,"games_per_worker":12,
 "inference_batch_rows":64,"inference_batch_wait_ms":4}}}
```

All selectors are resolved and SHA-verified before launch. Each challenger is the candidate against the current leader as reference; candidate replaces the leader only with more than half the points. A tie retains the reference. A complete VALID Arena with zero technical games and matching checkpoint identities is required before selection and the next Arena. The final `winner-N` workflow output contains the winner and the metrics of the final comparison. Each Arena uses the same seed and number of pairs, so it receives the same generated starting positions and color swaps. Each uses Golden, CUDA central inference, standard notifications, path resolver, and strict production checks. `execution` accepts workers (must be 16), games_per_worker, inference_batch_rows and inference_batch_wait_ms. Defaults are 8 contexts, cap 64 and wait 4 ms. Run the normal `job --check` and `job` commands; no other sections can accompany `arena_series`.

### Остановка между сравнениями arena_series

Для серии, запущенной с поддержкой этой команды, укажите исходные параметры и тот же каталог запусков.

```bash
V2=gocube_golden.orchestrator_v2.production_entrypoint
.venv/bin/python -m "$V2" stop-after-arena "$PARAMETERS" --runs-root "$RUNS_ROOT"
.venv/bin/python -m "$V2" status "$PARAMETERS" --runs-root "$RUNS_ROOT"
```

Команда возвращает ответ сразу. При `stop_requested: true` контроллер доиграет
`last_started`, проверит результат, сохранит `winner-N` и освободит блокировку.
Повторный запрос безопасен. Если следующая арена уже начала выполняться, запрос
относится к ней. При `last_arena: true` серия завершается обычным `COMPLETED`.
Ошибки проверки результата сохраняют обычное поведение. Старые версии протокола
эту команду не поддерживают.

Дождитесь `state: SOFT_STOPPED` и `controller_active: false`. Для продолжения
с первого незавершённого сравнения на той же ревизии выполните проверку и
возобновление. Повторный запуск через `job` также продолжает такую серию.

```bash
.venv/bin/python -m "$V2" job "$PARAMETERS" --runs-root "$RUNS_ROOT" --check
.venv/bin/python -m "$V2" resume "$PARAMETERS" --runs-root "$RUNS_ROOT"
```

## GoCube Native Search v1

Сначала соберите [ядро GNS](../gns-v1.md) из исполняемой ревизии через
`tools/daoqi/install.sh --source-only` и `python -m gocube_golden.gns_build`.
В `arenas[]` для двух 5CH checkpoint задайте явный `referee` (golden или golden-2)
и объект `search_backends` с обоими ключами `candidate` и `reference`.
Каждый принимает `golden-python` или `daoqi-native-v1`. Разрешён один checkpoint
с обеих сторон. Поле `execution` задаёт workers, games_per_worker,
inference_batch_rows и inference_batch_wait_ms. Для Torus9 можно закрепить пул
`frozen_startset` через pairs и fingerprint всего упорядоченного списка стартов.
Короткая арена использует начало проверенного пула. Значения cpuct и fpu профиля
относятся к Python. Параметры GNS фиксированы в версии алгоритма.

В online 5CH с `self_play.referee=golden-2` можно указать
`self_play.search_backend=daoqi-native-v1`. Без явного выбора действует
`golden-python`. Смена backend требует отдельного решения оператора.

Для серии S114000 проверьте `configs/operator/gns-v1-s114000.json` через
`production_entrypoint job FILE --runs-root ROOT --check`, сверьте SHA обоих
участников и параметры, затем запустите ту же команду без `--check` на свободной
GPU. После серии отдельно проверьте и запустите `configs/operator/gns-v1-timing.json`.
Сохраняются штатные уведомления и отдельные evaluation ID.

Для технических арен V5 разрешена также доска 16×16. Broker строит представление
для инференса из исходного Torus9, заново вычисляя геометрию и сетку разностей
площади. Набор размеров для обучения V5 остаётся 9, 13 и 19.
