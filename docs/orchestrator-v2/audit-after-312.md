# Аудит Orchestrator V2 после #312

База проверки — origin/main 90d15b5 с #313, #314 и #315.
[Инструкция запуска](ORCHESTRATOR_V2_LAUNCH_GUIDE.md) описывает параметры, режимы и восстановление.

## Как воспроизвести

Все сценарии используют tmp_path и синтетические данные. Запускайте из чистой ревизии
проектным .venv/bin/python -m pytest. Названия тестов позволяют выбрать сценарий через -k.

| Риск и сценарий | Исправление или проверенный механизм | Регрессия |
| --- | --- | --- |
| После fork контроллер теряет оба flock до записи active-child, второй workflow получает ту же линию | Передача открытых дескрипторов workflow и всех выходных lineage в Popen через pass_fds. Новый владелец проверяет также оставшуюся группу active-child | test_worker_holds_both_locks_after_controller_loss |
| PID и pgid совпали с другой программой после перезапуска | Supervisor сохраняет Linux boot ID и starttime из /proc/PID/stat. При несовпадении или неизвестном происхождении живой группы запрещены reattach и отправка сигнала по сохранённому PID. Lease PID больше не блокирует запуск вместо flock | test_reused_pid_or_legacy_identity_never_signalled |
| Старая ревизия не передаёт блокировки | Перед новым запуском зарегистрированного writer требуется поддержка протокола. Новый оператор не меняет pin. Старая программа, запущенная отдельно, этим кодом не управляется | test_pinned_runtime_without_lock_protocol_is_refused |
| Получили новый checkpoint, контроллер потерян до публикации ответа | ProductionTrainOne использует существующую проверку маркера commit, родителя и config, затем согласует Supervisor. Сам файл весов без commit недостаточен | test_train_one_reconciles_committed_execution_for_next_generation |
| Два workflow одновременно открыли один evaluation ID | Отдельный flock на время проверки, очистки незавершённых продуктов и исполнения. Worker наследует его. Результат с незавершённым надзором нельзя считать подтверждённым | test_same_evaluation_excludes_second_writer_before_result |
| Готовый матч опередил сохранение состояния составной задачи | Сохраняются identity и итог Arena. Повторное обращение проверяет их и не играет матч заново | test_nested_arena_stop_reuses_committed_result |
| Остановка после Arena конкурирует с паузой. Прежняя команда stop не имела ID | Общее окно приёма команд под arena-boundary.lock, идентификатор и время запроса, проверка конфликтов, отдельное подтверждение после выхода | test_operator_stop_commits_result_and_resumes_once |
| Запрос между checkpoint и Arena ещё не попал в минутный poll | Контроллер читает durable pause на границе поколения и матча. Сигнал внутри worker остаётся прежним | test_pause_at_generation_commit_precedes_arena_without_poll_delay |
| Контроллер завершился между SOFT_STOPPED в lineage и workflow | Повторно публикуется та же квитанция. Потребить запрос разрешается при resume после его подтверждения | test_workflow_safe_pause_resume_and_stop |
| Обычный job отвергал cap. Профиль parent терял часть настроек Arena | Нормализация и передача cap, seeds и Arena execution. Проверка на уровне driver. Сравнение весов и всех моментов Adam после паузы с непрерывной траекторией | test_parent_profile_preserves_budgets_and_explicit_overrides, test_capped_generation_resume_matches_uninterrupted_adam |

## Итоговый путь

1. production_entrypoint job FILE --check → new_parameters либо сохранённое раскрытие → execution_policy → compile_job или проверка digest. Обычная проверка не читает дополнительные партии для cap.
2. job FILE → регистрация и pin → immutable checkout → подписанный controller → WorkflowRunner, блокировки, lease и READY. Разрешение на исполнение ограничено владельцем, типом операции и ревизией. Оно не заменяет блокировку.
3. Continuous training и arms идут через ProductionTrainOne и SupervisorV2 в generation_child. Scratch использует тот же надзор со своим запросом. Driver отвечает за self-play, replay, optimizer, проверку и сохранение checkpoint. После commit контроллер согласует состояние и проверяет запросы перед Arena и следующим поколением.
4. Standalone, series, winner selection, scratch, periodic и A/B используют ArenaRunnerV2. Профиль фиксирует судью и поиск, startset и парные цвета входят в контракт сравнения. Ошибки исполнения и технические исходы отделены от поражения. Периодический матч не выбирает модель по проценту побед.
5. Статус и квитанция относятся к одному запросу до resume. Снимок обучения, граница операции и завершение матча имеют разные способы остановки. Признак safe_to_shutdown относится к данной задаче, другие задачи на хосте проверяются отдельно. Сетевую доставку выполняет стандартный outbox. Старое подтверждение снимка проверяется под registration lock.

Хранилище не мигрирует. Manifest определяет ACTIVE, ARCHIVED или DISCARDED. Одна
линия занимает runs/&lt;topology&gt;/active/&lt;id&gt;/, ссылки на родителя включают lineage,
checkpoint ID, относительный путь и SHA-256. При resume каталог сохраняется.
Межлинейные оценки используют evaluations/&lt;id&gt;/, внутрисемейные периодические
оценки остаются под arena/ линии. Архивирование и защита зависимостей остаются
за run_lifecycle и каталогом. Никаких операций с существующими линиями аудит не требует.

## Что осталось от прежних режимов

* **Действующие зависимости.** ProductionLineage, immutable runtime, адресное восстановление Git,
  явный rollover с проверкой pin, performance_tuning.contracts для fingerprint и проверки
  overrides, signed generation и Arena workers. Удаление этих частей нарушило бы resume или идентичность.
* **Совместимость.** Исторические adaptation checkpoints дают начальную модель и provenance.
  Старые migration fixtures и диагностические импорты используют adaptation. У replay_budget
  остались snapshot и отчётные контракты, его запуск с legacy Golden заблокирован.
  LegacyConcurrencyAdapter используется в тестируемом внутреннем sweep с возвратом к baseline.
  Прямое обращение к адаптеру оставлено только в этом режиме. Обычный Operator Job не создаёт sweep. Имена старых
  workflow actions остаются читаемыми. Старые результаты Golden сохраняют свою идентичность.
* **Удалено.** Не вызываемый компилятором production handler calibration, преобразователь
  его результата, дублирующие неиспользуемые методы sweep и re-export API performance_tuning
  из пакета V2. Прямой CLI для этих операций отсутствует.

## Отдельные задачи

### Внешний Daoqi

У tools/arena_profiles/torus9.py, torus16.py и daoqi_report.py есть зависимости
от golden_rescore и старых полей margin. Изменение только admission создало бы
противоречие между политикой и отчётом. Сохранена блокировка external_player.
Для следующей задачи нужны версионированные контракты игрока и судьи,
перенос терминального подсчёта в общий профиль, отдельный fingerprint,
отчёт без обязательного старого пересчёта и проверка paired starts, swap,
двух пасов, watchdog и расхождения ответов на синтетических позициях.
Исторический reader оставить раздельным. Выбор Daoqi как судьи двух сетей
остаётся отдельным режимом с override_reason.

### Универсальная доска

1. #313–315 уже дали 16×16 для training и inference, V5 с шестью коми
   1.5–6.5 и board_mix × komi_mix. Фактическое коми закрепляется за группой
   партий. generate_only уже доступен через job. Он пишет каталожные шарды
   без learner и новых обученных весов. Использовать эти механизмы повторно.
2. Frozen collection сейчас вызывает общий generate_shard из контроллера.
   Следующий шаг — вынести сбор в supervised worker с собственным permit,
   heartbeat и подтверждением транзакции каталога. После потери владельца
   принимать только проверенные committed shards, повторять незаконченный блок.
3. Спроектировать входной manifest нескольких независимых источников с SHA,
   идентичностью игрока, топологии, фактического коми, судьи, схемы целей,
   split и веса. Раздельно определить веса источника, числа игр и updates.
   Устранить повтор игры и пересечение с holdout. В preflight проверять
   ссылки и метаданные, содержимое проверять в worker. Сохранить ссылки при архивировании.
4. Приёмка на 16×128 — четыре размера × шесть коми, согласованность форм голов
   и MLV, детерминированный порядок выборки после прерывания, отсутствие
   копирования, отсутствие optimizer и фиктивного checkpoint в generate_only.
   Полный кросс-продукт условий в данном аудите не обучался.

## Диагностика

Для ограниченного интеграционного теста из чистой ревизии выполните
`GOCUBE_TEST_JOB_CUDA=1 .venv/bin/python -m pytest -q tests/test_operator_cuda_smoke.py`.
Тест создаёт временный исторический источник, отдельный runs root и HTTPS-имитатор
Telegram на loopback. Реальные job --telegram-test, job --check и job запускаются
в изолированном окружении теста. Четыре шага scratch с batch 2 проверяют
публикацию в каталоге, результат worker и отсутствие active-child после завершения.
Доставка в настоящий Telegram этим тестом не подтверждается.

### Локальные результаты

* Серия Orchestrator, operator pause/rollover/recovery, job entry, 5CH и scratch дала
  487 passed, 2 skipped. Пропущены две несовместимые комбинации online и
  исторического Policy Surprise. Тесты с маркером katago_reference в эту серию не входили.
* Отдельная серия после последних правок включала CUDA job, workflow, continuous,
  Arena, pause, scratch recovery и руководство. Результат 96 passed. Наборы пересекаются.
* Относительно 90d15b5 в реализации добавлено 355 и удалено 280 строк,
  в тестах добавлено 272 и удалено 10 строк. Документация посчитана отдельно в diff.
