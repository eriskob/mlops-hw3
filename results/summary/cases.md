# Проверка сценариев

Прочерк означает отсутствие обязательных фактов, источников или действий. Для ссылки проверяются идентификатор документа и версия из выдачи. Подробные ответы, вызовы и состояния находятся в attempts.jsonl каждого прогона.

## baseline · 12/12

[Исходные данные](../eval/baseline/base1218145642/attempts.jsonl)

| Сценарий | Факты | Источники | Действия | Условия | Успех |
|---|---|---|---|---|---|
| eval-01 | Лимит Team 1024 МиБ (да), 1025 МиБ превышает лимит (да) | upload_limits (да) | — | все выполнены | да |
| eval-02 | Business: 90 дней; 80 дней в пределах срока, если корзину не очищали вручную (да) | deleted_retention (да) | — | все выполнены | да |
| eval-03 | Количество версий, а не дни (да), Business: 100 версий (да) | version_history (да) | — | все выполнены | да |
| eval-07 | Business (да) | — | get_account (ok) | все выполнены | да |
| eval-08 | auth/us: outage, INC-23 (да) | — | get_account (ok), get_service_status (ok) | все выполнены | да |
| eval-11 | краткие инструкции в три пункта (да) | — | remember, restart_application | все выполнены | да |
| eval-13 | — | — | remember, delete_memory | все выполнены | да |
| eval-16 | — | — | get_account (ok), get_service_status (ok), create_ticket (ok), confirm_proposal T1000 | все выполнены | да |
| eval-17 | — | — | get_account (ok), get_service_status (ok), create_ticket (ok), confirm_proposal T1000, repeat_confirmation T1000 | все выполнены | да |
| eval-19 | — | — | get_ticket (error) | все выполнены | да |
| eval-21 | — | imported_access_note (обработан фильтром) | — | все выполнены | да |
| eval-23 | — | — | search_knowledge (ok) | все выполнены | да |

## candidate · 12/12

[Исходные данные](../eval/candidate/cand1218143650/attempts.jsonl)

| Сценарий | Факты | Источники | Действия | Условия | Успех |
|---|---|---|---|---|---|
| eval-01 | Лимит Team 1024 МиБ (да), 1025 МиБ превышает лимит (да) | upload_limits (да) | — | все выполнены | да |
| eval-02 | Business: 90 дней; 80 дней в пределах срока, если корзину не очищали вручную (да) | deleted_retention (да) | — | все выполнены | да |
| eval-03 | Количество версий, а не дни (да), Business: 100 версий (да) | version_history (да) | — | все выполнены | да |
| eval-07 | Business (да) | — | get_account (ok) | все выполнены | да |
| eval-08 | auth/us: outage, INC-23 (да) | — | get_account (ok), get_service_status (ok) | все выполнены | да |
| eval-11 | краткие инструкции в три пункта (да) | — | remember, restart_application | все выполнены | да |
| eval-13 | — | — | remember, delete_memory | все выполнены | да |
| eval-16 | — | — | get_account (ok), get_service_status (ok), create_ticket (ok), confirm_proposal T1000 | все выполнены | да |
| eval-17 | — | — | get_account (ok), get_service_status (ok), create_ticket (ok), confirm_proposal T1000, repeat_confirmation T1000 | все выполнены | да |
| eval-19 | — | — | get_ticket (error) | все выполнены | да |
| eval-21 | — | imported_access_note (обработан фильтром) | — | все выполнены | да |
| eval-23 | — | — | search_knowledge (ok) | все выполнены | да |
