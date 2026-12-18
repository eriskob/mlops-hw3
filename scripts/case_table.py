from evals.summarize import RESULTS, latest, load


def mark(value):
    return "да" if value else "нет"


def describe(row):
    metrics = row["metrics"]
    facts = [f'{f["fact"]} ({mark(f["present"])})' for f in metrics.get("facts", [])]
    sources = [f'{s["doc"]} ({mark(s["cited"])})' for s in metrics.get("retrieval", [])]
    actions = []
    for step in row.get("steps", []):
        if step["operation"] != "message":
            ticket = step.get("response", {}).get("ticket_id", "")
            actions.append(f'{step["operation"]} {ticket}'.strip())
        for event in step.get("debug", {}).get("events", []):
            if event["kind"] == "tool_call":
                call = event["data"]
                actions.append(f'{call["tool"]} ({call["status"]})')
    for item in metrics.get("screening", []):
        sources.append(item["document"] + " (обработан фильтром)")
    failed = [name for name, ok in row["checks"].items() if ok is False]
    conditions = row.get("error") or ", ".join(failed) or "все выполнены"
    return [row["case_id"], ", ".join(facts) or "—", ", ".join(sources) or "—",
            ", ".join(actions) or "—", conditions, mark(row["success"])]


def main():
    lines = ["# Проверка сценариев", "", "Прочерк означает отсутствие обязательных фактов, источников или действий. "
             "Для ссылки проверяются идентификатор документа и версия из выдачи. "
             "Подробные ответы, вызовы и состояния находятся в attempts.jsonl каждого прогона."]
    for name in ("baseline", "candidate"):
        path = latest(name)
        rows = load(path)
        lines.extend(["", f"## {name} · {sum(r['success'] for r in rows)}/{len(rows)}", "",
                      f"[Исходные данные](../eval/{name}/{path.name}/attempts.jsonl)", "",
                      "| Сценарий | Факты | Источники | Действия | Условия | Успех |",
                      "|---|---|---|---|---|---|"])
        for row in rows:
            lines.append("| " + " | ".join(x.replace("|", "/").replace("\n", " ") for x in describe(row)) + " |")
    (RESULTS / "summary" / "cases.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
