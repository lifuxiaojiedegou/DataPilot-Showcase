"""Template replies for standalone greetings and help requests."""

from collections.abc import Iterable
from unicodedata import category

from pydantic import ValidationError

from agent_app.runtime_core.profile import profile_cache_version
from agent_app.schemas.common import Column, Dataset
from agent_app.schemas.profile import ProfileOut
from agent_app.storage.db import RunStore

from .schemas import DatasetPointer


_GUIDANCE_QUESTIONS = frozenset({"你好", "您好", "在吗", "hi", "hello", "帮助", "怎么用", "你能做什么"})


def _ignorable_edge(character: str) -> bool:
    return (
        character.isspace()
        or category(character).startswith("P")
        or "\U0001f1e6" <= character <= "\U0001f1ff"
        or "\U0001f300" <= character <= "\U0001faff"
        or "\u2600" <= character <= "\u27bf"
        or character in "\u200d\ufe0e\ufe0f\ufeff"
    )


def is_guidance_question(question: str) -> bool:
    start, end = 0, len(question)
    while start < end and _ignorable_edge(question[start]):
        start += 1
    while end > start and _ignorable_edge(question[end - 1]):
        end -= 1
    return question[start:end].lower() in _GUIDANCE_QUESTIONS


def cached_dataset_profile(store: RunStore, dataset: Dataset | DatasetPointer) -> ProfileOut | None:
    cached = store.get_cached_profile(
        dataset.sha256, sheet=dataset.sheet, parser_profile_id=dataset.parser_profile_id,
        profile_version=profile_cache_version(dataset.header_row, dataset.text_columns),
    )
    if cached is None:
        return None
    try:
        return ProfileOut.model_validate_json(cached)
    except ValidationError:
        return None


def guidance_reply(datasets: Iterable[tuple[str, ProfileOut | None]]) -> str:
    descriptions = []
    for name, profile in datasets:
        description = f"「{name}」"
        if profile is not None:
            labels = list(dict.fromkeys(col.label.strip() for col in profile.columns if col.label.strip()))[:5]
            description += f"有 {profile.row_count} 行"
            if labels:
                description += "，列包括" + "、".join(f"「{label}」" for label in labels)
        descriptions.append(description)
    if not descriptions:
        return "你好！请先上传表格，或选择一个内置示例。选表后，可以告诉我想看哪个指标、按什么分组或筛选。"
    return (
        "你好！当前已选 " + "；".join(descriptions)
        + "。你可以告诉我想看哪个指标、按什么分组或筛选，也可以先查看表结构。"
    )


def table_overview_ideas(profile: ProfileOut, columns: list[Column]) -> list[str]:
    if not profile.row_count:
        return []
    usable = [column for column in columns if column.null_count < profile.row_count and column.parse_errors == 0]

    def measure(column: Column) -> bool:
        label = column.label.strip().casefold()
        return column.kind in {"integer", "decimal"} and not (
            label.endswith(("_id", "_seq", "_code", "编号", "序号", "编码")) or label in {"id", "seq", "code"}
        )

    def dimension_ok(column: Column) -> bool:
        label = column.label.strip().casefold()
        return column.kind in {"text", "boolean"} and not label.endswith(("_id", "编号", "序号"))

    amount = next((column.label for column in usable if measure(column)), None)
    dimensions = [column.label for column in usable if dimension_ok(column)]
    date = next((column.label for column in usable if column.kind in {"date", "timestamp"}), None)
    ideas: list[str] = []
    if dimensions:
        ideas.append(
            f"按「{dimensions[0]}」汇总「{amount}」" if amount else f"按「{dimensions[0]}」比较记录数"
        )
    if amount and len(dimensions) > 1:
        ideas.append(f"按「{dimensions[1]}」对比「{amount}」的分布")
    elif amount:
        ideas.append(f"查看「{amount}」的分布")
    if amount and date:
        ideas.append(f"按「{date}」画「{amount}」的趋势图")
    return ideas[:3]


def table_overview_reply(profile: ProfileOut, columns: list[Column]) -> str:
    labels = "、".join(f"「{column.label}」" for column in columns)
    description = f"这张表有 {profile.row_count} 行，可从 {labels} 这些字段入手。"
    if not profile.row_count:
        return description + "表里目前没有数据行。"
    ideas = table_overview_ideas(profile, columns)
    if not ideas:
        return description + "可以指定要筛选的字段和值，再查看符合条件的记录。"
    numbered = "\n".join(f"{idx}. {idea}" for idx, idea in enumerate(ideas, 1))
    return f"{description}你可以先试试：\n{numbered}\n你想先看哪一个？"
