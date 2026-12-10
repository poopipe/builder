"""command binding and execution"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from builder.commands.command_context import CommandContext
from builder.commands.commands_types import Command, CommandEntry, CommandItem
from builder.session_journal import log_exception


def run_command[P](context: CommandContext, command: Command[P], params: P) -> None:
    """journal and execute one command; surface failures in the status line"""
    context.application.journal.record(
        "command",
        label=command.label,
        params=params,
    )
    try:
        command.run(context, params)
    except Exception as exc:
        log_exception(f"command failed: {command.label}", exc)
        context.ui.status = f"Error: {exc}"


def bind_entry(context: CommandContext, entry: CommandEntry[Any]) -> Callable[[], None]:
    """return a zero-arg callback that runs the entry's command with context and params"""

    def run_bound() -> None:
        run_command(context, entry.command, entry.params)

    return run_bound


def bind_command_items(
    context: CommandContext, entries: tuple[CommandItem, ...]
) -> list[tuple[str, Callable[[], None]]]:
    """bind command entries to labeled zero-arg button callbacks"""
    items: list[tuple[str, Callable[[], None]]] = []
    entry: CommandItem
    for entry in entries:
        items.append((entry.command.label, bind_entry(context, entry)))
    return items
