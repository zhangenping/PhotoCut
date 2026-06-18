from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from photocut.models.project import ProjectMeta, Region


@dataclass
class EditSnapshot:
    regions: list[Region]
    meta: ProjectMeta
    session_masks: dict[str, np.ndarray]
    session_mask_manual: set[str]
    selected_id: str | None


def clone_regions(regions: list[Region]) -> list[Region]:
    return [Region.from_dict(region.to_dict()) for region in regions]


def clone_meta(meta: ProjectMeta) -> ProjectMeta:
    return ProjectMeta.from_dict(meta.to_dict())


def clone_session_masks(session_masks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {key: mask.copy() for key, mask in session_masks.items()}


class UndoStack:
    def __init__(self, max_depth: int = 50) -> None:
        self._undo: list[EditSnapshot] = []
        self._redo: list[EditSnapshot] = []
        self._max_depth = max_depth

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def push(self, snapshot: EditSnapshot) -> None:
        self._undo.append(snapshot)
        if len(self._undo) > self._max_depth:
            self._undo.pop(0)
        self._redo.clear()

    def undo(self, current: EditSnapshot) -> EditSnapshot | None:
        if not self._undo:
            return None
        self._redo.append(current)
        return self._undo.pop()

    def redo(self, current: EditSnapshot) -> EditSnapshot | None:
        if not self._redo:
            return None
        self._undo.append(current)
        return self._redo.pop()
