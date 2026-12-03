"""Deprecated WorstCaseAttack."""

from __future__ import annotations

import logging
from typing import Any

from sacroml.attacks.classifier_attack import ClassifierAttack

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WorstCaseAttack(ClassifierAttack):
    """Deprecated alias for :class:`ClassifierAttack`."""

    def __new__(cls, *args: Any, **kwargs: Any) -> ClassifierAttack:
        """Construct a ClassifierAttack."""
        logger.warning(
            "WorstCaseAttack is deprecated and will be removed in the future. "
            "Use ClassifierAttack instead."
        )
        return super().__new__(cls)
