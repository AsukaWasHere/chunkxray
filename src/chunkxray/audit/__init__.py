"""Structural chunking damage audit helpers and models."""

from chunkxray.audit.damage import audit_corpus, audit_document_chunks, compute_damage_score
from chunkxray.models import DamageEvent, DamageKind, DamageSeverity, StrategyAuditReport

__all__ = [
    "DamageEvent",
    "DamageKind",
    "DamageSeverity",
    "StrategyAuditReport",
    "audit_corpus",
    "audit_document_chunks",
    "compute_damage_score",
]
