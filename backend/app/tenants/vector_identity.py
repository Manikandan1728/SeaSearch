"""
backend/app/tenants/vector_identity.py — Canonical Vector Identity Construction and Parsing.

Provides centralized, deterministic vector identity management across the SeaSearch vector lifecycle.
Ensures consistent identifiers for vector upserts, authoritative SQLite publication, exact deletion,
and stale-worker fencing.
"""

from __future__ import annotations

import re
from typing import Any
import uuid


def build_vector_id_v2(
    tenant_id: str,
    message_id: str,
    revision: int = 1,
    pub_gen: int = 1,
    allocation_id: str | None = None,
    profile: str = "fake",
) -> str:
    """
    Construct an authoritative versioned canonical vector identifier (Phase 9D-Fix-2).
    Format: vec_v2_{clean_tenant}__{clean_message}_r{revision}_g{pub_gen}_{suffix}
    Guarantees that every write attempt receives an independently unique external ID,
    preventing any same-revision stale-worker overwrites in ChromaDB (CONS-9D-01-A).
    """
    clean_tenant = re.sub(r"[^a-zA-Z0-9_]", "_", tenant_id)[:32]
    clean_msg = re.sub(r"[^a-zA-Z0-9_]", "_", message_id)[:32]
    suffix = (allocation_id.replace("-", "") if allocation_id else uuid.uuid4().hex)[:8]
    return f"vec_v2_{clean_tenant}__{clean_msg}_r{revision}_g{pub_gen}_{suffix}"


def build_vector_id(
    tenant_id: str,
    message_id: str,
    revision: int = 1,
    profile: str = "fake",
    pub_gen: int = 1,
    allocation_id: str | None = None,
) -> str:
    """
    Construct a canonical vector identifier.
    If allocation_id is provided, constructs a versioned v2 identifier.
    Otherwise maintains canonical v1 format for backwards compatibility.
    """
    if allocation_id is not None or pub_gen > 1:
        return build_vector_id_v2(tenant_id, message_id, revision, pub_gen, allocation_id, profile)
    clean_tenant = re.sub(r"[^a-zA-Z0-9_]", "_", tenant_id)[:36]
    clean_msg = re.sub(r"[^a-zA-Z0-9_]", "_", message_id)[:36]
    return f"vec_{clean_tenant}__{clean_msg}_r{revision}"


def parse_vector_id(vector_id: str) -> dict[str, Any] | None:
    """
    Parse a canonical vector identifier (v1 or v2) into its components.
    Returns dict with keys: tenant_id, message_id, revision, or None if malformed.
    """
    if not vector_id or not isinstance(vector_id, str):
        return None
    if vector_id.startswith("vec_v2_"):
        m = re.search(r"_r(\d+)_g(\d+)_([a-zA-Z0-9_]+)$", vector_id)
        if m:
            rev = int(m.group(1))
            gen = int(m.group(2))
            sfx = m.group(3)
            core = vector_id[7 : m.start()]
            if "__" in core:
                parts = core.split("__", 1)
                t_tok = parts[0]
                m_tok = parts[1]
            else:
                parts = core.rsplit("_", 1)
                t_tok = parts[0] if len(parts) == 2 else core
                m_tok = parts[1] if len(parts) == 2 else ""
            return {
                "version": 2,
                "tenant_id": t_tok,
                "message_id": m_tok,
                "tenant_token": t_tok,
                "message_token": m_tok,
                "revision": rev,
                "publication_generation": gen,
                "pub_gen": gen,
                "allocation_suffix": sfx,
            }
    if not vector_id.startswith("vec_"):
        return None
    rev_match = re.search(r"_r(\d+)$", vector_id)
    if not rev_match:
        return None
    rev = int(rev_match.group(1))
    core = vector_id[4 : -len(f"_r{rev}")]
    if "__" in core:
        parts = core.split("__", 1)
        return {
            "version": 1,
            "tenant_id": parts[0],
            "message_id": parts[1],
            "tenant_token": parts[0],
            "message_token": parts[1],
            "revision": rev,
        }
    parts = core.rsplit("_", 1)
    if len(parts) == 2:
        return {
            "version": 1,
            "tenant_id": parts[0],
            "message_id": parts[1],
            "tenant_token": parts[0],
            "message_token": parts[1],
            "revision": rev,
        }
    return {
        "version": 1,
        "raw_core": core,
        "revision": rev,
    }


class VectorIdentityFactory:
    """
    Factory for producing canonical vector identities and collection identifiers.
    """

    def __init__(self, tenant_id: str, profile: str = "fake") -> None:
        self.tenant_id = tenant_id
        self.profile = profile

    def make_id(self, message_id: str, revision: int = 1) -> str:
        return build_vector_id(self.tenant_id, message_id, revision, self.profile)

    def allocate_id(
        self,
        message_id: str,
        revision: int = 1,
        pub_gen: int = 1,
        allocation_id: str | None = None,
    ) -> str:
        return build_vector_id_v2(self.tenant_id, message_id, revision, pub_gen, allocation_id, self.profile)

    def matches_tenant(self, vector_id: str) -> bool:
        parsed = parse_vector_id(vector_id)
        if not parsed:
            return False
        clean_expected = re.sub(r"[^a-zA-Z0-9_]", "_", self.tenant_id)[:36]
        return parsed.get("tenant_id") in (self.tenant_id, clean_expected) or parsed.get("tenant_token") in (self.tenant_id, clean_expected)

    @staticmethod
    def collection_name(tenant_id: str, profile: str = "fake") -> str:
        """
        Derive a safe, valid ChromaDB collection name for a tenant and embedding profile.
        Maintains 100% backwards compatibility for 'fake' test profile (tenant_{id}_vectors),
        while strictly partitioning distinct production profiles (tenant_{id}__{profile}_vectors).
        """
        safe_suffix = re.sub(r"[^a-zA-Z0-9_]", "_", tenant_id)[:20]
        if profile and profile != "fake":
            safe_prof = re.sub(r"[^a-zA-Z0-9_]", "_", profile)[:12]
            return f"tenant_{safe_suffix}__{safe_prof}_vectors"
        return f"tenant_{safe_suffix}_vectors"

    @staticmethod
    def vector_id(tenant_id: str, message_id: str, revision: int = 1, profile: str = "fake") -> str:
        return build_vector_id(tenant_id, message_id, revision, profile)
