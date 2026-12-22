from __future__ import annotations

from copy import deepcopy
from typing import Any

from helpers.config import Settings
from models.BaseDataModel import SupabaseRestClient
from models.enums import JobStatusEnum
from models.JobModel import JobAsset, JobRecord, _utcnow


class SupabaseJobStore:
    """Shared job metadata store backed by Supabase Postgres via PostgREST."""

    def __init__(self, settings: Settings, client: SupabaseRestClient | None = None) -> None:
        self.settings = settings
        self.client = client or SupabaseRestClient(settings)

    def create(self, job_id: str, source_key: str, storage_bucket: str = "") -> JobRecord:
        record = JobRecord(
            job_id=job_id,
            source_key=source_key,
            storage_bucket=storage_bucket or self.settings.supabase_storage_bucket,
        )
        self.client.request(
            "POST",
            "jobs",
            json=self._to_row(record),
            prefer="return=representation",
        )
        return record

    def get(self, job_id: str) -> JobRecord | None:
        rows = self.client.request(
            "GET",
            "jobs",
            params={"job_id": f"eq.{job_id}", "select": "*"},
        )
        if not rows:
            return None
        return self._from_row(rows[0])

    def update(self, job_id: str, **fields: Any) -> JobRecord:
        patch: dict[str, Any] = dict(fields)
        if "cache" in patch and isinstance(patch["cache"], dict):
            existing_cache = self._get_cache(job_id)
            if existing_cache is None:
                raise KeyError(job_id)
            merged_cache = dict(existing_cache)
            merged_cache.update(patch["cache"])
            patch["cache"] = merged_cache
        patch["updated_at"] = _utcnow()
        rows = self.client.request(
            "PATCH",
            "jobs",
            params={"job_id": f"eq.{job_id}"},
            json=patch,
            prefer="return=representation",
        )
        if not rows:
            raise KeyError(job_id)
        return self._from_row(rows[0])

    def _get_cache(self, job_id: str) -> dict[str, Any] | None:
        rows = self.client.request(
            "GET",
            "jobs",
            params={"job_id": f"eq.{job_id}", "select": "cache"},
        )
        if not rows:
            return None
        return dict(rows[0].get("cache") or {})

    def cache_get(self, job_id: str, key: str) -> Any:
        cache = self._get_cache(job_id)
        if cache is None:
            return None
        return deepcopy(cache.get(key))

    def cache_set(self, job_id: str, key: str, value: Any) -> None:
        cache = self._get_cache(job_id)
        if cache is None:
            raise KeyError(job_id)
        cache[key] = deepcopy(value)
        rows = self.client.request(
            "PATCH",
            "jobs",
            params={"job_id": f"eq.{job_id}"},
            json={"cache": cache, "updated_at": _utcnow()},
            prefer="return=representation",
        )
        if not rows:
            raise KeyError(job_id)

    def record_asset(
        self,
        job_id: str,
        object_key: str,
        *,
        asset_kind: str,
        storage_bucket: str = "",
        content_type: str | None = None,
    ) -> JobAsset:
        bucket = storage_bucket or self.settings.supabase_storage_bucket
        assets = self.record_assets(
            job_id,
            [
                {
                    "object_key": object_key,
                    "asset_kind": asset_kind,
                    "storage_bucket": bucket,
                    "content_type": content_type,
                }
            ],
        )
        return assets[0]

    def record_assets(self, job_id: str, items: list[dict[str, Any]]) -> list[JobAsset]:
        if not items:
            return []
        default_bucket = self.settings.supabase_storage_bucket
        assets: list[JobAsset] = []
        rows: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str]] = set()
        for item in items:
            bucket = item.get("storage_bucket") or default_bucket
            object_key = item["object_key"]
            pair = (bucket, object_key)
            if pair in seen_keys:
                continue
            seen_keys.add(pair)
            asset = JobAsset(
                job_id=job_id,
                storage_bucket=bucket,
                object_key=object_key,
                asset_kind=item["asset_kind"],
                content_type=item.get("content_type"),
            )
            assets.append(asset)
            rows.append(
                {
                    "job_id": asset.job_id,
                    "storage_bucket": asset.storage_bucket,
                    "object_key": asset.object_key,
                    "asset_kind": asset.asset_kind,
                    "content_type": asset.content_type,
                }
            )
        self.client.request(
            "POST",
            "job_assets",
            params={"on_conflict": "storage_bucket,object_key"},
            json=rows,
            prefer="resolution=merge-duplicates,return=representation",
        )
        return assets

    def list_assets(self, job_id: str) -> list[JobAsset]:
        rows = self.client.request(
            "GET",
            "job_assets",
            params={"job_id": f"eq.{job_id}", "select": "*", "order": "created_at.asc"},
        )
        return [
            JobAsset(
                job_id=row["job_id"],
                storage_bucket=row.get("storage_bucket") or "",
                object_key=row.get("object_key") or "",
                asset_kind=row.get("asset_kind") or "",
                content_type=row.get("content_type"),
                created_at=row.get("created_at") or _utcnow(),
            )
            for row in rows or []
        ]

    def log_hitl_decision(self, job_id: str, decision_type: str, payload: dict[str, Any]) -> None:
        self.client.request(
            "POST",
            "hitl_decisions",
            json={
                "job_id": job_id,
                "decision_type": decision_type,
                "payload": payload,
            },
        )

    def save_glossary(self, job_id: str, glossary: dict[str, str]) -> None:
        self.client.request(
            "POST",
            "glossary_audit_logs",
            json={"job_id": job_id, "glossary": glossary},
        )
        rows = [
            {
                "job_id": job_id,
                "source_term": source_term,
                "target_term": target_term,
            }
            for source_term, target_term in glossary.items()
            if source_term
        ]
        if rows:
            self.client.request(
                "POST",
                "glossary_entries",
                params={"on_conflict": "job_id,source_term"},
                json=rows,
                prefer="resolution=merge-duplicates",
            )

    def ping(self) -> bool:
        self.client.request("GET", "jobs", params={"select": "job_id", "limit": "1"})
        return True

    @staticmethod
    def _to_row(record: JobRecord) -> dict[str, Any]:
        return {
            "job_id": record.job_id,
            "status": record.status,
            "stage": record.stage,
            "progress": record.progress,
            "storage_bucket": record.storage_bucket,
            "source_key": record.source_key,
            "source_md_key": record.source_md_key,
            "translated_md_key": record.translated_md_key,
            "output_key": record.output_key,
            "error": record.error,
            "hitl": record.hitl,
            "cache": record.cache,
            "created_at": record.created_at,
            "updated_at": record.updated_at,
        }

    @staticmethod
    def _from_row(row: dict[str, Any]) -> JobRecord:
        return JobRecord(
            job_id=row["job_id"],
            status=row.get("status") or JobStatusEnum.CREATED,
            stage=row.get("stage") or JobStatusEnum.CREATED,
            progress=float(row.get("progress") or 0.0),
            storage_bucket=row.get("storage_bucket") or "",
            source_key=row.get("source_key") or "",
            source_md_key=row.get("source_md_key"),
            translated_md_key=row.get("translated_md_key"),
            output_key=row.get("output_key"),
            error=row.get("error"),
            hitl=row.get("hitl"),
            cache=row.get("cache") or {},
            created_at=row.get("created_at") or _utcnow(),
            updated_at=row.get("updated_at") or _utcnow(),
        )
