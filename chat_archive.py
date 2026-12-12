"""Manual text snapshots only. No generation, audio, or automatic persistence."""
from __future__ import annotations
import json
from typing import Literal, Optional, Union
from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import text


class ArchiveSource(BaseModel):
    document: str = Field(max_length=1000)
    page: Optional[Union[str, int]] = None


class ArchiveMessage(BaseModel):
    role: Literal['user', 'assistant']
    content: str = Field(min_length=1, max_length=100000)
    sources: list[ArchiveSource] = Field(default_factory=list, max_length=100)
    topic: str = Field(default='', max_length=1000)
    usedGlobalKnowledge: bool = False
    usedImage: bool = False


class ArchiveSnapshot(BaseModel):
    activity: Literal['ask', 'oral_exam']
    title: str = Field(min_length=1, max_length=200)
    subject: str = Field(default='', max_length=10000)
    messages: list[ArchiveMessage] = Field(min_length=1, max_length=1000)

    @model_validator(mode='after')
    def bounded_snapshot(self):
        if not self.title.strip() or not any(m.content.strip() for m in self.messages):
            raise ValueError('Title and conversation must not be blank')
        if len(self.model_dump_json().encode('utf-8')) > 2_000_000:
            raise ValueError('Conversation is too large to archive')
        return self


def archive_router(session_factory, verify_user):
    router = APIRouter(prefix='/projects/{project_id}/chat-archive')

    def owned(db, project_id, user):
        if not db.execute(text('select id from projects where id=:project_id and user_id=:user_id'),
                          {'project_id': str(project_id), 'user_id': user['id']}).first():
            raise HTTPException(404, 'Project not found')

    @router.get('')
    def list_snapshots(project_id: UUID, offset: int = Query(0, ge=0), user=Depends(verify_user)):
        with session_factory() as db:
            owned(db, project_id, user)
            rows = db.execute(text('''select id, activity, title, created_at, updated_at,
                jsonb_array_length(messages) as message_count from chat_archives
                where project_id=:project_id order by updated_at desc, id limit 51 offset :offset'''),
                {'project_id': str(project_id), 'offset': offset}).mappings().all()
            return {'items': [dict(row) for row in rows[:50]], 'has_more': len(rows) > 50}

    @router.get('/{archive_id}')
    def get_snapshot(project_id: UUID, archive_id: UUID, user=Depends(verify_user)):
        with session_factory() as db:
            owned(db, project_id, user)
            row = db.execute(text('select * from chat_archives where id=:id and project_id=:project_id'),
                             {'id': str(archive_id), 'project_id': str(project_id)}).mappings().first()
            if not row:
                raise HTTPException(404, 'Archived conversation not found')
            return dict(row)

    @router.put('/{archive_id}')
    def save_snapshot(project_id: UUID, archive_id: UUID, snapshot: ArchiveSnapshot, user=Depends(verify_user)):
        with session_factory() as db:
            owned(db, project_id, user)
            row = db.execute(text('''insert into chat_archives (id, project_id, activity, title, subject, messages)
                values (:id, :project_id, :activity, :title, :subject, cast(:messages as jsonb))
                on conflict (id) do update set title=excluded.title, subject=excluded.subject,
                    messages=excluded.messages, updated_at=now()
                where chat_archives.project_id=excluded.project_id and chat_archives.activity=excluded.activity
                returning id, updated_at'''), {
                    'id': str(archive_id), 'project_id': str(project_id), 'activity': snapshot.activity,
                    'title': snapshot.title.strip(), 'subject': snapshot.subject,
                    'messages': json.dumps([m.model_dump() for m in snapshot.messages], ensure_ascii=False)
                }).mappings().first()
            if not row:
                raise HTTPException(409, 'Archive identity conflict')
            db.commit()
            return dict(row)

    @router.delete('/{archive_id}')
    def delete_snapshot(project_id: UUID, archive_id: UUID, user=Depends(verify_user)):
        with session_factory() as db:
            owned(db, project_id, user)
            db.execute(text('delete from chat_archives where id=:id and project_id=:project_id'),
                       {'id': str(archive_id), 'project_id': str(project_id)})
            db.commit()
            return {'status': 'deleted'}

    return router
