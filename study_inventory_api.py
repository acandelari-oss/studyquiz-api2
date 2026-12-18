"""Backend-only inventory settings and compact status. Disabled by default."""
from fastapi import APIRouter, Depends, HTTPException, Body
import study_inventory as inv


def inventory_router(sessions, verify_user):
    router=APIRouter()
    @router.get('/projects/{project_id}/study-inventory')
    def status(project_id:str,user=Depends(verify_user)):
        if not inv.enabled():return {'enabled':False}
        with sessions() as db:
            inv.owned(db,project_id,user['id'])
            prefs=inv.execute(db,'SELECT quiz_difficulty,quiz_style,quiz_language,flashcard_language FROM study_material_preferences WHERE project_id=:p AND user_id=:u',p=project_id,u=user['id']).mappings().first()
            pools=inv.execute(db,'''SELECT p.id,p.activity,p.target_count,p.readiness_notified_at,
                (SELECT count(*) FROM study_inventory_items i WHERE i.pool_id=p.id AND i.state='available') AS available,
                (SELECT j.status FROM study_generation_jobs j WHERE j.pool_id=p.id AND j.kind IN ('initial','refill') ORDER BY j.created_at DESC LIMIT 1) AS status
                FROM study_inventory_pools p WHERE project_id=:p AND user_id=:u AND auto_refill_enabled''',p=project_id,u=user['id']).mappings().all()
            notices=inv.execute(db,'''SELECT n.id,n.activity FROM study_material_notifications n
                WHERE n.project_id=:p AND n.user_id=:u AND n.read_at IS NULL
                AND NOT EXISTS (SELECT 1 FROM study_material_notifications seen
                    WHERE seen.project_id=:p AND seen.user_id=:u AND seen.read_at IS NOT NULL)
                ORDER BY n.created_at,n.id LIMIT 1''',p=project_id,u=user['id']).mappings().all()
            return {'enabled':True,'preferences':dict(prefs) if prefs else None,'pools':[dict(p) for p in pools], 'notifications':[dict(n) for n in notices]}
    @router.put('/projects/{project_id}/study-material-preferences')
    def save(project_id:str,values:dict=Body(...),user=Depends(verify_user)):
        if not inv.enabled():raise HTTPException(404,'Study inventory not enabled')
        with sessions() as db:
            inv.owned(db,project_id,user['id'])
            if not inv.execute(db,"SELECT 1 FROM projects WHERE id=:p AND study_mode='learning'",p=project_id).first():
                raise HTTPException(409,'Enter Study Mode first')
            inv.preferences(db,project_id,user['id'],values);db.commit()
        return {'saved':True}
    @router.patch('/projects/{project_id}/study-inventory/notifications/{notification_id}')
    def read_notification(project_id:str,notification_id:str,user=Depends(verify_user)):
        if not inv.enabled():raise HTTPException(404,'Study inventory not enabled')
        with sessions() as db:
            inv.owned(db,project_id,user['id'])
            inv.execute(db,'UPDATE study_material_notifications SET read_at=now() WHERE project_id=:p AND user_id=:u AND EXISTS (SELECT 1 FROM study_material_notifications chosen WHERE chosen.id=CAST(:id AS uuid) AND chosen.project_id=:p AND chosen.user_id=:u)',id=notification_id,p=project_id,u=user['id']);db.commit()
        return {'read':True}
    return router
