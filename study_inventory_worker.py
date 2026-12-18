"""Run explicitly: DOUNO_STUDY_INVENTORY=1 python -m study_inventory_worker.

Use a separate worker process, not the web server. Disabled unless opted in.
"""
import asyncio
import os
import uuid
import study_inventory as inv

async def run():
    if not inv.enabled():raise SystemExit('Inventory disabled. Set DOUNO_STUDY_INVENTORY=1 explicitly to run this worker.')
    import main
    from study_inventory_adapter import generator
    from study_inventory_runtime import background_once
    generate=main.cost.operation("study_inventory")(generator(main.SessionLocal,main.client,main.quiz_generation_dependencies))
    owner=str(uuid.uuid4())
    while True:
        try:
            worked=await background_once(main.SessionLocal,main.resolve_learning_scope,generate,owner)
        except Exception as error:
            print('STUDY_INVENTORY_WORKER_ERROR',type(error).__name__);worked=False
        await asyncio.sleep(1 if worked else 5)

if __name__=='__main__':asyncio.run(run())
