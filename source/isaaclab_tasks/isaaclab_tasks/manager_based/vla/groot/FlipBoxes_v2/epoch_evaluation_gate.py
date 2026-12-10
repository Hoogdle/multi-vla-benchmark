"""Paired-agent epoch evaluation boundary; success and failure review are explicit."""
import json
from pathlib import Path
import time
def await_evaluation(output,backend,epoch,status):
    path=Path(output)/'epoch_evaluations'/f'epoch_{epoch:02d}.json'
    def deferred():
        policy_path=Path(output)/'evaluation_policy.json'
        if not policy_path.is_file():
            return False
        policy=json.loads(policy_path.read_text())
        if policy.get('backend') != backend:
            raise ValueError('Evaluation scheduling backend mismatch')
        if policy.get('mode') == 'deferred':
            status(stage='training', completed_epochs=epoch, evaluation_status='pending_deferred',
                   evaluation_record=str(path), last_queued_epoch=epoch,
                   evaluation_scheduling='deferred')
            return True
        if policy.get('mode') != 'blocking':
            raise ValueError('Unknown evaluation scheduling mode')
        return False
    if deferred():
        return
    status(stage='awaiting_epoch_evaluation',completed_epochs=epoch,evaluation_record=str(path))
    while True:
        if deferred():
            return
        if path.is_file():
            report=json.loads(path.read_text())
            if report.get('backend')!=backend or report.get('epoch')!=epoch:
                raise ValueError('Epoch evaluation provenance mismatch')
            if report.get('completed') is True:
                if report.get('vlm_provenance_verified') is not True:
                    raise ValueError('Epoch evaluation must verify actual VLM provenance')
                if report.get('prescribed_trials',0)<1 or report.get('completed_trials')!=report['prescribed_trials']:
                    raise ValueError('Every prescribed development trial must have a recorded outcome')
                if report.get('failed_trials',0)>0 and not report.get('failure_review'):
                    raise ValueError('Failed epoch requires a concrete failure-stage review')
                if report.get('continue_training') is True:
                    status(stage='training',evaluation_status='reviewed',last_reviewed_epoch=epoch)
                    return
                status(stage='paused_for_failure_correction',completed_epochs=epoch,evaluation_record=str(path))
        time.sleep(30)
