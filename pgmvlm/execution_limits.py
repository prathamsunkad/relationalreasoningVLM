"""Execution limits that do not change the scientific plan or LR horizon."""
from __future__ import annotations


def effective_update_limit(total, max_updates=None):
    if type(total) is not int or total < 1:
        raise ValueError('total must be a positive integer')
    if max_updates is None:
        return total
    if type(max_updates) is not int or not 1 <= max_updates <= total:
        raise ValueError('max_updates must be a positive integer no greater than total')
    return max_updates


def completion_status(progress, total, limit):
    """A pending/partial validation cannot complete even a capped run."""
    update = progress['update']
    full_pass = update == total and not progress['pending_validation']
    capped = update >= limit and limit < total and not progress['pending_validation']
    plateau = bool(progress.get('early_stopped')) and not progress['pending_validation']
    reason = ('validation_plateau' if plateau else 'one_epoch' if full_pass
              else 'update_cap' if capped else 'allocation_boundary')
    return dict(complete=full_pass or capped or plateau, full_pass_complete=full_pass,
                update_cap_reached=capped, stop_reason=reason)
