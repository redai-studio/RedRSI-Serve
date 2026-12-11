"""Reject incomplete measurements before they can define a baseline or a win."""
import math


def require_complete_measurement(result, label='measurement'):
    if not {'latency_ms','output_tok_s','error_rate'} <= result.keys():
        raise ValueError(f'{label}: missing required performance evidence')
    if result.get('errors',0) or float(result['error_rate']) != 0:
        raise ValueError(f'{label}: request failures cannot define a performance reference')
    for key in ('latency_ms','output_tok_s'):
        value=float(result[key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'{label}: invalid {key}={value}')
    return result
