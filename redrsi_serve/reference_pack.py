"""Content-addressed numerical screening reference and exact workload replay.

This fixes comparison inputs/tolerances; it does not certify end-task quality.
Weight identity below is a file-manifest check, explicitly not a full weight hash.
"""
import base64
import hashlib
import json
import pathlib


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def model_identity(model_path):
    root = pathlib.Path(model_path)
    manifests = {}
    for p in sorted(root.glob('*.json')):
        if p.name in ('config.json', 'tokenizer_config.json', 'preprocessor_config.json') or p.name.endswith('.index.json'):
            manifests[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    weights = [(p.name, p.stat().st_size) for p in sorted(root.glob('*.safetensors'))]
    return {'metadata_sha256': manifests, 'weight_file_sizes': weights,
            'scope': 'metadata hashes and weight file sizes; full weight bytes not hashed'}


def save_pack(engine, path):
    payload = {
        'schema': 1, 'scope': 'fixed-input numerical screening; end-task quality unqualified',
        'model_identity': model_identity(engine.model_path),
        'reference_engine_commit': engine.current_git_head(),
        'workload': {'requests': engine.speed_requests, 'concurrency': engine.speed_concurrency,
                     'input_len': engine.speed_input_len, 'output_len': engine.speed_output_len},
        'golden_acc_inputs': engine.golden_acc_inputs, 'golden_acc_tokens': engine.golden_acc_tokens,
        'golden_first_lps': engine.golden_first_lps, 'golden_tf_lps': engine.golden_tf_lps,
        'golden_acc_bytes_b64': base64.b64encode(engine.golden_acc_bytes).decode(),
        'tolerances': [engine.tol_mean_p_diff, engine.tol_p95_p_diff, engine.tol_w_kl],
        'golden_speed_inputs': engine.golden_speed_inputs, 'golden_probe_inputs': engine.golden_probe_inputs,
    }
    if getattr(engine, 'agent_session_golden_turn2_ref', ''):
        payload['agent_session_golden_turn2_ref'] = engine.agent_session_golden_turn2_ref
    document = {'sha256': digest(payload), 'payload': payload}
    pathlib.Path(path).write_text(json.dumps(document, ensure_ascii=False))
    return document['sha256']


def load_pack(engine, path, *, expected_sha256=None):
    document = json.loads(pathlib.Path(path).read_text())
    data = document['payload']
    if document['sha256'] != digest(data) or data.get('schema') != 1:
        raise ValueError('Reference pack integrity/schema mismatch')
    if expected_sha256 is not None and document['sha256'] != expected_sha256:
        raise ValueError('Reference pack differs from the frozen search protocol')
    if digest(data['model_identity']) != digest(model_identity(engine.model_path)):
        raise ValueError('Reference pack belongs to different model metadata/weight manifest')
    contract = {'requests': engine.speed_requests, 'concurrency': engine.speed_concurrency,
                'input_len': engine.speed_input_len, 'output_len': engine.speed_output_len}
    if data['workload'] != contract:
        raise ValueError('Reference pack workload differs; start a separately identified protocol')
    inputs, tokens = data['golden_acc_inputs'], data['golden_acc_tokens']
    if not inputs or len(inputs) != len(tokens) or any(len(t) != n for (_, n), t in zip(inputs, tokens)):
        raise ValueError('Incomplete numerical reference')
    if len(data['golden_speed_inputs']) != engine.speed_requests:
        raise ValueError('Incomplete benchmark workload')
    for name in ('golden_acc_inputs', 'golden_acc_tokens', 'golden_first_lps', 'golden_tf_lps',
                 'golden_speed_inputs', 'golden_probe_inputs'):
        setattr(engine, name, data[name])
    engine.golden_acc_bytes = base64.b64decode(data['golden_acc_bytes_b64'], validate=True)
    engine.tol_mean_p_diff, engine.tol_p95_p_diff, engine.tol_w_kl = data['tolerances']
    engine.total_prefill_tokens = sum(map(len, engine.golden_speed_inputs))
    if data.get('agent_session_golden_turn2_ref'):
        engine.agent_session_golden_turn2_ref = str(data['agent_session_golden_turn2_ref'])
        if getattr(engine, 'agent_session_suite', None) is not None:
            engine.agent_session_suite.golden_turn2_ref_text = engine.agent_session_golden_turn2_ref
    return document['sha256']
