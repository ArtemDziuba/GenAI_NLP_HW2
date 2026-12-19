"""Run the saved GEC LoRA with Ollama's bundled CUDA llama-server."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


PROJECT = Path(__file__).resolve().parent
SERVER_URL = 'http://127.0.0.1:8081'
_server = None


def export_adapter(adapter_dir, base_config, log_dir=None, timeout=None,
                   architecture='Qwen3_5TextModel'):
    """Convert only LoRA tensors, retaining their FP32 precision."""
    adapter_dir = Path(adapter_dir).resolve()
    artifact_dir = PROJECT if log_dir is None else Path(log_dir).resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    config_dir = (PROJECT / 'tools' / 'qwen35-text-config' if log_dir is None
                  else artifact_dir / 'export_config')
    config_dir.mkdir(parents=True, exist_ok=True)
    config = dict(base_config.get('text_config', base_config))
    # Export the decoder adapter with its matching converter architecture.
    # Qwen's text-only default also disables unneeded MTP-head discovery.
    config['architectures'] = [architecture]
    config.pop('quantization_config', None)
    (config_dir / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    output = adapter_dir / 'adapter-f32.gguf'
    partial = output.with_name('adapter-f32.partial.gguf')
    converter = PROJECT / 'tools' / 'llama.cpp' / 'convert_lora_to_gguf.py'
    log_path = artifact_dir / 'adapter_export.log'
    with log_path.open('w', encoding='utf-8') as log:
        result = subprocess.run(
            [sys.executable, str(converter), '--base', str(config_dir),
             '--outfile', str(partial), '--outtype', 'f32', str(adapter_dir)],
            cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
            timeout=timeout,
        )
    if result.returncode:
        detail = log_path.read_text(encoding='utf-8', errors='replace')[-2500:]
        raise RuntimeError(f'Adapter export failed. See {log_path}\n{detail}')
    partial.replace(output)
    print(f'Exported adapter only: {output}', flush=True)
    return output


def api(endpoint, payload=None, timeout=600):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode('utf-8')
    request = Request(SERVER_URL + endpoint, data=data, headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def stop_server():
    global _server
    if _server is not None and _server.poll() is None:
        _server.terminate()
        _server.wait(timeout=15)
    _server = None


def start_server(gguf_path, adapter_path, context_length=8192, log_path=None, startup_timeout=180):
    """Start a local CUDA server with a separate base and trained LoRA."""
    global _server
    stop_server()
    runtime = Path(os.environ['LOCALAPPDATA']) / 'Programs' / 'Ollama' / 'lib' / 'ollama'
    cuda_dir = runtime / 'cuda_v13'
    env = os.environ.copy()
    env['GGML_BACKEND_PATH'] = str(cuda_dir / 'ggml-cuda.dll')
    env['PATH'] = str(cuda_dir) + os.pathsep + str(runtime) + os.pathsep + env.get('PATH', '')
    log_path = PROJECT / 'native_gec_server.log' if log_path is None else Path(log_path).resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(runtime / 'llama-server.exe'),
        '--model', str(Path(gguf_path).resolve()),
        '--lora', str(Path(adapter_path).resolve()),
        '--host', '127.0.0.1', '--port', '8081',
        '--n-gpu-layers', 'all', '--device', 'CUDA0',
        '--ctx-size', str(context_length), '--parallel', '1',
        '--batch-size', '512', '--ubatch-size', '128',
        '--cache-ram', '256',
        '--flash-attn', 'on', '--reasoning', 'off', '--no-webui',
    ]
    with log_path.open('w', encoding='utf-8') as log:
        _server = subprocess.Popen(
            command, cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    print(f'Starting CUDA inference with the trained adapter. Log: {log_path}', flush=True)
    deadline = time.monotonic() + startup_timeout
    while time.monotonic() < deadline:
        if _server.poll() is not None:
            tail = log_path.read_text(encoding='utf-8', errors='replace')[-5000:]
            raise RuntimeError(f'Native server exited with code {_server.returncode}.\n{tail}')
        try:
            health = api('/health', timeout=max(0.1, min(2, deadline - time.monotonic())))
            if health.get('status') == 'ok':
                adapters = api('/lora-adapters')
                expected = Path(adapter_path).resolve()
                active = [item for item in adapters if item.get('scale', 0) != 0
                          and Path(item['path']).resolve() == expected]
                if not active:
                    raise RuntimeError('The requested trained adapter is not active on the server.')
                print('CUDA server ready; trained LoRA is active.', flush=True)
                return _server
        except (URLError, HTTPError, TimeoutError):
            time.sleep(1)
    stop_server()
    raise RuntimeError(f'Server startup timed out. See {log_path}')


def predict(token_ids, max_new_tokens=3072, stream_output=False, verbose=True, timeout=600):
    """Use the exact tokenized training prompt with the native /completion API."""
    payload = {
        'prompt': list(token_ids), 'n_predict': max_new_tokens,
        'temperature': 0, 'seed': 42, 'repeat_penalty': 1.0,
        'cache_prompt': True, 'stream': stream_output,
    }
    started = time.perf_counter()
    if stream_output:
        request = Request(SERVER_URL + '/completion', data=json.dumps(payload).encode('utf-8'),
                          headers={'Content-Type': 'application/json'})
        pieces = []
        with urlopen(request, timeout=timeout) as response:
            for line in response:
                if not line.startswith(b'data: '):
                    continue
                event = json.loads(line[6:])
                piece = event.get('content', '')
                pieces.append(piece)
                print(piece, end='', flush=True)
                if event.get('stop'):
                    result = event
        result['content'] = ''.join(pieces)
        print()
    else:
        result = api('/completion', payload, timeout=timeout)
    if result.get('truncated') or result.get('stopped_limit') or result.get('stop_type') == 'limit':
        raise RuntimeError('Generation reached its context or output limit; increase the relevant budget.')
    elapsed = time.perf_counter() - started
    timings = result.get('timings', {})
    count = result.get('tokens_predicted', timings.get('predicted_n', 0))
    rate = timings.get('predicted_per_second', count / max(elapsed, 0.001))
    if verbose:
        print(f'{count} output tokens | {elapsed:.1f}s total | {rate:.1f} decode tokens/s', flush=True)
    return result['content'].strip()
