"""Exercise HTTP routes and range delivery from a restored job without model weights."""
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    secret = 'fixture-only-key'
    (root/'key').write_text(secret+'\n')
    job = 'video_123_1'
    content = bytes(range(256)) * 1683
    (root/(job+'.mp4')).write_bytes(content)
    (root/(job+'.json')).write_text(json.dumps(dict(id=job, model='minimax-h3',
        seed=3, frames=124, size='832x480', created_at=123, status='completed')))
    with socket.socket() as port:
        port.bind(('127.0.0.1', 0))
        number = port.getsockname()[1]
    cmd = [str(Path(sys.argv[1]).resolve()), '--model', str(root/'missing'), '--output', tmp,
           '--api-key-file', str(root/'key'), '--port', str(number)]
    proc = subprocess.Popen(cmd, cwd=tmp, env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    def request(path, status=200, auth=True, **headers):
        conn = http.client.HTTPConnection('127.0.0.1', number, timeout=4)
        try:
            if auth:
                headers['Authorization'] = 'Bearer '+secret
            conn.request('GET', path, headers=headers)
            res = conn.getresponse()
            assert status == res.status, (path, res.status)
            return res.read()
        finally:
            conn.close()
    try:
        for _ in range(150):
            assert proc.poll() is None
            try:
                request('/demo', auth=False)
                break
            except OSError:
                time.sleep(.1)
        spec = json.loads(request('/openapi.json'))
        assert '/v1/plugin' in spec['paths']
        request('/v1/plugin', 401, False)
        manifest = json.loads(request('/v1/plugin'))
        assert manifest == dict(schema=1,engine='fasth3',capabilities=['video.generate','video.animate'])
        url = '/v1/videos/'+job+'/content'
        request(url, 401, False)
        assert request(url) == content
        assert request(url, 206, Range='bytes=120000-310005') == content[120000:310006]
        request('/v1/videos/video_999_1/content', 404)
    finally:
        proc.terminate()
        proc.wait(timeout=6)
    (root/'key').write_text('\n')
    assert subprocess.run(cmd, timeout=5).returncode != 0
