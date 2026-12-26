"""Run sequential, fixed-seed, authenticated /v1/videos tests. Python is not used in inference."""
from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
from statistics import median
import subprocess
import tempfile
import time
import urllib.request

PROMPT = ('A tiny folded yellow paper sailboat drifting across a quiet forest pond. '
          'A steady low camera tracks the boat as ripples expand on the surface. '
          'Morning light flickers through green leaves. Only water sounds and distant birds.')


def probe(path):
    streams = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-show_entries',
        'stream=codec_name,codec_type,width,height,nb_frames,r_frame_rate,channels,duration',
        '-of', 'json', str(path)]))['streams']
    v, = [s for s in streams if s['codec_type'] == 'video']
    a, = [s for s in streams if s['codec_type'] == 'audio']
    assert v['codec_name'] == 'h264' and v['r_frame_rate'] == '24/1'
    assert a['codec_name'] == 'aac' and a['channels'] == 2
    def digest(stream, codec):
        output = subprocess.check_output(['ffmpeg', '-v', 'error', '-xerror', '-nostdin',
                '-i', str(path), '-map', '0:'+stream+':0', '-c:'+stream, codec, '-f', 'hash', '-hash', 'sha256', '-'])
        return output.decode().strip().split('=')[-1]
    return dict(width=v['width'], height=v['height'], frames=int(v['nb_frames']),
                duration=float(v['duration']), audio_seconds=float(a['duration']),
                video_sha256=digest('v', 'rawvideo'), audio_sha256=digest('a', 'pcm_s16le'))


def benchmark(binary, model, output, gpu, runs, old, size, reference, keyframe):
    output.mkdir(mode=0o700, parents=True)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    secret = secrets.token_hex(32)
    endpoint = 'http://127.0.0.1:'+str(port)
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def request(path, data=None, mime='application/json'):
        if isinstance(data,dict):
            data = json.dumps(data).encode()
        req = urllib.request.Request(endpoint+path, data, {'Content-Type':mime, 'Authorization':'Bearer '+secret})
        with client.open(req, timeout=120) as r:
            return r.read() if path.endswith('/content') else json.load(r)

    with tempfile.TemporaryDirectory() as tmp, (output/'server.log').open('w') as log:
        keyfile = Path(tmp)/'key'
        keyfile.write_text(secret)
        auth = ['--api-key',secret] if old else ['--api-key-file',str(keyfile)]
        args = [str(binary.resolve()), '--model', str(model.absolute()), '--devices', '0',
                '--host','127.0.0.1','--port',str(port),'--output',str(output/'jobs'), *auth]
        proc = subprocess.Popen(args, stdout=log, stderr=log, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))
        try:
            for _ in range(1200):
                if proc.poll() is not None: raise RuntimeError('Server stopped. Check server.log')
                try:
                    health = request('/health')
                except OSError:
                    time.sleep(.5)
                    continue
                if health['status']=='ready': break
                time.sleep(.5)
            else: raise TimeoutError('server startup')
            print(health, flush=True)
            assert health['precision']=='bf16' and health['vae_precision']=='fp16'
            assert health['dit_precision']=='bf16' and health['default_inference_steps']==6
            if not old: assert request('/v1/plugin')['engine']=='fasth3'
            (output/'health.json').write_text(json.dumps(health,indent=2))
            rows=[]
            for i in range(runs+1+int(bool(keyframe))):
                animate = i>runs
                key = 'animate' if animate else 'text-'+str(i)
                values = dict(prompt=PROMPT, size=size, frames=124, seed=47+i)
                body,mime = values,'application/json'
                if animate:
                    values['prompt'] = ('A slow camera push toward the ceramic teapot. Wisps of white steam drift from '
                                        'its spout. Keep the bamboo handle and the wooden tabletop still. Soft room tone.')
                    mime = 'multipart/form-data; boundary=FastH3Bench'
                    body = b''.join((f'--FastH3Bench\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n').encode() for k,v in values.items())
                    body += (b'--FastH3Bench\r\nContent-Disposition: form-data; name="first_frame"; filename="reference.png"\r\n'
                             b'Content-Type: image/png\r\n\r\n'+keyframe.read_bytes()+b'\r\n--FastH3Bench--\r\n')
                start=time.monotonic()
                job=request('/v1/videos',body,mime)
                route='/v1/videos/'+job['id']
                stages={}
                while job['status'] in ['queued','in_progress']:
                    t=time.monotonic()-start
                    if t>2000: raise TimeoutError('job deadline')
                    if job['stage'] not in stages:
                        stages[job['stage']]=round(t,3)
                        print(key, job['stage'], round(t,2), flush=True)
                    time.sleep(.05)
                    job=request(route)
                if job['status']!='completed': raise RuntimeError(job['error'])
                mp4=request(route+'/content')
                elapsed=time.monotonic()-start
                filename=output/(key+'.mp4')
                filename.write_bytes(mp4)
                result=dict(key=key,seconds=round(elapsed,4),stages=stages,seed=job['seed'],mode=job['mode'],
                            sha256=hashlib.sha256(mp4).hexdigest(),bytes=len(mp4),**probe(filename))
                assert result['seed']==values['seed'] and job['num_inference_steps']==6
                assert result['mode']==('first_frame' if animate else 't2va')
                assert result['frames']==124 and str(result['width'])+'x'+str(result['height'])==size
                if reference:
                    ref = next(x for x in map(json.loads,(reference/'results.jsonl').read_text().splitlines()) if x['key']==key)
                    for k in ['seed','mode','width','height','frames']: assert result[k]==ref[k]
                    for k in ['sha256','video_sha256','audio_sha256']:result[k+'_equal']=result[k]==ref[k]
                rows.append(result)
                print(key,result['seconds'], result['sha256'],flush=True)
                with (output/'results.jsonl').open('a') as f: print(json.dumps(result),file=f)
            print('Warm text median:',median(r['seconds'] for r in rows[1:runs+1]))
        finally:
            proc.terminate()
            try: proc.wait(8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('binary',type=Path)
    p.add_argument('model',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--gpu',default=0,type=int)
    p.add_argument('--runs',default=3,type=int)
    p.add_argument('--old',action='store_true')
    p.add_argument('--size',default='832x480')
    p.add_argument('--reference',type=Path)
    p.add_argument('--keyframe',type=Path)
    benchmark(**vars(p.parse_args()))
