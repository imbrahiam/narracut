"""Transcribe Spanish clips through the Classbook VPS. Credentials stay there."""

import argparse
import hashlib
import io
import json
import os
import shlex
import subprocess
import tempfile
from pathlib import Path

import soundfile as sf
from scipy.signal import resample_poly

from narracut import digest

PROMPT = (
    "Transcripción literal en español dominicano de una narración de manhwa sin editar. "
    "Incluye cada intento, repetición, sílaba interrumpida, muletilla, comentario y autocorrección tal como se oye. "
    "No resumas ni corrijas la gramática."
)
REMOTE = r"""
import sys,json,secrets,urllib.request,urllib.error,re
from pathlib import Path
env=Path('.env').read_text().splitlines()
key=next(s.partition('=')[2].strip().strip(chr(34)+chr(39)) for s in env if s.startswith('OPENAI_API_KEY='))
config=Path('compose.yaml').read_text()
model=re.search(r'^\s*STT_MODEL:\s*([\w.-]+)',config,re.M).group(1)
if sys.argv[1]=='config':
 print(model)
 sys.exit()
if model!=sys.argv[1]:sys.exit('STT model changed')
boundary=secrets.token_hex(24)
data=bytearray()
for field,value in dict(model=model,language='es',prompt=sys.argv[2],response_format='json').items():
 data.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"\r\n\r\n{value}\r\n'.encode())
data.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="clip.flac"\r\nContent-Type: audio/flac\r\n\r\n'.encode())
data.extend(sys.stdin.buffer.read())
data.extend(f'\r\n--{boundary}--\r\n'.encode())
req=urllib.request.Request('https://api.openai.com/v1/audio/transcriptions',data=bytes(data),headers={'Authorization':'Bearer '+key,'Content-Type':'multipart/form-data; boundary='+boundary})
try:
 with urllib.request.urlopen(req,timeout=140) as r: obj=json.load(r)
except urllib.error.HTTPError as e:
 err=json.loads(e.read()).get('error',{})
 sys.exit('API error %s: %s %s'%(e.code,err.get('code'),err.get('param')))
print(json.dumps({k:obj[k] for k in ['text','usage','words','segments'] if k in obj}))
"""


def remote(mode, audio=b""):
    cmd = (
        "cd ~/dev/personal/classbook && python3 -c "
        + shlex.quote(REMOTE)
        + " "
        + shlex.quote(mode)
        + " "
        + shlex.quote(PROMPT)
    )
    p = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "cloud", cmd],
        check=False,
        input=audio,
        capture_output=True,
        timeout=165,
    )
    if p.returncode:
        raise RuntimeError(p.stderr.decode()[-250:])
    return p.stdout.decode().strip()


def encode(f, a, b):
    f.seek(a)
    x = f.read(b - a, always_2d=True)
    buf = io.BytesIO()
    sf.write(
        buf,
        resample_poly(x[:, 0], 16000, f.samplerate),
        16000,
        format="FLAC",
        subtype="PCM_16",
    )
    return buf.getvalue()


def run(job, indices):
    state = json.loads((job / "review.json").read_text(encoding="utf-8"))
    source = Path(state["source"])
    if digest(source) != state["sha256"]:
        raise ValueError("Source changed")
    model = remote("config")
    version = hashlib.sha256((model + PROMPT + "flac16-v1").encode()).hexdigest()[:16]
    directory = job / "api" / state["sha256"] / version
    directory.mkdir(parents=True, exist_ok=True)
    with sf.SoundFile(source) as f:
        for i in indices:
            if not 0 <= i < len(state["chunks"]):
                raise IndexError(i)
            dest = directory / f"{i:04}.json"
            if not dest.exists():
                c = state["chunks"][i]
                a = max(0, c["start"] - 5 * f.samplerate)
                b = min(f.frames, c["end"] + 5 * f.samplerate)
                audio = encode(f, a, b)
                result = json.loads(remote(model, audio))
                if not result.get("text", "").strip():
                    raise ValueError(f"Empty transcript: {i}")
                result.update(
                    model=model,
                    start=a / f.samplerate,
                    end=b / f.samplerate,
                    block=i,
                    source_sha256=state["sha256"],
                    audio_sha256=hashlib.sha256(audio).hexdigest(),
                )
                with tempfile.NamedTemporaryFile(
                    mode="w", dir=directory, delete=False, encoding="utf-8"
                ) as tmp:
                    json.dump(result, tmp, indent=2, ensure_ascii=False)
                os.replace(tmp.name, dest)
            print(i, model, dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", type=Path)
    p.add_argument("blocks", type=int, nargs="+")
    args = p.parse_args()
    run(args.job, args.blocks)
