"""Still frames of the robot's face (tools/robot/face/face.html) at given P, A, D.

Uses face_still.html (the face page with a ?still=1 mode that settles the
springs with blinks and darts held off) and headless Firefox.

  python3 tools/robot/face/render_faces.py OUT_DIR name:v:a:d[:p] ...
  (v, d in [-1, 1]; a in [0, 1], 0.4 neutral; p pain in [0, 1])
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, 'still', 'face_still.html')


def main():
  out, specs = sys.argv[1], sys.argv[2:]
  os.makedirs(out, exist_ok=True)
  for spec in specs:
    parts = spec.split(':')
    name, v, a, d = parts[0], *parts[1:4]
    p = parts[4] if len(parts) > 4 else '0'
    url = (f'file://{PAGE}?view=face&still=1&v={v}&a={a}&d={d}&p={p}'
           '&grid=44')
    prof = tempfile.mkdtemp()
    path = os.path.join(out, f'{name}.png')
    subprocess.run(['firefox', '--headless', '--no-remote', '-profile', prof,
                    '--window-size=480,300', '--screenshot', path, url],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   timeout=120)
    print(path, os.path.exists(path))


if __name__ == '__main__':
  main()
