"""Pack the offline studio and the repository sample into studio/index.html."""
import base64
from pathlib import Path

studio = Path(__file__).resolve().parent
root = studio.parent
html = (studio / 'studio.html.in').read_text(encoding='utf8')
for key, file in [('STYLE','style.css'), ('MODEL','model.js'), ('MAIN','studio.js')]:
    html = html.replace('/* ' + key + ' */', (studio / file).read_text(encoding='utf8'))
demo = (root / '8.wav').read_bytes()
html = html.replace('__SAMPLE__', base64.b64encode(demo).decode('ascii'))
output = studio / 'index.html'
output.write_bytes(html.encode('utf8'))
print(output)
