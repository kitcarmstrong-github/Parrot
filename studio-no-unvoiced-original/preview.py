"""Local development preview and opt-in synthetic audio source for the recording test."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

APP = Path(__file__).with_name("index.html")

# In this test page only, loop the supplied example through a Web Audio stream.
TEST = """
async function mockStream() {
  const dest=ac.createMediaStreamDestination();
  const input=ac.createBufferSource();
  input.buffer=bufferFor(clip.human);
  input.loop=true;
  input.connect(dest);input.start(ac.currentTime+.12);
  setTimeout(()=>input.stop(),32000);
  return dest.stream;
}
function download(blob,ext) {
  const report=document.createElement('p');
  document.querySelector('main').prepend(report);
  report.style.gridColumn='1/-1';
  report.textContent=ext+' '+blob.size+' bytes';
  if(ext==='mp4'||ext==='webm'){
    const v=document.createElement('video');
    v.onloadeddata=()=>{report.textContent+=' decoded '+v.videoWidth+'x'+v.videoHeight;};
    v.onerror=()=>{report.textContent+=' failed';};
    v.controls=true;v.width=380;
    v.src=URL.createObjectURL(blob);
    report.after(v);
    blob.arrayBuffer().then(b=>decoder.decodeAudioData(b)).then(sound=>{
      const a=sound.getChannelData(0);
      report.textContent+=' audio '+sound.duration.toFixed(2)+' s, peak '+a.reduce((m,x)=>Math.max(m,Math.abs(x)),0).toFixed(2);
    }).catch(()=>{report.textContent+=' audio decoding unavailable';});
  }
}
"""

class Preview(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/", "/test"):
            self.send_error(404)
            return
        html = APP.read_text(encoding='utf8')
        if self.path == '/test':
            html = html.replace("navigator.mediaDevices.getUserMedia(","mockStream(")
            html = html.replace("if(!navigator.mediaDevices?.getUserMedia)", "if(false)")
            html = html.replace("function download(blob,ext)", "function unusedDownload(blob,ext)")
            html = html.replace("basePlot();draw(0);sample(false);", TEST+"\nbasePlot();draw(0);sample(false);")
            html = html.replace("Audio stays on this device", "Synthetic input • No microphone")
            html = html.replace("if(autoplay &&", "if(false && autoplay &&")
        body = html.encode('utf8')
        self.send_response(200)
        self.send_header("Content-Type","text/html;charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

if __name__ == "__main__":
    HTTPServer(("127.0.0.1", 8934),Preview).serve_forever()
