"""Display the full offline Bokeh explorer inside a notebook with an image fallback."""
import base64
import gzip
from pathlib import Path
from IPython.display import display


def display_explorer(folder):
    folder = Path(folder)
    png = base64.b64encode((folder / "cluster_map.png").read_bytes()).decode("ascii")
    packed = gzip.compress((folder / "article_explorer.html").read_bytes(), compresslevel=5, mtime=0)
    data = base64.b64encode(packed).decode("ascii")
    html = """<section style="position:relative;width:100%;max-width:1120px">
<figure style="margin:0"><img alt="All article summaries projected by assigned category"
 style="width:100%;height:auto" src="data:image/png;base64,PREVIEW">
<figcaption>Saved cluster map. Hover is available in the interactive view or by opening article_explorer.html in a browser.</figcaption></figure>
<iframe title="Interactive news category map" style="visibility:hidden;position:absolute;inset:0;border:0;width:100%;height:700px"></iframe>
<script>
(async function(root) {
  const frame = root.querySelector('iframe');
  const preview = root.querySelector('figure');
  try {
    const bytes = Uint8Array.from(atob('PACKED'), c => c.charCodeAt(0));
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
    const documentHTML = await new Response(stream).text();
    frame.onload = function() {
      let attempts = 0;
      function ready() {
        try {
          const roots = frame.contentWindow.Bokeh?.index?.roots || [];
          if (Object.values(roots).some(view => view.model.type === 'Figure' && view.model.document?.is_idle)) {
            frame.style.position = 'relative';
            frame.style.visibility = 'visible';
            preview.hidden = true;
            return;
          }
        } catch (error) { return; }
        if (++attempts < 200) setTimeout(ready, 150);
      }
      ready();
    };
    frame.srcdoc = documentHTML;
  } catch (error) { console.warn('Using saved cluster map', error); }
})(document.currentScript.parentElement);
</script></section>""".replace("PREVIEW", png).replace("PACKED", data)
    display({"text/html": html, "image/png": png, "text/plain": "News category map. Open article_explorer.html for the interactive standalone view."}, raw=True)
