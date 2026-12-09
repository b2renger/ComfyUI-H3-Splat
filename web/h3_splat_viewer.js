import { app } from "../../scripts/app.js";

app.registerExtension({
  name: "H3Splat.InteractiveViewer",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "H3PreviewGaussianSplat") return;

    const origCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = origCreated ? origCreated.apply(this, arguments) : undefined;

      const wrap = document.createElement("div");
      wrap.style.width = "100%";
      wrap.style.height = "100%";
      wrap.style.minHeight = "380px";
      wrap.style.borderRadius = "8px";
      wrap.style.overflow = "hidden";
      wrap.style.border = "1px solid rgba(255,255,255,0.14)";
      wrap.style.background = "#969696";

      const iframe = document.createElement("iframe");
      iframe.src = "/h3splat/viewer?embed=1";
      iframe.style.width = "100%";
      iframe.style.height = "100%";
      iframe.style.border = "0";
      iframe.style.display = "block";
      wrap.appendChild(iframe);

      // Keep wheel & drag events inside the 3D viewer instead of zooming/panning the graph
      wrap.addEventListener("wheel", (e) => e.stopPropagation(), { passive: false });
      wrap.addEventListener("pointerdown", (e) => e.stopPropagation());

      const widget = this.addDOMWidget("splat_viewer", "preview", wrap, {
        serialize: false,
        hideOnZoom: false,
      });
      widget.computeSize = (width) => [Math.max(width || 420, 420), 440];
      this._splatIframe = iframe;
      this.setSize([460, 520]);
      return r;
    };

    const origExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      if (origExecuted) origExecuted.apply(this, arguments);
      const file = message?.ply_file?.[0];
      if (file && this._splatIframe) {
        const url = `/h3splat/viewer?embed=1&file=${encodeURIComponent(file)}&t=${Date.now()}`;
        this._splatIframe.src = url;
      }
    };
  },
});
