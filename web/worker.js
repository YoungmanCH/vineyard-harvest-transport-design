// Runs the Python files of this repository in the browser (Pyodide). The inputs stay in the browser.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
const FILES = ["model/model.py", "model/fitted.py", "model/human.py", "model/machine.py", "model/fee.py", "model/validate.py", "pick6.py", "run_final_a.py", "run_validation.py", "web/tool.py"];

const ready = (async () => {
  const { loadPyodide } = await import(PYODIDE + "pyodide.mjs");
  const texts = Promise.all(FILES.map(async (f) => {
    const r = await fetch(new URL("../" + f, self.location), { cache: "no-cache" });
    if (!r.ok) throw new Error(f + ": " + r.status);
    return [f.split("/").pop(), await r.text()];
  }));
  const py = await loadPyodide({ indexURL: PYODIDE });
  await py.loadPackage(["numpy", "pandas"], { messageCallback: () => {} });
  for (const [name, text] of await texts) py.FS.writeFile(name, text);
  py.runPython("import json, tool; tool.stand_ins(); import validate");
  postMessage({ type: "ready" });
  return py;
})();

ready.catch((e) => postMessage({ type: "error", text: String(e) }));

onmessage = async ({ data }) => {
  const py = await ready;
  try {
    py.globals.set("text", JSON.stringify(data.q));
    const out = py.runPython(`json.dumps(tool.${data.what}(json.loads(text)), default=float)`);
    postMessage({ type: data.what, id: data.id, out: JSON.parse(out) });
  } catch (e) {
    postMessage({ type: "error", id: data.id, text: String(e) });
  }
};
