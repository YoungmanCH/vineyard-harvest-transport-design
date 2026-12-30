// Runs the simulator of this repository in the browser (Pyodide). The inputs stay in the browser.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";

const ready = (async () => {
  const { loadPyodide } = await import(PYODIDE + "pyodide.mjs");
  const get = async (f) => {
    const r = await fetch(new URL("../" + f, self.location), { cache: "no-cache" });
    if (!r.ok) throw new Error(f + ": " + r.status);
    return r;
  };
  const list = await (await get("web/sim_files.json")).json();
  const texts = Promise.all(list.files.map(async (f) => [f, await (await get(f)).text()]));
  const py = await loadPyodide({ indexURL: PYODIDE });
  await py.loadPackage(list.packages, { messageCallback: () => {} });
  for (const [name, text] of await texts) {
    const dir = name.split("/").slice(0, -1).join("/");
    if (dir) py.FS.mkdirTree("/home/pyodide/" + dir);
    py.FS.writeFile("/home/pyodide/" + name, text);
  }
  py.runPython("import sys; sys.path[:0] = ['web', 'model']; import simulate, run_final_a, pick6");
  postMessage({ type: "ready" });
  return py;
})();

ready.catch((e) => postMessage({ type: "error", text: String(e) }));

onmessage = async ({ data }) => {
  const py = await ready;
  try {
    const say = (share, hours) => postMessage({ type: "progress", id: data.id, side: data.side, share, hours });
    const out = py.globals.get("simulate").main(JSON.stringify(data.q), say);
    postMessage({ type: "done", id: data.id, side: data.side, out: JSON.parse(out) });
  } catch (e) {
    postMessage({ type: "error", id: data.id, side: data.side, text: String(e) });
  }
};
