// Checks the WebAssembly build: `make wasm && node webassembly/test.mjs`.
// Trains a tiny supervised model, predicts, saves, reloads and predicts again.
import FastTextModule from "./fasttext_wasm.js";

const M = await FastTextModule();
const lines = [];
for (let i = 0; i < 400; i++) {
  lines.push(i % 2 ? "__label__deu das ist ein kleiner test und noch mehr text"
                   : "__label__eng this is a small test and some more text");
}
M.FS.writeFile("/train.txt", lines.join("\n") + "\n");

const a = new M.Args();
Object.assign(a, { input: "/train.txt", output: "/model", thread: 1, epoch: 5, lr: 0.5, minCount: 1,
                   dim: 10, minn: 2, maxn: 4, bucket: 10000, verbose: 0 });
a.model = M.ModelName.supervised;
a.loss = M.LossName.softmax;

const top = (ft, text) => {
  const p = ft.predict(text, 2, 0.0);
  const r = [];
  for (let i = 0; i < p.size(); i++) r.push(p.get(i));
  p.delete();
  return r;
};

const ft = new M.FastText();
ft.train(a, () => {});
const before = top(ft, "das ist ein test");
ft.saveModel("/model.bin");

const ft2 = new M.FastText();
ft2.loadModel("/model.bin");
const after = top(ft2, "das ist ein test");

const ok = before[0][1] === "__label__deu" && before[0][0] > 0.9 &&
           JSON.stringify(before) === JSON.stringify(after) &&
           top(ft2, "this is a test")[0][1] === "__label__eng";
console.log(ok ? "webassembly test passed" : "webassembly test FAILED", JSON.stringify(before));
process.exit(ok ? 0 : 1);
