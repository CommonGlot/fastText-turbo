/**
 * Copyright (c) 2017-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <args.h>
#include <autotune.h>
#include <densematrix.h>
#include <fasttext.h>
#include <trainfeed.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <real.h>
#include <vector.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <thread>

using namespace pybind11::literals;
namespace py = pybind11;

py::str castToPythonString(const std::string& s, const char* onUnicodeError) {
  PyObject* handle = PyUnicode_DecodeUTF8(s.data(), s.length(), onUnicodeError);
  if (!handle) {
    throw py::error_already_set();
  }

  // py::str's constructor from a PyObject assumes the string has been encoded
  // for python 2 and not encoded for python 3 :
  // https://github.com/pybind/pybind11/blob/ccbe68b084806dece5863437a7dc93de20bd9b15/include/pybind11/pytypes.h#L930
#if PY_MAJOR_VERSION < 3
  PyObject* handle_encoded =
      PyUnicode_AsEncodedString(handle, "utf-8", onUnicodeError);
  Py_DECREF(handle);
  handle = handle_encoded;
#endif

  py::str handle_str = py::str(handle);
  Py_DECREF(handle);
  return handle_str;
}

std::vector<std::pair<fasttext::real, py::str>> castToPythonString(
    const std::vector<std::pair<fasttext::real, std::string>>& predictions,
    const char* onUnicodeError) {
  std::vector<std::pair<fasttext::real, py::str>> transformedPredictions;

  for (const auto& prediction : predictions) {
    transformedPredictions.emplace_back(
        prediction.first,
        castToPythonString(prediction.second, onUnicodeError));
  }

  return transformedPredictions;
}

std::pair<std::vector<py::str>, std::vector<py::str>> getLineText(
    fasttext::FastText& m,
    const std::string text,
    const char* onUnicodeError) {
  std::shared_ptr<const fasttext::Dictionary> d = m.getDictionary();
  std::stringstream ioss(text);
  std::string token;
  std::vector<py::str> words;
  std::vector<py::str> labels;
  while (d->readWord(ioss, token)) {
    uint32_t h = d->hash(token);
    int32_t wid = d->getId(token, h);
    fasttext::entry_type type = wid < 0 ? d->getType(token) : d->getType(wid);

    if (type == fasttext::entry_type::word) {
      words.push_back(castToPythonString(token, onUnicodeError));
      // Labels must not be OOV!
    } else if (type == fasttext::entry_type::label && wid >= 0) {
      labels.push_back(castToPythonString(token, onUnicodeError));
    }
    if (token == fasttext::Dictionary::EOS) {
      break;
}
  }
  return std::pair<std::vector<py::str>, std::vector<py::str>>(words, labels);
}

PYBIND11_MODULE(fasttext_pybind, m) {
  py::class_<fasttext::Args>(m, "args")
      .def(py::init<>())
      .def_readwrite("input", &fasttext::Args::input)
      .def_readwrite("output", &fasttext::Args::output)
      .def_readwrite("lr", &fasttext::Args::lr)
      .def_readwrite("lrUpdateRate", &fasttext::Args::lrUpdateRate)
      .def_readwrite("dim", &fasttext::Args::dim)
      .def_readwrite("ws", &fasttext::Args::ws)
      .def_readwrite("epoch", &fasttext::Args::epoch)
      .def_readwrite("minCount", &fasttext::Args::minCount)
      .def_readwrite("minCountLabel", &fasttext::Args::minCountLabel)
      .def_readwrite("neg", &fasttext::Args::neg)
      .def_readwrite("wordNgrams", &fasttext::Args::wordNgrams)
      .def_readwrite("loss", &fasttext::Args::loss)
      .def_readwrite("model", &fasttext::Args::model)
      .def_readwrite("bucket", &fasttext::Args::bucket)
      .def_readwrite("minn", &fasttext::Args::minn)
      .def_readwrite("maxn", &fasttext::Args::maxn)
      .def_readwrite("thread", &fasttext::Args::thread)
      .def_readwrite("t", &fasttext::Args::t)
      .def_readwrite("label", &fasttext::Args::label)
      .def_readwrite("verbose", &fasttext::Args::verbose)
      .def_readwrite("pretrainedVectors", &fasttext::Args::pretrainedVectors)
      .def_readwrite("saveOutput", &fasttext::Args::saveOutput)
      .def_readwrite("seed", &fasttext::Args::seed)
      .def_readwrite("cropProb", &fasttext::Args::cropProb)
      .def_readwrite("cropMin", &fasttext::Args::cropMin)
      .def_readwrite("cropMax", &fasttext::Args::cropMax)
      .def_readwrite("cropUnit", &fasttext::Args::cropUnit)
      .def_readwrite("normProb", &fasttext::Args::normProb)
      .def_readwrite("dictThreads", &fasttext::Args::dictThreads)
      .def("addCrop", &fasttext::Args::addCrop)

      .def_readwrite("qout", &fasttext::Args::qout)
      .def_readwrite("retrain", &fasttext::Args::retrain)
      .def_readwrite("qnorm", &fasttext::Args::qnorm)
      .def_readwrite("cutoff", &fasttext::Args::cutoff)
      .def_readwrite("dsub", &fasttext::Args::dsub)

      .def_readwrite(
          "autotuneValidationFile", &fasttext::Args::autotuneValidationFile)
      .def_readwrite("autotuneMetric", &fasttext::Args::autotuneMetric)
      .def_readwrite(
          "autotunePredictions", &fasttext::Args::autotunePredictions)
      .def_readwrite("autotuneDuration", &fasttext::Args::autotuneDuration)
      .def_readwrite("autotuneModelSize", &fasttext::Args::autotuneModelSize)
      .def("setManual", [](fasttext::Args& m, const std::string& argName) {
        m.setManual(argName);
      });

  py::enum_<fasttext::model_name>(m, "model_name")
      .value("cbow", fasttext::model_name::cbow)
      .value("skipgram", fasttext::model_name::sg)
      .value("supervised", fasttext::model_name::sup)
      .export_values();

  py::enum_<fasttext::loss_name>(m, "loss_name")
      .value("hs", fasttext::loss_name::hs)
      .value("ns", fasttext::loss_name::ns)
      .value("softmax", fasttext::loss_name::softmax)
      .value("ova", fasttext::loss_name::ova)
      .export_values();

  py::enum_<fasttext::metric_name>(m, "metric_name")
      .value("f1score", fasttext::metric_name::f1score)
      .value("f1scoreLabel", fasttext::metric_name::f1scoreLabel)
      .value("precisionAtRecall", fasttext::metric_name::precisionAtRecall)
      .value(
          "precisionAtRecallLabel",
          fasttext::metric_name::precisionAtRecallLabel)
      .value("recallAtPrecision", fasttext::metric_name::recallAtPrecision)
      .value(
          "recallAtPrecisionLabel",
          fasttext::metric_name::recallAtPrecisionLabel)
      .export_values();

  m.def(
      "segmentLines",
      [](py::buffer buf, py::buffer off, int64_t seg, int64_t longer) -> py::object {
        // GPU table of the long lines (gpu_kernels.segments): lines longer than `longer` bytes are cut after a
        // whitespace byte about every seg bytes; rows (line, start, end, partial slot, or -1 for a whole line: one
        // with a literal </s>, or with no whitespace to cut at), combine rows (line, first slot, slots), number of
        // slots. None if no line is longer than `longer`.
        // py::buffer, not py::array_t: array_t copied the batch's text (0.4 ms for 10 MB) on every call
        py::buffer_info bi = buf.request(), oi = off.request();
        if (bi.itemsize != 1 || oi.itemsize != 8 || bi.ndim != 1 || oi.ndim != 1 ||
            bi.strides[0] != 1 || oi.strides[0] != 8) {
          throw std::invalid_argument("segmentLines: contiguous uint8 text and int64 offsets");
        }
        const uint8_t* b = static_cast<const uint8_t*>(bi.ptr);
        const int64_t* o = static_cast<const int64_t*>(oi.ptr);
        const int64_t n = oi.shape[0] - 1;
        // the common case (no long line) with the GIL held: releasing it for a few microseconds lets another
        // driver thread take it, and getting it back can take a switch interval
        bool any = false;
        for (int64_t i = 0; i < n && !any; i++) {
          any = o[i + 1] - o[i] > longer;
        }
        if (!any) {
          return py::none();
        }
        std::vector<int64_t> rows, comb;
        int64_t slots = 0;
        {
          py::gil_scoped_release release;
          static const char eos[] = "</s>";
          auto ws = [](uint8_t c) {
            return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r' || c == 0;
          };
          std::vector<int64_t> cuts;
          for (int64_t i = 0; i < n; i++) {
            const int64_t s = o[i], e = o[i + 1];
            if (e - s <= longer) {
              continue;  // done by the per-line launch
            }
            cuts.clear();
            if (std::search(b + s, b + e, eos, eos + 4) == b + e) {
              int64_t t = s + seg, prev = s;
              while (t < e - seg / 2) {
                const int64_t stop = std::min(e, t + seg / 2);
                int64_t p = t;
                while (p < stop && !ws(b[p])) {
                  p++;
                }
                if (p < stop && p + 1 < e - 1) {
                  cuts.push_back(p + 1);
                  prev = p + 1;
                }
                t = std::max(t + seg / 2, prev + seg);
              }
            }
            if (cuts.empty()) {
              rows.insert(rows.end(), {i, s, e, -1});
              continue;
            }
            comb.insert(comb.end(), {i, slots, (int64_t)cuts.size() + 1});
            int64_t a = s;
            for (int64_t c : cuts) {
              rows.insert(rows.end(), {i, a, c, slots++});
              a = c;
            }
            rows.insert(rows.end(), {i, a, e, slots++});
          }
        }
        py::array_t<int64_t> r({(py::ssize_t)rows.size() / 4, (py::ssize_t)4});
        std::copy(rows.begin(), rows.end(), r.mutable_data());
        py::array_t<int64_t> c({(py::ssize_t)comb.size() / 3, (py::ssize_t)3});
        std::copy(comb.begin(), comb.end(), c.mutable_data());
        return py::make_tuple(r, c, slots);
      });

  m.def(
      "train",
      [](fasttext::FastText& ft, fasttext::Args& a) {
        if (a.hasAutotune()) {
          fasttext::Autotune autotune(std::shared_ptr<fasttext::FastText>(
              &ft, [](fasttext::FastText*) {}));
          autotune.train(a);
        } else {
          ft.train(a);
        }
      },
      py::call_guard<py::gil_scoped_release>());

  // Training examples for fasttext.torch_train, read exactly as train() reads them (see trainfeed.h).
  py::class_<fasttext::TrainFeed>(m, "TrainFeed")
      .def(py::init([](fasttext::FastText& ft, int32_t worker, int32_t workers) {
        return new fasttext::TrainFeed(
            std::make_shared<fasttext::Args>(ft.getArgs()), ft.getDictionary(), worker, workers);
      }))
      .def("next", [](fasttext::TrainFeed& f, int32_t n) {
        std::vector<int32_t> ids, targets;
        std::vector<int64_t> offsets, targetOffsets;
        int64_t tokens;
        {
          py::gil_scoped_release release;
          tokens = f.next(n, ids, offsets, targets, targetOffsets);
        }
        return py::make_tuple(
            py::array_t<int32_t>(ids.size(), ids.data()),
            py::array_t<int64_t>(offsets.size(), offsets.data()),
            py::array_t<int32_t>(targets.size(), targets.data()),
            py::array_t<int64_t>(targetOffsets.size(), targetOffsets.data()),
            tokens);
      });

  py::class_<fasttext::Vector>(m, "Vector", py::buffer_protocol())
      .def(py::init<py::ssize_t>())
      .def_buffer([](fasttext::Vector& m) -> py::buffer_info {
        return py::buffer_info(
            m.data(),
            sizeof(fasttext::real),
            py::format_descriptor<fasttext::real>::format(),
            1,
            {m.size()},
            {sizeof(fasttext::real)});
      });

  py::class_<fasttext::DenseMatrix>(
      m, "DenseMatrix", py::buffer_protocol(), py::module_local())
      .def(py::init<>())
      .def(py::init<py::ssize_t, py::ssize_t>())
      .def_buffer([](fasttext::DenseMatrix& m) -> py::buffer_info {
        return py::buffer_info(
            m.data(),
            sizeof(fasttext::real),
            py::format_descriptor<fasttext::real>::format(),
            2,
            {m.size(0), m.size(1)},
            {sizeof(fasttext::real) * m.size(1),
             sizeof(fasttext::real) * (int64_t)1});
      });

  py::class_<fasttext::Meter>(m, "Meter")
      .def(py::init<bool>())
      .def("scoreVsTrue", &fasttext::Meter::scoreVsTrue)
      .def(
          "precisionRecallCurveLabel",
          (std::vector<std::pair<double, double>>(fasttext::Meter::*)(int32_t)
               const) &
              fasttext::Meter::precisionRecallCurve)
      .def(
          "precisionRecallCurve",
          (std::vector<std::pair<double, double>>(fasttext::Meter::*)() const) &
              fasttext::Meter::precisionRecallCurve)
      .def(
          "precisionAtRecallLabel",
          (double (fasttext::Meter::*)(int32_t, double) const) &
              fasttext::Meter::precisionAtRecall)
      .def(
          "precisionAtRecall",
          (double (fasttext::Meter::*)(double) const) &
              fasttext::Meter::precisionAtRecall)
      .def(
          "recallAtPrecisionLabel",
          (double (fasttext::Meter::*)(int32_t, double) const) &
              fasttext::Meter::recallAtPrecision)
      .def(
          "recallAtPrecision",
          (double (fasttext::Meter::*)(double) const) &
              fasttext::Meter::recallAtPrecision);

  py::class_<fasttext::FastText>(m, "fasttext")
      .def(py::init<>())
      .def("getArgs", &fasttext::FastText::getArgs)
      .def(
          "getInputMatrix",
          [](fasttext::FastText& m) {
            std::shared_ptr<const fasttext::DenseMatrix> mm =
                m.getInputMatrix();
            return mm.get();
          },
          pybind11::return_value_policy::reference)
      .def(
          "getOutputMatrix",
          [](fasttext::FastText& m) {
            std::shared_ptr<const fasttext::DenseMatrix> mm =
                m.getOutputMatrix();
            return mm.get();
          },
          pybind11::return_value_policy::reference)
      .def(
          "setMatrices",
          [](fasttext::FastText& m,
             py::buffer inputMatrixBuffer,
             py::buffer outputMatrixBuffer) {
            py::buffer_info inputMatrixInfo = inputMatrixBuffer.request();
            py::buffer_info outputMatrixInfo = outputMatrixBuffer.request();

            m.setMatrices(
                std::make_shared<fasttext::DenseMatrix>(
                    inputMatrixInfo.shape[0],
                    inputMatrixInfo.shape[1],
                    static_cast<float*>(inputMatrixInfo.ptr)),
                std::make_shared<fasttext::DenseMatrix>(
                    outputMatrixInfo.shape[0],
                    outputMatrixInfo.shape[1],
                    static_cast<float*>(outputMatrixInfo.ptr)));
          })
      .def(
          "prepareTraining",
          [](fasttext::FastText& m, fasttext::Args& a, std::string dictionaryCache) {
            m.prepareTraining(a, dictionaryCache);
          },
          py::arg("args"), py::arg("dictionaryCache") = std::string(),
          py::call_guard<py::gil_scoped_release>())
      .def(
          "hierarchicalSoftmaxTree",
          [](fasttext::FastText& m) {
            auto t = m.hierarchicalSoftmaxTree();
            return py::make_tuple(t.first, t.second);
          })
      .def(
          "trainingTokens",
          // tokens per epoch, as the learning-rate schedule of train() counts them
          [](fasttext::FastText& m) { return m.getDictionary()->ntokens(); })
      .def(
          "loadModel",
          [](fasttext::FastText& m, std::string s) { m.loadModel(s); })
      .def(
          "saveModel",
          [](fasttext::FastText& m, std::string s) { m.saveModel(s); })
      .def(
          "test",
          [](fasttext::FastText& m,
             const std::string& filename,
             int32_t k,
             fasttext::real threshold) {
            std::ifstream ifs(filename);
            if (!ifs.is_open()) {
              throw std::invalid_argument("Test file cannot be opened!");
            }
            fasttext::Meter meter(false);
            m.test(ifs, k, threshold, meter);
            ifs.close();
            return std::tuple<int64_t, double, double>(
                meter.nexamples(), meter.precision(), meter.recall());
          })
      .def(
          "getMeter",
          [](fasttext::FastText& m, const std::string& filename, int32_t k) {
            std::ifstream ifs(filename);
            if (!ifs.is_open()) {
              throw std::invalid_argument("Test file cannot be opened!");
            }
            fasttext::Meter meter(true);
            m.test(ifs, k, 0.0, meter);
            ifs.close();

            return meter;
          })
      .def(
          "getSentenceVector",
          [](fasttext::FastText& m,
             fasttext::Vector& v,
             const std::string text) {
            std::stringstream ioss(text);
            m.getSentenceVector(ioss, v);
          })
      .def(
          "tokenize",
          [](fasttext::FastText& m, const std::string text) {
            std::vector<std::string> text_split;
            std::shared_ptr<const fasttext::Dictionary> d = m.getDictionary();
            std::stringstream ioss(text);
            std::string token;
            while (!ioss.eof()) {
              while (d->readWord(ioss, token)) {
                text_split.push_back(token);
              }
            }
            return text_split;
          })
      .def("getLine", &getLineText)
      .def(
          "getFeaturesBytes",
          // getFeatures for a batch given as one UTF-8 buffer of lines, each ending in '\n': no
          // per-line Python strings to convert. Each thread takes a contiguous block of lines and
          // appends their features to one buffer of its own (no allocation per line, no two threads
          // writing next to each other); the blocks are then copied into the output in parallel.
          [](fasttext::FastText& m, py::bytes data, int32_t threads) {
            std::shared_ptr<const fasttext::Dictionary> d = m.getDictionary();
            char* buf = nullptr;
            Py_ssize_t len = 0;
            PyBytes_AsStringAndSize(data.ptr(), &buf, &len);
            std::vector<int64_t> starts;
            for (Py_ssize_t i = 0; i < len;) {
              starts.push_back(i);
              const void* nl = memchr(buf + i, '\n', len - i);
              i = nl ? static_cast<const char*>(nl) - buf + 1 : len;
            }
            starts.push_back(len);
            const int64_t n = starts.size() - 1;
            const int32_t t = std::max<int32_t>(1, std::min<int64_t>(threads, std::max<int64_t>(n, 1)));
            struct LineBuf : std::streambuf {
              void set(char* b, char* e) {
                setg(b, b, e);
              }
            };
            auto parallel = [&](auto&& body) {
              std::vector<std::thread> pool;
              for (int32_t w = 1; w < t; w++) {
                pool.emplace_back(body, w);
              }
              body(0);
              for (auto& th : pool) {
                th.join();
              }
            };
            std::vector<std::vector<int32_t>> block(t);   // features of thread w's lines, appended
            std::vector<int64_t> count(n);                 // features per line
            {
              py::gil_scoped_release release;
              parallel([&](int32_t w) {
                std::vector<int32_t> words, labels;
                LineBuf lb;
                std::istream in(&lb);
                for (int64_t i = n * w / t; i < n * (w + 1) / t; i++) {
                  lb.set(buf + starts[i], buf + starts[i + 1]);
                  in.clear();
                  d->getLine(in, words, labels);
                  count[i] = words.size();
                  block[w].insert(block[w].end(), words.begin(), words.end());
                }
              });
            }
            py::array_t<int64_t> offsets(n + 1);
            auto po = offsets.mutable_unchecked<1>();
            int64_t total = 0;
            for (int64_t i = 0; i < n; i++) {
              po(i) = total;
              total += count[i];
            }
            po(n) = total;
            py::array_t<int32_t> ids(total);
            int32_t* pi = ids.mutable_data();
            const int64_t* off = offsets.data();
            {
              py::gil_scoped_release release;
              parallel([&](int32_t w) {
                std::copy(block[w].begin(), block[w].end(), pi + off[n * w / t]);
              });
            }
            return py::make_tuple(ids, offsets);
          })
      .def(
          "getBytesList",
          // The text of lines[start:stop] of a Python list of str as one UTF-8 buffer, for building the
          // features on a device: each line as in predict (a line break inside it as a space), closed by a
          // newline, and the offsets of the lines (n + 1 values). The UTF-8 of each str is taken with the
          // GIL held; the copy runs without it. With `out` (a writable uint8 array, e.g. pinned memory) the
          // text goes there and the first value is its size in bytes, or None if out is too small.
          [](fasttext::FastText&, py::list lines, int64_t start, int64_t stop, int32_t threads,
             py::object out) -> py::tuple {
            start = std::max<int64_t>(0, start);
            stop = std::min<int64_t>(stop, static_cast<int64_t>(PyList_GET_SIZE(lines.ptr())));
            const int64_t n = std::max<int64_t>(0, stop - start);
            std::vector<const char*> ptr(n);
            std::vector<Py_ssize_t> len(n);
            py::array_t<int64_t> offsets(n + 1);
            int64_t* po = offsets.mutable_data();
            po[0] = 0;
            for (int64_t i = 0; i < n; i++) {
              PyObject* s = PyList_GET_ITEM(lines.ptr(), start + i);
              if (!PyUnicode_Check(s)) {
                throw py::type_error("predict on a device takes a list of str");
              }
              ptr[i] = PyUnicode_AsUTF8AndSize(s, &len[i]);
              if (!ptr[i]) {
                throw py::error_already_set();
              }
              po[i + 1] = po[i] + len[i] + 1;
            }
            py::object result;
            char* pb;
            if (out.is_none()) {
              py::array_t<uint8_t> buf(po[n]);
              pb = reinterpret_cast<char*>(buf.mutable_data());
              result = buf;
            } else {
              py::buffer_info info = py::cast<py::buffer>(out).request(true);
              if (info.itemsize != 1 || info.ndim != 1 || info.strides[0] != 1) {
                throw py::type_error("out must be a contiguous uint8 array");
              }
              if (info.shape[0] < po[n]) {
                return py::make_tuple(py::none(), offsets);
              }
              pb = static_cast<char*>(info.ptr);
              result = py::int_(po[n]);
            }
            const int32_t t = std::max<int32_t>(1, std::min<int64_t>(threads, std::max<int64_t>(n / 4096, 1)));
            {
              py::gil_scoped_release release;
              auto body = [&](int32_t w) {
                for (int64_t i = n * w / t; i < n * (w + 1) / t; i++) {
                  char* o = pb + po[i];
                  std::memcpy(o, ptr[i], len[i]);
                  for (Py_ssize_t j = 0; j < len[i]; j++) {
                    if (o[j] == '\n') {
                      o[j] = ' ';
                    }
                  }
                  o[len[i]] = '\n';
                }
              };
              std::vector<std::thread> pool;
              for (int32_t w = 1; w < t; w++) {
                pool.emplace_back(body, w);
              }
              body(0);
              for (auto& th : pool) {
                th.join();
              }
            }
            return py::make_tuple(result, offsets);
          },
          py::arg("lines"), py::arg("start"), py::arg("stop"), py::arg("threads"), py::arg("out") = py::none())
      .def(
          "getFeaturesList",
          // getFeaturesBytes for lines[start:stop] of a Python list of str, read in place: each line is
          // one line of text as in predict (a line break inside it counts as a space, and the closing
          // newline is added), so the features are those of predict(list). The UTF-8 of each str is
          // taken with the GIL held (one C call per line); the rest runs without it.
          [](fasttext::FastText& m, py::list lines, int64_t start, int64_t stop, int32_t threads) {
            std::shared_ptr<const fasttext::Dictionary> d = m.getDictionary();
            start = std::max<int64_t>(0, start);
            stop = std::min<int64_t>(stop, static_cast<int64_t>(PyList_GET_SIZE(lines.ptr())));
            const int64_t n = std::max<int64_t>(0, stop - start);
            std::vector<const char*> ptr(n);
            std::vector<Py_ssize_t> len(n);
            for (int64_t i = 0; i < n; i++) {
              PyObject* s = PyList_GET_ITEM(lines.ptr(), start + i);
              if (!PyUnicode_Check(s)) {
                throw py::type_error("predict on a device takes a list of str");
              }
              ptr[i] = PyUnicode_AsUTF8AndSize(s, &len[i]);
              if (!ptr[i]) {
                throw py::error_already_set();
              }
            }
            const int32_t t = std::max<int32_t>(1, std::min<int64_t>(threads, std::max<int64_t>(n, 1)));
            struct LineBuf : std::streambuf {
              void set(char* b, char* e) {
                setg(b, b, e);
              }
            };
            auto parallel = [&](auto&& body) {
              std::vector<std::thread> pool;
              for (int32_t w = 1; w < t; w++) {
                pool.emplace_back(body, w);
              }
              body(0);
              for (auto& th : pool) {
                th.join();
              }
            };
            std::vector<std::vector<int32_t>> block(t);
            std::vector<int64_t> count(n);
            {
              py::gil_scoped_release release;
              parallel([&](int32_t w) {
                std::vector<int32_t> words, labels;
                std::string line;
                LineBuf lb;
                std::istream in(&lb);
                for (int64_t i = n * w / t; i < n * (w + 1) / t; i++) {
                  line.assign(ptr[i], len[i]);
                  for (char& c : line) {
                    if (c == '\n') {
                      c = ' ';
                    }
                  }
                  line.push_back('\n');
                  lb.set(&line[0], &line[0] + line.size());
                  in.clear();
                  d->getLine(in, words, labels);
                  count[i] = words.size();
                  block[w].insert(block[w].end(), words.begin(), words.end());
                }
              });
            }
            py::array_t<int64_t> offsets(n + 1);
            auto po = offsets.mutable_unchecked<1>();
            int64_t total = 0;
            for (int64_t i = 0; i < n; i++) {
              po(i) = total;
              total += count[i];
            }
            po(n) = total;
            py::array_t<int32_t> ids(total);
            int32_t* pi = ids.mutable_data();
            const int64_t* off = offsets.data();
            {
              py::gil_scoped_release release;
              parallel([&](int32_t w) {
                std::copy(block[w].begin(), block[w].end(), pi + off[n * w / t]);
              });
            }
            return py::make_tuple(ids, offsets);
          })
      .def(
          "getFeatures",
          // The input-matrix rows a prediction averages, for each line (each must end in a newline, as
          // for predict): words, character n-gram buckets and word n-grams, from Dictionary::getLine.
          // Returned flat, as (ids, offsets) with line i's ids in ids[offsets[i]:offsets[i+1]], the
          // input format of an embedding bag, so the rest of the prediction can run elsewhere (e.g. on
          // a GPU). Lines are split among threads, without the GIL.
          [](fasttext::FastText& m, const std::vector<std::string>& lines, int32_t threads) {
            std::shared_ptr<const fasttext::Dictionary> d = m.getDictionary();
            std::vector<std::vector<int32_t>> feats(lines.size());
            {
              py::gil_scoped_release release;
              const int64_t n = lines.size();
              const int32_t t = std::max<int32_t>(1, std::min<int64_t>(threads, n));
              // One stream per thread reads each line in place (no copy, no stream built per line).
              struct LineBuf : std::streambuf {
                void set(const std::string& s) {
                  char* b = const_cast<char*>(s.data());
                  setg(b, b, b + s.size());
                }
              };
              auto work = [&](int32_t w) {
                std::vector<int32_t> labels;
                LineBuf buf;
                std::istream in(&buf);
                for (int64_t i = n * w / t; i < n * (w + 1) / t; i++) {
                  buf.set(lines[i]);
                  in.clear();
                  d->getLine(in, feats[i], labels);
                }
              };
              std::vector<std::thread> pool;
              for (int32_t w = 1; w < t; w++) {
                pool.emplace_back(work, w);
              }
              work(0);
              for (auto& th : pool) {
                th.join();
              }
            }
            int64_t total = 0;
            for (const auto& f : feats) {
              total += f.size();
            }
            py::array_t<int32_t> ids(total);
            py::array_t<int64_t> offsets(lines.size() + 1);
            auto pi = ids.mutable_unchecked<1>();
            auto po = offsets.mutable_unchecked<1>();
            int64_t k = 0;
            for (size_t i = 0; i < feats.size(); i++) {
              po(i) = k;
              for (int32_t id : feats[i]) {
                pi(k++) = id;
              }
            }
            po(feats.size()) = k;
            return py::make_tuple(ids, offsets);
          })
      .def(
          "multilineGetLine",
          [](fasttext::FastText& m,
             const std::vector<std::string> lines,
             const char* onUnicodeError) {
            std::shared_ptr<const fasttext::Dictionary> d = m.getDictionary();
            std::vector<std::vector<py::str>> all_words;
            std::vector<std::vector<py::str>> all_labels;
            for (const auto& text : lines) {
              auto pair = getLineText(m, text, onUnicodeError);
              all_words.push_back(pair.first);
              all_labels.push_back(pair.second);
            }
            return std::pair<
                std::vector<std::vector<py::str>>,
                std::vector<std::vector<py::str>>>(all_words, all_labels);
          })
      .def(
          "getVocab",
          [](fasttext::FastText& m, const char* onUnicodeError) {
            py::str s;
            std::vector<py::str> vocab_list;
            std::vector<int64_t> vocab_freq;
            std::shared_ptr<const fasttext::Dictionary> d = m.getDictionary();
            vocab_freq = d->getCounts(fasttext::entry_type::word);
            for (int32_t i = 0; i < vocab_freq.size(); i++) {
              vocab_list.push_back(
                  castToPythonString(d->getWord(i), onUnicodeError));
            }
            return std::pair<std::vector<py::str>, std::vector<int64_t>>(
                vocab_list, vocab_freq);
          })
      .def(
          "getLabels",
          [](fasttext::FastText& m, const char* onUnicodeError) {
            std::vector<py::str> labels_list;
            std::vector<int64_t> labels_freq;
            std::shared_ptr<const fasttext::Dictionary> d = m.getDictionary();
            labels_freq = d->getCounts(fasttext::entry_type::label);
            for (int32_t i = 0; i < labels_freq.size(); i++) {
              labels_list.push_back(
                  castToPythonString(d->getLabel(i), onUnicodeError));
            }
            return std::pair<std::vector<py::str>, std::vector<int64_t>>(
                labels_list, labels_freq);
          })
      .def(
          "quantize",
          [](fasttext::FastText& m,
             const std::string input,
             bool qout,
             int32_t cutoff,
             bool retrain,
             int epoch,
             double lr,
             int thread,
             int verbose,
             int32_t dsub,
             bool qnorm) {
            fasttext::Args qa = fasttext::Args();
            qa.input = input;
            qa.qout = qout;
            qa.cutoff = cutoff;
            qa.retrain = retrain;
            qa.epoch = epoch;
            qa.lr = lr;
            qa.thread = thread;
            qa.verbose = verbose;
            qa.dsub = dsub;
            qa.qnorm = qnorm;
            m.quantize(qa);
          })
      .def(
          "predict",
          // NOTE: text needs to end in a newline
          // to exactly mimic the behavior of the cli
          [](fasttext::FastText& m,
             const std::string text,
             int32_t k,
             fasttext::real threshold,
             const char* onUnicodeError) {
            std::stringstream ioss(text);
            std::vector<std::pair<fasttext::real, std::string>> predictions;
            m.predictLine(ioss, predictions, k, threshold);

            return castToPythonString(predictions, onUnicodeError);
          })
      .def(
          "multilinePredict",
          // NOTE: text needs to end in a newline
          // to exactly mimic the behavior of the cli
          [](fasttext::FastText& m,
             const std::vector<std::string>& lines,
             int32_t k,
             fasttext::real threshold,
             const char* onUnicodeError,
             int32_t threads) {
            std::vector<py::array_t<fasttext::real>> allProbabilities;
            std::vector<std::vector<py::str>> allLabels;
            // Scored in batches (FastText::predictLines): the same results
            // as predictLine for each line, with one pass over the output
            // matrix per batch.
            std::vector<std::vector<std::pair<fasttext::real, std::string>>>
                linePredictions;
            {
              py::gil_scoped_release release;
              m.predictLines(lines, linePredictions, k, threshold, threads);
            }

            for (const auto& predictions : linePredictions) {
              std::vector<fasttext::real> probabilities;
              std::vector<py::str> labels;

              for (const auto& prediction : predictions) {
                probabilities.push_back(prediction.first);
                labels.push_back(
                    castToPythonString(prediction.second, onUnicodeError));
              }

              allProbabilities.emplace_back(
                  probabilities.size(), probabilities.data());
              allLabels.push_back(labels);
            }

            return make_pair(allLabels, allProbabilities);
          })
      .def(
          "testLabel",
          [](fasttext::FastText& m,
             const std::string filename,
             int32_t k,
             fasttext::real threshold) {
            std::ifstream ifs(filename);
            if (!ifs.is_open()) {
              throw std::invalid_argument("Test file cannot be opened!");
            }
            fasttext::Meter meter(false);
            m.test(ifs, k, threshold, meter);
            std::shared_ptr<const fasttext::Dictionary> d = m.getDictionary();
            std::unordered_map<std::string, py::dict> returnedValue;
            for (int32_t i = 0; i < d->nlabels(); i++) {
              returnedValue[d->getLabel(i)] = py::dict(
                  "precision"_a = meter.precision(i),
                  "recall"_a = meter.recall(i),
                  "f1score"_a = meter.f1Score(i));
            }

            return returnedValue;
          })
      .def(
          "getWordId",
          [](fasttext::FastText& m, const std::string& word) {
            return m.getWordId(word);
          })
      .def(
          "getSubwordId",
          [](fasttext::FastText& m, const std::string word) {
            return m.getSubwordId(word);
          })
      .def(
          "getLabelId",
          [](fasttext::FastText& m, const std::string& label) {
            return m.getLabelId(label);
          })
      .def(
          "getInputVector",
          [](fasttext::FastText& m, fasttext::Vector& vec, int32_t ind) {
            m.getInputVector(vec, ind);
          })
      .def(
          "getWordVector",
          [](fasttext::FastText& m,
             fasttext::Vector& vec,
             const std::string word) { m.getWordVector(vec, word); })
      .def(
          "getNN",
          [](fasttext::FastText& m,
             const std::string& word,
             int32_t k,
             const char* onUnicodeError) {
            return castToPythonString(m.getNN(word, k), onUnicodeError);
          })
      .def(
          "getAnalogies",
          [](fasttext::FastText& m,
             const std::string& wordA,
             const std::string& wordB,
             const std::string& wordC,
             int32_t k,
             const char* onUnicodeError) {
            return castToPythonString(
                m.getAnalogies(k, wordA, wordB, wordC), onUnicodeError);
          })
      .def(
          "getSubwords",
          [](fasttext::FastText& m,
             const std::string word,
             const char* onUnicodeError) {
            std::vector<std::string> subwords;
            std::vector<int32_t> ngrams;
            std::shared_ptr<const fasttext::Dictionary> d = m.getDictionary();
            d->getSubwords(word, ngrams, subwords);
            std::vector<py::str> transformedSubwords;

            for (const auto& subword : subwords) {
              transformedSubwords.push_back(
                  castToPythonString(subword, onUnicodeError));
            }

            return std::pair<std::vector<py::str>, std::vector<int32_t>>(
                transformedSubwords, ngrams);
          })
      .def("isQuant", [](fasttext::FastText& m) { return m.isQuant(); })
      .def(
          "getDenseRows",
          [](fasttext::FastText& m, bool output) {
            // the input or output matrix as floats, rebuilt from the codes for quantized models
            const int64_t n = m.rows(output), d = m.getArgs().dim;
            py::array_t<float> a({n, d});
            float* dst = a.mutable_data();
            {
              py::gil_scoped_release release;
              m.copyRows(output, dst);
            }
            return a;
          })
      .def(
          "getVocabTable",
          [](fasttext::FastText& m) {
            // the GPU vocabulary: words then labels, an open-addressing table of 2^ceil(log2(4n)) slots keyed
            // on fastText's hash with linear probing, the bytes of every entry, their offsets and types, and
            // the id of </s> (-1 if absent)
            std::shared_ptr<const fasttext::Dictionary> d = m.getDictionary();
            const int64_t n = int64_t(d->nwords()) + d->nlabels();
            int64_t size = 16;
            while (size < 4 * n) {
              size <<= 1;
            }
            py::array_t<int32_t> table(size);
            py::array_t<int64_t> off(n + 1);
            py::array_t<int8_t> type(n);
            std::string bytes;
            int64_t eos = -1;
            {
              py::gil_scoped_release release;
              int32_t* t = table.mutable_data();
              int64_t* o = off.mutable_data();
              int8_t* ty = type.mutable_data();
              std::fill(t, t + size, -1);
              o[0] = 0;
              for (int64_t i = 0; i < n; i++) {
                const std::string w = d->getWord(int32_t(i));
                int64_t sl = int64_t(d->hash(w)) & (size - 1);
                while (t[sl] >= 0) {
                  sl = (sl + 1) & (size - 1);
                }
                t[sl] = int32_t(i);
                bytes += w;
                o[i + 1] = int64_t(bytes.size());
                ty[i] = i < d->nwords() ? 0 : 1;
                if (eos < 0 && w == fasttext::Dictionary::EOS) {
                  eos = i;
                }
              }
            }
            if (bytes.empty()) {
              bytes.push_back('\0');
            }
            py::array_t<uint8_t> vb(bytes.size());
            std::memcpy(vb.mutable_data(), bytes.data(), bytes.size());
            return py::make_tuple(table, vb, off, type, eos);
          })
      .def("getPruneMap", [](fasttext::FastText& m) {
        // row offset of each n-gram bucket after pruning (-1: pruned away); empty if not pruned
        std::vector<int32_t> v = m.getDictionary()->pruneMap();
        return py::array_t<int32_t>(v.size(), v.data());
      });
}
