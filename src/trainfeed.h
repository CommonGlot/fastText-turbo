/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <fstream>
#include <memory>
#include <random>
#include <vector>

#include "args.h"
#include "dictionary.h"

namespace fasttext {

// Supervised training examples exactly as FastText::trainThread reads them, for
// an external trainer (fasttext.torch_train): worker w of n reads the training
// file from offset w * size / n and wraps around at its end, with the same
// Dictionary::getLine (crop and normalization augmentation included), the same
// random choice of the target label as FastText::supervised, and a random
// generator seeded like trainThread's (w + seed).
class TrainFeed {
 private:
  std::shared_ptr<const Args> args_;
  std::shared_ptr<const Dictionary> dict_;
  std::ifstream ifs_;
  std::minstd_rand rng_;
  std::vector<int32_t> line_;
  std::vector<int32_t> labels_;

 public:
  TrainFeed(
      std::shared_ptr<const Args> args,
      std::shared_ptr<const Dictionary> dict,
      int32_t worker,
      int32_t workers);

  // Appends up to n examples: their input rows to `ids`, where each starts to
  // `offsets`, and the label id of each to `targets` (for one-vs-all, every
  // label of the line goes to `targets` and `targetOffsets` marks where each
  // example's labels start). Lines without input rows or labels are skipped as
  // trainThread skips them. Returns the tokens read, counted as trainThread
  // counts them for the learning-rate schedule.
  int64_t next(
      int32_t n,
      std::vector<int32_t>& ids,
      std::vector<int64_t>& offsets,
      std::vector<int32_t>& targets,
      std::vector<int64_t>& targetOffsets);
};

} // namespace fasttext
