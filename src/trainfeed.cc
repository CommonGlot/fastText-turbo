/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "trainfeed.h"

#include <stdexcept>

#include "utils.h"

namespace fasttext {

TrainFeed::TrainFeed(
    std::shared_ptr<const Args> args,
    std::shared_ptr<const Dictionary> dict,
    int32_t worker,
    int32_t workers)
    : args_(args), dict_(dict), ifs_(args->input), rng_(worker + args->seed) {
  if (!ifs_.is_open()) {
    throw std::invalid_argument(args_->input + " cannot be opened for training!");
  }
  if (workers < 1 || worker < 0 || worker >= workers) {
    throw std::invalid_argument("TrainFeed needs 0 <= worker < workers");
  }
  utils::seek(ifs_, worker * utils::size(ifs_) / workers);
}

int64_t TrainFeed::next(
    int32_t n,
    std::vector<int32_t>& ids,
    std::vector<int64_t>& offsets,
    std::vector<int32_t>& targets,
    std::vector<int64_t>& targetOffsets) {
  const bool augment = !args_->crops.empty() || args_->normProb > 0.0;
  const bool ova = args_->loss == loss_name::ova;
  int64_t tokens = 0;
  int32_t got = 0;
  // A file without any usable line would loop forever; give up after reading
  // it several times over without an example.
  const int64_t limit = 4 * (dict_->ntokens() + 1) + 1024;
  while (got < n) {
    if (augment) {
      tokens += dict_->getLine(ifs_, line_, labels_, rng_);
    } else {
      tokens += dict_->getLine(ifs_, line_, labels_);
    }
    if (labels_.empty() || line_.empty()) {
      if (got == 0 && tokens > limit) {
        throw std::runtime_error("no training example with both input and a label");
      }
      continue;
    }
    offsets.push_back(ids.size());
    ids.insert(ids.end(), line_.begin(), line_.end());
    targetOffsets.push_back(targets.size());
    if (ova) {
      targets.insert(targets.end(), labels_.begin(), labels_.end());
    } else {
      // as FastText::supervised: one of the line's labels, drawn uniformly
      std::uniform_int_distribution<> uniform(0, labels_.size() - 1);
      targets.push_back(labels_[uniform(rng_)]);
    }
    got++;
  }
  return tokens;
}

} // namespace fasttext
