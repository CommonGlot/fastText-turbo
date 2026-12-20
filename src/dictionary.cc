/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "dictionary.h"

#include <assert.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <exception>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <thread>

#include "textnorm.h"

namespace fasttext {

const std::string Dictionary::EOS = "</s>";
const std::string Dictionary::BOW = "<";
const std::string Dictionary::EOW = ">";

Dictionary::Dictionary(std::shared_ptr<Args> args)
    : args_(args),
      word2int_(MAX_VOCAB_SIZE, -1),
      size_(0),
      nwords_(0),
      nlabels_(0),
      ntokens_(0),
      pruneidx_size_(-1) {}

Dictionary::Dictionary(std::shared_ptr<Args> args, std::istream& in)
    : args_(args),
      size_(0),
      nwords_(0),
      nlabels_(0),
      ntokens_(0),
      pruneidx_size_(-1) {
  load(in);
}

int32_t Dictionary::find(const std::string_view w) const {
  return find(w, hash(w));
}

int32_t Dictionary::find(const std::string_view w, uint32_t h) const {
  int32_t word2intsize = word2int_.size();
  int32_t id = h % word2intsize;
  while (word2int_[id] != -1 && words_[word2int_[id]].word != w) {
    id = (id + 1) % word2intsize;
  }
  return id;
}

void Dictionary::add(const std::string& w) {
  int32_t h = find(w);
  ntokens_++;
  if (word2int_[h] == -1) {
    entry e;
    e.word = w;
    e.count = 1;
    e.type = getType(w);
    words_.push_back(e);
    word2int_[h] = size_++;
  } else {
    words_[word2int_[h]].count++;
  }
}

int32_t Dictionary::nwords() const {
  return nwords_;
}

int32_t Dictionary::nlabels() const {
  return nlabels_;
}

int64_t Dictionary::ntokens() const {
  return ntokens_;
}

const std::vector<int32_t>& Dictionary::getSubwords(int32_t i) const {
  assert(i >= 0);
  assert(i < nwords_);
  return words_[i].subwords;
}

const std::vector<int32_t> Dictionary::getSubwords(
    const std::string& word) const {
  int32_t i = getId(word);
  if (i >= 0) {
    return getSubwords(i);
  }
  std::vector<int32_t> ngrams;
  if (word != EOS) {
    computeSubwords(BOW + word + EOW, ngrams);
  }
  return ngrams;
}

void Dictionary::getSubwords(
    const std::string& word,
    std::vector<int32_t>& ngrams,
    std::vector<std::string>& substrings) const {
  int32_t i = getId(word);
  ngrams.clear();
  substrings.clear();
  if (i >= 0) {
    ngrams.push_back(i);
    substrings.push_back(words_[i].word);
  }
  if (word != EOS) {
    computeSubwords(BOW + word + EOW, ngrams, &substrings);
  }
}

bool Dictionary::discard(int32_t id, real rand) const {
  assert(id >= 0);
  assert(id < nwords_);
  if (args_->model == model_name::sup) {
    return false;
  }
  return rand > pdiscard_[id];
}

int32_t Dictionary::getId(const std::string_view w, uint32_t h) const {
  int32_t id = find(w, h);
  return word2int_[id];
}

int32_t Dictionary::getId(const std::string_view w) const {
  int32_t h = find(w);
  return word2int_[h];
}

entry_type Dictionary::getType(int32_t id) const {
  assert(id >= 0);
  assert(id < size_);
  return words_[id].type;
}

entry_type Dictionary::getType(const std::string_view w) const {
  return (w.find(args_->label) == 0) ? entry_type::label : entry_type::word;
}

std::string Dictionary::getWord(int32_t id) const {
  assert(id >= 0);
  assert(id < size_);
  return words_[id].word;
}

// The correct implementation of fnv should be:
// h = h ^ uint32_t(uint8_t(str[i]));
// Unfortunately, earlier version of fasttext used
// h = h ^ uint32_t(str[i]);
// which is undefined behavior (as char can be signed or unsigned).
// Since all fasttext models that were already released were trained
// using signed char, we fixed the hash function to make models
// compatible whatever compiler is used.
uint32_t Dictionary::hash(const std::string_view str) const {
  uint32_t h = 2166136261;
  for (size_t i = 0; i < str.size(); i++) {
    h = h ^ uint32_t(int8_t(str[i]));
    h = h * 16777619;
  }
  return h;
}

namespace {
// h % d for 32-bit h and d without a division (Lemire, Kaser and Kurz, "Faster remainder by direct
// computation", 2019): exact for every 32-bit h when M = floor((2^64 - 1) / d) + 1. Each word's
// n-grams need one bucket remainder per n-gram, and a 32-bit division costs about 25 cycles.
struct FastMod {
  uint32_t d;
#if defined(__SIZEOF_INT128__) && !defined(FT_DIV_MOD)  // -DFT_DIV_MOD: plain h % d (for ablations)
  uint64_t m;
  // d is 0 for models without subwords; the remainder is then never taken.
  explicit FastMod(uint32_t d) : d(d), m(d ? UINT64_C(0xFFFFFFFFFFFFFFFF) / d + 1 : 0) {}
  uint32_t operator()(uint32_t h) const {
    return uint32_t((static_cast<__uint128_t>(m * h) * d) >> 64);
  }
#else
  explicit FastMod(uint32_t d) : d(d) {}
  uint32_t operator()(uint32_t h) const {
    return h % d;
  }
#endif
};
} // namespace

void Dictionary::computeSubwords(
    const std::string& word,
    std::vector<int32_t>& ngrams,
    std::vector<std::string>* substrings) const {
  const FastMod bucket(uint32_t(args_->bucket));
  for (size_t i = 0; i < word.size(); i++) {
    if ((word[i] & 0xC0) == 0x80) {
      continue;
    }
    // The FNV hash is extended byte by byte, giving hash(ngram) for every
    // prefix without building each n-gram string.
    uint32_t h = 2166136261;
    for (size_t j = i, n = 1; j < word.size() && n <= args_->maxn; n++) {
      do {
        h = (h ^ uint32_t(int8_t(word[j++]))) * 16777619;
      } while (j < word.size() && (word[j] & 0xC0) == 0x80);
      if (n >= args_->minn && !(n == 1 && (i == 0 || j == word.size()))) {
        pushHash(ngrams, bucket(h));
        if (substrings) {
          substrings->push_back(word.substr(i, j - i));
        }
      }
    }
  }
}

void Dictionary::initNgrams() {
  for (size_t i = 0; i < size_; i++) {
    std::string word = BOW + words_[i].word + EOW;
    words_[i].subwords.clear();
    words_[i].subwords.push_back(i);
    if (words_[i].word != EOS) {
      computeSubwords(word, words_[i].subwords);
    }
  }
}

bool Dictionary::readWord(std::istream& in, std::string& word) const {
  int c;
  std::streambuf& sb = *in.rdbuf();
  word.clear();
  while ((c = sb.sbumpc()) != EOF) {
    if (c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == '\v' ||
        c == '\f' || c == '\0') {
      if (word.empty()) {
        if (c == '\n') {
          word += EOS;
          return true;
        }
        continue;
      } else {
        if (c == '\n')
          sb.sungetc();
        return true;
      }
    }
    word.push_back(c);
  }
  // trigger eofbit
  in.get();
  return !word.empty();
}

void Dictionary::readFromFile(std::istream& in) {
  std::string word;
  int64_t minThreshold = 1;
  while (readWord(in, word)) {
    add(word);
    if (ntokens_ % 1000000 == 0 && args_->verbose > 1) {
      std::cerr << "\rRead " << ntokens_ / 1000000 << "M words" << std::flush;
    }
    if (size_ > 0.75 * MAX_VOCAB_SIZE) {
      minThreshold++;
      threshold(minThreshold, minThreshold);
    }
  }
  threshold(args_->minCount, args_->minCountLabel);
  initTableDiscard();
  initNgrams();
  if (args_->verbose > 0) {
    std::cerr << "\rRead " << ntokens_ / 1000000 << "M words" << std::endl;
    std::cerr << "Number of words:  " << nwords_ << std::endl;
    std::cerr << "Number of labels: " << nlabels_ << std::endl;
  }
  if (size_ == 0) {
    throw std::invalid_argument(
        "Empty vocabulary. Try a smaller -minCount value.");
  }
}

namespace {

bool isSpace(uint8_t c) {
  return c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == '\v' ||
      c == '\f' || c == '\0';
}

// Counts of the tokens of one part of the file: an open-addressing table on
// the token's FNV hash. Each entry keeps the byte offset of the token's first
// occurrence, so the merged entries can be put in the order readFromFile adds
// them.
struct TokenCounts {
  struct Item {
    std::string word;
    int64_t count;
    int64_t first;
    uint32_t h;
    bool label;
  };
  std::vector<Item> items;
  std::vector<int32_t> slots;
  uint64_t mask = 0;
  int64_t tokens = 0;
  int64_t pruneAt;
  int64_t minThreshold = 1;
  // the most occurrences one word can have lost to the prunes so far
  int64_t lost = 0;

  explicit TokenCounts(int64_t pruneAt) : pruneAt(pruneAt) {
    rehash(1 << 16);
  }

  void rehash(size_t n) {
    slots.assign(n, -1);
    mask = n - 1;
    for (int32_t i = 0; i < static_cast<int32_t>(items.size()); i++) {
      uint64_t s = items[i].h & mask;
      while (slots[s] >= 0) {
        s = (s + 1) & mask;
      }
      slots[s] = i;
    }
  }

  void add(std::string_view w, uint32_t h, int64_t offset, bool label) {
    tokens++;
    uint64_t s = h & mask;
    while (slots[s] >= 0) {
      Item& it = items[slots[s]];
      if (it.h == h && it.word == w) {
        it.count++;
        return;
      }
      s = (s + 1) & mask;
    }
    slots[s] = static_cast<int32_t>(items.size());
    items.push_back(Item{std::string(w), 1, offset, h, label});
    if (static_cast<int64_t>(items.size()) > pruneAt) {
      // as readFromFile when the vocabulary gets too large: drop the rare
      // words (labels are kept), with a threshold that grows each time
      minThreshold++;
      const int64_t t = minThreshold;
      lost += t - 1;
      items.erase(
          std::remove_if(
              items.begin(),
              items.end(),
              [t](const Item& e) { return !e.label && e.count < t; }),
          items.end());
      rehash(slots.size());
    } else if (items.size() * 2 > slots.size()) {
      rehash(slots.size() * 2);
    }
  }
};

} // namespace

// Each of `threads` threads counts the tokens of one part of the file (cut
// after a newline, so no token spans two parts), as readWord splits them;
// the counts are then merged by hash partition. A part with more distinct
// tokens than its share of 0.75 * MAX_VOCAB_SIZE drops its rare words as
// readFromFile does; then a second pass counts again every word that can
// still reach minCount. So every label and every word of the dictionary has
// its exact count (readFromFile's own pruning can lower them), and the entries
// are added in the order of their first occurrence in the file: without
// pruning the dictionary equals readFromFile's, up to the order of entries
// with equal counts, which std::sort leaves open.
void Dictionary::readFromFile(const std::string& path, int32_t threads) {
  std::ifstream probe(path, std::ifstream::binary | std::ifstream::ate);
  if (!probe.is_open()) {
    throw std::invalid_argument(path + " cannot be opened for training!");
  }
  const int64_t size = static_cast<int64_t>(probe.tellg());
  probe.close();
  threads = std::max<int32_t>(1, threads);
  // part boundaries: just after the first newline at or after i * size / threads
  std::vector<int64_t> cuts(threads + 1, size);
  cuts[0] = 0;
  {
    std::ifstream in(path, std::ifstream::binary);
    for (int32_t i = 1; i < threads; i++) {
      int64_t p = std::max(cuts[i - 1], size * i / threads);
      in.clear();
      in.seekg(p);
      int c;
      while (p < size && (c = in.get()) != EOF) {
        p++;
        if (c == '\n') {
          break;
        }
      }
      cuts[i] = p;
    }
  }
  const int64_t pruneAt =
      std::max<int64_t>(1 << 20, int64_t(0.75 * MAX_VOCAB_SIZE) / threads * 4);
  std::vector<TokenCounts> parts;
  parts.reserve(threads);
  for (int32_t i = 0; i < threads; i++) {
    parts.emplace_back(pruneAt);
  }
  std::vector<std::exception_ptr> errors(threads);
  const uint32_t eosHash = hash(EOS);
  const std::string& prefix = args_->label;
  auto isLabel = [&prefix](std::string_view w) {
    return w.size() >= prefix.size() && w.compare(0, prefix.size(), prefix) == 0;
  };
  // runs fn(i) on every part at once; rethrows the first error
  auto parallel = [&](auto fn) {
    std::vector<std::thread> pool;
    for (int32_t i = 0; i < threads; i++) {
      pool.emplace_back([&, i]() {
        try {
          fn(i);
        } catch (...) {
          errors[i] = std::current_exception();
        }
      });
    }
    for (auto& t : pool) {
      t.join();
    }
    for (auto& e : errors) {
      if (e) {
        std::rethrow_exception(e);
      }
    }
  };
  // calls tok(word, hash, offset of its first byte) for every token of part i, in order
  auto scan = [&](int32_t i, auto tok) {
    std::ifstream in(path, std::ifstream::binary);
    in.seekg(cuts[i]);
    const int64_t block = 1 << 24;
    std::vector<char> buf(block);
    std::string word;
    int64_t wordStart = 0;
    int64_t pos = cuts[i];
    while (pos < cuts[i + 1]) {
      const int64_t n = std::min(block, cuts[i + 1] - pos);
      in.read(buf.data(), n);
      if (in.gcount() != n) {
        throw std::runtime_error(path + ": short read while counting tokens");
      }
      for (int64_t k = 0; k < n; k++) {
        const uint8_t c = static_cast<uint8_t>(buf[k]);
        if (isSpace(c)) {
          if (!word.empty()) {
            tok(word, hash(word), wordStart);
            word.clear();
          }
          if (c == '\n') {
            tok(EOS, eosHash, pos + k);
          }
        } else {
          if (word.empty()) {
            wordStart = pos + k;
          }
          word.push_back(static_cast<char>(c));
        }
      }
      pos += n;
    }
    if (!word.empty()) { // the file's last token, without a newline
      tok(word, hash(word), wordStart);
    }
  };
  parallel([&](int32_t i) {
    TokenCounts& tc = parts[i];
    scan(i, [&](std::string_view w, uint32_t h, int64_t off) { tc.add(w, h, off, isLabel(w)); });
  });
  int64_t total = 0, lost = 0;
  for (auto& tc : parts) {
    total += tc.tokens;
    lost += tc.lost;
  }
  // merge: partition p sums the counts of the tokens with h % threads == p and
  // keeps what the final threshold can keep: labels (never pruned, so exact)
  // and the words that, with the occurrences the prunes may have dropped,
  // can reach minCount
  std::vector<std::vector<TokenCounts::Item>> merged(threads);
  parallel([&](int32_t p) {
    TokenCounts m(std::numeric_limits<int64_t>::max());
    for (auto& tc : parts) {
      for (auto& it : tc.items) {
        if (static_cast<int32_t>(it.h % threads) != p) {
          continue;
        }
        uint64_t s = it.h & m.mask;
        bool found = false;
        while (m.slots[s] >= 0) {
          auto& e = m.items[m.slots[s]];
          if (e.h == it.h && e.word == it.word) {
            e.count += it.count;
            e.first = std::min(e.first, it.first);
            found = true;
            break;
          }
          s = (s + 1) & m.mask;
        }
        if (!found) {
          m.slots[s] = static_cast<int32_t>(m.items.size());
          m.items.push_back(it);
          if (m.items.size() * 2 > m.slots.size()) {
            m.rehash(m.slots.size() * 2);
          }
        }
      }
    }
    for (auto& e : m.items) {
      if (e.count + (e.label ? 0 : lost) >= (e.label ? args_->minCountLabel : args_->minCount)) {
        merged[p].push_back(std::move(e));
      }
    }
  });
  parts.clear();
  std::vector<TokenCounts::Item> all;
  for (auto& m : merged) {
    std::move(m.begin(), m.end(), std::back_inserter(all));
  }
  merged.clear();
  if (lost > 0) {
    // some part dropped words: count the remaining words again, exactly
    // (a word dropped from every part has at most `lost` occurrences)
    TokenCounts cand(std::numeric_limits<int64_t>::max());
    std::vector<int32_t> which;
    for (int32_t j = 0; j < static_cast<int32_t>(all.size()); j++) {
      if (!all[j].label) {
        cand.add(all[j].word, all[j].h, 0, false);
        which.push_back(j);
      }
    }
    const size_t nc = cand.items.size();
    std::vector<std::vector<int64_t>> cnt(threads), first(threads);
    parallel([&](int32_t i) {
      cnt[i].assign(nc, 0);
      first[i].assign(nc, std::numeric_limits<int64_t>::max());
      scan(i, [&](std::string_view w, uint32_t h, int64_t off) {
        uint64_t sl = h & cand.mask;
        while (cand.slots[sl] >= 0) {
          const int32_t j = cand.slots[sl];
          const auto& e = cand.items[j];
          if (e.h == h && e.word == w) {
            if (cnt[i][j]++ == 0) {
              first[i][j] = off;
            }
            return;
          }
          sl = (sl + 1) & cand.mask;
        }
      });
    });
    for (size_t j = 0; j < nc; j++) {
      auto& it = all[which[j]];
      it.count = 0;
      it.first = std::numeric_limits<int64_t>::max();
      for (int32_t i = 0; i < threads; i++) {
        it.count += cnt[i][j];
        it.first = std::min(it.first, first[i][j]);
      }
    }
    all.erase(
        std::remove_if(
            all.begin(),
            all.end(),
            [&](const TokenCounts::Item& e) { return !e.label && e.count < args_->minCount; }),
        all.end());
  }
  std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) {
    return a.first < b.first;
  });
  words_.clear();
  words_.reserve(all.size());
  for (auto& it : all) {
    entry e;
    e.type = it.label ? entry_type::label : entry_type::word;
    e.word = std::move(it.word);
    e.count = it.count;
    words_.push_back(std::move(e));
  }
  size_ = words_.size();
  ntokens_ = total;
  threshold(args_->minCount, args_->minCountLabel);
  initTableDiscard();
  initNgrams();
  if (args_->verbose > 0) {
    std::cerr << "\rRead " << ntokens_ / 1000000 << "M words" << std::endl;
    std::cerr << "Number of words:  " << nwords_ << std::endl;
    std::cerr << "Number of labels: " << nlabels_ << std::endl;
  }
  if (size_ == 0) {
    throw std::invalid_argument(
        "Empty vocabulary. Try a smaller -minCount value.");
  }
}

void Dictionary::threshold(int64_t t, int64_t tl) {
  sort(words_.begin(), words_.end(), [](const entry& e1, const entry& e2) {
    if (e1.type != e2.type) {
      return e1.type < e2.type;
    }
    return e1.count > e2.count;
  });
  words_.erase(
      remove_if(
          words_.begin(),
          words_.end(),
          [&](const entry& e) {
            return (e.type == entry_type::word && e.count < t) ||
                (e.type == entry_type::label && e.count < tl);
          }),
      words_.end());
  words_.shrink_to_fit();
  size_ = 0;
  nwords_ = 0;
  nlabels_ = 0;
  std::fill(word2int_.begin(), word2int_.end(), -1);
  for (auto it = words_.begin(); it != words_.end(); ++it) {
    int32_t h = find(it->word);
    word2int_[h] = size_++;
    if (it->type == entry_type::word) {
      nwords_++;
    }
    if (it->type == entry_type::label) {
      nlabels_++;
    }
  }
}

void Dictionary::initTableDiscard() {
  pdiscard_.resize(size_);
  for (size_t i = 0; i < size_; i++) {
    real f = real(words_[i].count) / real(ntokens_);
    pdiscard_[i] = std::sqrt(args_->t / f) + args_->t / f;
  }
}

std::vector<int64_t> Dictionary::getCounts(entry_type type) const {
  std::vector<int64_t> counts;
  for (auto& w : words_) {
    if (w.type == type) {
      counts.push_back(w.count);
    }
  }
  return counts;
}

void Dictionary::addWordNgrams(
    std::vector<int32_t>& line,
    const std::vector<int32_t>& hashes,
    int32_t n) const {
  for (int32_t i = 0; i < hashes.size(); i++) {
    uint64_t h = hashes[i];
    for (int32_t j = i + 1; j < hashes.size() && j < i + n; j++) {
      h = h * 116049371 + hashes[j];
      pushHash(line, h % args_->bucket);
    }
  }
}

void Dictionary::addSubwords(
    std::vector<int32_t>& line,
    const std::string_view token,
    int32_t wid) const {
  if (wid < 0) { // out of vocab
    if (token != EOS) {
      std::string concat;
      concat.reserve(BOW.size() + token.size() + EOW.size());
      concat += BOW;
      concat.append(token.data(), token.size());
      concat += EOW;
      computeSubwords(concat, line);
    }
  } else {
    if (args_->maxn <= 0) { // in vocab w/o subwords
      line.push_back(wid);
    } else { // in vocab w/ subwords
      const std::vector<int32_t>& ngrams = getSubwords(wid);
      line.insert(line.end(), ngrams.cbegin(), ngrams.cend());
    }
  }
}

void Dictionary::reset(std::istream& in) const {
  if (in.eof()) {
    in.clear();
    in.seekg(std::streampos(0));
  }
}

int32_t Dictionary::getLine(
    std::istream& in,
    std::vector<int32_t>& words,
    std::minstd_rand& rng) const {
  std::uniform_real_distribution<> uniform(0, 1);
  std::string token;
  int32_t ntokens = 0;

  reset(in);
  words.clear();
  while (readWord(in, token)) {
    int32_t h = find(token);
    int32_t wid = word2int_[h];
    if (wid < 0) {
      continue;
    }

    ntokens++;
    if (getType(wid) == entry_type::word && !discard(wid, uniform(rng))) {
      words.push_back(wid);
    }
    if (ntokens > MAX_LINE_SIZE || token == EOS) {
      break;
    }
  }
  return ntokens;
}

int32_t Dictionary::getLine(
    std::istream& in,
    std::vector<int32_t>& words,
    std::vector<int32_t>& labels) const {
  std::vector<int32_t> word_hashes;
  std::string token;
  int32_t ntokens = 0;

  reset(in);
  words.clear();
  labels.clear();
  while (readWord(in, token)) {
    uint32_t h = hash(token);
    int32_t wid = getId(token, h);
    entry_type type = wid < 0 ? getType(token) : getType(wid);

    ntokens++;
    if (type == entry_type::word) {
      addSubwords(words, token, wid);
      word_hashes.push_back(h);
    } else if (type == entry_type::label && wid >= 0) {
      labels.push_back(wid - nwords_);
    }
    if (token == EOS) {
      break;
    }
  }
  addWordNgrams(words, word_hashes, args_->wordNgrams);
  return ntokens;
}

// Training variant for -cropProb and -normProb (FastText::trainThread uses it
// only when one of them is set). Labels are read as in getLine; with
// probability -cropProb only a random span of -cropMin..-cropMax characters
// or words of the text is kept, and with probability -normProb the words are
// normalized like the CommonLID input cleaner. Features are then computed as
// in getLine. The returned token count is that of the whole line, so the
// learning-rate schedule does not change.
int32_t Dictionary::getLine(
    std::istream& in,
    std::vector<int32_t>& words,
    std::vector<int32_t>& labels,
    std::minstd_rand& rng) const {
  std::vector<std::string> tokens;
  std::string token;
  int32_t ntokens = 0;

  reset(in);
  words.clear();
  labels.clear();
  while (readWord(in, token)) {
    uint32_t h = hash(token);
    int32_t wid = getId(token, h);
    entry_type type = wid < 0 ? getType(token) : getType(wid);
    ntokens++;
    if (type == entry_type::word) {
      tokens.push_back(token);
    } else if (type == entry_type::label && wid >= 0) {
      labels.push_back(wid - nwords_);
    }
    if (token == EOS) {
      break;
    }
  }
  if (!args_->crops.empty()) {
    // One draw picks at most one kind of span (in the order given); with only the
    // -cropProb options this is the same draw as before.
    const double u = std::uniform_real_distribution<>(0, 1)(rng);
    double cum = 0.0;
    for (const auto& spec : args_->crops) {
      cum += spec.prob;
      if (u < cum) {
        cropTokens(tokens, rng, spec);
        break;
      }
    }
  }
  // Normalize after cropping, as when a short input is cleaned before
  // prediction.
  if (args_->normProb > 0 &&
      std::uniform_real_distribution<>(0, 1)(rng) < args_->normProb) {
    std::vector<std::string> kept;
    for (auto& t : tokens) {
      if (t != EOS) {
        text::normalizeToken(t);
      }
      if (!t.empty()) {
        kept.push_back(std::move(t));
      }
    }
    tokens.swap(kept);
  }
  std::vector<int32_t> word_hashes;
  for (const auto& t : tokens) {
    uint32_t h = hash(t);
    int32_t wid = getId(t, h);
    entry_type type = wid < 0 ? getType(t) : getType(wid);
    if (type == entry_type::word) {
      addSubwords(words, t, wid);
      word_hashes.push_back(h);
    }
  }
  addWordNgrams(words, word_hashes, args_->wordNgrams);
  return ntokens;
}

// Keeps a random span of the text tokens (the end-of-sentence token stays):
// cropUnit "word" counts tokens, "char" counts UTF-8 characters of the
// tokens joined by single spaces.
void Dictionary::cropTokens(
    std::vector<std::string>& tokens,
    std::minstd_rand& rng,
    const Args::CropSpec& spec) const {
  const bool eos = !tokens.empty() && tokens.back() == EOS;
  if (eos) {
    tokens.pop_back();
  }
  const int32_t length =
      std::uniform_int_distribution<int32_t>(spec.min, spec.max)(rng);
  if (spec.word) {
    if (length < static_cast<int32_t>(tokens.size())) {
      auto first = tokens.begin() +
          std::uniform_int_distribution<size_t>(0, tokens.size() - length)(rng);
      tokens = std::vector<std::string>(first, first + length);
    }
  } else {
    std::string joined;
    for (const auto& t : tokens) {
      if (!joined.empty()) {
        joined.push_back(' ');
      }
      joined += t;
    }
    std::vector<size_t> starts;
    for (size_t i = 0; i < joined.size(); i++) {
      if (!text::isContinuation(static_cast<uint8_t>(joined[i]))) {
        starts.push_back(i);
      }
    }
    if (length < static_cast<int32_t>(starts.size())) {
      const size_t first =
          std::uniform_int_distribution<size_t>(0, starts.size() - length)(rng);
      const size_t begin = starts[first];
      const size_t end = first + length < starts.size() ? starts[first + length]
                                                        : joined.size();
      tokens.clear();
      std::string word;
      for (size_t i = begin; i <= end; i++) {
        if (i == end || joined[i] == ' ') {
          if (!word.empty()) {
            tokens.push_back(word);
            word.clear();
          }
        } else {
          word.push_back(joined[i]);
        }
      }
    }
  }
  if (eos) {
    tokens.push_back(EOS);
  }
}

namespace {
bool readWordNoNewline(std::string_view& in, std::string_view& word) {
  const std::string_view spaces(" \n\r\t\v\f\0");
  std::string_view::size_type begin = in.find_first_not_of(spaces);
  if (begin == std::string_view::npos) {
    in.remove_prefix(in.size());
    return false;
  }
  in.remove_prefix(begin);
  word = in.substr(0, in.find_first_of(spaces));
  in.remove_prefix(word.size());
  return true;
}
} // namespace

int32_t Dictionary::getStringNoNewline(
    std::string_view in,
    std::vector<int32_t>& words,
    std::vector<int32_t>& labels) const {
  std::vector<int32_t> word_hashes;
  std::string_view token;
  int32_t ntokens = 0;

  words.clear();
  labels.clear();
  while (readWordNoNewline(in, token)) {
    uint32_t h = hash(token);
    int32_t wid = getId(token, h);
    entry_type type = wid < 0 ? getType(token) : getType(wid);

    ntokens++;
    if (type == entry_type::word) {
      addSubwords(words, token, wid);
      word_hashes.push_back(h);
    } else if (type == entry_type::label && wid >= 0) {
      labels.push_back(wid - nwords_);
    }
    if (token == EOS) {
      break;
    }
  }
  addWordNgrams(words, word_hashes, args_->wordNgrams);
  return ntokens;
}

std::vector<int32_t> Dictionary::pruneMap() const {
  std::vector<int32_t> m;
  if (pruneidx_size_ < 0) {
    return m;
  }
  m.assign(args_->bucket, -1);
  for (const auto& kv : pruneidx_) {
    if (kv.first >= 0 && kv.first < args_->bucket) {
      m[kv.first] = kv.second;
    }
  }
  return m;
}

void Dictionary::pushHash(std::vector<int32_t>& hashes, int32_t id) const {
  if (pruneidx_size_ == 0 || id < 0) {
    return;
  }
  if (pruneidx_size_ > 0) {
    if (pruneidx_.count(id)) {
      id = pruneidx_.at(id);
    } else {
      return;
    }
  }
  hashes.push_back(nwords_ + id);
}

std::string Dictionary::getLabel(int32_t lid) const {
  if (lid < 0 || lid >= nlabels_) {
    throw std::invalid_argument(
        "Label id is out of range [0, " + std::to_string(nlabels_) + "]");
  }
  return words_[lid + nwords_].word;
}

void Dictionary::save(std::ostream& out) const {
  out.write((char*)&size_, sizeof(int32_t));
  out.write((char*)&nwords_, sizeof(int32_t));
  out.write((char*)&nlabels_, sizeof(int32_t));
  out.write((char*)&ntokens_, sizeof(int64_t));
  out.write((char*)&pruneidx_size_, sizeof(int64_t));
  for (int32_t i = 0; i < size_; i++) {
    entry e = words_[i];
    out.write(e.word.data(), e.word.size() * sizeof(char));
    out.put(0);
    out.write((char*)&(e.count), sizeof(int64_t));
    out.write((char*)&(e.type), sizeof(entry_type));
  }
  for (const auto pair : pruneidx_) {
    out.write((char*)&(pair.first), sizeof(int32_t));
    out.write((char*)&(pair.second), sizeof(int32_t));
  }
}

void Dictionary::load(std::istream& in) {
  words_.clear();
  in.read((char*)&size_, sizeof(int32_t));
  in.read((char*)&nwords_, sizeof(int32_t));
  in.read((char*)&nlabels_, sizeof(int32_t));
  in.read((char*)&ntokens_, sizeof(int64_t));
  in.read((char*)&pruneidx_size_, sizeof(int64_t));
  for (int32_t i = 0; i < size_; i++) {
    char c;
    entry e;
    while ((c = in.get()) != 0) {
      e.word.push_back(c);
    }
    in.read((char*)&e.count, sizeof(int64_t));
    in.read((char*)&e.type, sizeof(entry_type));
    words_.push_back(e);
  }
  pruneidx_.clear();
  for (int32_t i = 0; i < pruneidx_size_; i++) {
    int32_t first;
    int32_t second;
    in.read((char*)&first, sizeof(int32_t));
    in.read((char*)&second, sizeof(int32_t));
    pruneidx_[first] = second;
  }
  initTableDiscard();
  initNgrams();

  int32_t word2intsize = std::ceil(size_ / 0.7);
  word2int_.assign(word2intsize, -1);
  for (int32_t i = 0; i < size_; i++) {
    word2int_[find(words_[i].word)] = i;
  }
}

void Dictionary::init() {
  initTableDiscard();
  initNgrams();
}

void Dictionary::prune(std::vector<int32_t>& idx) {
  std::vector<int32_t> words, ngrams;
  for (auto it = idx.cbegin(); it != idx.cend(); ++it) {
    if (*it < nwords_) {
      words.push_back(*it);
    } else {
      ngrams.push_back(*it);
    }
  }
  std::sort(words.begin(), words.end());
  idx = words;

  if (ngrams.size() != 0) {
    int32_t j = 0;
    for (const auto ngram : ngrams) {
      pruneidx_[ngram - nwords_] = j;
      j++;
    }
    idx.insert(idx.end(), ngrams.begin(), ngrams.end());
  }
  pruneidx_size_ = pruneidx_.size();

  std::fill(word2int_.begin(), word2int_.end(), -1);

  int32_t j = 0;
  for (int32_t i = 0; i < words_.size(); i++) {
    if (getType(i) == entry_type::label ||
        (j < words.size() && words[j] == i)) {
      words_[j] = words_[i];
      word2int_[find(words_[j].word)] = j;
      j++;
    }
  }
  nwords_ = words.size();
  size_ = nwords_ + nlabels_;
  words_.erase(words_.begin() + size_, words_.end());
  initNgrams();
}

void Dictionary::dump(std::ostream& out) const {
  out << words_.size() << std::endl;
  for (auto it : words_) {
    std::string entryType = "word";
    if (it.type == entry_type::label) {
      entryType = "label";
    }
    out << it.word << " " << it.count << " " << entryType << std::endl;
  }
}

} // namespace fasttext
