// Sequence IDs and batch positions follow Project 0's two_prompt.cpp.
#include "llama.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;
using Tokens = std::vector<llama_token>;
using Clock = std::chrono::steady_clock;

static void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

static double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

struct Distribution {
    const float * logits;
    int size;
    double maximum;
    double sum = 0;
    Distribution(const float * row, int n) : logits(row), size(n) {
        require(row, "missing logits");
        maximum = *std::max_element(row, row + n);
        for (int i = 0; i < size; ++i) sum += mass(i);
        require(std::isfinite(sum) && sum > 0, "invalid distribution");
    }
    double mass(int id) const { return std::exp(logits[id] - maximum); }
    double logprob(int id) const { return logits[id] - maximum - std::log(sum); }
    int sample(std::mt19937_64 & rng) const {
        double target = std::generate_canonical<double, 53>(rng) * sum;
        for (int i = 0; i < size; ++i) {
            target -= mass(i);
            if (target < 0) return i;
        }
        return int(std::max_element(logits, logits + size) - logits);
    }
};

class Sampler {
    static constexpr int batch_capacity = 512;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_adapter_lora, decltype(&llama_adapter_lora_free)> adapter{nullptr, llama_adapter_lora_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
    const llama_vocab * vocab;
    llama_batch batch;
    Tokens saved_prefix;

    void add(int token, int pos, int sequence, bool logits) {
        int i = batch.n_tokens++;
        batch.token[i] = token;
        batch.pos[i] = pos;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = sequence;
        batch.logits[i] = logits;
    }

    void decode() {
        require(llama_decode(ctx.get(), batch) == 0, "llama_decode failed");
        batch.n_tokens = 0;
    }

    int prefill(const Tokens & tokens, int begin, int end, int seq, bool final_logits) {
        int row = -1;
        for (int pos = begin; pos < end; ++pos) {
            bool last = pos == end - 1 && final_logits;
            if (last) row = batch.n_tokens;
            add(tokens[pos], pos, seq, last);
            if (batch.n_tokens == batch_capacity || pos == end - 1) decode();
        }
        return row;
    }

    Tokens tokenize(const std::string & prompt) const {
        int n = llama_tokenize(vocab, prompt.data(), int(prompt.size()), nullptr, 0, true, true);
        require(n < 0, "could not size prompt");
        Tokens tokens(-n);
        require(llama_tokenize(vocab, prompt.data(), int(prompt.size()), tokens.data(),
                               int(tokens.size()), true, true) == int(tokens.size()), "tokenization failed");
        return tokens;
    }

    std::string render(const json & messages) const {
        std::vector<std::string> roles, contents;
        std::vector<llama_chat_message> chat;
        for (const auto & m : messages) {
            roles.push_back(m.at("role"));
            contents.push_back(m.at("content"));
        }
        for (size_t i = 0; i < roles.size(); ++i) chat.push_back({roles[i].c_str(), contents[i].c_str()});
        auto tmpl = llama_model_chat_template(model.get(), nullptr);
        require(tmpl, "model has no chat template");
        int n = llama_chat_apply_template(tmpl, chat.data(), chat.size(), true, nullptr, 0);
        require(n > 0, "chat template failed");
        std::string rendered(n + 1, '\0');
        require(llama_chat_apply_template(tmpl, chat.data(), chat.size(), true, rendered.data(), n + 1) == n,
                "chat template failed");
        rendered.resize(n);
        return rendered;
    }

    std::string piece(int token) const {
        std::string out(256, '\0');
        int n = llama_token_to_piece(vocab, token, out.data(), int(out.size()), 0, false);
        if (n < 0) {
            out.resize(-n);
            n = llama_token_to_piece(vocab, token, out.data(), int(out.size()), 0, false);
        }
        require(n >= 0, "token conversion failed");
        out.resize(n);
        return out;
    }

public:
    Sampler(const char * path, int threads, int capacity, const char * adapter_path) {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        model.reset(llama_model_load_from_file(path, mp));
        require(bool(model), "model load failed");
        vocab = llama_model_get_vocab(model.get());
        auto cp = llama_context_default_params();
        cp.n_ctx = capacity;
        cp.n_seq_max = 9;
        cp.n_batch = cp.n_ubatch = batch_capacity;
        cp.n_threads = cp.n_threads_batch = threads;
        cp.kv_unified = true;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        ctx.reset(llama_init_from_model(model.get(), cp));
        require(bool(ctx), "context initialization failed");
        if (adapter_path) {
            adapter.reset(llama_adapter_lora_init(model.get(), adapter_path));
            require(bool(adapter), "could not load LoRA adapter");
            auto * handle = adapter.get();
            float scale = 1.0f;
            require(llama_set_adapters_lora(ctx.get(), &handle, 1, &scale) == 0,
                    "could not attach LoRA adapter");
        }
        batch = llama_batch_init(batch_capacity, 0, 1);
    }
    ~Sampler() { llama_batch_free(batch); }

    json generate(const json & req) {
        const auto start = Clock::now();
        batch.n_tokens = 0;
        const auto mem = llama_get_memory(ctx.get());
        const std::string rendered = req.contains("prompt_ids") ? req.value("prompt_text", "") :
                                     render(req.at("messages"));
        const Tokens prompt = req.contains("prompt_ids") ? req.at("prompt_ids").get<Tokens>() :
                                                         tokenize(rendered);
        require(!prompt.empty(), "empty prompt");
        for (auto token : prompt) require(token >= 0 && token < llama_vocab_n_tokens(vocab),
                                          "prompt token out of vocabulary");
        const int limit = req.at("max_tokens");
        const int count = req.value("count", 8);
        const bool shared = req.at("mode") == "shared";
        const bool greedy = req.value("greedy", false);
        const auto forced = req.value("forced_ids", std::vector<Tokens>{});
        require(forced.empty() || int(forced.size()) == count, "wrong number of forced completions");
        for (const auto & ids : forced) {
            require(!ids.empty() && int(ids.size()) <= limit, "invalid forced completion length");
            for (auto token : ids) require(token >= 0 && token < llama_vocab_n_tokens(vocab),
                                          "forced token out of vocabulary");
        }
        require(count >= 1 && count <= 8 && limit >= 1, "invalid count or max_tokens");
        const int prompt_size = int(prompt.size());
        require(prompt_size + count * limit <= int(llama_n_ctx(ctx.get())), "KV context too small");
        int tokens_prefilled = 0;
        size_t prompt_state_bytes = 0;
        int reused = 0;
        double prefill_time = 0;
        double decode_time = 0;
        json completions = json::array();
        std::mt19937_64 rng(req.at("seed").get<uint64_t>());
        for (int run = 0; run < (shared ? 1 : count); ++run) {
            auto prefill_start = Clock::now();
            for (int seq = 1; seq <= 8; ++seq) llama_memory_seq_rm(mem, seq, -1, -1);
            if (shared) {
                // Reuse only the token-identical prefix. Recompute the last token for its logits.
                reused = int(std::mismatch(saved_prefix.begin(), saved_prefix.end(),
                                           prompt.begin(), prompt.end() - 1).first - saved_prefix.begin());
                require(llama_memory_seq_rm(mem, 0, reused, -1), "prefix eviction failed");
            } else {
                llama_memory_clear(mem, false);
                saved_prefix.clear();
            }
            int first_row = prefill(prompt, reused, prompt_size, 0, true);
            tokens_prefilled += prompt_size - reused;
            if (shared) saved_prefix = prompt;
            const int width = shared ? count : 1;
            std::vector<int> rows(width, first_row);
            std::vector<Tokens> ids(width);
            std::vector<std::vector<double>> lps(width);
            std::vector<std::string> texts(width);
            if (shared) {
                for (int i = 0; i < width; ++i) llama_memory_seq_cp(mem, 0, i + 1, 0, -1);
            }
            prefill_time += seconds(prefill_start);
            if (run == 0) prompt_state_bytes = llama_state_seq_get_size(ctx.get(), 0);
            auto decode_start = Clock::now();
            for (int step = 0; step < limit; ++step) {
                for (int i = 0; i < width; ++i) {
                    if (rows[i] < 0) continue;
                    Distribution p(llama_get_logits_ith(ctx.get(), rows[i]), llama_vocab_n_tokens(vocab));
                    const Tokens * replay = forced.empty() ? nullptr : &forced[shared ? i : run];
                    int token;
                    if (replay) {
                        token = replay->at(step);
                    } else if (greedy) {
                        token = int(std::max_element(p.logits, p.logits + p.size) - p.logits);
                    } else {
                        token = p.sample(rng);
                    }
                    ids[i].push_back(token);
                    lps[i].push_back(p.logprob(token));
                    if (llama_vocab_is_eog(vocab, token)) {
                        require(!replay || step + 1 == int(replay->size()), "forced tokens follow EOG");
                        rows[i] = -1;
                        continue;
                    }
                    texts[i] += piece(token);
                    rows[i] = replay && step + 1 == int(replay->size()) ? -1 : batch.n_tokens;
                    if (rows[i] >= 0 && step + 1 < limit) add(token, prompt_size + step, shared ? i + 1 : 0, true);
                }
                if (!batch.n_tokens) break;
                decode();
            }
            decode_time += seconds(decode_start);
            for (int i = 0; i < width; ++i) {
                completions.push_back({{"text", texts[i]}, {"ids", ids[i]}, {"logprobs", lps[i]}});
            }
        }
        return {{"prompt_ids", prompt}, {"prompt_text", rendered}, {"answers", completions},
                {"prefill_tokens", tokens_prefilled}, {"prefill_s", prefill_time},
                {"prompt_state_bytes", prompt_state_bytes},
                {"decode_s", decode_time}, {"total_s", seconds(start)}};
    }

    json rescore(const json & req) {
        batch.n_tokens = 0;
        llama_memory_clear(llama_get_memory(ctx.get()), false);
        saved_prefix.clear();
        Tokens prompt = req.at("prompt_ids");
        Tokens answer = req.at("ids");
        require(!prompt.empty() && !answer.empty(), "empty sequence");
        require(prompt.size() + answer.size() <= llama_n_ctx(ctx.get()), "sequence exceeds context");
        int row = prefill(prompt, 0, int(prompt.size()), 0, true);
        std::vector<double> lps;
        for (size_t i = 0; i < answer.size(); ++i) {
            require(answer[i] >= 0 && answer[i] < llama_vocab_n_tokens(vocab), "token out of vocabulary");
            Distribution p(llama_get_logits_ith(ctx.get(), row), llama_vocab_n_tokens(vocab));
            lps.push_back(p.logprob(answer[i]));
            if (i + 1 < answer.size()) {
                add(answer[i], int(prompt.size() + i), 0, true);
                decode();
                row = 0;
            }
        }
        return {{"logprobs", lps}};
    }
};

int main(int argc, char ** argv) {
    if (argc != 4 && argc != 5) {
        std::cerr << "usage: ldls_sampler MODEL THREADS CONTEXT [ADAPTER]\n";
        return 2;
    }
    llama_backend_init();
    try {
        Sampler sampler(argv[1], std::stoi(argv[2]), std::stoi(argv[3]), argc == 5 ? argv[4] : nullptr);
        for (std::string line; std::getline(std::cin, line);) {
            auto req = json::parse(line);
            auto out = req.contains("ids") ? sampler.rescore(req) : sampler.generate(req);
            std::cout << out.dump(-1, ' ', true, json::error_handler_t::replace) << std::endl;
        }
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    llama_backend_free();
}
